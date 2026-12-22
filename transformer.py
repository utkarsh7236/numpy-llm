"""A byte-level decoder (MLP, attention, MLP, attention, MLP) with explicit derivatives.

Each sublayer reads a LayerNorm of the residual stream and adds its output back to it.

Running this file trains the model and saves the best weights to model.npz.
generate.py loads them back to sample text, so recall never needs retraining.
"""

import json
import os
import signal
import time
from pathlib import Path
import numpy as np

# Tuned on 2026-12-21 (see notes.md). Training takes about 14 minutes on an M3 Pro.
seed = 7236
context_length = 256  # Long enough to keep the question in view while answering.
embedding_dim = 128
hidden_dim = 512
batch_size = 16
learning_rate = 0.003  # Peak rate, after the warmup. 0.004 collapsed for some seeds.
warmup_steps = 200
min_lr_fraction = 0.1  # The cosine decay ends at this fraction of the peak.
n_iterations = 35_000
eval_interval = 500
eval_windows = 512  # Fixed windows drawn once from each split for every evaluation.
temperature = 0.7  # Default for generate.py. Lower values loop on "the the the".
vocab_size = 256  # Every UTF-8 byte is a token.
# The sublayers in order, each as (kind, index among layers of that kind).
layers = (('mlp', 1), ('attention', 1), ('mlp', 2), ('attention', 2), ('mlp', 3))
norm_eps = 1e-5  # Added to the variance in every LayerNorm.
data_dir = Path(__file__).with_name('training')  # train.txt and val.txt from prepare_data.py
text_file = None  # Set a UTF-8 path to train on one file instead, split 90/10.
model_file = Path(__file__).with_name('model.npz')
# Seconds between progress lines while training (0: none). train.sh and train.pbs set
# TRAIN_PROGRESS so that train_display.py can draw a progress bar between evaluations.
progress_seconds = float(os.environ.get('TRAIN_PROGRESS', 0))


def encode(text):
    """Convert text to UTF-8 bytes, so every string is in the vocabulary."""
    return np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(int)


def decode(tokens):
    return bytes(int(t) for t in tokens).decode('utf-8', errors='replace')


def load_splits():
    """Return the training and validation bytes as read-only memory maps."""
    if text_file is not None:
        data = np.memmap(text_file, dtype=np.uint8, mode='r')
        split = int(0.9 * len(data))
        return data[:split], data[split:]
    if not (data_dir / 'train.txt').exists():
        raise FileNotFoundError('Run prepare_data.py to fill the training folder.')
    return [np.memmap(data_dir / f'{name}.txt', dtype=np.uint8, mode='r')
            for name in ('train', 'val')]


def get_batch(data, rng, size=None):
    """Draw windows of T + 1 bytes from one split only."""
    starts = rng.integers(len(data) - context_length, size=size or batch_size)
    windows = data[starts[:, None] + np.arange(context_length + 1)].astype(int)
    return windows[:, :-1], windows[:, 1:]


def initialize_parameters(rng, vocab_size, T, d, h):
    """Initialize embeddings and scale linear maps by inverse sqrt(fan-in)."""
    def matrix(m, n):
        return rng.standard_normal((m, n)) / np.sqrt(m)

    p = dict(E=rng.normal(0, 0.2, (vocab_size, d)), P=rng.normal(0, 0.02, (T, d)))
    for n, (kind, i) in enumerate(layers, 1):
        p[f'gamma{n}'], p[f'beta{n}'] = np.ones(d), np.zeros(d)  # LayerNorm n
        if kind == 'mlp':
            p[f'W_up{i}'], p[f'W_down{i}'] = matrix(d, h), matrix(h, d)
        else:
            for name in 'qkvo':
                p[f'W_{name}{i}'] = matrix(d, d)
    final = len(layers) + 1
    p[f'gamma{final}'], p[f'beta{final}'] = np.ones(d), np.zeros(d)
    p['W_out'] = matrix(d, vocab_size)
    return p


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def layer_norm(y, p, n):
    """Normalize each row to zero mean and unit variance, then scale and shift."""
    centered = y - y.mean(axis=-1, keepdims=True)
    inv_std = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + norm_eps)
    y_hat = centered * inv_std
    return y_hat * p[f'gamma{n}'] + p[f'beta{n}'], (y_hat, inv_std)


def attention(x, p, layer):
    """Causal self-attention, A V W_o. The caller adds the residual."""
    T = x.shape[1]
    q, k, v = (x @ p[f'W_{n}{layer}'] for n in 'qkv')
    scores = q @ k.swapaxes(1, 2) / np.sqrt(q.shape[-1])  # (B, T, T)
    mask = np.triu(np.full((T, T), -np.inf), k=1)
    a = softmax(scores + mask)
    u = a @ v
    return u @ p[f'W_o{layer}'], (x, q, k, v, a, u)


def mlp(x, p, i):
    """The same tanh network on every row, tanh(x W_up) W_down. The caller adds the residual."""
    z = np.tanh(x @ p[f'W_up{i}'])
    return z @ p[f'W_down{i}'], (x, z)


def forward(tokens, p):
    """Return logits and intermediate arrays needed for the chain rule.

    Parameters
    ----------
    tokens : integer array, shape (B, T)
        Each row is a sequence ordered from past to future.
    p : dict
        Embeddings and weight matrices.
    """
    T = tokens.shape[1]
    y = p['E'][tokens] + p['P'][:T]  # (B, T, d), the residual stream
    caches = []
    for n, (kind, i) in enumerate(layers, 1):
        normed, norm_cache = layer_norm(y, p, n)
        out, cache = sublayers[kind](normed, p, i)
        y = y + out
        caches.append((norm_cache, cache))
    g, final_cache = layer_norm(y, p, len(layers) + 1)
    logits = g @ p['W_out']  # (B, T, vocabulary)
    return logits, (tokens, caches, final_cache, g)


def cross_entropy(logits, y):
    """Return mean negative log probability and its derivative w.r.t. logits."""
    s = logits.reshape(-1, logits.shape[-1])
    s = s - s.max(axis=1, keepdims=True)
    target = np.arange(y.size), y.ravel()
    # Compute log probabilities before exponentiating to avoid log(0).
    log_probs = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    loss = -log_probs[target].mean()
    ds = np.exp(log_probs)
    ds[target] -= 1  # softmax minus one-hot targets
    return loss, ds.reshape(logits.shape) / y.size


def evaluate(p, x, y, chunk=256):
    """Mean cross-entropy over many windows, in chunks to bound memory."""
    total = sum(cross_entropy(forward(x[i:i+chunk], p)[0], y[i:i+chunk])[0] * y[i:i+chunk].size
                for i in range(0, len(x), chunk))
    return total / y.size


def outer_sum(left, right):
    """Sum outer products over all batch and time indices."""
    return left.reshape(-1, left.shape[-1]).T @ right.reshape(-1, right.shape[-1])


def layer_norm_backward(dout, cache, p, n, grads):
    """Store the gain and shift derivatives in grads and return d(loss)/d(input)."""
    y_hat, inv_std = cache
    grads[f'gamma{n}'] = (dout * y_hat).reshape(-1, y_hat.shape[-1]).sum(axis=0)
    grads[f'beta{n}'] = dout.reshape(-1, dout.shape[-1]).sum(axis=0)
    dy_hat = dout * p[f'gamma{n}']
    return inv_std * (dy_hat - dy_hat.mean(axis=-1, keepdims=True)
                      - y_hat * (dy_hat * y_hat).mean(axis=-1, keepdims=True))


def mlp_backward(dout, cache, p, i, grads):
    """Store the MLP weight derivatives in grads and return d(loss)/d(input)."""
    x, z = cache
    grads[f'W_down{i}'] = outer_sum(z, dout)
    dr = (dout @ p[f'W_down{i}'].T) * (1 - z**2)
    grads[f'W_up{i}'] = outer_sum(x, dr)
    return dr @ p[f'W_up{i}'].T


def attention_backward(dout, cache, p, layer, grads):
    """Store the attention weight derivatives in grads and return d(loss)/d(input)."""
    x, q, k, v, a, u = cache
    grads[f'W_o{layer}'] = outer_sum(u, dout)
    du = dout @ p[f'W_o{layer}'].T
    da = du @ v.swapaxes(1, 2)
    dv = a.swapaxes(1, 2) @ du
    # Each softmax row has Jacobian diag(a) - a a^T. Masked entries stay zero.
    ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
    ds /= np.sqrt(q.shape[-1])
    dq = ds @ k
    dk = ds.swapaxes(1, 2) @ q

    dx = 0
    for n, derivative in [('q', dq), ('k', dk), ('v', dv)]:
        grads[f'W_{n}{layer}'] = outer_sum(x, derivative)
        dx += derivative @ p[f'W_{n}{layer}'].T
    return dx


def backward(dlogits, cache, p):
    """Propagate the mean loss gradient back through every residual sublayer."""
    tokens, caches, final_cache, g = cache
    grads = {}

    grads['W_out'] = outer_sum(g, dlogits)
    dy = layer_norm_backward(dlogits @ p['W_out'].T, final_cache, p, len(layers) + 1, grads)
    for n in range(len(layers), 0, -1):
        kind, i = layers[n - 1]
        norm_cache, sublayer_cache = caches[n - 1]
        dnormed = sublayer_backwards[kind](dy, sublayer_cache, p, i, grads)
        dy = dy + layer_norm_backward(dnormed, norm_cache, p, n, grads)  # + residual path

    dx = dy
    grads['E'] = np.zeros_like(p['E'])
    np.add.at(grads['E'], tokens, dx)  # Repeated indices must accumulate.
    grads['P'] = np.zeros_like(p['P'])
    grads['P'][:tokens.shape[1]] = dx.sum(axis=0)
    return grads


sublayers = dict(mlp=mlp, attention=attention)
sublayer_backwards = dict(mlp=mlp_backward, attention=attention_backward)


def learning_rate_at(step):
    """Rise linearly for warmup_steps, then follow a half cosine down to the minimum."""
    if step <= warmup_steps:
        return learning_rate * step / warmup_steps
    progress = (step - warmup_steps) / (n_iterations - warmup_steps)
    cosine = (1 + np.cos(np.pi * progress)) / 2
    return learning_rate * (min_lr_fraction + (1 - min_lr_fraction) * cosine)


def adam(p, grads, m, v, step):
    """Update parameters in place. Bias correction assumes steps start at 1."""
    beta1, beta2 = 0.9, 0.999
    lr = learning_rate_at(step)
    for name, g in grads.items():
        m[name] = beta1 * m[name] + (1 - beta1) * g
        v[name] = beta2 * v[name] + (1 - beta2) * g**2
        m_hat = m[name] / (1 - beta1**step)
        v_hat = v[name] / (1 - beta2**step)
        p[name] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if not np.isfinite(p[name]).all():
            raise FloatingPointError(f"Nonfinite values in {name}")


def gradient_check():
    """Compare every derivative on a tiny repeated-token batch."""
    p = initialize_parameters(np.random.default_rng(7), 4, 4, 3, 5)
    tokens = np.array([[0, 1, 0, 2], [3, 2, 1, 1]])
    y = np.array([[1, 0, 2, 3], [2, 1, 1, 0]])
    logits, cache = forward(tokens, p)
    grads = backward(cross_entropy(logits, y)[1], cache, p)
    eps = 1e-5
    for name, w in p.items():
        numeric = np.empty_like(w)
        for i in np.ndindex(w.shape):
            original = w[i]
            w[i] = original + eps
            plus = cross_entropy(forward(tokens, p)[0], y)[0]
            w[i] = original - eps
            minus = cross_entropy(forward(tokens, p)[0], y)[0]
            w[i] = original
            numeric[i] = (plus - minus) / (2 * eps)
        g = grads[name]
        error = np.linalg.norm(g - numeric) / (np.linalg.norm(g) + np.linalg.norm(numeric))
        print(f'{name:7} relative gradient error {error:.3e}')
        if not (error < 1e-5 and np.linalg.norm(g) > 0):
            raise ArithmeticError(f'Gradient check failed for {name}')

    for t in range(1, tokens.shape[1]):
        changed = tokens.copy()
        changed[:, t:] = (changed[:, t:] + 1) % 4
        np.testing.assert_allclose(forward(changed, p)[0][:, :t], logits[:, :t],
                                   atol=1e-12, rtol=0)
    print('Causality check passed')


def train(train_data, val_data):
    """Return the parameters with the lowest validation loss and the loss history.

    Ctrl-C, or SIGTERM from a PBS qdel or walltime limit, stops training early
    and keeps the best parameters seen so far.
    """
    if min(len(train_data), len(val_data)) <= context_length:
        raise ValueError("Each split needs at least context_length + 1 bytes.")

    rng = np.random.default_rng(seed)
    p = initialize_parameters(rng, vocab_size, context_length, embedding_dim, hidden_dim)
    print('Trainable parameters:', sum(w.size for w in p.values()))
    fixed = [get_batch(part, rng, eval_windows) for part in (train_data, val_data)]
    m = {name: np.zeros_like(w) for name, w in p.items()}
    v = {name: np.zeros_like(w) for name, w in p.items()}
    best_loss = np.inf
    history = []
    start = last_report = time.monotonic()
    recent = []
    print(' step    train    valid   valid perplexity')
    try:
        for step in range(n_iterations + 1):
            if step % eval_interval == 0 or step == n_iterations:
                tr, val = [evaluate(p, x, y) for x, y in fixed]
                if val < best_loss:
                    best_loss, best_step = val, step
                    best = {name: w.copy() for name, w in p.items()}
                history.append((step, tr, val))
                print(f'{step:5}  {tr:7.4f}  {val:7.4f}  {np.exp(val):8.2f}', flush=True)
            if step == n_iterations:
                break
            x, y = get_batch(train_data, rng)
            logits, cache = forward(x, p)
            loss, dlogits = cross_entropy(logits, y)
            grads = backward(dlogits, cache, p)
            if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
                raise FloatingPointError(f'Nonfinite loss or gradient at step {step}')
            adam(p, grads, m, v, step + 1)
            recent.append(loss)
            if progress_seconds and time.monotonic() - last_report >= progress_seconds:
                last_report = time.monotonic()
                print(f'progress step {step + 1}/{n_iterations}  loss {np.mean(recent):.4f}  '
                      f'lr {learning_rate_at(step + 1):.2e}  time {last_report - start:.1f}',
                      flush=True)
                recent = []
    except KeyboardInterrupt:
        print('Stopped early; keeping the best parameters so far.')
    print(f'Lowest validation loss at step {best_step}: {best_loss:.4f}')
    return best, np.array(history), best_step, best_loss


def save_model(path, p, info):
    """Write every weight array plus a JSON record of how they were trained."""
    np.savez(path, config=json.dumps(info), **p)


def load_model(path=model_file):
    """Return the saved weights and their training record.

    The shapes of the weights fix T, d, h and C, so editing the hyperparameters
    above does not change a model that was already trained.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'No trained model at {path}. Train one with ./train.sh (PBS) or ./train.sh train (here)')
    with np.load(path) as f:
        info = json.loads(str(f['config']))
        p = {name: f[name] for name in f.files if name != 'config'}
    names = initialize_parameters(np.random.default_rng(0), 1, 1, 1, 1).keys()
    if missing := [name for name in names if name not in p]:
        raise KeyError(f'{path} is missing {", ".join(missing)}: it was trained with an '
                       'older architecture. Retrain with ./train.sh (PBS) or ./train.sh train (here)')
    return p, info


def generate(p, prompt, rng, n_tokens=200, temperature=temperature, stop=None):
    """Sample bytes from the model, feeding back only the most recent context.

    Returns the prompt plus the new text. Sampling ends early once the new text
    ends with stop, which is then removed.
    """
    if not prompt or temperature <= 0:
        raise ValueError('Provide a nonempty prompt and positive temperature.')
    T = p['P'].shape[0]
    tokens = encode(prompt).tolist()
    start = len(tokens)
    stop_tokens = encode(stop).tolist() if stop else None
    for _ in range(n_tokens):
        logits, _ = forward(np.array([tokens[-T:]]), p)
        probs = softmax(logits[0, -1] / temperature)
        tokens.append(int(rng.choice(len(probs), p=probs)))
        if stop_tokens and tokens[start:][-len(stop_tokens):] == stop_tokens:
            del tokens[-len(stop_tokens):]
            break
    return decode(tokens)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')  # Save the figure without opening a window.
    import matplotlib.pyplot as plt

    signal.signal(signal.SIGTERM, signal.default_int_handler)  # Treat like Ctrl-C.
    gradient_check()
    train_data, val_data = load_splits()
    params, history, best_step, best_loss = train(train_data, val_data)
    info = dict(layers=[kind for kind, _ in layers], context_length=context_length, embedding_dim=embedding_dim,
                hidden_dim=hidden_dim, vocab_size=vocab_size, batch_size=batch_size,
                learning_rate=learning_rate, warmup_steps=warmup_steps,
                min_lr_fraction=min_lr_fraction, n_iterations=n_iterations,
                last_eval_step=int(history[-1, 0]), eval_windows=eval_windows, seed=seed,
                best_step=int(best_step), val_loss=float(best_loss),
                data=str(text_file) if text_file else 'training/train.txt')
    save_model(model_file, params, info)
    print(f'Saved the step {best_step} weights to {model_file.name}')

    plt.plot(history[:, 0], history[:, 1], label='Training')
    plt.plot(history[:, 0], history[:, 2], label='Validation')
    plt.xlabel('Gradient steps')
    plt.ylabel('Cross-entropy (nats per byte)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('loss.png')
