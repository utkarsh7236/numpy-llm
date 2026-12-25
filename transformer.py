"""A byte-level GPT-style decoder with explicit derivatives.

Four blocks, each a multi-head causal self-attention layer followed by a GELU MLP.
Each sublayer reads a LayerNorm of the residual stream and adds its output back to it.

Running this file trains the model and saves the best weights to model.npz.
generate.py loads them back to sample text, so recall never needs retraining.

The code is meant to move to JAX. The model functions use only operations that
jax.numpy also has, never update an array in place, and keep the dtype of their
inputs: constants are Python numbers, since numpy scalars would promote float32
arrays to float64. Random numbers, data loading and printing stay outside them.
"""

import json
import math
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np

# The learning-rate schedule was tuned on 2026-12-21 for a smaller model, and its peak
# lowered for this one on 2026-12-24 (see notes.md).
seed = 7236
context_length = 256  # Long enough to keep the question in view while answering.
embedding_dim = 256
hidden_dim = 1024
n_heads = 4  # Attention heads per layer, each embedding_dim // n_heads wide.
n_blocks = 4  # Each block is an attention layer followed by an MLP.
batch_size = 16
learning_rate = 0.001  # Peak rate, after the warmup. 0.003 suited d = 128 but learns slowly here.
warmup_steps = 200
min_lr_fraction = 0.1  # The cosine decay ends at this fraction of the peak.
n_iterations = 35_000
eval_interval = 500
eval_windows = 512  # Fixed windows drawn once from each split for every evaluation.
temperature = 0.7  # Default for generate.py. Lower values loop on "the the the".
vocab_size = 256  # Every UTF-8 byte is a token.
dtype = np.float32  # Weights and arithmetic. The derivative check runs in float64.
# The sublayers in order, each as (kind, index among layers of that kind).
layers = tuple((kind, i) for i in range(1, n_blocks + 1) for kind in ('attention', 'mlp'))
norm_eps = 1e-5  # Added to the variance in every LayerNorm.
gelu_scale = math.sqrt(2 / math.pi)  # GELU uses the tanh form, as in GPT-2.
data_dir = Path(__file__).with_name('training')  # train.txt and val.txt from prepare_data.py
text_file = None  # Set a UTF-8 path to train on one file instead, split 90/10.
model_file = Path(__file__).with_name('model.npz')
# Seconds between progress lines while training (0: none). train.sh and train.pbs set
# TRAIN_PROGRESS so that train_display.py can draw a progress bar between evaluations.
progress_seconds = float(os.environ.get('TRAIN_PROGRESS', 0))
# Threads that share the rows of each training batch and evaluation chunk. numpy releases
# Python's lock inside its array operations, so the threads run at once; one thread alone
# leaves the element-wise work (softmax, GELU, LayerNorm), most of a step, on one core.
# Give each thread one BLAS thread (OPENBLAS_NUM_THREADS=1): threads calling a multithreaded
# OpenBLAS wait on each other. train.sh and train.pbs set both (see notes.md, 2026-12-24).
n_threads = int(os.environ.get('TRAIN_THREADS', 1))


def encode(text):
    """Convert text to UTF-8 bytes, so every string is in the vocabulary."""
    return np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int32)


def decode(tokens):
    return bytes(int(t) for t in tokens).decode('utf-8', errors='replace')


def load_splits():
    """Return the training bytes in memory and the validation bytes as a memory map.

    Every batch reads 16 random windows. From a memory map each is a separate read
    from the file system, which on Lustre took about 80 ms each (1.3 s a batch) on
    2026-12-24, so the training split (7.4 GB) is read once instead. Validation is
    only read once, for the fixed evaluation windows.
    """
    if text_file is not None:
        data = np.fromfile(text_file, dtype=np.uint8)
        split = int(0.9 * len(data))
        return data[:split], data[split:]
    if not (data_dir / 'train.txt').exists():
        raise FileNotFoundError('Run prepare_data.py to fill the training folder.')
    return (np.fromfile(data_dir / 'train.txt', dtype=np.uint8),
            np.memmap(data_dir / 'val.txt', dtype=np.uint8, mode='r'))


def get_batch(data, rng, size=None):
    """Draw windows of T + 1 bytes from one split only."""
    starts = rng.integers(len(data) - context_length, size=size or batch_size)
    windows = data[starts[:, None] + np.arange(context_length + 1)].astype(np.int32)
    return windows[:, :-1], windows[:, 1:]


def initialize_parameters(rng, vocab_size, T, d, h, dtype=dtype):
    """Initialize embeddings and scale linear maps by inverse sqrt(fan-in)."""
    if d % n_heads:
        raise ValueError(f'An embedding width of {d} does not split into {n_heads} heads.')

    def matrix(m, n):
        return rng.standard_normal((m, n)) / math.sqrt(m)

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
    return {name: w.astype(dtype) for name, w in p.items()}


def one_hot(indices, n, dtype):
    """Row indices[...] of the n x n identity, with shape indices.shape + (n,)."""
    return (indices[..., None] == np.arange(n)).astype(dtype)


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def layer_norm(y, p, n):
    """Normalize each row to zero mean and unit variance, then scale and shift."""
    centered = y - y.mean(axis=-1, keepdims=True)
    inv_std = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + norm_eps)
    y_hat = centered * inv_std
    return y_hat * p[f'gamma{n}'] + p[f'beta{n}'], (y_hat, inv_std)


def split_heads(x):
    """(B, T, d) -> (B, H, T, d/H). Head a gets the a-th block of d/H columns."""
    B, T, d = x.shape
    return x.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(x):
    """(B, H, T, d/H) -> (B, T, d), placing the heads' columns side by side."""
    B, H, T, d_head = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * d_head)


def attention(x, p, i):
    """Causal multi-head self-attention, [A_1 V_1, ..., A_H V_H] W_o. The caller adds the residual."""
    T = x.shape[1]
    q, k, v = (split_heads(x @ p[f'W_{n}{i}']) for n in 'qkv')  # (B, H, T, d/H)
    q = q * q.shape[-1] ** -0.5  # Dividing Q by sqrt(d/H) is cheaper than dividing the scores.
    scores = q @ k.swapaxes(-1, -2)  # (B, H, T, T)
    causal = np.tril(np.ones((T, T), dtype=bool))  # Row t may only see columns up to t.
    a = softmax(np.where(causal, scores, -np.inf))
    u = merge_heads(a @ v)  # (B, T, d)
    return u @ p[f'W_o{i}'], (x, q, k, v, a, u)


def gelu(r):
    """GELU in its tanh form, r s with s = (1 + tanh(sqrt(2/pi) (r + 0.044715 r^3))) / 2.

    Also returns s, which the derivative reuses. Powers are written as products:
    numpy has no fast path for r**3 and calls pow on every element.
    """
    s = 0.5 + 0.5 * np.tanh(r * (gelu_scale + gelu_scale * 0.044715 * (r * r)))
    return r * s, s


def gelu_derivative(r, s, z):
    """d GELU/dr = s + 2 z (1 - s) sqrt(2/pi) (1 + 3 * 0.044715 r^2), given s and z = r s."""
    return s + z * (1 - s) * (2 * gelu_scale + 6 * gelu_scale * 0.044715 * (r * r))


def mlp(x, p, i):
    """The same GELU network on every row, GELU(x W_up) W_down. The caller adds the residual."""
    r = x @ p[f'W_up{i}']
    z, s = gelu(r)
    return z @ p[f'W_down{i}'], (x, r, s, z)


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
    s = logits - logits.max(axis=-1, keepdims=True)
    # Compute log probabilities before exponentiating to avoid log(0).
    log_probs = s - np.log(np.exp(s).sum(axis=-1, keepdims=True))
    targets = one_hot(y, logits.shape[-1], logits.dtype)
    loss = -(log_probs * targets).sum() / y.size
    return loss, (np.exp(log_probs) - targets) / y.size  # softmax minus one-hot targets


def split_rows(start, stop, parts):
    """Split rows start..stop into at most `parts` slices whose sizes differ by at most one."""
    parts = max(1, min(parts, stop - start))
    bounds = [start + (stop - start) * k // parts for k in range(parts + 1)]
    return [slice(a, b) for a, b in zip(bounds, bounds[1:])]


@lru_cache(maxsize=None)
def thread_pool(threads):
    """One pool per thread count, kept for the whole run."""
    return ThreadPoolExecutor(threads, thread_name_prefix='rows')


def map_rows(f, row_slices):
    """f applied to each slice of rows, on n_threads threads at once."""
    if n_threads <= 1 or len(row_slices) == 1:
        return [f(rows) for rows in row_slices]
    return list(thread_pool(n_threads).map(f, row_slices))


def evaluate(p, x, y, chunk=64):
    """Mean cross-entropy over many windows, in chunks to bound memory.

    The threads share each chunk, so memory stays that of one chunk.
    """
    def summed_loss(rows):
        return float(cross_entropy(forward(x[rows], p)[0], y[rows])[0]) * y[rows].size
    total = 0
    for i in range(0, len(x), chunk):
        total += sum(map_rows(summed_loss, split_rows(i, min(i + chunk, len(x)), n_threads)))
    return total / y.size


def loss_and_gradients(p, x, y):
    """Mean cross-entropy of a batch and its gradient, with the rows shared among threads.

    Each thread runs forward and backward on its own rows. Weighting each part by its
    share of the rows gives the mean over the batch: the same as one pass, up to rounding.
    """
    def part(rows):
        logits, cache = forward(x[rows], p)
        loss, dlogits = cross_entropy(logits, y[rows])
        return loss, backward(dlogits, cache, p)
    row_slices = split_rows(0, len(x), n_threads)
    results = map_rows(part, row_slices)
    if len(results) == 1:
        return results[0]
    weights = [(rows.stop - rows.start) / len(x) for rows in row_slices]
    loss = sum(w * loss for w, (loss, _) in zip(weights, results))
    grads = {name: sum(w * g[name] for w, (_, g) in zip(weights, results)) for name in results[0][1]}
    return loss, grads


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
    x, r, s, z = cache
    grads[f'W_down{i}'] = outer_sum(z, dout)
    dr = (dout @ p[f'W_down{i}'].T) * gelu_derivative(r, s, z)
    grads[f'W_up{i}'] = outer_sum(x, dr)
    return dr @ p[f'W_up{i}'].T


def attention_backward(dout, cache, p, i, grads):
    """Store the attention weight derivatives in grads and return d(loss)/d(input)."""
    x, q, k, v, a, u = cache  # q is already divided by sqrt(d/H).
    grads[f'W_o{i}'] = outer_sum(u, dout)
    du = split_heads(dout @ p[f'W_o{i}'].T)  # (B, H, T, d/H)
    da = du @ v.swapaxes(-1, -2)
    dv = a.swapaxes(-1, -2) @ du
    # Each softmax row has Jacobian diag(a) - a a^T. Masked entries stay zero.
    ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
    dq = (ds @ k) * q.shape[-1] ** -0.5
    dk = ds.swapaxes(-1, -2) @ q

    dx = 0
    for n, derivative in [('q', dq), ('k', dk), ('v', dv)]:
        derivative = merge_heads(derivative)
        grads[f'W_{n}{i}'] = outer_sum(x, derivative)
        dx = dx + derivative @ p[f'W_{n}{i}'].T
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
    # Repeated bytes add up; the one-hot product sums them without an in-place update.
    grads['E'] = outer_sum(one_hot(tokens, p['E'].shape[0], dx.dtype), dx)
    grads['P'] = np.pad(dx.sum(axis=0), ((0, p['P'].shape[0] - tokens.shape[1]), (0, 0)))
    return grads


sublayers = dict(mlp=mlp, attention=attention)
sublayer_backwards = dict(mlp=mlp_backward, attention=attention_backward)


def learning_rate_at(step):
    """Rise linearly for warmup_steps, then follow a half cosine down to the minimum."""
    if step <= warmup_steps:
        return learning_rate * step / warmup_steps
    progress = (step - warmup_steps) / (n_iterations - warmup_steps)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    return learning_rate * (min_lr_fraction + (1 - min_lr_fraction) * cosine)


def adam(p, grads, m, v, step):
    """Return the updated parameters and moments. Bias correction assumes steps start at 1."""
    beta1, beta2 = 0.9, 0.999
    lr = learning_rate_at(step)
    m = {name: beta1 * m[name] + (1 - beta1) * g for name, g in grads.items()}
    v = {name: beta2 * v[name] + (1 - beta2) * g**2 for name, g in grads.items()}
    p = {name: w - lr * (m[name] / (1 - beta1**step)) / (np.sqrt(v[name] / (1 - beta2**step)) + 1e-8)
         for name, w in p.items()}
    return p, m, v


def gradient_check():
    """Compare every derivative with finite differences on a tiny network, in float64."""
    # Five positions but windows of four, so the last row of P must get a zero derivative.
    p = initialize_parameters(np.random.default_rng(7), 4, 5, 2 * n_heads, 5, np.float64)
    tokens = np.array([[0, 1, 0, 2], [3, 2, 1, 1]], dtype=np.int32)
    y = np.array([[1, 0, 2, 3], [2, 1, 1, 0]], dtype=np.int32)
    logits, cache = forward(tokens, p)
    grads = backward(cross_entropy(logits, y)[1], cache, p)

    def loss(name, w):
        return cross_entropy(forward(tokens, {**p, name: w})[0], y)[0]

    eps = 1e-5
    for name, w in p.items():
        shifts = eps * np.eye(w.size).reshape(w.size, *w.shape)  # One element at a time.
        numeric = np.array([(loss(name, w + s) - loss(name, w - s)) / (2 * eps)
                            for s in shifts]).reshape(w.shape)
        g = grads[name]
        error = np.linalg.norm(g - numeric) / (np.linalg.norm(g) + np.linalg.norm(numeric))
        print(f'{name:7} relative gradient error {error:.3e}')
        if not (error < 1e-5 and np.linalg.norm(g) > 0):
            raise ArithmeticError(f'Gradient check failed for {name}')

    # Training in float32 must stay in float32: one numpy float64 scalar would promote it.
    p32 = {name: w.astype(np.float32) for name, w in p.items()}
    logits32, cache32 = forward(tokens, p32)
    loss32, dlogits32 = cross_entropy(logits32, y)
    grads32 = backward(dlogits32, cache32, p32)
    zeros = {name: np.zeros_like(w) for name, w in p32.items()}
    updated = adam(p32, grads32, zeros, zeros, 1)
    arrays = [logits32, loss32, *grads32.values(), *(w for d in updated for w in d.values())]
    if promoted := {str(w.dtype) for w in arrays} - {'float32'}:
        raise TypeError(f'float32 inputs gave {", ".join(sorted(promoted))} results')

    for t in range(1, tokens.shape[1]):
        changed = np.where(np.arange(tokens.shape[1]) >= t, (tokens + 1) % 4, tokens)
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
    best_loss = math.inf
    history = []
    start = last_report = time.monotonic()
    recent = []
    print(' step    train    valid   valid perplexity')
    try:
        for step in range(n_iterations + 1):
            if step % eval_interval == 0 or step == n_iterations:
                tr, val = [evaluate(p, x, y) for x, y in fixed]
                if val < best_loss:
                    # adam returns new arrays, so these are never overwritten: no copy needed.
                    best_loss, best_step, best = val, step, p
                history.append((step, tr, val))
                print(f'{step:5}  {tr:7.4f}  {val:7.4f}  {math.exp(val):8.2f}', flush=True)
            if step == n_iterations:
                break
            x, y = get_batch(train_data, rng)
            loss, grads = loss_and_gradients(p, x, y)
            if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
                raise FloatingPointError(f'Nonfinite loss or gradient at step {step}')
            p, m, v = adam(p, grads, m, v, step + 1)
            if bad := [name for name, w in p.items() if not np.isfinite(w).all()]:
                raise FloatingPointError(f'Nonfinite values in {", ".join(bad)}')
            recent.append(float(loss))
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


def architecture():
    """What the weight shapes do not record: the sublayer order, heads and activation."""
    return dict(layers=[kind for kind, _ in layers], n_heads=n_heads, activation='gelu')


def save_model(path, p, info):
    """Write every weight array plus a JSON record of how they were trained."""
    np.savez(path, config=json.dumps(info), **p)


def load_model(path=model_file):
    """Return the saved weights and their training record.

    The shapes of the weights fix T, d, h and C, so editing those hyperparameters
    above does not change a model that was already trained. The sublayer order,
    number of heads and activation are recorded instead, and must match this code.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'No trained model at {path}. Train one with ./train.sh (PBS) or ./train.sh train (here)')
    with np.load(path) as f:
        info = json.loads(str(f['config']))
        p = {name: f[name] for name in f.files if name != 'config'}
    saved = {key: info.get(key) for key in architecture()}
    names = initialize_parameters(np.random.default_rng(0), 1, 1, n_heads, 1).keys()
    if saved != architecture() or any(name not in p for name in names):
        old = ', '.join(f'{key} {value}' for key, value in saved.items())
        raise ValueError(f'{path.name} was trained with another architecture ({old}). '
                         'Retrain with ./train.sh (PBS) or ./train.sh train (here)')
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
        logits, _ = forward(np.array([tokens[-T:]], dtype=np.int32), p)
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
    info = dict(**architecture(), n_blocks=n_blocks, context_length=context_length,
                embedding_dim=embedding_dim, hidden_dim=hidden_dim, vocab_size=vocab_size,
                dtype=np.dtype(dtype).name, batch_size=batch_size,
                learning_rate=learning_rate, warmup_steps=warmup_steps,
                min_lr_fraction=min_lr_fraction, n_iterations=n_iterations,
                last_eval_step=int(history[-1, 0]), eval_windows=eval_windows, seed=seed,
                threads=n_threads,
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
