# numpy-llm

A small byte-level language model written from scratch in numpy, with every derivative worked out by hand. It is a more complex version of [small-language-model](https://github.com/utkarsh7236/small-language-model), trained on one million instruction-following conversations and 664,000 astrophysics documents. The math is in [transformer.pdf](transformer.pdf).

## Architecture

Three residual layers: causal self-attention, a tanh MLP, then causal self-attention again. Each attention layer has a single head, and there is no LayerNorm. Every UTF-8 byte is a token, so any text can be encoded.

```
    text → UTF-8 bytes; the model reads the last 256    c_1 … c_256, each in 0…255
                  │
    ┌─────────────▼─────────────┐
    │  embed     X = E[c] + P   │             E: 256×128   P: 256×128
    └─────────────┬─────────────┘
                  │ X  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  causal self-attention 1      │     W_q1 W_k1 W_v1 W_o1: 128×128 each
      │ │  softmax(QKᵀ/√d + mask) V W_o │
      │ └─────────┬─────────────────────┘
      └──────────(+)   H = X + Attn1(X)
                  │ H  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  MLP   tanh(H W_1) W_2        │     W_1: 128×512   W_2: 512×128
      │ └─────────┬─────────────────────┘
      └──────────(+)   F = H + MLP(H)
                  │ F  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  causal self-attention 2      │     W_q2 W_k2 W_v2 W_o2: 128×128 each
      │ │  softmax(QKᵀ/√d + mask) V W_o │
      │ └─────────┬─────────────────────┘
      └──────────(+)   G = F + Attn2(F)
                  │ G  (256×128)
    ┌─────────────▼─────────────┐
    │  unembed   L = G W_out    │             W_out: 128×256
    └─────────────┬─────────────┘
                  │ L  (256×256)
       softmax → p(next byte) at each of the 256 positions
```

The mask stops each position from attending to later ones, so one window of 256 bytes trains 256 next-byte predictions at once.

| Size | Symbol | Value |
|---|---|---|
| Vocabulary (bytes) | C | 256 |
| Context | T | 256 bytes |
| Embedding width | d | 128 |
| MLP hidden width | h | 512 |

| Weights | Shape | Parameters |
|---|---|---:|
| `E` byte embeddings | 256 × 128 | 32,768 |
| `P` position embeddings | 256 × 128 | 32,768 |
| Attention 1: `W_q1`, `W_k1`, `W_v1`, `W_o1` | 4 × (128 × 128) | 65,536 |
| MLP: `W_1`, `W_2` | 128 × 512, 512 × 128 | 131,072 |
| Attention 2: `W_q2`, `W_k2`, `W_v2`, `W_o2` | 4 × (128 × 128) | 65,536 |
| `W_out` | 128 × 256 | 32,768 |
| **Total** | | **360,448** |

Saved as float64, the weights take 2.9 MB.

## Usage

```sh
./train.sh                   # train, save model.npz, then sample the example prompts
./train.sh train             # train and save model.npz only
./train.sh submit            # train on a ricky2 compute node through PBS (train.pbs), then watch it
./train.sh watch [job]       # watch a submitted job again (default: your newest one)
./run.sh                     # load model.npz and chat: type a message, get a reply, repeat
./run.sh --raw               # continue each line you type as plain text instead
./run.sh --temperature 0.5 --tokens 400
```

While training runs here, or while you watch a PBS job, `train_display.py` draws an evaluation table under a live footer: a progress bar, recent training loss, learning rate, time per step, time left, and a sparkline of the validation loss with the best value so far. While the job is queued it shows the queue and PBS's comment. Ctrl-C while training here stops early and keeps the best weights; while watching, it only stops watching, and the job keeps running. When the output is not a terminal, the plain training output passes through.

Replies are sampled up to 2,000 bytes by default (`--tokens`). In chat mode a reply stops early when the model starts the next `User:` turn; with `--raw` there is no stop, so it runs the full length. Each message is answered on its own: earlier turns are not fed back in, and a 256-byte context would hold little of them anyway.

The first run creates `.venv` and downloads two datasets into `training/`: one million instruction-following conversations ([AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M](https://huggingface.co/datasets/AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M), 3.3 GB of parquet) and 664,000 astrophysics documents ([Ashu9675/space-llm-training-data](https://huggingface.co/datasets/Ashu9675/space-llm-training-data), 4.5 GB of arXiv astro-ph papers and abstracts plus space pages from FineWeb-Edu). Together they flatten to 8.2 GB of text, about 55% of it astrophysics. To rebuild the text after a change, delete `training/train.txt` or run `.venv/bin/python -I prepare_data.py`.

Training and recall are separate steps:

- **Train** (`transformer.py`): checks every derivative against finite differences, trains, and saves the weights with the lowest validation loss to `model.npz` with a JSON record of the hyperparameters and loss. It also writes `loss.png`. Ctrl-C stops training early and still saves the best weights so far.
- **Recall** (`generate.py`): loads `model.npz` and samples text, with no training. Each message is wrapped as `User: …\nAssistant:`, the format the model was trained on, and sampling stops when the model starts the next `User:` turn. `--raw` continues text as given. `--chat` (what `run.sh` runs) replies to one typed message at a time. With no message, it samples three example prompts and writes `results.txt`.

The model's sizes are read from the saved weights, so changing the hyperparameters in `transformer.py` does not affect a `model.npz` that was already trained.

## Training

| Setting | Value |
|---|---|
| Batch | 16 windows of 257 bytes |
| Steps | 35,000 (36M bytes, about 0.5% of `train.txt`) |
| Optimizer | Adam; learning rate warms up to 0.003 over 200 steps, then decays along a cosine to 0.0003 |
| Evaluation | every 500 steps, on the same 512 windows from each split |
| Time | about 14 minutes on an M3 Pro at T=64; at T=256 about 0.22 s/step on ricky2 with 8 threads, so roughly 2–2.5 hours |

## Results

Validation loss on 8,192 held-out bytes, each predicted from the 64 bytes before it (lower is better):

| Run | Parameters | Training | Loss (nats/byte) |
|---|---:|---|---:|
| Original settings: T=10, d=64, h=128, B=8, constant learning rate 0.002 | 82,560 | 5,000 steps, 13 s | 2.47 |
| Original settings, trained longer | 82,560 | 80,000 steps, about 1.5 min | 2.19 |
| Tuned settings with T=64, chat data only | 335,872 | 35,000 steps, about 14 min | **1.74** |
| Same, chat + astrophysics data (the current `model.npz`) | 335,872 | 35,000 steps, about 14 min | 1.82 chat / **1.61** astro |

The original settings level off near 2.2 within a couple of minutes, and with a constant learning rate they get worse if trained longer: by 450,000 steps the loss has risen by about 0.6. The rest of the improvement comes from the new settings: a 64-byte context, a wider model, and a learning rate that warms up and then decays. The tuning runs are in [notes.md](notes.md).

![Training and validation loss](loss.png)

The text is still not coherent. Since adding the astrophysics data, the model answers every prompt in the style of an arXiv paper. The opening of a sample at temperature 0.7 (`./train.sh`):

```
User: Write a short poem about the ocean.
Assistant: The function of the SFF a read in communis constection in to applications across, and stription of the total points of like stocheir a seastically supportant the densities creatures and interation treating a phydows.
```

## Files

| File | Contents |
|---|---|
| `transformer.py` | Model, backpropagation and training. Saves `model.npz` and `loss.png`. |
| `generate.py` | Loads `model.npz` and samples text. |
| `prepare_data.py` | Downloads both datasets and writes `training/train.txt` and `training/val.txt`. |
| `train.sh` | Creates the venv and data, then trains and samples the example prompts. `./train.sh submit` trains through PBS instead. |
| `train_display.py` | Draws training live, for `train.sh` and for a PBS job's log. |
| `train.pbs` | PBS job for ricky2: 8 cores, 6 h on `jupiterq`; streams output to `train.<job>.log`. |
| `run.sh` | Loads `model.npz` and replies to typed messages, one at a time. |
| `transformer.tex`, `transformer.pdf` | The math, matching `transformer.py`. |
| `notes.md` | Full change log. |
| `model.npz`, `loss.png`, `results.txt` | Weights, loss curve and samples from the last training run. |
