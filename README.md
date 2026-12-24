# numpy-llm

A small byte-level language model written from scratch in numpy, with every derivative worked out by hand. It is a more complex version of [small-language-model](https://github.com/utkarsh7236/small-language-model), trained on one million instruction-following conversations and 664,000 astrophysics documents. The math is in [transformer.pdf](transformer.pdf).

## Architecture

Five residual sublayers: three tanh MLPs with the two causal self-attention layers sandwiched between them (MLP, attention, MLP, attention, MLP). Each sublayer reads a LayerNorm of the residual stream and adds its output back to it ("pre-norm"), and a final LayerNorm comes before the output projection. Each attention layer has a single head. Every UTF-8 byte is a token, so any text can be encoded.

```
    text → UTF-8 bytes; the model reads the last 256    c_1 … c_256, each in 0…255
                  │
    ┌─────────────▼─────────────┐
    │  embed    Y0 = E[c] + P   │             E: 256×128   P: 256×128
    └─────────────┬─────────────┘
                  │ Y0  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 128 each
      │ ├───────────────────────────────┤
      │ │  MLP 1                        │     W_up1: 128×512   W_down1: 512×128
      │ │  tanh(Y W_up) W_down          │
      │ └─────────┬─────────────────────┘
      └──────────(+)   Y1 = Y0 + MLP1(LN1(Y0))
                  │ Y1  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 128 each
      │ ├───────────────────────────────┤
      │ │  causal self-attention 1      │     W_q1 W_k1 W_v1 W_o1: 128×128 each
      │ │  softmax(QKᵀ/√d + mask) V W_o │
      │ └─────────┬─────────────────────┘
      └──────────(+)   Y2 = Y1 + Attn1(LN2(Y1))
                  │ Y2  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 128 each
      │ ├───────────────────────────────┤
      │ │  MLP 2                        │     W_up2: 128×512   W_down2: 512×128
      │ │  tanh(Y W_up) W_down          │
      │ └─────────┬─────────────────────┘
      └──────────(+)   Y3 = Y2 + MLP2(LN3(Y2))
                  │ Y3  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 128 each
      │ ├───────────────────────────────┤
      │ │  causal self-attention 2      │     W_q2 W_k2 W_v2 W_o2: 128×128 each
      │ │  softmax(QKᵀ/√d + mask) V W_o │
      │ └─────────┬─────────────────────┘
      └──────────(+)   Y4 = Y3 + Attn2(LN4(Y3))
                  │ Y4  (256×128)
      ┌───────────┤
      │ ┌─────────▼─────────────────────┐
      │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 128 each
      │ ├───────────────────────────────┤
      │ │  MLP 3                        │     W_up3: 128×512   W_down3: 512×128
      │ │  tanh(Y W_up) W_down          │
      │ └─────────┬─────────────────────┘
      └──────────(+)   Y5 = Y4 + MLP3(LN5(Y4))
                  │ Y5  (256×128)
    ┌─────────────▼─────────────┐
    │  LayerNorm 6   G = LN(Y5) │             γ, β: 128 each
    │  unembed   L = G W_out    │             W_out: 128×256
    └─────────────┬─────────────┘
                  │ L  (256×256)
       softmax → p(next byte) at each of the 256 positions
```

The mask stops each position from attending to later ones, so one window of 256 bytes trains 256 next-byte predictions at once. The MLPs act on each position separately, so the first one, before any attention, can only transform each byte and position on its own.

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
| MLP 1, 2, 3: `W_up1…3`, `W_down1…3` | 3 × (128 × 512 + 512 × 128) | 393,216 |
| Attention 1, 2: `W_q1…W_o2` | 8 × (128 × 128) | 131,072 |
| LayerNorm 1–6: `gamma1…6`, `beta1…6` | 12 × 128 | 1,536 |
| `W_out` | 128 × 256 | 32,768 |
| **Total** | | **624,128** |

Saved as float64, the weights take 5.0 MB.

## Usage

```sh
./train.sh                   # train on a ricky2 compute node through PBS (train.pbs), then watch it
./train.sh -l walltime=12:00:00   # the same, with extra qsub options (`./train.sh submit` also works)
./train.sh local             # train on this machine, save model.npz, then sample the example prompts
./train.sh train             # train on this machine and save model.npz only
./train.sh watch [job]       # watch a submitted job again (default: your newest one)
./run.sh                     # load model.npz and chat: type a message, get a reply, repeat
./run.sh --raw               # continue each line you type as plain text instead
./run.sh --temperature 0.5 --tokens 400
```

While training runs here, or while you watch a PBS job, `train_display.py` draws an evaluation table under a live footer: a progress bar, recent training loss, learning rate, time per step, time left, and a sparkline of the validation loss with the best value so far. While the job is queued it shows the queue and PBS's comment. Ctrl-C while training here stops early and keeps the best weights; while watching, it only stops watching, and the job keeps running. When the output is not a terminal, the plain training output passes through.

Replies are sampled up to 2,000 bytes by default (`--tokens`). In chat mode a reply stops early when the model starts the next `User:` turn; with `--raw` there is no stop, so it runs the full length. Replies are shown chat-style: `Assistant:` on its own line, then the reply with surrounding whitespace removed, wrapped to the terminal; `--raw` output is left as sampled. Each message is answered on its own: earlier turns are not fed back in, and a 256-byte context would hold little of them anyway.

The first run creates `.venv` and downloads two datasets into `training/`: one million instruction-following conversations ([AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M](https://huggingface.co/datasets/AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M), 3.3 GB of parquet) and 664,000 astrophysics documents ([Ashu9675/space-llm-training-data](https://huggingface.co/datasets/Ashu9675/space-llm-training-data), 4.5 GB of arXiv astro-ph papers and abstracts plus space pages from FineWeb-Edu). Together they flatten to 8.2 GB of text, about 55% of it astrophysics. To rebuild the text after a change, delete `training/train.txt` or run `.venv/bin/python -I prepare_data.py`.

Training and recall are separate steps:

- **Train** (`transformer.py`): checks every derivative against finite differences, trains, and saves the weights with the lowest validation loss to `model.npz` with a JSON record of the hyperparameters and loss. It also writes `loss.png`. Ctrl-C stops training early and still saves the best weights so far.
- **Recall** (`generate.py`): loads `model.npz` and samples text, with no training. Each message is wrapped as `User: …\nAssistant:`, the format the model was trained on, and sampling stops when the model starts the next `User:` turn. `--raw` continues text as given. `--chat` (what `run.sh` runs) replies to one typed message at a time. With no message, it samples three example prompts and writes `results.txt`.

The model's sizes are read from the saved weights, so changing the hyperparameters in `transformer.py` does not affect a `model.npz` that was already trained.

## Training

| Setting | Value |
|---|---|
| Batch | 16 windows of 257 bytes |
| Steps | 35,000 (143M bytes, about 2% of `train.txt`) |
| Optimizer | Adam; learning rate warms up to 0.003 over 200 steps, then decays along a cosine to 0.0003 |
| Evaluation | every 500 steps, on the same 512 windows from each split |
| Time | about 0.35 s/step on the ricky2 login node with 8 threads, so roughly 3.5–4 hours (the earlier attention–MLP–attention model took 2.2 hours at 0.22 s/step on a compute node) |

## Results

Validation loss on 8,192 held-out bytes, each predicted from the 64 bytes before it (lower is better):

| Run | Parameters | Training | Loss (nats/byte) |
|---|---:|---|---:|
| Original settings: T=10, d=64, h=128, B=8, constant learning rate 0.002 | 82,560 | 5,000 steps, 13 s | 2.47 |
| Original settings, trained longer | 82,560 | 80,000 steps, about 1.5 min | 2.19 |
| Tuned settings with T=64, chat data only | 335,872 | 35,000 steps, about 14 min | **1.74** |
| Same, chat + astrophysics data | 335,872 | 35,000 steps, about 14 min | 1.82 chat / **1.61** astro |

The attention–MLP–attention model was then trained at T=256 (360,448 parameters, PBS job 46491, 2.2 hours): its lowest loss on the 512 mixed validation windows used during training was 1.612 at the last step. That is the `model.npz` in the repo. **The current code (three MLPs and LayerNorm) has not been fully trained yet**, and it cannot load that `model.npz`: retrain with `./train.sh`.

The original settings level off near 2.2 within a couple of minutes, and with a constant learning rate they get worse if trained longer: by 450,000 steps the loss has risen by about 0.6. The rest of the improvement comes from the new settings: a 64-byte context, a wider model, and a learning rate that warms up and then decays. The tuning runs are in [notes.md](notes.md).

![Training and validation loss](loss.png)

The text is still not coherent. Since adding the astrophysics data, the model answers every prompt in the style of an arXiv paper. The opening of a sample at temperature 0.7 (`./train.sh local`):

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
| `train.sh` | Creates the venv and data, then submits `train.pbs` to PBS and watches it. `./train.sh local` trains on this machine and samples the example prompts instead. |
| `train_display.py` | Draws training live, for `train.sh` and for a PBS job's log. |
| `train.pbs` | PBS job for ricky2: 8 cores, 6 h on `jupiterq`; streams output to `train.<job>.log`. |
| `run.sh` | Loads `model.npz` and replies to typed messages, one at a time. |
| `transformer.tex`, `transformer.pdf` | The math, matching `transformer.py`. |
| `notes.md` | Full change log. |
| `model.npz`, `loss.png`, `results.txt` | Weights, loss curve and samples from the last training run. |
