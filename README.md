# numpy-llm

A small byte-level language model written from scratch in numpy, with every derivative worked out by hand. It is a more complex version of [small-language-model](https://github.com/utkarsh7236/small-language-model), trained on one million instruction-following conversations and 664,000 astrophysics documents. The math is in [transformer.pdf](transformer.pdf). The model code is written to move to JAX: it uses only array operations that `jax.numpy` also has and never updates an array in place.

## Architecture

Four transformer blocks in the GPT-2 arrangement. Each block is a causal self-attention layer with 4 heads followed by a GELU MLP. Each of these eight sublayers reads a LayerNorm of the residual stream and adds its output back to it ("pre-norm"), and a final LayerNorm comes before the output projection. Every UTF-8 byte is a token, so any text can be encoded. The weights and all arithmetic are float32.

```
    text → UTF-8 bytes; the model reads the last 256    c_1 … c_256, each in 0…255
                  │
    ┌─────────────▼─────────────┐
    │  embed    Y0 = E[c] + P   │             E: 256×256   P: 256×256
    └─────────────┬─────────────┘
                  │ Y0  (256×256)
  ┌───────────────┼──────────────── block b = 1, 2, 3, 4, each with its own weights
  │   ┌───────────┤
  │   │ ┌─────────▼─────────────────────┐
  │   │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 256 each
  │   │ ├───────────────────────────────┤
  │   │ │  causal self-attention        │     W_qb W_kb W_vb W_ob: 256×256 each
  │   │ │  4 heads, each 64 wide:       │
  │   │ │  softmax(QKᵀ/√64 + mask) V    │
  │   │ │  concatenate heads, then W_o  │
  │   │ └─────────┬─────────────────────┘
  │   └──────────(+)   Y ← Y + Attn_b(LN(Y))
  │   ┌───────────┤
  │   │ ┌─────────▼─────────────────────┐
  │   │ │  LayerNorm  γ⊙(Y−μ)/σ + β     │     γ, β: 256 each
  │   │ ├───────────────────────────────┤
  │   │ │  MLP                          │     W_upb: 256×1024   W_downb: 1024×256
  │   │ │  GELU(Y W_up) W_down          │
  │   │ └─────────┬─────────────────────┘
  │   └──────────(+)   Y ← Y + MLP_b(LN(Y))
  └───────────────┼────────────────
                  │ Y8  (256×256)
    ┌─────────────▼─────────────┐
    │  LayerNorm 9   G = LN(Y8) │             γ, β: 256 each
    │  unembed   L = G W_out    │             W_out: 256×256
    └─────────────┬─────────────┘
                  │ L  (256×256)
       softmax → p(next byte) at each of the 256 positions
```

The mask stops each position from attending to later ones, so one window of 256 bytes trains 256 next-byte predictions at once. Each head uses its own 64 columns of Q, K and V, so the four heads can attend to different things; their outputs are placed side by side before `W_o`. The MLPs act on each position separately. GELU is the tanh form used by GPT-2, which is also the default of `jax.nn.gelu`.

| Size | Symbol | Value |
|---|---|---|
| Vocabulary (bytes) | C | 256 |
| Context | T | 256 bytes |
| Embedding width | d | 256 |
| Attention heads | H | 4, each d/H = 64 wide |
| MLP hidden width | h | 1024 |
| Blocks (attention, then MLP) | | 4 |

| Weights | Shape | Parameters |
|---|---|---:|
| `E` byte embeddings | 256 × 256 | 65,536 |
| `P` position embeddings | 256 × 256 | 65,536 |
| Attention 1–4: `W_q1…W_o4` | 16 × (256 × 256) | 1,048,576 |
| MLP 1–4: `W_up1…4`, `W_down1…4` | 4 × (256 × 1024 + 1024 × 256) | 2,097,152 |
| LayerNorm 1–9: `gamma1…9`, `beta1…9` | 18 × 256 | 4,608 |
| `W_out` | 256 × 256 | 65,536 |
| **Total** | | **3,346,944** |

Saved as float32, the weights take 13.4 MB.

## Usage

```sh
./train.sh                   # train on a ricky2 compute node through PBS (train.pbs), then watch it
./train.sh -l walltime=12:00:00   # the same, with extra qsub options (`./train.sh submit` also works)
./train.sh local             # train on this machine, save model.npz, then sample the example prompts
./train.sh train             # train on this machine and save model.npz only
./train.sh watch [job]       # watch a submitted job again (default: your newest one)
./train_watch_progress.sh [job]   # the same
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

The model's sizes (T, d, h) are read from the saved weights, so changing them in `transformer.py` does not affect a `model.npz` that was already trained. The block layout, number of heads and activation are recorded in `model.npz` instead: `generate.py` refuses a file that does not match the code and says to retrain.

After changing code, run the tests. They say which failures follow from a deliberate change and which are mistakes ([test/README.md](test/README.md)):

```sh
.venv/bin/python test --changed    # tests of what changed; without --changed, all of them (about 35 s)
```

## Training

| Setting | Value |
|---|---|
| Batch | 16 windows of 257 bytes |
| Steps | 35,000 (143M bytes, about 2% of `train.txt`) |
| Optimizer | Adam; learning rate warms up to 0.001 over 200 steps, then decays along a cosine to 0.0001 |
| Evaluation | every 500 steps, on the same 512 windows from each split |
| Data | `train.txt` is read into memory at the start (7.4 GB, about 50 s); `val.txt` is memory-mapped |
| Threads | 16 threads share each batch and evaluation chunk, one row each (`TRAIN_THREADS`, set by `train.sh` and `train.pbs`), each with a single-threaded OpenBLAS |
| Time | about 0.31 s/step on a compute node (0.21 s on the ricky2 login node) and 2 s per evaluation, so about 3 hours for 35,000 steps; `train.pbs` asks for 16 cores and 12 h |

The smaller models used a peak learning rate of 0.003. For this one, the first 1,000 steps at 0.003 gave a validation loss of 2.609, against 2.158 at 0.001 (the three-MLP model had 2.479 at the same step), so the peak is now 0.001.

Most of a step is element-wise numpy work (softmax over 4 heads, GELU, LayerNorm), which numpy runs on one core; the matrix products are about a third. So the rows of each batch are split among threads, each running forward and backward on its own rows, and the parts' gradients are averaged, weighted by their share of the rows. numpy releases Python's lock inside its array operations, so the threads run at once. This gives the same gradient as one pass, up to float32 rounding (about 2e-6 relative), and exactly the same with `TRAIN_THREADS=1`. Each thread needs a single-threaded OpenBLAS: threads calling a multithreaded OpenBLAS wait on each other. `train.sh` and `train.pbs` also set two environment variables that make this faster on ricky2. `GLIBC_TUNABLES` keeps freed arrays in the process instead of handing them back to the system, which saves about 15% of a step. `NUMPY_MADVISE_HUGEPAGE=0` stops numpy from requesting huge pages, which made the kernel stall while compacting memory: an evaluation took 239 s with it on and 34 s with it off. The training text is read into memory because 16 random reads a step from Lustre took up to 1.3 s.

## Results

Validation loss on 8,192 held-out bytes, each predicted from the 64 bytes before it (lower is better):

| Run | Parameters | Training | Loss (nats/byte) |
|---|---:|---|---:|
| Original settings: T=10, d=64, h=128, B=8, constant learning rate 0.002 | 82,560 | 5,000 steps, 13 s | 2.47 |
| Original settings, trained longer | 82,560 | 80,000 steps, about 1.5 min | 2.19 |
| Tuned settings with T=64, chat data only | 335,872 | 35,000 steps, about 14 min | **1.74** |
| Same, chat + astrophysics data | 335,872 | 35,000 steps, about 14 min | 1.82 chat / **1.61** astro |

The attention–MLP–attention model was then trained at T=256 (360,448 parameters, PBS job 46491, 2.2 hours): its lowest loss on the 512 mixed validation windows used during training was 1.612 at the last step. The three-MLP model with LayerNorm (624,128 parameters, float64, PBS job 48056, 4.8 hours) reached **1.415** at step 34,000 (perplexity 4.12) on the same windows; that is the `model.npz` and `loss.png` in this folder. **The current code (four blocks, 4 heads, GELU, float32) has not been fully trained yet**, and it cannot load that `model.npz`: retrain with `./train.sh`.

The original settings level off near 2.2 within a couple of minutes, and with a constant learning rate they get worse if trained longer: by 450,000 steps the loss has risen by about 0.6. The rest of the improvement comes from the new settings: a 64-byte context, a wider model, and a learning rate that warms up and then decays. The tuning runs are in [notes.md](notes.md).

![Training and validation loss](loss.png)

The text is still not coherent. Since adding the astrophysics data, the model answers every prompt in the style of an arXiv paper. The opening of a sample from the attention–MLP–attention model at temperature 0.7 (`./train.sh local`):

```
User: Write a short poem about the ocean.
Assistant: The function of the SFF a read in communis constection in to applications across, and stription of the total points of like stocheir a seastically supportant the densities creatures and interation treating a phydows.
```

## Files

| File | Contents |
|---|---|
| `transformer.py` | Model, backpropagation and training in float32, written to move to JAX. Saves `model.npz` and `loss.png`. |
| `generate.py` | Loads `model.npz` and samples text. |
| `prepare_data.py` | Downloads both datasets and writes `training/train.txt` and `training/val.txt`. |
| `train.sh` | Creates the venv and data, then submits `train.pbs` to PBS and watches it. `./train.sh local` trains on this machine and samples the example prompts instead. |
| `train_watch_progress.sh` | Watches a PBS training job live; the same as `./train.sh watch [job]`. |
| `train_display.py` | Draws training live, for `train.sh` and for a PBS job's log. |
| `train.pbs` | PBS job for ricky2: 16 cores, 16 GB, 12 h on `jupiterq`; streams output to `train.<job>.log`. |
| `run.sh` | Loads `model.npz` and replies to typed messages, one at a time. |
| `transformer.tex`, `transformer.pdf` | The math, matching `transformer.py`. |
| `test/` | Tests of all of the code, with a verdict on which failures are acceptable after a change. Start with `test/README.md`. |
| `notes.md` | Full change log. |
| `model.npz`, `loss.png`, `results.txt` | Weights, loss curve and samples from the last training run. |
