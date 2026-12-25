# numpy-llm notes

Full change log for this repo. Any agent (Claude or Codex) working here should read this first and keep it current.

## Rule: every change is logged twice

Whenever the architecture, data, tokenization or training math changes:

1. **`transformer.tex` → `transformer.pdf`**: update the math so it matches `transformer.py`, then recompile (`latexmk -pdf transformer.tex && latexmk -c`) and check the pages render cleanly. The PDF shows only the math needed, with no history, rationale or results.
2. **`notes.md` (this file)**: add a dated entry to the log below with the full details: what was asked, what changed and why, files touched, parameter count, checks run and results. Update "Current model" too.

ricky2 has no LaTeX. The PDF has been built with a standalone `tectonic` binary in the session scratchpad (see 2026-12-21 and 2026-12-24): `tectonic transformer.tex` in a scratch copy, then copy the PDF back.

## Rule: keep `transformer.py` ready for JAX

Utkarsh plans to port the code to JAX (stated 2026-12-24). Until then, write model code so that it ports directly:

- Use only array operations that `jax.numpy` also has.
- Never update an array in place (`a[i] = …`, `+=` on arrays, `np.add.at`, `out=`). Build new arrays instead (`np.where`, `np.pad`, one-hot products), and return new dicts (`adam` returns `p, m, v`).
- Write constants as Python numbers (`math.sqrt(2 / math.pi)`, `x ** -0.5`). numpy 2 treats numpy scalars such as `np.sqrt(64)` or `np.cos(…)` as float64 and promotes float32 arrays with them.
- Use int32 tokens (JAX's default integer).
- Keep random numbers, data loading (`np.memmap`), checks that raise, and printing outside the model functions.
- `gradient_check()` raises if a float32 forward, backward or Adam step returns any other dtype.

## Rule: run the tests after a change

`.venv/bin/python test --changed` tests what changed and says which failures are acceptable. Once a change is intended, record it with `.venv/bin/python test --accept --intended NAME ...`. See `test/README.md`.

## Current model

- Layers (since 2026-12-24, "four GPT-2 blocks"): embeddings → 4 × (attention → MLP) → LayerNorm → output projection. Each of the eight sublayers is pre-norm, `Y + f(LN(Y))`, with its own LayerNorm gain and shift (`gamma1…9`, `beta1…9`). Attention is causal with 4 heads, each 64 columns of Q, K and V; MLPs are GELU (tanh form), 256 → 1024 → 256.
- Tokens: UTF-8 bytes, `C = 256`. Context `T = 256`, `d = 256`, `h = 1024`, `H = 4`.
- Parameters: **3,346,944** = `(C+T)d` 131,072 + `16d²` 1,048,576 + `8dh` 2,097,152 + `18d` 4,608 (LayerNorm) + `dC` 65,536. 13.4 MB as float32.
- Precision: float32 weights and arithmetic. The derivative check runs in float64 on a tiny network.
- Data: `training/train.txt` (7.38 GB) and `training/val.txt` (0.81 GB), built by `prepare_data.py` from one million instruction conversations (see 2026-12-20) and 664K astrophysics documents (see 2026-12-21, astrophysics data). About 55% of the bytes are astrophysics. `load_splits` reads `train.txt` into memory at the start (48 s from Lustre on 2026-12-24) and memory-maps `val.txt`.
- Training: Adam, batch 16, 35,000 steps; learning rate warms up linearly to 0.001 over 200 steps (0.003 until 2026-12-24), then follows a cosine down to 0.0001. Every 500 steps, evaluate on the same 512 windows per split and keep the best-validation weights. 16 threads share each batch and evaluation chunk (`TRAIN_THREADS`, one OpenBLAS thread each; see 2026-12-24, threads). About 0.31 s/step on a compute node (0.21 s on the login node) and 2 s per evaluation, so about 3 h; `train.pbs` asks for 16 cores and 12 h. Needs `GLIBC_TUNABLES` and `NUMPY_MADVISE_HUGEPAGE=0`, which `train.sh` and `train.pbs` set (see 2026-12-24).
- Saved model: `model.npz` (one array per weight, plus `config`, a JSON record of hyperparameters, best step and loss). `config` also records the layer order, heads and activation; `load_model` refuses a file whose record differs from the code. `generate.py` loads it to sample, with no retraining.
- Run: `./train.sh` (train, then sample), `./train.sh train`, `./train.sh submit` (PBS on ricky2, then watch it), `./train.sh watch [job]` or `./train_watch_progress.sh [job]`, `./run.sh` (chat with `model.npz`). Training is drawn live by `train_display.py`. Creates `.venv` and the training data if missing. Sampling defaults to 2,000 bytes.
- Running: PBS job 49001 (started 2026-12-24 20:41 EST on tpb213, 16 threads), the first full run of the four-block model. It overwrites `model.npz` and `loss.png` when it ends.
- Latest result: `model.npz` is the **previous** three-MLP model (tanh, float64, 624,128 parameters; PBS job 48056, 2026-12-23/24): 1.4154 nats/byte (perplexity 4.12) on the in-training 512 windows of the mixed `val.txt`, best at step 34,000 of 35,000, in 4.8 h on tpb204. It is committed in `7715e73`. The current code cannot load it; the four-block model has not been fully trained.

## Log

### 2026-12-16: starting point (from small-language-model)

Commit `5990752`. Copied from `~/GitHub/small-language-model` (written with Codex). Character-level: one causal attention head then a tanh MLP, both residual. 77 characters from three of Utkarsh's papers (`sample.txt`), 43,264 parameters. The PDF was a 3-page math summary of `transformer.py`.

### 2026-12-20: attention → MLP → attention; instruction dataset; byte tokens (Claude)

**Asked:** change the network to a transformer, MLP, transformer 3-layer system; log every such change in both the PDF (math only) and a notes file (full log); download [AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M](https://huggingface.co/datasets/AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M) into `training/` and train on it.

**Architecture** (`transformer.py`)
- "Transformer" read as a causal self-attention layer, matching the earlier README idea of attention blocks with an MLP between them. Forward: `H = Attn¹(X)`, `F = H + tanh(H W_1) W_2`, `G = Attn²(F)`, `L = G W_out`, where `Attn(Y) = Y + softmax(QKᵀ/√d + mask) V W_o`.
- Attention weights renamed `W_q1 … W_o1` (layer 1) and `W_q2 … W_o2` (layer 2). MLP keeps `W_1`, `W_2`.
- Forward and backward attention moved into `attention()` and `attention_backward()` so both layers share one implementation. `outer_sum` moved to module level.
- Hyperparameters unchanged.

**Tokens:** switched from characters to UTF-8 bytes (`vocab_size = 256`, `encode`/`decode` via `bytes`). The dataset has many scripts (Aya is multilingual, plus code and math), so a character vocabulary would run to thousands of rows in `E` and `W_out`. Also, the old dict-based `encode` can't handle 3.7 GB in Python. English text is unchanged since ASCII characters are single bytes. Data is read with `np.memmap`, so nothing is loaded into RAM.

**Data** (`prepare_data.py`, `training/`)
- Downloads all 16 parquet files (every split: 50k, 100k, 250k, 500k, 1m; 3.3 GB) at pinned revision `92f1a05ad3e33fab5446f4bd7822e3d6157ae2a2` into `training/data/`, verifying SHA-256 against the Hub's LFS ids. Reruns skip verified files.
- Flattens the **1m** split (choose another with `prepare_data.py 250k` etc.). Each conversation becomes `User: …\nAssistant: …` lines plus a blank line. Roles are capitalised; empty turns are dropped (about 87% of `System:` turns in the Orca part were empty).
- A random 10% of conversations go to `val.txt` (seed 7236). The parquet rows are grouped by source (all 125,000 rows of `1m-00000` are Orca), so a positional 90/10 split would have put whole sources in validation.
- Result: `train.txt` 899,631 conversations (3.35 GB), `val.txt` 100,369 (0.37 GB). Download plus flatten took 75 s.
- `training/` is gitignored, since files over 100 MB can't go to GitHub.
- Licenses: Tulu-3 parts ODC-BY-1.0 (some subsets Apache 2.0, CC-BY-4.0, CC-BY-NC-4.0); Orca AgentInstruct CDLA-Permissive-2.0.
- `sample.txt` is kept but no longer used by default. Set `text_file = 'sample.txt'` to train on it with the old positional 90/10 split.

**Environment:** this repo had no `.venv`, and Anaconda's numpy is broken (missing `libgfortran.5.dylib`). Created `.venv` from `/opt/anaconda3/bin/python3` (3.12) with numpy 2.5.5, matplotlib 3.11.2 and pyarrow 26.0.1. `run.sh` now creates the venv and runs `prepare_data.py` when they are missing.

**PDF** (`transformer.tex`)
- Defined `\attn(Y) = Y + UW_o` for a generic input `Y` and added §1.2 (attention, feedforward, attention). Backprop is now written once for a generic attention layer (`Ō → Ȳ`) and applied with `(Y,O) = (F,G)` then `(X,H)`.
- `C = 77` → `C = 256` bytes; `N`: `4d²` → `8d²`, 43,264 → 82,560. Validation is now "a random 10% of conversations".
- Removed the `\newpage` before §2 and §3 so it stays at 3 full pages.

**Checks:** finite-difference gradient check passes for all 13 parameter arrays (largest relative error 2.8e-8). Causality check passes. `latexmk` gives no overfull or underfull boxes; all 3 pages were rendered and inspected.

**Run** (`./run.sh`, 13 s): best validation loss **2.531 nats/byte at step 3,700** (perplexity 12.6); final step 2.687. Samples in `results.txt` are still gibberish with some English words. One run sees 5,000 × 8 × 10 = 400K bytes, about 0.01% of `train.txt`, so the model is now limited by steps and by the 10-byte context, not by data.

### 2026-12-21: training and recall split, README, hyperparameter tuning (Claude)

**Asked:** update the README with the actual architecture size and a schematic of the model; separate training and recall so a trained model is saved to disk and can be reloaded from its weights; then tune the hyperparameters of the 3-layer setup.

**Training and recall** (`transformer.py`, `generate.py`, `run.sh`)
- `transformer.py` now saves the best-validation weights to `model.npz` with `np.savez`: one array per weight plus `config`, a JSON string with the hyperparameters, best step and validation loss. `load_model()` reads it back without pickle and checks that all 13 weights are present. T, d, h come from the weight shapes, so later edits to the hyperparameters can't break an existing file.
- `generate(p, prompt, rng, n_tokens, temperature, stop)` now takes the weights and random generator as arguments instead of module globals, and uses `T = P.shape[0]`.
- New `generate.py` loads `model.npz` and samples. It wraps each message as `User: …\nAssistant:` and stops when the model writes `\nUser:`. Flags: `--raw` (continue text as given), `--temperature` (default 0.7), `--tokens` (200), `--seed` (7237), `--model`. With no message it samples the three example prompts and writes `results.txt`. A model trained with `text_file` set needs `--raw`, since the examples are chat prompts.
- `run.sh`: `train`, `generate [args]`, or no argument for both in turn. Removed `OPENBLAS_NUM_THREADS=1`: numpy in `.venv` links Apple Accelerate, so the variable did nothing, and Accelerate's threads make a step 1.2–2× faster.
- Training uses the Agg backend and no longer opens a plot window, so `run.sh` goes straight on to sampling. `loss.png` is still written.
- Ctrl-C during training stops early and still saves the best weights so far.
- Factored out `load_splits()` and `evaluate()`. Added `__pycache__/` to `.gitignore`.

**Evaluation fix.** Validation used one fixed batch of 8 windows × 10 bytes = 80 predictions. The curve was mostly noise: the last run ended at train 2.2 vs valid 2.65 with no real overfitting, since every training byte is new, and the "best step" was chosen from that noise. Now 512 fixed windows per split (`eval_windows`) are evaluated every 500 steps in chunks of 256. Train and validation now track each other within about 0.02.

**Tuning method.** A sweep script outside the repo reused `forward`, `backward` and `cross_entropy` and added a learning-rate schedule, β₂, gradient clipping and init scales as options. Every run was scored on the same 8,192 bytes from `val.txt`, each predicted from the T bytes before it, so different context lengths compare fairly. Runs were single-threaded and in parallel. All numbers are nats/byte (lower is better).

Round 1: width d=64, h=128, constant lr, each run 6.4M training bytes (16× the old run).

| T | B | lr | steps | loss |
|---|---|---|---|---|
| 10 | 8 | 0.002 | 5,000 (old run) | 2.470 |
| 10 | 8 | 0.002 | 80,000 | 2.194 |
| 10 | 32 | 0.002 | 20,000 | 2.103 |
| 32 | 8 | 0.002 | 25,000 | 2.070 |
| 32 | 32 | 0.002 | 6,250 | 2.076 |
| 64 | 8 | 0.001 / 0.002 / 0.004 | 12,500 | 2.160 / 2.115 / 2.199 |
| 64 | 32 | 0.002 | 3,125 | 2.165 |
| 128 | 8 | 0.002 | 6,250 | 2.224 |

Round 2: T=32, B=32, 6,250 steps; warmup 100 steps then cosine decay to 10%, unless stated.

| change | loss |
|---|---|
| constant lr 0.002 (round 1) | 2.076 |
| cosine, lr 0.002 / 0.004 / 0.008 | 2.090 / 2.000 / 1.989 |
| lr 0.008 + clip global gradient norm at 1 | 1.993 |
| lr 0.004, linear decay instead of cosine | 1.994 |
| lr 0.004, β₂ = 0.99 | 2.000 |
| lr 0.004, h = 256 | 1.994 |
| lr 0.004, T=16 B=64 / T=64 B=16 (same bytes per step) | 1.993 / 2.013 |
| lr 0.004, d = 128, h = 512 (≈3× the compute per byte) | 1.944 |

Round 3: equal wall-clock budget (5 min with default threading). Step time was measured per size; warmup 200 steps.

| T | B | d | h | lr | steps | loss |
|---|---|---|---|---|---|---|
| 32 | 32 | 64 | 256 | 0.008 | 39,600 | 1.866 |
| 32 | 32 | 96 | 384 | 0.006 | 27,150 | 1.841 |
| 32 | 32 | 128 | 512 | 0.004 | 19,650 | 1.815 |
| 32 | 32 | 128 | 512 | 0.008 | 19,650 | 3.327 (blew up near step 3,000, never recovered) |
| 32 | 32 | 192 | 768 | 0.004 | 11,800 | 1.865 |
| 16 | 64 | 128 | 512 | 0.004 | 19,650 | 1.838 |
| 64 | 16 | 128 | 512 | 0.004 | 19,650 | 1.810 |

Round 4: final size (T=64, B=16, d=128, h=512) at the full budget of 35,000 steps.

| lr | seed | loss |
|---|---|---|
| 0.003 | 7236 / 2 / 3 | 1.734 / 1.735 / 1.725 |
| 0.004 | 7236 | 1.763 |
| 0.004 | 2 | collapsed at about step 5,500 (all-positions loss 3.95), stopped |
| 0.004, clip 1 | 7236 | behind 0.003 at every checkpoint, stopped at 17,000 |
| 0.005 | 7236 | behind 0.003 at every checkpoint, stopped at 17,000 |

I also trained the old settings (T=10, B=8, constant lr 0.002) for the same wall-clock time, about 600,000 steps. The all-positions loss bottomed at 2.29 around step 120,000, then rose steadily to 2.92 by step 450,000. I stopped that run there. A constant rate with no LayerNorm gets worse with long training.

Conclusions:
- **Learning-rate decay** was worth about 0.08. It also allows a higher peak rate.
- **Width d=128, h=4d** is best at a fixed time budget. d=192 is too slow per step, and d=64 saturates.
- **Context 32–64** were tied on loss. T=64 was chosen because the example prompts are about 48 bytes, so with T=32 the model can't see the whole question.
- **B=32 at T=32, or B=16 at T=64** (1,024 bytes per step). Doubling the batch doubles the step time, so it gives no speedup.
- **lr 0.003**, not 0.004: without LayerNorm, 0.004 collapses for some seeds, and 0.003 was better anyway.
- **No effect:** gradient clipping, β₂ = 0.99, linear vs. cosine decay.

**Final hyperparameters**

| | old | new |
|---|---|---|
| `context_length` T | 10 | 64 |
| `embedding_dim` d | 64 | 128 |
| `hidden_dim` h | 128 | 512 |
| `batch_size` B | 8 | 16 |
| `learning_rate` | 0.002, constant | peak 0.003, `warmup_steps` 200, cosine to `min_lr_fraction` 0.1 |
| `n_iterations` | 5,000 | 35,000 |
| `eval_interval` | 50 | 500 |
| `eval_windows` | one batch of 8 | 512 |
| `temperature` (default for sampling) | 0.3 | 0.7 |

Sampling temperature: at 0.3 and 0.5 the model loops ("the the the", or runs of spaces), and all three prompts drift into nearly the same text. At 0.9 and above it garbles words. 0.7 reads best.

**Training math changed:** `adam()` uses `learning_rate_at(step)`, so `η_t = η min(t/t_w, 0.1 + 0.45[1 + cos(π(t − t_w)/(t_max − t_w))])` with η = 0.003, t_w = 200, t_max = 35,000. The `min` form equals the code's if/else: during warmup t/t_w is the smaller term, and after it the cosine term is.

**PDF** (`transformer.tex`): d=128 and T=64 in §1; B=16 and T+1=65 in §2; h=512 and N=335,872 in §3; the Adam update now uses η_t, with the schedule on the same row; evaluation is "every 500 steps on the same 512 strings from each set", over t ∈ {0, 500, …, 35000}; generation uses r = min(n, 64). The schedule pushed §4 onto a 4th page, so the θ update moved into the Adam `align` and the schedule became a single row. It's back to 3 pages.

**Checks:** finite-difference gradient check passes for all 13 arrays (largest relative error 2.8e-8). Causality check passes. Save → load round trip is bit-identical. `generate.py` runs in a separate process from `model.npz`, and errors clearly if the file is missing. `latexmk` gives no overfull or underfull boxes, and all 3 pages were rendered and inspected.

**Run** (`./run.sh train`): 20.6 min while sweeps shared the CPU. An idle-machine timing of 3,500 steps took 82 s, so about 14 min. Best validation **1.761 at step 35,000** (perplexity 5.82; the last step was also the best). On the 8,192-byte full-context metric: **1.737 nats/byte** (2.51 bits/byte), against 2.470 for the old run. `loss.png`: train and validation overlap, one small bump near step 16,500 that recovers, still falling at the end. Samples in `results.txt` (temperature 0.7) are still not coherent, but they are mostly English words, and replies open like answers ("The …", markdown such as `**Term**:`).

### 2026-12-21: chatbot.sh, 1,000-byte default (Claude)

Asked: default to 1,000 sampled tokens (Utkarsh finds `--raw` with long samples reads best), and replace `./run.sh generate` with an interactive `./chatbot.sh`. No multi-turn memory yet.

- `generate.py`: `--tokens` default 200 → 1000. New `--chat`: loads the model once, then loops reading a line from the terminal and printing a reply; an empty line, `exit`/`quit` or Ctrl-D ends it. Each message is wrapped as `User: …\nAssistant:` on its own, with no earlier turns in the prompt (the 64-byte context could not hold them anyway). `--raw` works in chat mode too (prompt `> `, each line continued as plain text). Sampling moved into a `reply()` helper shared by both modes.
- `run.sh`: `generate` subcommand removed; `./run.sh` passes `--tokens 1000` when sampling the example prompts.
- `chatbot.sh` (new): creates `.venv` if missing, errors if there is no `model.npz`, then runs `generate.py --chat --tokens 1000`, passing any options through.
- README usage and file table updated. No model, data or math change, so the PDF is unchanged.

**Checks:** piped two messages into `./chatbot.sh --tokens 150` and one into `./chatbot.sh --raw --tokens 120`; both replied and exited on EOF. `./run.sh generate` now prints the usage line and exits 2.

### 2026-12-21: context 64 → 256, 2,000-byte default (Claude)

Asked: chat replies were gibberish. Raise the context so the question stays in view while the model answers, and sample up to 2,000 bytes.

- `transformer.py`: `context_length` 64 → 256. Everything else is unchanged, including B=16, so a step now covers 4,096 bytes instead of 1,024 and attention scores are 256×256, not 64×64. Expect training to take several times longer than the 14 minutes at T=64. Not timed or retrained yet.
- Parameters: `P` is now 256×128, so N = 335,872 + 192·128 = **360,448** (2.9 MB as float64).
- `generate.py` `--tokens` default, `chatbot.sh` and `./run.sh` all use 2,000 → was 1,000.
- `model.npz` is still the T=64 model. `generate.py` reads T from the saved `P`, so it keeps working until `./run.sh train` replaces it.

**PDF** (`transformer.tex`): T=256 in §1; T+1=257 in §2; N=360,448 in §3; r = min(n, 256) in generation.

### 2026-12-21: astrophysics data (Claude)

**Asked:** add [Ashu9675/space-llm-training-data](https://huggingface.co/datasets/Ashu9675/space-llm-training-data) to the training data.

**The dataset:** three plain-text files at pinned revision `271d61bc0cdbbe2c6fc851fdaad7282475cca66c`. Documents are separated by a line that is exactly `---`. Licence tag MIT; the card says FineWeb-Edu content is ODC-BY.

| file | size | documents | contents |
|---|---:|---:|---|
| `arxiv_astro_full.txt` | 377 MB | 283,699 | title + abstract; astro-ph.*, gr-qc, physics.space-ph |
| `fineweb_space_combined.txt` | 1.07 GB | 108,369 | FineWeb-Edu pages filtered by space keywords (the card says ~95K) |
| `jsalt_astroph_full.txt` | 3.02 GB | 271,544 | astro-ph abstract, introduction and conclusions, with raw LaTeX (`$…$`, `\citep{}`) |

**Changes** (`prepare_data.py`)
- `download()` now takes the repo, revision, folder, a file filter and a local folder, so both datasets share it. The astrophysics files go to `training/space/`, verified against the Hub's LFS SHA-256 ids, as before.
- `flatten()` writes the chat conversations first, then each astrophysics document (stripped, followed by a blank line). Each conversation or document goes to `val.txt` with probability 10%, from one generator (seed 7236). The conversations draw first, so their split is byte-for-byte the same as before: the first 374,522,194 bytes of the new `val.txt` are the old `val.txt`.
- Result: 899,631 + 597,293 training items (7.38 GB), 100,369 + 66,319 validation items (0.81 GB). Astrophysics is 4.03 of the 7.38 GB of training bytes (55%). `get_batch` samples by byte, so that is also the share of training windows. Download plus flatten: 99 s.
- No changes to the model, tokens or training. **PDF:** the data sentence in §3.1 now names both sources and says 10% of each is held out. Still 3 pages; no overfull boxes.

**Checks:** gradient check passes (largest relative error 2.8e-8). Causality check passes. Document counts match the dataset card for both arXiv files.

**Run** (`./run.sh`, 14.1 min). This run started before the context 64 → 256 change above, so it trained at **T=64**; `model.npz` is that model. Best in-training validation **1.750 at step 35,000** (the last step) on the mixed `val.txt`. Old and new T=64 weights, scored on 8,192 bytes each from each part of `val.txt`, from full context:

| model | chat | astrophysics |
|---|---:|---:|
| before (chat only) | 1.745 | 1.916 |
| after (chat + astro) | 1.815 | **1.610** |

The model trades 0.07 nats/byte on chat for 0.31 on astrophysics. Samples in `results.txt` now answer every prompt in arXiv style: words like "spectrum", "dark", "emission" and "stars", LaTeX (`\citep{…}`, `$\sim 10^{-1}$`), and few chat-style openings. The `\nUser:` stop rarely fires, so samples run to the 2,000-byte limit. To weight chat more heavily, draw each batch from the two sources with a fixed probability instead of by byte share.

### 2026-12-21: PBS training on ricky2 (Claude)

**Asked:** an option to submit training to ricky2 through a PBS job script. Training is numpy only, with no GPU code, so the job asks for CPUs.

**Changes**
- `train.pbs` (new): `jupiterq`, `select=1:ncpus=8:mem=16gb`, `walltime=06:00:00`. It runs in `$PBS_O_WORKDIR`, sets `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS` to `$NCPUS` (otherwise OpenBLAS would start 80 threads, one per core on the node) and `MPLBACKEND=Agg`. Output streams to `train.<job number>.log`. It stops if `.venv` or `training/train.txt` is missing, because compute nodes should not download the data. Python is started with `exec`, so PBS's SIGTERM reaches it directly.
- `run.sh submit [qsub options]`: creates `.venv` and `training/` on the login node if missing, then runs `qsub [options] train.pbs`. For example, `./run.sh submit -l walltime=12:00:00`.
- `transformer.py`: SIGTERM is now handled like Ctrl-C, so `qdel` or the walltime limit stops training and still saves the best weights and `loss.png` (PBS waits about 10 s before SIGKILL; saving takes under a second).
- `.gitignore`: `/train.*.log`.

**Sizing:** ricky2 numpy uses scipy-openblas 0.3.31. Step time at T=256, B=16 on the ricky2 login node: 0.44 s with 1 thread, 0.26 s with 4, 0.22 s with 8 and 0.21 s with 16. 35,000 steps × 0.22 s ≈ 2.1 h, plus evaluations, so 6 h leaves margin. Measured on a shared login node, so compute-node times may differ.

**Checks:** ran `train.pbs` with `bash` on the login node, in a scratch copy with fake `PBS_O_WORKDIR`/`PBS_JOBID`/`NCPUS`, then sent SIGTERM after the step-0 evaluation. Gradient and causality checks passed. It printed "Stopped early", saved `model.npz` (2.9 MB, step 0) and `loss.png`, and exited 0. **Not yet submitted to the queue.** The compute-node run, real step times and the T=256 retrain are still to do.

### 2026-12-21: rename `run.sh` → `train.sh`, `chatbot.sh` → `run.sh`; data on ricky2 (Claude)

**Asked:** download the training data on ricky2; then rename the scripts so training is `./train.sh` and chatting with the model is `./run.sh`.

**Data on ricky2** (`/fs/lustre/scratch2/mali/numpy-llm`): created `.venv` from `/usr/bin/python3.11` (3.11.13; the default `python3` is 3.9) with numpy 2.4.6, pyarrow 27.0.0 and matplotlib, then ran `.venv/bin/python -I prepare_data.py`. All 19 files passed their SHA-256 checks. The item counts and sizes match the astrophysics entry above exactly: 899,631 + 597,293 train and 100,369 + 66,319 val; `train.txt` 7.38 GB, `val.txt` 0.81 GB.

**Rename** (done with `git mv`; supersedes the script names in earlier entries, including `./run.sh submit` in the PBS entry above)
- `run.sh` → `train.sh`, otherwise unchanged: `./train.sh` trains then samples, `./train.sh train` only trains, and `./train.sh submit [qsub options]` submits `train.pbs`. The usage line now points to `./run.sh` for chat.
- `chatbot.sh` → `run.sh`, otherwise unchanged. The "no `model.npz`" message now says to train with `./train.sh train`.
- References updated in `train.pbs` (comment and both error messages), `transformer.py` (the "no trained model" error) and `README.md` (usage, recall paragraph, sample caption, file table). Older log entries keep the names in use when they were written.
- The PBS session had uncommitted edits to `run.sh`; they were carried into `train.sh` unchanged, apart from the names in it.

**Checks:** `sh -n` passes on both scripts and `bash -n` on `train.pbs`; `./train.sh bogus` prints the new usage line and exits 2; piping a message into `./run.sh --tokens 40` loaded `model.npz` and replied; no `chatbot` reference remains outside the log.

### 2026-12-21: live training display (Claude)

**Asked:** make `./train.sh` display training nicely, both when it trains here and when it goes through PBS.

**Changes**
- `train_display.py` (new; standard library only, run with `.venv/bin/python -I`):
  - `run` starts `transformer.py` and draws its output.
  - `watch [job]` follows a PBS job. While the job is queued it polls `qstat -x -f` every 5 s and shows the state, queue, time waiting and PBS's comment. Once `train.<number>.log` appears it draws the log, and it stops when the job is finished (`F`) or PBS no longer knows it. With no job it takes the newest of your `numpy-llm` jobs from `qselect`, or else the newest `train.*.log`.
  - On a terminal, the derivative check becomes one ✓ line (largest relative error). Each evaluation is a table row with the change in validation loss and a ★ on a new best. A live footer shows the progress bar, mean training loss since the last update, learning rate, seconds per step, elapsed time, time left (from the average time per step so far, evaluations included) and a sparkline of the validation loss with the best value. `NO_COLOR` turns off colour.
  - When the output is not a terminal, the training output passes through unchanged, without progress lines.
  - Ctrl-C under `run` reaches `transformer.py` too, which stops early and saves as before; the display keeps drawing until it exits and returns its exit status. Under `watch`, Ctrl-C only stops watching and prints how to reattach (`./train.sh watch <number>`) or cancel (`qdel <number>`).
- `transformer.py`: if `TRAIN_PROGRESS` is set to a number of seconds, `train()` prints `progress step S/N  loss L  lr R  time T` at most that often, where L is the mean loss since the previous line and T is seconds since training started. It is unset by default, so a direct `python transformer.py` prints exactly what it did before. The line uses no random numbers, so training is unchanged. No math change, so the PDF is unchanged.
- `train.sh`: `train` and the default run go through `train_display.py run`. `submit` prints the job id, then watches the job when the output is a terminal. New `watch [job]`. The usage line and header comments are updated. It no longer `exec`s Python for training, so `set -e` still sees its exit status.
- `train.pbs`: `export TRAIN_PROGRESS=5`, about 1,500 extra lines in a 2 h log.
- `README.md`: usage lines, a paragraph on the display, and a file-table row.

**Checks** (in a scratch copy with `n_iterations = 60`, `eval_interval = 20`, `eval_windows = 16`, run under `script` as a pseudo-terminal and replayed through a small terminal emulator):
- `./train.sh train` drew the table, footer and final summary, and exited 0.
- Sending SIGINT to both Python processes mid-run, as a terminal's Ctrl-C does, gave "stopped early", saved the step 20 weights, said "training stopped early", and exited 0.
- `./train.sh watch 777.bob2` against a stub `qstat` (Q, then R, then F) showed "queued in jupiterq for 1:35 · Not Running: …", then the job's log live, then "job 777.bob2 finished", and exited 0.
- Piped output is the old plain format; `watch | head` exits quietly; `./train.sh nope` prints the usage line and exits 2.
- **Not yet tested against a real PBS job.**

### 2026-12-21: three MLPs sandwiching the attention layers, with LayerNorm (Claude)

**Asked:** add two more MLP layers and sandwich them around the appropriate attention and normalization layers; update the README and `transformer.pdf`. This followed job 46491 (old architecture, T=256, 35,000 steps in 7,953 s, best val 1.6118 at step 35,000) and a chat sample that stayed English but off-topic for "spectral sirens".

**Interpretation:** the two attention layers are sandwiched between three MLPs (MLP, Attn, MLP, Attn, MLP). There was no normalization before, so this adds a pre-norm LayerNorm (learned γ, β) before each sublayer, plus a final one before `W_out`: the standard GPT-2-style placement. The residual moved out of `attention()` into the forward loop.

**Changes**
- `transformer.py`: new `layers` tuple and `norm_eps = 1e-5`; `layer_norm`/`layer_norm_backward`, `mlp`/`mlp_backward`; `attention` returns `A V W_o` without the residual; `forward`/`backward` loop over `layers`. Weight names: `W_up{1,2,3}`, `W_down{1,2,3}` (were `W_1`, `W_2`), `gamma{1..6}`, `beta{1..6}`; attention names unchanged. `model.npz` `config` gains `layers`. `load_model` now says to retrain when the weights are from an older architecture. Hyperparameters unchanged (lr 0.003 was tuned without LayerNorm, not retuned).
- `generate.py`: reads h from `W_up1`.
- `transformer.tex`: separate attention, MLP and LayerNorm subsections; residual stream `Y^(n)`; LayerNorm backward; N = 624,128. ricky2 has no LaTeX (no `pdflatex`/`latexmk`, no module), so `transformer.pdf` (4 pages) was built with a standalone `tectonic` 0.15.0 binary downloaded with the user's permission to the session scratchpad (not kept): `tectonic transformer.tex` in a scratch copy, no warnings after splitting two overfull lines, pages checked by eye. `latexmk -pdf transformer.tex && latexmk -c` still works where LaTeX is installed.
- `README.md`: architecture text, diagram and parameter table; training time and bytes seen (35,000 × 16 × 256 = 143M bytes, about 2%; the old "36M, 0.5%" was for T=64); results note that `model.npz` is the old architecture.

**Checks:** gradient check passes for all 29 arrays (largest relative error 1.9e-7, on `E`), causality check passes. Step time at B=16, T=256, 8 threads on the ricky2 login node: 0.35 s (old model: 0.22 s on a compute node), so 35,000 steps ≈ 3.5–4 h; the 6 h PBS walltime still fits.

Sanity run (ricky2 login node, 8 threads, real data, `n_iterations = 1500` so the cosine decay is compressed into 1,500 steps): validation 2.659 / 2.379 / **2.152** at steps 500 / 1,000 / 1,500, with no instability at lr 0.003. Job 46491 (old model, full 35,000-step schedule) had 2.702 / 2.547 / 2.435 at the same steps. The new model is ahead, but part of that gap is the faster decay, so this is a stability check, not a fair comparison. **Next:** `./train.sh submit` for the full run.

### 2026-12-21: `./train.sh` submits to PBS by default (Claude)

**Asked:** `./train.sh submit` was refused; make `./train.sh` launch a PBS job by default.

**Cause of the refusal (observed 2026-12-21 evening EST, ricky2):** not the script. `qsub` and `qstat -B` fail with `cannot connect to server bob2 (errno=15010)`, and TCP port 15001 on bob2 (172.28.127.21) refuses connections from ricky2. Job 46491 had been submitted the same afternoon (started 14:14 on tpb230), so the PBS server went down or became unreachable after that. Whether it is back is unknown; check `qstat -B`.

**Changes**
- `train.sh`: the default (no arguments) is now `submit`. Arguments starting with `-` are passed to `qsub` (`./train.sh -l walltime=12:00:00`); `./train.sh submit [opts]` still works. The old default (train here, then sample) is now `./train.sh local`; `train` and `watch` are unchanged. If `qsub` fails, its error is shown, followed by a note pointing to `qstat -B` and `./train.sh local`, and the script exits 1. Usage line and header comments updated.
- `README.md` (usage, sample caption, file table), `run.sh` and `transformer.py` (missing/old model messages) updated to the new modes. `train.pbs` messages still say `./train.sh submit`, which remains valid.

**Checks:** `sh -n` passes. In a scratch copy with a stub `qsub`: no arguments, `submit`, `-l walltime=12:00:00` and `submit -q jupiterq` all call `qsub [opts] train.pbs` and print the job id; a stub that fails like bob2 prints the error and hint and exits 1; `./train.sh nope` prints the usage line and exits 2. A real submission was not possible while bob2 is down.


### 2026-12-23: full LayerNorm run submitted (Claude)

**Asked:** PBS is back up, resubmit the training job.

- `qstat -B` at 2026-12-23 21:08 EST: bob2 `Active` again (the Dec 21 outage is over).
- `./train.sh submit` → **job 48056.bob2** (`jupiterq`, 8 CPUs, 16 GB, walltime 06:00:00). This is the full 35,000-step run of the LayerNorm/3-layer model from the entry above. Output goes to `train.48056.log`; follow it with `./train.sh watch 48056`.
- When submitted, the job was queued (`Q`) with PBS comment "would exceed overall limit on resource ncpus in queue": it waits until jupiterq has free CPUs. It started at 22:16 EST on tpb204 (8 CPUs; the node's load average was about 45 of 80 cores). Step time was 0.80 s for the first few hundred steps, which would have needed 7.7 h and overrun the 6 h walltime, then dropped to about 0.47 s; at 22:42 (step 2,713) the projected total was about 4.6 h, inside the walltime. Validation 1.992 at step 2,000 and 1.900 at 2,500.
- When the job finishes it overwrites `model.npz` and `loss.png`. The job 46491 weights (old architecture, val 1.6118 at step 35,000) remain in git history, since `model.npz` is tracked.
- **Next:** once it finishes, compare against job 46491 (validation at the same steps, full-context nats/byte), regenerate the samples, and check that `./train.sh watch` behaved on a real job (untested until now).

### 2026-12-24: chat-style reply layout (Claude)

**Asked:** strip the leading whitespace from replies and show them in the usual ChatGPT-like format.

- `generate.py`: `reply()` strips whitespace around the reply. New `layout()` prints `Assistant:` on its own line, then the reply wrapped at word boundaries (terminal width, at most 100 columns), keeping its line breaks and indentation; an empty reply shows as `(empty reply)`. The typed prompt is now `You: `. Single-message output and future `results.txt` files use the same layout. `--raw` is unchanged.
- Display only: the model still sees `User: …\nAssistant:`, so sampling, `transformer.py`, the PDF and `model.npz` are unaffected.
- `README.md`: one sentence on the layout. `results.txt` was not regenerated; it is still from an older model.

**Checks:** stubbed replies (leading blank lines, whitespace only, long line, indented code) lay out correctly, and `--raw` returns the sampled text untouched. `./run.sh`, a single message and `--raw` all run with the job 48056 `model.npz`.

### 2026-12-24: four GPT-2 blocks, 4 heads, GELU, float32 (Claude)

**Asked:** after a feasibility estimate for 16 blocks (about 30–45 h for 35,000 steps), implement the four-block version and keep the rest of the proposal: multi-head attention, GELU, `d = 256`, `h = 1024`, and float32 instead of the float16 first asked for (numpy's float16 matrix product ran at 0.1 GFLOP/s on ricky2, about 3,000× slower than float64, since numpy has no fast float16 path on CPUs). Update `README.md` and `transformer.pdf` to match the code. Keep the code ready for the planned move to JAX (rule above).

**Changes**
- `transformer.py`:
  - Hyperparameters: `embedding_dim` 128 → 256, `hidden_dim` 512 → 1024, new `n_heads = 4`, `n_blocks = 4` and `dtype = np.float32`; `layers` is now 4 × (attention, MLP). Batch, steps, warmup, the shape of the decay and initialization are unchanged. The peak learning rate is now 0.001 instead of 0.003, after the learning-rate runs below.
  - Attention: `split_heads`/`merge_heads` reshape `(B, T, d)` ↔ `(B, H, T, d/H)`, so head `a` uses the `a`-th block of 64 columns of Q, K and V. Q is multiplied by `(d/H) ** -0.5` before the scores, which is cheaper than scaling the `(T, T)` scores and gives the same result. The mask uses `np.where`. Backward splits dU into heads; dQ = dS K / √d_h, dK = dSᵀ Q / √d_h (the cached Q already carries the scale).
  - MLP: tanh → GELU in its tanh form (as in GPT-2, and the default of `jax.nn.gelu`). `gelu` returns `z = r s` and `s = (1 + tanh u)/2`; `gelu_derivative(r, s, z) = s + z (1 − s)(2c + 6 · 0.044715 c r²)`, `c = √(2/π)`, from `1 − tanh² u = 4s(1 − s)`. Powers are written as products: `r**3` calls `pow` on every element and made the MLP forward pass 357 ms instead of about 30 ms.
  - JAX-portable rewrite: `cross_entropy` and the `E` gradient use one-hot arrays instead of `ds[target] -= 1` and `np.add.at`; the `P` gradient uses `np.pad`; `adam` returns new `p, m, v`, so `train` keeps the best weights without copying; `learning_rate_at` uses `math` (an `np.cos` result would promote every float32 update to float64); tokens are int32; the nonfinite-parameter check moved from `adam` to `train`.
  - `gradient_check`: float64, tiny network `C = 4`, `T = 5` (one more position than the windows, so the padded `P` gradient is checked), `d = 2 · n_heads`, `h = 5`; finite differences use `np.eye` shifts instead of writing into the weights; causality check builds the changed tokens with `np.where`; new check that a float32 forward, backward and Adam step stay float32.
  - `evaluate` chunks 256 → 64 windows: 256 windows with 4 heads would need about 5 GB of attention arrays.
  - `load_splits` reads `train.txt` into memory with `np.fromfile` instead of memory-mapping it; `val.txt` stays a memory map, since it is only read once for the fixed evaluation windows. During the stability run below, the process spent more than half its time in the Lustre client's synchronous read (`cl_sync_io_wait`), and timing `get_batch` alone gave 1.25 s a batch (16 random reads of about 80 ms each). Earlier in the same run the reads cost about 0.1 s a step, so Lustre latency varies a lot. Loading takes 48 s and 7.4 GB of RAM; training uses about 10 GB of the 16 GB the job requests. The bytes, and so the batches, are unchanged.
  - `architecture()` (layer order, `n_heads`, activation) is saved in `model.npz`'s `config` with `n_blocks` and `dtype`. `load_model` refuses a file whose record differs, with a `ValueError` naming the saved layout. This catches the job 48056 model, whose weight names (`W_up1`, …) would otherwise load into the GELU code.
- `generate.py`: the "Loaded" line shows blocks and heads; a missing or mismatched `model.npz` exits with the message instead of a traceback.
- `train.pbs`, `train.sh`: `GLIBC_TUNABLES` keeps freed blocks of up to 32 MB in the process (`mmap_threshold` 32 MB, `trim_threshold` 16 GB, `top_pad` 256 MB). By default glibc hands each freed 17 MB intermediate array back to the system, and the next one is faulted in and zeroed again. Measured on the login node: 1.16–1.20 s/step → 0.97–1.01 s/step in a synthetic loop. They also set `NUMPY_MADVISE_HUGEPAGE=0`. ricky2 runs transparent huge pages with `defrag=madvise`, and numpy requests huge pages for large arrays, so those page faults try to compact memory in place. `/proc/vmstat` showed 727,080 compaction stalls since boot, 98% failed, and about 22 new ones a second while training. Two runs started together: reading `train.txt` into memory took 48 s with the variable set and 407 s without it. `train.sh` keeps values already set in the environment. `train.pbs` walltime 6 h → 24 h (jupiterq allows up to 96 h), with a comment on time and memory.
- `transformer.tex` → `transformer.pdf`: `d = 256`; multi-head attention (column blocks, per-head scores and backward); GELU and its derivative; four blocks (8 sublayers, LN⁽⁹⁾); N = 3,346,944; single precision and the float64 derivative check; η = 0.001; generation up to 2,000 characters or a new `User:` turn (the old text said 200). Built with `tectonic` 0.17.0, the official x86_64 musl release, whose SHA-256 matched the digest GitHub lists for it, kept only in the session scratchpad. No warnings and no overfull or underfull boxes; all 4 pages checked by eye.
- `README.md`: a line on the JAX plan; architecture text, diagram (one block drawn, repeated 4×) and tables; how `model.npz` records the architecture; the Training table (learning rate, data in memory, time) with paragraphs on the learning-rate runs and on speed; results (job 48056 added; the current code untrained); file table.

**Checks** (ricky2 login node, in `numpy-llm/`, 8 BLAS threads unless stated)
- Derivative check: all 45 arrays pass, largest relative error 4.2e-9 (`W_k3`); causality and float32 dtype checks pass; 3.5 s.
- Multi-head attention matches a plain loop over heads in float64 (largest difference 3.6e-15). The tanh form of GELU is within 4.7e-4 of the exact erf form on [−6, 6].
- Full size: 3,346,944 parameters, all float32, and a training step keeps everything float32. Save → load round trip is identical; `model.npz` is 13.4 MB. The job 48056 `model.npz` is refused with the architecture message, and `generate.py hi` exits 1 with it.
- Memory: with the data memory-mapped, peak RSS was 1.0 GB while training and 2.3 GB during an evaluation of 512 windows. With `train.txt` in memory, a training run peaked at 9.6 GB (the job asks for 16 GB).
- Speed: element-wise numpy work (softmax over 4 heads, GELU, LayerNorm) is about 60% of a step and runs on one core; matrix products are about 0.35 s. My estimate of 8–11 h for 35,000 steps before this change came from a one-head tanh benchmark and was too low. Generation: 27 ms per byte with 4 BLAS threads (37 ms with 1) at full context, so a 2,000-byte reply takes about a minute.
- Learning-rate runs: real data, the first 1,000 steps of the real schedule (so the rate stays at its peak after step 200), and identical batches in every run. Validation loss on the 512 fixed windows:

  | Peak rate | Step 500 | Step 1,000 | Training loss near step 950–990 |
  |---|---|---|---|
  | 0.003 | 2.669 | 2.609 | 2.54–2.63 (flat from step 600) |
  | 0.002 | 2.646 | not finished when written | 2.29–2.33 |
  | **0.001** | 2.630 | **2.158** | 2.17–2.20 |
  | job 48056, three-MLP model at 0.003 | 2.663 | 2.479 | |

  No run diverged. The peak is now 0.001. A lower rate (such as 0.0005) was not tried, and 1,000 steps do not show which rate ends best after 35,000.
- Timing from these runs: 0.83–0.88 s/step with `train.txt` in memory, and 31–34 s per evaluation with `NUMPY_MADVISE_HUGEPAGE=0`, against 160–239 s with huge pages requested. The 0.003 run, still reading the memory map, went from 1.1 s/step to 2.3–3.2 s/step as Lustre slowed.
- End to end: a scratch copy with `d = 32`, `h = 64`, 20 steps on 60 KB of text ran `python transformer.py` through the derivative check, training, `model.npz` (its `config` records `layers`, `n_heads` 4, `activation` gelu, `dtype` float32, `learning_rate` 0.001) and `loss.png`; `generate.py` loaded it and sampled. `sh -n train.sh` and `bash -n train.pbs` pass.
- The test suite in `test/` (written in a parallel Claude session; see `test/README.md`) passes on this state: 197 tests with 2,147 cases in 28 s, apart from its 2 recorded known bugs (sparkline rounding in `train_display.py`, and `train()` raising `UnboundLocalError` when stopped during the first evaluation).

**Next:** `./train.sh` (24 h walltime) and compare with job 48056 at the same steps (2.663 / 2.479 at 500 / 1,000; best 1.4154). Its first 1,000 steps should be close to the 0.001 run above (2.630 / 2.158), up to rounding differences on another CPU. Then regenerate `results.txt`. Later: a lower peak rate is worth one short run; porting to JAX should remove most of the step time, since XLA fuses the element-wise work; a KV cache would make generation much faster.

### 2026-12-24: test suite in `test/` (Claude)

**Asked:** a test suite that checks every function, all logic and every math operation, alone and in combination, so that a failure at any step is caught, and that can tell acceptable failures (the code was changed on purpose) from unacceptable ones.

**Changes**
- New folder `test/`: 197 tests using only the standard library, about 30 s. Derivatives are checked by complex step and finite differences, the model against loop formulas from `transformer.tex`, and the sublayers in 258 chains and 31 stacks with 1, 2 and 4 heads.
- Each test is marked as a law (`@invariant`) or a present choice (`@design`). `test/baseline.json` records the accepted code and values. After a failure, `test/triage.py` compares the two and answers NOT ACCEPTABLE, UNDECIDED or ACCEPTABLE.
- `test/mutate.py` plants small errors in a scratch copy, to see whether the tests notice them.
- `README.md`: how to run the tests, and a row in the file table. No project code was changed.

**Checks**
- The current code passes: 2,147 cases, apart from the two known bugs below.
- Planted errors, first run: 3,857 in `transformer.py`, `prepare_data.py` and the scripts, 369 not noticed. None of those were in `softmax`, `layer_norm`, `gelu`, `mlp`, `forward`, `cross_entropy`, `backward` or `adam`. Tests were added for the real gaps. Second run, on training, loading, saving, generation in `transformer.py` and the scripts: 1,399 planted, 21 not noticed, of which 16 change nothing visible.
- 28 realistic changes: 25 got the expected verdict. The other three were reviewed and left as they are.
- Not covered: `generate.py` and `train_display.py` have tests, but no valid planted-error run. `prepare_data.py` and `gradient_check` were not planted again after tests were added.

**Known bugs in the project code, not fixed** (marked `@known_bug`)
- `train()` ends with `UnboundLocalError` if Ctrl-C or SIGTERM arrives during the first evaluation, since `best_step` is not set yet.
- The sparkline in `train_display.py` never draws its tallest bar, because of the `1e-12` in the scaling.

**Next:** fix the two bugs. Commit this entry and the corrections to `test/test_data.py` and `test/test_display.py`, which were made after `a593d84`.

### 2026-12-24: batch rows shared among 16 threads (Claude)

**Asked:** is the job parallel wherever it can be? Then: stop the running job, parallelize for 16 cores, run the tests, resubmit.

**Why:** numpy runs element-wise work (softmax, GELU, LayerNorm), about 60% of a step, on one core; only the matrix products used the job's 8 BLAS threads. Benchmark on the ricky2 login node, full-size model, random tokens, B = 16:

| Setup | s/step |
|---|---|
| 1 thread × 8 BLAS threads (before) | 0.85 |
| 2 × 4 | 0.58 |
| 4 × 2 | 0.67 |
| 4 × 4 | 0.47 |
| 8 × 2 | 0.70 |
| **8 × 1** | **0.23** |
| **16 × 1** | **0.19** (0.21 with the final code) |

Several Python threads calling a multithreaded OpenBLAS wait on each other, so each thread must have one BLAS thread. Evaluation of 512 windows: 14.6 s before, 4.0 s with 8 threads, 1.8 s with 16.

**Changes**
- `transformer.py`: new setting `n_threads` from `TRAIN_THREADS` (default 1). New `split_rows` (contiguous slices whose sizes differ by at most one), `thread_pool` (one `ThreadPoolExecutor` per count, cached), `map_rows` (runs on the main thread when there is one slice or one thread), and `loss_and_gradients` (each thread does forward, cross-entropy and backward on its rows; losses and gradients are averaged with weights rows/B). `train` calls `loss_and_gradients`; `evaluate` splits each 64-window chunk among the threads, so memory stays that of one chunk. `model.npz`'s `config` records `threads`. The model functions are untouched (JAX rule): the threads live outside them, and under JAX `jit`/`vmap` would replace them.
- `train.pbs`: `ncpus=16`, walltime 24 h → 12 h; sets `TRAIN_THREADS=$NCPUS` (default 16) and `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`.
- `train.sh`: `./train.sh train` and `local` set `TRAIN_THREADS` (default 16, an existing value wins) and one BLAS thread for training only; sampling with `generate.py` keeps its BLAS threads.
- Tests: new `test_training.Threads` (slices cover each row once; gradients and loss equal one pass for 1, 2, 3, 5, 8 threads in float64 and float32, bit-identical with 1; `evaluate` unchanged for threads × chunks; errors and Ctrl-C in a thread reach the caller; slices run at the same time, checked with a barrier), `Train.test_threads_train_the_same_way` (2 and 3 threads), `Program.test_a_stopped_job_with_threads_saves_its_weights` (SIGTERM with `TRAIN_THREADS=3`, `config` records 3), `test_scripts.Train.test_thread_settings`; `Job.test_settings_for_the_program` and the `config` expectation updated. `baseline.json` accepted with `--intended __main__ train.pbs train.sh train evaluate`.
- `README.md`: Training table (threads, time) and the speed paragraph; `train.pbs` row. `transformer.tex`/`.pdf` unchanged: the gradient is the same mean over the batch.

**Checks** (in `numpy-llm/`)
- Full size, 16 threads: loss within 4.8e-7 and gradients within 2.2e-6 (relative) of one pass, all float32; with 1 thread, identical. Evaluation within 6e-8. Peak RSS 4.2 GB without `train.txt`, so about 11.6 GB with it (job asks for 16 GB).
- Test suite: 205 tests, 2,982 cases, 30 s: all pass but the 2 known bugs.
- Planted errors in `split_rows`, `thread_pool`, `map_rows`, `loss_and_gradients`, `evaluate`, `n_threads`: 294 planted, 20 not noticed after the two tests added for gaps (`TRAIN_THREADS` misspelt; work silently serial). The 20 change nothing visible (`len(x)` ↔ `len(y)`, argument order in `min`/`max`, serial vs pool path for one slice, thread-name prefix, `lru_cache` size), except a pool without its thread count, which still runs in parallel.
- Job 48989 (8 threads, old code, started 20:18 EST) was stopped with `qdel` at step 156; it saved its step-0 weights over `model.npz`, and `model.npz` and `loss.png` were restored from git.
- **Job 49001** submitted at 20:41 EST, running on tpb213 with 16 CPUs: 0.31 s/step on the compute node (slower than the login node's 0.21 s), so about 3 h. Validation 2.6295 at step 500, matching the single-thread learning-rate run (2.630).

**Next:** when job 49001 ends, compare with job 48056 and the learning-rate runs (step 1,000 should be near 2.158), regenerate `results.txt`, and commit. The two known bugs are still open.

### 2026-12-24: `train_watch_progress.sh` (Claude)

**Asked:** a script to view training progress, named `train_watch_progress.sh`.

- New `train_watch_progress.sh [job]`: runs `./train.sh watch [job]` (evaluation table, progress bar, time left; newest numpy-llm job if no number is given). Ctrl-C stops watching, not the job.
- `test/test_scripts.py`: `Watch.test_watches_the_given_or_newest_job`; baseline accepted with `--intended train_watch_progress.sh`. `README.md`: run commands and file table.
- **Checks:** test suite 206 tests, 2,984 cases: all pass but the 2 known bugs.
