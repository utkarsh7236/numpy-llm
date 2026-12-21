# numpy-llm notes

Full change log for this repo. Any agent (Claude or Codex) working here should read this first and keep it current.

## Rule: every change is logged twice

Whenever the architecture, data, tokenization or training math changes:

1. **`transformer.tex` → `transformer.pdf`**: update the math so it matches `transformer.py`, then recompile (`latexmk -pdf transformer.tex && latexmk -c`) and check the pages render cleanly. The PDF shows only the math needed, with no history, rationale or results.
2. **`notes.md` (this file)**: add a dated entry to the log below with the full details: what was asked, what changed and why, files touched, parameter count, checks run and results. Update "Current model" too.

## Current model

- Layers: embeddings → causal self-attention → tanh MLP (64 → 128 → 64) → causal self-attention → output projection. Every layer has a residual connection. No LayerNorm.
- Tokens: UTF-8 bytes, `C = 256`. Context `T = 64`, `d = 128`, `h = 512`.
- Parameters: **335,872** (≈336K) = `(C+T)d` 40,960 + `8d²` 131,072 + `2dh` 131,072 + `dC` 32,768. 2.7 MB as float64.
- Data: `training/train.txt` and `training/val.txt`, built by `prepare_data.py` (see 2026-12-20).
- Training: Adam, batch 16, 35,000 steps; learning rate warms up linearly to 0.003 over 200 steps, then follows a cosine down to 0.0003. Every 500 steps, evaluate on the same 512 windows per split and keep the best-validation weights. About 14 min on an M3 Pro.
- Saved model: `model.npz` (one array per weight, plus `config`, a JSON record of hyperparameters, best step and loss). `generate.py` loads it to sample, with no retraining.
- Run: `./run.sh` (train, then sample), `./run.sh train`, `./run.sh generate "message"`. Creates `.venv` and the training data if missing.
- Latest result: validation loss **1.737 nats/byte** on 8,192 held-out bytes from full context (1.761 on the in-training 512 windows).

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
