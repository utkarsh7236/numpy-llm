# numpy-llm notes

Full change log for this repo. Any agent (Claude or Codex) working here should read this first and keep it current.

## Rule: every change is logged twice

Whenever the architecture, data, tokenization or training math changes:

1. **`transformer.tex` → `transformer.pdf`**: update the math so it matches `transformer.py`, then recompile (`latexmk -pdf transformer.tex && latexmk -c`) and check the pages render cleanly. The PDF shows only the math needed, with no history, rationale or results.
2. **`notes.md` (this file)**: add a dated entry to the log below with the full details: what was asked, what changed and why, files touched, parameter count, checks run and results. Update "Current model" too.

## Current model

- Layers: embeddings → causal self-attention → tanh MLP (64 → 128 → 64) → causal self-attention → output projection. Every layer has a residual connection. No LayerNorm.
- Tokens: UTF-8 bytes, `C = 256`. Context `T = 10`, `d = 64`, `h = 128`.
- Parameters: **82,560** (≈83K) = `(C+T)d` 17,024 + `8d²` 32,768 + `2dh` 16,384 + `dC` 16,384.
- Data: `training/train.txt` and `training/val.txt`, built by `prepare_data.py` (see 2026-12-20).
- Training: Adam, lr 0.002, batch 8, 5,000 steps, eval every 50 steps on one fixed batch per split, keep best-validation weights.
- Run: `./run.sh` (creates `.venv` and the training data if missing).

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
