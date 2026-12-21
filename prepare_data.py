"""Download the training datasets and flatten them to UTF-8 text.

Usage: .venv/bin/python -I prepare_data.py [split]    split is 50k, 100k, 250k, 500k or 1m (default)

Two datasets, each pinned to a revision and checked against the Hub's SHA-256 ids:
- Instructions: training/data/*.parquet (every split, as published). Each conversation of
  the chosen split becomes "User: ...\nAssistant: ...\n\n". Empty turns are dropped.
- Astrophysics: training/space/*.txt, plain text whose documents are separated by a
  "---" line (arXiv astro-ph papers and abstracts, plus space pages from FineWeb-Edu).
  Each document becomes its text followed by a blank line.

Writes training/train.txt and training/val.txt: a random 10% of conversations and of
documents go to val.txt.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

chat = dict(repo='AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M',
            revision='92f1a05ad3e33fab5446f4bd7822e3d6157ae2a2', folder='data')
space = dict(repo='Ashu9675/space-llm-training-data',
             revision='271d61bc0cdbbe2c6fc851fdaad7282475cca66c', folder='')
space_files = ['arxiv_astro_full.txt', 'fineweb_space_combined.txt', 'jsalt_astroph_full.txt']
root = Path(__file__).with_name('training')
val_fraction = 0.1
seed = 7236


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def download(repo, revision, folder, keep, local):
    """Fetch the files keep(path) selects into training/local/, skipping verified ones."""
    api = f'https://huggingface.co/api/datasets/{repo}/tree/{revision}/{folder}'.rstrip('/')
    with urllib.request.urlopen(api) as response:
        files = [f for f in json.load(response) if keep(f['path'])]
    for f in files:
        path = root / local / Path(f['path']).name
        expected = f['lfs']['oid']
        if path.exists() and path.stat().st_size == f['size'] and sha256(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {f['path']} ({f['size'] / 1e6:.0f} MB)", flush=True)
        part = path.with_name(path.name + '.part')
        urllib.request.urlretrieve(
            f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{f["path"]}', part)
        if sha256(part) != expected:
            raise IOError(f'Checksum mismatch for {f["path"]}')
        part.rename(path)


def conversations(split):
    files = sorted((root / 'data').glob(f'{split}-*.parquet'))
    if not files:
        raise FileNotFoundError(f'No parquet files for split {split!r}')
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=['messages'],
                                                        batch_size=10_000):
            for messages in batch.column('messages').to_pylist():
                yield '\n'.join(f"{m['role'].capitalize()}: {m['content']}"
                                for m in messages if m['content'].strip())


def documents(path):
    """Yield the non-empty documents of a text file split on lines that are exactly '---'."""
    lines = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.rstrip('\n') == '---':
                if text := ''.join(lines).strip():
                    yield text
                lines = []
            else:
                lines.append(line)
    if text := ''.join(lines).strip():
        yield text


def flatten(split):
    rng = np.random.default_rng(seed)
    sources = [(f'{split} conversations', conversations(split))]
    sources += [(name, documents(root / 'space' / name)) for name in space_files]
    out = {name: open(root / f'{name}.txt', 'w', encoding='utf-8', errors='replace')
           for name in ('train', 'val')}
    try:
        for label, texts in sources:
            counts = {'train': 0, 'val': 0}
            for text in texts:
                name = 'val' if rng.random() < val_fraction else 'train'
                out[name].write(text + '\n\n')
                counts[name] += 1
            print(f"{label}: {counts['train']:,} train, {counts['val']:,} val", flush=True)
    finally:
        for f in out.values():
            f.close()
    for name in out:
        print(f"{name}.txt: {(root / f'{name}.txt').stat().st_size / 1e9:.2f} GB")


if __name__ == '__main__':
    download(**chat, keep=lambda p: p.endswith('.parquet'), local='data')
    download(**space, keep=lambda p: p in space_files, local='space')
    flatten(sys.argv[1] if len(sys.argv) > 1 else '1m')
