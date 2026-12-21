"""Download the instruction-following dataset and flatten one split to UTF-8 text.

Usage: .venv/bin/python -I prepare_data.py [split]    split is 50k, 100k, 250k, 500k or 1m (default)

Writes training/data/*.parquet (every split, as published), training/train.txt and
training/val.txt. Each conversation becomes "User: ...\nAssistant: ...\n\n" and a
random 10% of conversations go to val.txt. Empty turns are dropped.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

repo = 'AmanPriyanshu/stratified-kmeans-diverse-instruction-following-100K-1M'
revision = '92f1a05ad3e33fab5446f4bd7822e3d6157ae2a2'  # Pinned so reruns get the same files.
root = Path(__file__).with_name('training')
val_fraction = 0.1
seed = 7236


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def download():
    """Fetch every parquet file, skipping ones already present with the right hash."""
    api = f'https://huggingface.co/api/datasets/{repo}/tree/{revision}/data'
    with urllib.request.urlopen(api) as response:
        files = [f for f in json.load(response) if f['path'].endswith('.parquet')]
    for f in files:
        path = root / f['path']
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


def flatten(split):
    files = sorted((root / 'data').glob(f'{split}-*.parquet'))
    if not files:
        raise FileNotFoundError(f'No parquet files for split {split!r}')
    rng = np.random.default_rng(seed)
    counts = {'train': 0, 'val': 0}
    out = {name: open(root / f'{name}.txt', 'w', encoding='utf-8', errors='replace')
           for name in counts}
    try:
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(columns=['messages'],
                                                            batch_size=10_000):
                for messages in batch.column('messages').to_pylist():
                    text = '\n'.join(f"{m['role'].capitalize()}: {m['content']}"
                                     for m in messages if m['content'].strip())
                    name = 'val' if rng.random() < val_fraction else 'train'
                    out[name].write(text + '\n\n')
                    counts[name] += 1
    finally:
        for f in out.values():
            f.close()
    for name, n in counts.items():
        size = (root / f'{name}.txt').stat().st_size
        print(f'{name}.txt: {n:,} conversations, {size / 1e9:.2f} GB')


if __name__ == '__main__':
    download()
    flatten(sys.argv[1] if len(sys.argv) > 1 else '1m')
