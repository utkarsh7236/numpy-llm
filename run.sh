#!/bin/sh
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install numpy matplotlib pyarrow
fi
if [ ! -f training/train.txt ]; then
    .venv/bin/python -I prepare_data.py
fi

export OPENBLAS_NUM_THREADS=1
exec .venv/bin/python transformer.py
