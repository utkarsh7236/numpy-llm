#!/bin/sh
# ./run.sh [options]   load model.npz and reply to one typed message at a time.
# Options pass through to generate.py, e.g. --temperature 0.5 --tokens 400 --raw.
# Each message is answered on its own; earlier turns are not fed back in.
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install numpy matplotlib pyarrow
fi
if [ ! -f model.npz ]; then
    echo "No model.npz: train one first with ./train.sh (PBS) or ./train.sh train (here)" >&2
    exit 1
fi
exec .venv/bin/python generate.py --chat --tokens 2000 "$@"
