#!/bin/sh
# ./run.sh                     train, save model.npz, then sample the example prompts
# ./run.sh train               train and save model.npz only
# ./run.sh generate [args]     load model.npz and sample (see generate.py --help)
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install numpy matplotlib pyarrow
fi
prepare() {
    if [ ! -f training/train.txt ]; then
        .venv/bin/python -I prepare_data.py
    fi
}

case "${1:-all}" in
    train) prepare; exec .venv/bin/python transformer.py ;;
    generate) shift; exec .venv/bin/python generate.py "$@" ;;
    all) prepare; .venv/bin/python transformer.py; exec .venv/bin/python generate.py ;;
    *) echo "Usage: ./run.sh [train | generate [message ...] [options]]" >&2; exit 2 ;;
esac
