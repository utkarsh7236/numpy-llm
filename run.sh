#!/bin/sh
# ./run.sh            train, save model.npz, then sample the example prompts (up to 2000 bytes each)
# ./run.sh train      train and save model.npz only
# To talk to a trained model, use ./chatbot.sh.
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
    all) prepare; .venv/bin/python transformer.py; exec .venv/bin/python generate.py --tokens 2000 ;;
    *) echo "Usage: ./run.sh [train]    (to chat with a trained model: ./chatbot.sh)" >&2; exit 2 ;;
esac
