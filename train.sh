#!/bin/sh
# ./train.sh          train, save model.npz, then sample the example prompts (up to 2000 bytes each)
# ./train.sh train    train and save model.npz only
# ./train.sh submit   train on a ricky2 compute node through PBS (train.pbs), then watch it;
#                     extra arguments go to qsub, e.g. -l walltime=12:00:00
# ./train.sh watch    watch a submitted job again (your newest one, or give its number)
# Training is drawn live by train_display.py: an evaluation table, progress bar and time left.
# Ctrl-C while training here stops early and keeps the best weights; while watching a job,
# it stops watching and the job keeps running.
# To talk to a trained model, use ./run.sh.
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
display() { .venv/bin/python -I train_display.py "$@"; }

case "${1:-all}" in
    train) prepare; display run ;;
    submit) prepare; shift
        job=$(qsub "$@" train.pbs)
        echo "Submitted PBS job $job"
        if [ -t 1 ]; then display watch "$job"; fi ;;
    watch) shift; display watch "$@" ;;
    all) prepare; display run; exec .venv/bin/python generate.py --tokens 2000 ;;
    *) echo "Usage: ./train.sh [train | submit [qsub options] | watch [job]]    (to chat with a trained model: ./run.sh)" >&2; exit 2 ;;
esac
