#!/bin/sh
# ./train.sh          train on a ricky2 compute node through PBS (train.pbs), then watch it;
#                     qsub options can follow, e.g. ./train.sh -l walltime=12:00:00
# ./train.sh submit   the same (kept for old habits)
# ./train.sh local    train on this machine, save model.npz, then sample the example prompts
# ./train.sh train    train on this machine and save model.npz only
# ./train.sh watch    watch a submitted job again (your newest one, or give its number)
# Training is drawn live by train_display.py: an evaluation table, progress bar and time left.
# Ctrl-C while training here stops early and keeps the best weights; while watching a job,
# it stops watching and the job keeps running.
# To talk to a trained model, use ./run.sh.
set -e
cd "$(dirname "$0")"
# Reuse freed numpy arrays instead of returning them to the system: about 15% faster
# training here (train.pbs sets the same for PBS jobs).
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=17179869184:glibc.malloc.top_pad=268435456}"
# Don't let numpy request huge pages: on ricky2 the kernel then stalls compacting memory.
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}"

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
# Train here with 16 threads sharing each batch, each with a single-threaded OpenBLAS
# (see train.pbs). TRAIN_THREADS set in the environment wins.
train_here() {
    TRAIN_THREADS="${TRAIN_THREADS:-16}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        .venv/bin/python -I train_display.py run
}

submit() {
    prepare
    if ! job=$(qsub "$@" train.pbs); then
        echo "qsub could not submit train.pbs. If it says it cannot connect to the server, the PBS" >&2
        echo "server is down or unreachable: check with qstat -B and try again later, or train on" >&2
        echo "this machine instead with ./train.sh local" >&2
        exit 1
    fi
    echo "Submitted PBS job $job"
    if [ -t 1 ]; then display watch "$job"; fi
}

case "${1:-submit}" in
    submit) [ $# -gt 0 ] && shift; submit "$@" ;;
    -*) submit "$@" ;;
    local) prepare; train_here; exec .venv/bin/python generate.py --tokens 2000 ;;
    train) prepare; train_here ;;
    watch) shift; display watch "$@" ;;
    *) echo "Usage: ./train.sh [submit] [qsub options] | local | train | watch [job]    (to chat with a trained model: ./run.sh)" >&2; exit 2 ;;
esac
