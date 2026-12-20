#!/bin/sh
set -e
cd "$(dirname "$0")"

export OPENBLAS_NUM_THREADS=1
exec .venv/bin/python transformer.py
