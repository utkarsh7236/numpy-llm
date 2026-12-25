#!/bin/sh
# ./train_watch_progress.sh [job]   watch a PBS training job live: the evaluation table,
#                                   a progress bar and the time left.
# With no job number it watches your newest numpy-llm job. Ctrl-C stops watching; the
# job keeps running. The same as ./train.sh watch [job].
cd "$(dirname "$0")"
exec ./train.sh watch "$@"
