#!/bin/bash
# RPM runs on the GPU machine: every RPM's arms (default LRU, Belady and
# blockwise) for one model and trace (traces from simulate_rpm.py), one
# service at a time:
#   nohup bash run_rpm.sh swe q36f8 400,450,500 [lru,belady,exclb] > /root/exp1new-rpm.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:?usage: run_rpm.sh <swe|tracelab|swe_k<K>> <q30|q36f8|q38> <rpm,rpm,...> [arm,arm,...]}
M=${2:?usage: run_rpm.sh <swe|tracelab|swe_k<K>> <q30|q36f8|q38> <rpm,rpm,...> [arm,arm,...]}
ARMS=${4:-lru,belady,exclb}
for rpm in ${3//,/ }; do
    RPM=$rpm bash $HERE/run_exp1new.sh $NAME $M ${ARMS//,/ }
done
echo "===== rpm done $NAME $M ${ARMS} $(date -u +%H:%M:%S)"
