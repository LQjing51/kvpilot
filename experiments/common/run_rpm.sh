#!/bin/bash
# Run the five policies sequentially at each rate, one fresh 1P1D service per arm.
# bash run_rpm.sh swe q36f8 100,300,500 [lru,ca,strata,belady,exclb]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:?usage: run_rpm.sh <swe|tracelab> <q30|q36f8|q38> <rpm,rpm,...> [arm,arm,...]}
M=${2:?usage: run_rpm.sh <swe|tracelab> <q30|q36f8|q38> <rpm,rpm,...> [arm,arm,...]}
export STRATA_MAX_SEQS=1
ARMS=${4:-lru,ca,strata,belady,exclb}
for rpm in ${3//,/ }; do
    RPM=$rpm bash $HERE/run_exp1new.sh $NAME $M ${ARMS//,/ }
done
echo "===== rpm done $NAME $M ${ARMS} $(date -u +%H:%M:%S)"
