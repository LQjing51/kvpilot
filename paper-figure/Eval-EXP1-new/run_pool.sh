#!/bin/bash
# Pool-size ablation on the GPU machine (simulate_ablation.py): for each pool
# factor in turn, the arms at one RPM, one service at a time:
#   setsid nohup bash run_pool.sh swe q30 180 1,0.8,0.5,0.2 [incp,exclu,exclb] > /root/exp1new-pool.log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
USAGE="usage: run_pool.sh <swe|tracelab> <q30|q36f8|q38> <rpm> <pool,pool,...> [arm,arm,...]"
NAME=${1:?$USAGE}
M=${2:?$USAGE}
RPM=${3:?$USAGE}
POOLS=${4:?$USAGE}
ARMS=${5:-incp,exclu,exclb}
for p in ${POOLS//,/ }; do
    POOL=$p RPM=$RPM bash $HERE/run_exp1new.sh $NAME $M ${ARMS//,/ }
done
echo "===== pool done $NAME $M RPM $RPM ${ARMS} $(date -u +%H:%M:%S)"
