#!/bin/bash
# The Eval-EXP1-new groups still to run on the GPU machine, one service at a time:
#   nohup bash run_all.sh > /root/exp1new-all.log 2>&1 &
# SWE Qwen3.6 LRU and Belady are done (they do not use the threshold); its
# blockwise reruns at 1% (the first one read Figure3's 5%, raw/.../exclb-t5).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
bash $HERE/run_exp1new.sh swe q36f8 exclb
for m in q38 q30; do
    bash $HERE/run_exp1new.sh swe $m lru belady exclb
done
for m in q36f8 q38 q30; do
    bash $HERE/run_exp1new.sh tracelab $m lru belady exclb
done
echo "===== all done $(date -u +%H:%M:%S)"
