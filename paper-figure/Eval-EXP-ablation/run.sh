#!/bin/bash
# Eval-EXP-ablation on the GPU machine: the steps from Origin towards KVPilot
# for one model on Eval-EXP1-new's SWE trace at one RPM, each arm on a
# fresh 1P1D service (utils/placement_ab/run_ab.sh), logs archived to
# raw/<model>/<rpm>/<arm>/. The last step, KVPilot (exclusive-penalty-blockwise-
# unblocking), is Eval-EXP1-new's own run (raw/<model>/<rpm>/minhbm, copied).
#   [RPM=<n>] setsid nohup bash run.sh <q30|q36f8|q38> [arm ...] > /root/ablation.log 2>&1 < /dev/null &
# RPM: one of Eval-EXP1-new's for the model (default the middle one):
# Qwen3-30B and Qwen3.8 60 / 180 / 300, Qwen3.6 100 / 300 / 500.
# THRESH=5: the arms' safe bound 5% instead of 1% (coeffs_<model>_t5.json here,
# the 1% one with thresh 0.05; the P side reads the bound from it), archived
# to raw-t5/<model>/<rpm>/<arm>/.
# Arms (default all, in this order):
#   origin  exclbmb (maxHBM, blocking), every next suffix the trace's mean
#           (signal_exp1new_swe<model>_mean.json)
#   pred    exclbmb, the oracle next suffix (Eval-EXP1-new's table)
#   unblock exclbm (maxHBM, reserve + lend), oracle
# Capacity, the 1% time model, trace and RPM as Eval-EXP1-new's RPM runs
# (run_exp1new.sh).
# AB_INPUT: replay another file (a smoke run on the trace's head); not archived.
set -uo pipefail
M=${1:?usage: run.sh <q30|q36f8|q38> [arm ...]}
shift
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/paper-figure/Eval-EXP-ablation
EXP1=$ROOT/paper-figure/Eval-EXP1-new
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
K=90
case $M in
    q30) export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507 TP_SIZE=2
         export HBM_BLOCKS=2361 DRAM_GIB=100
         MID=180 TS= ;;
    q36f8) export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3.6-35B-A3B-FP8 TP_SIZE=2
           export HBM_BLOCKS=$((787 + 3 * K)) DRAM_GIB=21
           MID=300 TS=_q36f8 ;;
    q38) export MODEL=/root/models/Qwen/Qwen3.8-Flash-Next-FP8 TP_SIZE=4
         export HBM_BLOCKS=$((1180 + 4 * K)) DRAM_GIB=27
         MID=180 TS=_q38 ;;
    *) echo "bad model $M"; exit 1 ;;
esac
RPM=${RPM:-$MID}
THRESH=${THRESH:-1}
case $THRESH in
    1) export KVPILOT_TIME_COEFFS_PATH=$EXP1/coeffs_${M}_t1.json; RAWD=raw ;;
    5) export KVPILOT_TIME_COEFFS_PATH=$HERE/coeffs_${M}_t5.json; RAWD=raw-t5 ;;
    *) echo "bad THRESH $THRESH"; exit 1 ;;
esac
[ -f "$KVPILOT_TIME_COEFFS_PATH" ] || { echo "missing $KVPILOT_TIME_COEFFS_PATH"; exit 1; }
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
SMOKE=${AB_INPUT:+1}
export AB_INPUT=${AB_INPUT:-$EXP1/rpm/$M/$RPM/exp1new_swe.jsonl} AB_CLIENTS=0 MAX_OUT=16
[ -f "$AB_INPUT" ] || { echo "missing $AB_INPUT"; exit 1; }
for arm in ${*:-origin pred unblock}; do
    table=
    case $arm in
        origin) ab=exclbmb table=$HERE/signal_exp1new_swe${TS}_mean.json ;;
        pred) ab=exclbmb ;;
        unblock) ab=exclbm ;;
        *) echo "bad arm $arm"; exit 1 ;;
    esac
    [ -z "$table" ] || [ -f "$table" ] || { echo "missing $table"; exit 1; }
    TAG=$M-r$RPM-t$THRESH-$arm${SMOKE:+-smoke}
    echo "===== $M $arm ($ab${table:+, $(basename $table)}, RPM $RPM, bound $THRESH%, HBM $HBM_BLOCKS blocks, DRAM $DRAM_GIB GiB/rank) $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    env AB_TABLE=$table KVPILOT_EXCL_PREALLOC_BLOCKS=0 \
        setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$ab" exp1nsw "$TAG"
    [ -n "$SMOKE" ] && continue
    L=$SD/dynamo-log/pab-exp1nsw-$ab-$TAG-logs
    OUT=$HERE/$RAWD/$M/$RPM/$arm
    mkdir -p "$OUT"
    gzip -c "$L/prefill-0.log" > "$OUT/prefill-0.log.gz"
    gzip -c "$L/decode-0.log" > "$OUT/decode-0.log.gz"
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/"
    grep -E "KVPILOT-EVICT|KVPILOT-EXCL|placement=" "$L/mooncake_master.log" | gzip -c > "$OUT/mooncake_master.kvpilot.log.gz"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done $M RPM $RPM bound $THRESH% $(date -u +%H:%M:%S)"
