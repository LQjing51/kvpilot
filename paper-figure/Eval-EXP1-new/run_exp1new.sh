#!/bin/bash
# Eval-EXP1-new on the GPU machine: arms of one model on one trace, one after
# another, each on a fresh 1P1D service (utils/placement_ab/run_ab.sh), logs
# archived to raw/<swe|tracelab>/<model>/<arm>/.
#   [REP=r2] bash run_exp1new.sh <swe|tracelab> <q30|q36f8|q38> <arm> [<arm> ...]
# REP: a repeat of arms already run, archived to raw/<ds>/<model>/<arm>-<REP>/.
# KV capacity in tokens as Eval-EXP1 (run_exp1.sh): Qwen3-30B-A3B's defaults
# at TP 2 (HBM 2361 blocks of 512, DRAM 100 GiB/rank); the hybrids the same
# tokens (787 blocks of 1536 / 1180 of 1024, DRAM 21 / 27 GiB/rank) plus their
# sessions' linear-attention states in HBM (3 / 4 per session, K sessions:
# those in the trace's first quarter, as simulate.py). Blockwise threshold 1%:
# the P side reads it from the time model's coefficients, so the arms that
# use one get this directory's copies (coeffs_<model>_t1.json, thresh 0.01;
# Figure3's have 0.05). The signal tables come from the same copies.
set -uo pipefail
NAME=${1:?usage: run_exp1new.sh <swe|tracelab|swe_k<K>> <q30|q36f8|q38> <arm>...}
M=${2:?usage: run_exp1new.sh <swe|tracelab|swe_k<K>> <q30|q36f8|q38> <arm>...}
shift 2
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/paper-figure/Eval-EXP1-new
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
# swe_k<K> (with RPM): the SWE trace with K sessions alive, exp1new_swe_k<K>.jsonl
# (README "Session 并发"), archived to raw-rpm/swe_k<K>/<model>/<rpm>/<arm>/.
case $NAME in
    swe) DS=exp1nsw K=90 ;;
    tracelab) DS=exp1ntl K=70 ;;
    swe_k*) DS=exp1nsw K=${NAME#swe_k} KT=-k${NAME#swe_k}
            [ -n "${RPM:-}" ] || { echo "$NAME needs RPM"; exit 1; } ;;
    *) echo "bad trace $NAME"; exit 1 ;;
esac
case $M in
    q30) export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507 TP_SIZE=2
         export HBM_BLOCKS=2361 DRAM_GIB=100 ;;
    q36f8) export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3.6-35B-A3B-FP8 TP_SIZE=2
           export HBM_BLOCKS=$((787 + 3 * K)) DRAM_GIB=21 ;;
    q38) export MODEL=/root/models/Qwen/Qwen3.8-Flash-Next-FP8 TP_SIZE=4
         export HBM_BLOCKS=$((1180 + 4 * K)) DRAM_GIB=27 ;;
    *) echo "bad model $M"; exit 1 ;;
esac
# POOL=<f> (with RPM): the ablation, HBM blocks and the DRAM below the eviction
# watermark (0.9 x DRAM_GIB) both scaled by f (simulate_ablation.py), archived
# to raw-pool/<ds>/<model>/<f>/<rpm>/<arm>/. The 10 GiB/rank above the
# watermark stays: exclusive writes the KV of HBM blocks lent to a load into
# it, and the 2 GiB a 20 GiB segment at 0.9 left failed a 56K-token writeback.
if [ -n "${POOL:-}" ]; then
    [ -n "${RPM:-}" ] || { echo "POOL needs RPM"; exit 1; }
    [ "$M" = q30 ] || { echo "POOL: q30 only"; exit 1; }
    export HBM_BLOCKS=$(awk -v b=$HBM_BLOCKS -v f=$POOL 'BEGIN { print int(b * f) }')
    export MOONCAKE_EVICTION_HIGH_WATERMARK=$(awk -v f=$POOL 'BEGIN { printf "%.4f", 0.9 * f / (0.9 * f + 0.1) }')
    export DRAM_GIB=$(awk -v g=$DRAM_GIB -v f=$POOL 'BEGIN { printf "%.0f", g * (0.9 * f + 0.1) }')
    # vLLM refuses a pool that cannot hold one max_model_len request (262144
    # tokens, 512 blocks of 512); the traces' prompts are at most 66K.
    [ $((HBM_BLOCKS * 512)) -lt 262144 ] && export PREFILL_EXTRA_ARGS_MORE="--max-model-len $((HBM_BLOCKS * 512))"
fi
export KVPILOT_TIME_COEFFS_PATH=$HERE/coeffs_${M}_t1.json
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
REP=${REP:-}
TAG=$M${REP:+-$REP}
RAW=$HERE/raw/$NAME/$M
# RPM=<n>: the trace with arrival timestamps (simulate_rpm.py), any number of
# requests in flight, decode output capped at 16 tokens; archived to
# raw-rpm/<ds>/<model>/<n>/<arm>/.
if [ -n "${RPM:-}" ]; then
    export AB_INPUT=$HERE/rpm/$M/$RPM/exp1new_$NAME.jsonl AB_CLIENTS=0 MAX_OUT=16
    [ -f "$AB_INPUT" ] || { echo "missing $AB_INPUT (simulate_rpm.py)"; exit 1; }
    TAG=$M${KT:-}-r$RPM${POOL:+-p${POOL/./}}${REP:+-$REP}
    RAW=$HERE/raw-rpm/$NAME/$M/$RPM
    [ -n "${POOL:-}" ] && RAW=$HERE/raw-pool/$NAME/$M/$POOL/$RPM
fi
for arm in "$@"; do
    echo "===== $NAME $M $arm${RPM:+ RPM $RPM}${POOL:+ pool $POOL}${REP:+ ($REP)} (HBM $HBM_BLOCKS blocks, DRAM $DRAM_GIB GiB/rank${MOONCAKE_EVICTION_HIGH_WATERMARK:+ watermark $MOONCAKE_EVICTION_HIGH_WATERMARK}) $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$arm" "$DS" "$TAG"
    L=$SD/dynamo-log/pab-$DS-$arm-$TAG-logs
    OUT=$RAW/$arm${REP:+-$REP}
    mkdir -p "$OUT"
    gzip -c "$L/prefill-0.log" > "$OUT/prefill-0.log.gz"
    gzip -c "$L/decode-0.log" > "$OUT/decode-0.log.gz"
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/" 2>/dev/null
    grep -E "KVPILOT-EVICT|KVPILOT-EXCL|placement=" "$L/mooncake_master.log" | gzip -c > "$OUT/mooncake_master.kvpilot.log.gz"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done $NAME $M $(date -u +%H:%M:%S)"
