#!/bin/bash
# Run one model/RPM on a fresh 1P1D service for each requested policy.
# Archive to ../end-to-end/raw/<dataset>/<model>/<rpm>/<arm>[-<REP>]/.
# Qwen3-30B uses the default capacity
# at TP 2 (HBM 2361 blocks of 512, DRAM 100 GiB/rank); the hybrids the same
# tokens (787 blocks of 1536 / 1180 of 1024, DRAM 21 / 27 GiB/rank) plus their
# sessions' linear-attention states in HBM (3 / 4 per session, K sessions:
# those in the trace's first quarter, as simulate.py). Blockwise threshold 1%:
# the P side reads it from the time model's coefficients, so the arms that
# use one get this directory's copies (coeffs_<model>_t1.json, thresh 0.01;
# Figure3's have 0.05). The signal tables come from the same copies.
set -uo pipefail
NAME=${1:?usage: run_exp1new.sh <swe|tracelab> <q30|q36f8|q38> <arm>...}
M=${2:?usage: run_exp1new.sh <swe|tracelab> <q30|q36f8|q38> <arm>...}
shift 2
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/experiments/common
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
case $NAME in
    swe) DS=exp1nsw K=90 ;;
    tracelab) DS=exp1ntl K=70 ;;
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
export KVPILOT_TIME_COEFFS_PATH=$HERE/coeffs_${M}_t1.json
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
REP=${REP:-}
RPM=${RPM:?use run_rpm.sh to specify the request rate}
export AB_INPUT=$HERE/rpm/$M/$RPM/exp1new_$NAME.jsonl AB_CLIENTS=0 MAX_OUT=16
[ -f "$AB_INPUT" ] || { echo "missing $AB_INPUT (simulate_rpm.py)"; exit 1; }
TAG=$M-r$RPM${REP:+-$REP}
RAW=$HERE/../end-to-end/raw/$NAME/$M/$RPM
for arm in "$@"; do
    echo "===== $NAME $M $arm${RPM:+ RPM $RPM}${REP:+ ($REP)} (HBM $HBM_BLOCKS blocks, DRAM $DRAM_GIB GiB/rank${MOONCAKE_EVICTION_HIGH_WATERMARK:+ watermark $MOONCAKE_EVICTION_HIGH_WATERMARK}) $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$arm" "$DS" "$TAG"
    L=$SD/dynamo-log/pab-$DS-$arm-$TAG-logs
    name=$arm
    if [ "$arm" = strata ] && [ "${STRATA_MAX_SEQS:-32}" = 1 ]; then name=strata-bs1; fi
    OUT=$RAW/$name${REP:+-$REP}
    mkdir -p "$OUT"
    gzip -c "$L/prefill-0.log" > "$OUT/prefill-0.log.gz"
    gzip -c "$L/decode-0.log" > "$OUT/decode-0.log.gz"
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/" 2>/dev/null
    grep -E "KVPILOT-EVICT|KVPILOT-EXCL|placement=" "$L/mooncake_master.log" | gzip -c > "$OUT/mooncake_master.kvpilot.log.gz"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done $NAME $M $(date -u +%H:%M:%S)"
