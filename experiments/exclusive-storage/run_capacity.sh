#!/bin/bash
# Exclusive vs inclusive at capacity on the GPU machine: arms on common's
# SWE trace at RPM 180, each on a fresh 1P1D service
# (utils/placement_ab/run_ab.sh), logs archived to raw/capacity/<arm>/.
#   setsid nohup bash run_capacity.sh [arm ...] > /root/exu.log 2>&1 < /dev/null &
# Arms (default incp exclb): incp (inclusive-penalty-reqwise), exclb (KVPilot,
# exclusive-penalty-blockwise-unblocking, as common's). Qwen3-30B-A3B at TP 2, HBM 2361
# blocks, DRAM 100 GiB/rank, the 1% time model, decode output capped at 16
# tokens (as common's RPM runs), a snapshot of HBM / DRAM every 100
# lines (KVPILOT_SNAPSHOT_EVERY).
set -uo pipefail
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/experiments/exclusive-storage
EXP1=$ROOT/experiments/common
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507 TP_SIZE=2
export HBM_BLOCKS=2361 DRAM_GIB=100
export KVPILOT_TIME_COEFFS_PATH=$EXP1/coeffs_q30_t1.json
export KVPILOT_SNAPSHOT_EVERY=100
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
export AB_INPUT=$EXP1/rpm/q30/180/exp1new_swe.jsonl AB_CLIENTS=0 MAX_OUT=16
for arm in ${*:-incp exclb}; do
    echo "===== capacity $arm $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    env KVPILOT_EXCL_PREALLOC_BLOCKS=0 \
        setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$arm" exp1nsw cap
    L=$SD/dynamo-log/pab-exp1nsw-$arm-cap-logs
    OUT=$HERE/raw/capacity/$arm
    mkdir -p "$OUT"
    cp "$EXP1/signal_exp1new_swe.json" "$HERE/raw/capacity/"
    for f in prefill-0 decode-0 frontend mooncake_master; do
        gzip -c "$L/$f.log" > "$OUT/$f.log.gz"
    done
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done capacity $(date -u +%H:%M:%S)"
