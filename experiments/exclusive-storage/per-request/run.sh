#!/bin/bash
# Per-request wait vs pipeline on the GPU machine: one fresh 1P1D service per
# arm (utils/placement_ab/run_ab.sh, dataset perreq), logs archived to ../raw/perreq/<name>/.
#   setsid nohup bash run.sh [name:arm:trace[:VAR=value] ...] > /root/perreq.log 2>&1 < /dev/null &
# Default arms:
#   ideal     exclu on perreq_ideal.jsonl (no fillers: HBM has room)
#   wait      exclw on perreq.jsonl
#   kvpilot   exclu on perreq.jsonl, KVPILOT_EXCL_PREALLOC_BLOCKS=128 (the
#             lent blocks' DRAM replicas allocated ahead of the lend)
# Qwen3-30B-A3B TP 2, HBM 600 blocks (fillers fill it quickly), DRAM 300 GiB
# per rank (the fillers written down stay below the watermark), decode 2
# tokens, the trace's timestamps set the sends. SMOKE=<lines>: replay that
# many first lines only, not archived.
set -uo pipefail
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/experiments/exclusive-storage/per-request
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507 TP_SIZE=2
export HBM_BLOCKS=600 DRAM_GIB=300 AB_CLIENTS=0 MAX_OUT=2
export KVPILOT_TIME_COEFFS_PATH=$HERE/coeffs_q30_t1.json
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
SPECS=${*:-ideal:exclu:perreq_ideal wait:exclw:perreq kvpilot:exclu:perreq:KVPILOT_EXCL_PREALLOC_BLOCKS=128}
for spec in $SPECS; do
    IFS=: read -r name arm trace setting <<< "$spec"
    input=$HERE/$trace.jsonl
    tag=$name
    if [ -n "${SMOKE:-}" ]; then
        # Same basename: run_ab.sh finds the signal table by it.
        mkdir -p /tmp/perreq-smoke && head -n "$SMOKE" "$input" > /tmp/perreq-smoke/$trace.jsonl
        input=/tmp/perreq-smoke/$trace.jsonl tag=$name-smoke
    fi
    echo "===== $name ($arm, $(basename $input), $(wc -l < $input) lines) $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    env AB_INPUT=$input ${setting:-} setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$arm" perreq "$tag"
    [ -n "${SMOKE:-}" ] && continue
    L=$SD/dynamo-log/pab-perreq-$arm-$tag-logs
    OUT=$HERE/../raw/perreq/$name
    mkdir -p "$OUT"
    cp "$HERE/cells_$trace.json" "$HERE/../raw/perreq/"
    for f in prefill-0 decode-0 frontend mooncake_master; do
        gzip -c "$L/$f.log" > "$OUT/$f.log.gz"
    done
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done $(date -u +%H:%M:%S)"
