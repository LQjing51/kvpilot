#!/bin/bash
# Eval-EXP3 on the GPU machine: arms on one expanded SWE trace (make_trace.py),
# one after another, each on a fresh 1P1D service (utils/placement_ab/run_ab.sh),
# logs archived to raw/x<K>/<rpm>/<arm>/.
#   setsid nohup bash run_exp3.sh <K> <rpm> <arm> [<arm> ...] > /root/exp3.log 2>&1 < /dev/null &
# Arms: incp, exclu (lend), exclw (wait), exclr (drop). Qwen3-30B-A3B at TP 2,
# default capacity (HBM 2361 blocks, DRAM 100 GiB/rank, watermark 0.9),
# arrivals from rpm/<rpm>/exp3_swe_x<K>.jsonl, decode output capped at 16
# tokens, a snapshot of HBM / DRAM every KVPILOT_SNAPSHOT_EVERY lines.
# REP: a repeat, archived to <arm>-<REP>/. AB_INPUT: replay another file (a
# smoke run on the trace's head); not archived then.
set -uo pipefail
K=${1:?usage: run_exp3.sh <K> <rpm> <arm>...}
RPM=${2:?usage: run_exp3.sh <K> <rpm> <arm>...}
shift 2
export ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/paper-figure/Eval-EXP3
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
export MODEL=/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507 TP_SIZE=2
export HBM_BLOCKS=2361 DRAM_GIB=100
export KVPILOT_TIME_COEFFS_PATH=$HERE/coeffs_q30_t1.json
export KVPILOT_SNAPSHOT_EVERY=${KVPILOT_SNAPSHOT_EVERY:-100}
export SETUP_MODELS_WAIT_S=${SETUP_MODELS_WAIT_S:-1800}
SMOKE=${AB_INPUT:+1}
export AB_INPUT=${AB_INPUT:-$HERE/rpm/$RPM/exp3_swe_x$K.jsonl} AB_CLIENTS=0 MAX_OUT=16
[ -f "$AB_INPUT" ] || { echo "missing $AB_INPUT (make_trace.py)"; exit 1; }
REP=${REP:-}
TAG=x$K-r$RPM${REP:+-$REP}${SMOKE:+-smoke}
for arm in "$@"; do
    echo "===== x$K RPM $RPM $arm${REP:+ ($REP)}${SMOKE:+ smoke $AB_INPUT} $(date -u +%H:%M:%S)"
    # Own process group: a worker that dies makes the launcher kill its whole
    # group (dynamo launch_utils `kill -TERM 0`), which would take this loop too.
    setsid -w bash $ROOT/utils/placement_ab/run_ab.sh "$arm" "exp3sw$K" "$TAG"
    L=$SD/dynamo-log/pab-exp3sw$K-$arm-$TAG-logs
    [ -n "$SMOKE" ] && continue
    OUT=$HERE/raw/x$K/$RPM/$arm${REP:+-$REP}
    mkdir -p "$OUT"
    for f in prefill-0 decode-0 frontend mooncake_master; do
        gzip -c "$L/$f.log" > "$OUT/$f.log.gz"
    done
    cp -f "$L/benchmark.log" "$L/run.out" "$OUT/"
    echo "archived $OUT: $(grep -c '^\[ok \]' "$OUT/benchmark.log") ok, $(grep -c '^\[ERR\]' "$OUT/benchmark.log") err"
done
echo "===== done x$K RPM $RPM $(date -u +%H:%M:%S)"
