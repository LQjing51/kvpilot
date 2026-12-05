#!/bin/bash
# A/B one arm of the KVPilot placement experiment on a fresh 1P1D service.
#   bash run_ab.sh <lru|belady|ca|cab|strata|stratat|stratak|incl|incp|excl|exclu|exclw|exclr|exclb|exclbb|exclbm|exclbmb|exclnd> <tracelab|swe|swe1to2b|swereq|swereqhbm|sweblock|sweblock160|sweblock512|swefile320|tlreq|toolagent|exp1swe|exp1tl|exp1swr|exp1tlr|exp1nsw|exp1ntl|exp3sw<K>|perreq> [tag]
# Every arm replays the same trace (*_mooncake_interleaved.jsonl,
# utils/trace_order; swe1to2b = swe_hbm1to2_budget220.jsonl; swereq / tlreq =
# datasets/req-priority-trace/{swe,tracelab}_reqprio.jsonl; swereqhbm = swereq with
# every signal HBM, signal_swe_reqprio_allhbm.json; sweblock =
# datasets/block-priority-trace/swe_blockprio.jsonl, HBM 600 blocks by default;
# sweblock160 = swe_blockprio_k160.jsonl, search_trace.py's pick for the default
# HBM, the first 160 lines warm-up; sweblock512 = swe_blockprio_k512.jsonl, the same
# pool 512 sessions at a time, the trace every model shares (Qwen3-30B, Qwen3.6 at
# TP 4) at default capacities, the first 512 lines warm-up; swefile320 =
# swe_fileorder_k320.jsonl, swe_full's sessions in file order, 320 at a time, the
# first 320 lines warm-up; exp1swe / exp1tl (exp1swr / exp1tlr: the round with
# sessions drawn at random) = Eval-EXP1's SWE and TraceLab
# traces, paper-figure/Eval-EXP1/<name>.jsonl, shared by Qwen3-30B, Qwen3.6
# and Qwen3.8 at TP 4; exp1nsw / exp1ntl = Eval-EXP1-new's SWE and TraceLab
# traces, paper-figure/Eval-EXP1-new/exp1new_<swe|tracelab>.jsonl; exp3sw<K> =
# Eval-EXP3's SWE trace with every session copied K times,
# paper-figure/Eval-EXP3/exp3_swe_x<K>.jsonl; perreq = Eval-EXP3-perreq's
# scripted requests, perreq.jsonl or, via AB_INPUT, perreq_ideal.jsonl) in file order, one
# request in flight, with forced decode output, under the same HBM pool,
# Mooncake DRAM size and SSD offload; only KVPILOT_PLACEMENT differs.
#   lru         upstream HBM free queue (FIFO), Mooncake evicts whole chunk
#               groups in access order; SSD write-through, SSD hits loaded
#               through into DRAM.
#   belady      same copies as lru, but HBM and DRAM evict the block whose next
#               use in the replayed trace is farthest (Belady's MIN).
#   ca          cachedattention: same copies as lru, but HBM and DRAM keep the
#               waiting requests' blocks (the last to run given up first), and
#               a request queued behind a prefill has its SSD-only chunks read
#               into DRAM before it runs, within KVPILOT_CA_PREFETCH_GIB per
#               rank (default all the DRAM below the eviction watermark: the
#               paper's C_mem, the watermark its threshold, the rest its buffer).
#   cab         ca with the prefill side batching up to BATCH_MAX_SEQS (default
#               32) requests (paper-figure/Eval-EXP1-batch).
#   strata      Strata (vllm kvpilot_strata): LRU placement, ca's prefetch with
#               the prefetched chunks renewed in LRU order instead of kept,
#               the prefill side batching up to STRATA_MAX_SEQS (default 32)
#               requests by Algorithm 1 (KVPILOT_STRATA_R, default 30).
#   stratat     strata, but the criterion weighs the load by where LMCache
#               found it (DRAM / SSD) and compares times, so R is 1
#               (KVPILOT_STRATA_TIERED=1; needs KVPILOT_TIME_COEFFS_PATH).
#   stratak     stratat, but CachedAttention's eviction (it keeps the waiting
#               requests' blocks), so Algorithm 1 is the only difference from
#               the cab arm (KVPILOT_STRATA_KEEP=1, and
#               KVPILOT_MASTER_PLACEMENT=cachedattention: the master reads
#               KVPILOT_PLACEMENT, which the strata arms leave unset).
#   incl        inclusive-safe-reqwise: same copies as lru, but HBM and DRAM
#               evict by the next turn's safe tier (none < SSD < DRAM < HBM =
#               pending), FIFO / LRU within a tier.
#   incp        inclusive-penalty-reqwise: same copies as lru, but HBM and DRAM
#               evict by the request's penalty in that tier.
#   excl        exclusive-penalty-reqwise: one copy per block, moved to the
#               signalled tier; full tiers demote by penalty (the load the
#               move down would expose).
#   exclu       exclusive-penalty-reqwise-unblocking: excl, but a signal also
#               keeps one prefill chunk of HBM free and an admission short of
#               HBM borrows held blocks for its loaded prefix instead of
#               waiting for their write to DRAM.
#   exclw       exclu's reserve, but a short admission waits for held blocks'
#               write to DRAM (KVPILOT_EXCL_SHORTFALL=wait).
#   exclr       exclu's reserve, but a short allocation drops held blocks
#               unwritten; their next turn recomputes them (=drop).
#   exclb       exclusive-penalty-blockwise-unblocking: exclu, but each block
#               goes to its own tier (fewest HBM, then DRAM blocks that keep
#               the next turn safe) and is evicted by the expected TTFT its
#               move down adds.
#   exclbb      exclb with the prefill side batching up to BATCH_MAX_SEQS (default
#               32) requests (paper-figure/Eval-EXP1-batch).
#   exclbm      the ablation's (paper-figure/Eval-EXP-ablation): exclb with the
#               most HBM on the same target, no DRAM
#               (KVPILOT_BLOCKWISE_LAYOUT=maxhbm).
#   exclbmb     exclbm without reserve or lend: an admission waits for its
#               whole prompt's room while held blocks are written to DRAM
#               (KVPILOT_EXCL_BLOCKING=1).
#   exclnd      exclusive-penalty-blockwise-unblocking-noevict: exclb, but a
#               signal places within the space the tiers have left (the
#               lowest safe layout, else the least exposed) instead of the
#               lowest safe tiers with evictions to make room.
# Every arm evicts a request from its tail in HBM and DRAM. All arms but lru
# take tiers and penalties from the time model (KVPILOT_TIME_COEFFS_PATH,
# default Figure3 fit_times2_swe.json) and the signal's suffix distribution.
# The signal is the next turn's tier and [t_hbm, t_dram, t_ssd] from the
# signal table signal_<trace>.json (make_req_table.py / toolagent_prep.py); with
# KVPILOT_ONLINE_PREDICT=1 it is predicted from the turn's tool calls instead.
#   HBM_BLOCKS  prefill KV pool in vLLM blocks (512 tokens, Qwen3.6 1536 at
#               TP 2, 1024 at TP 4); empty = what GPU_MEM_UTIL leaves
#               (Qwen3-30B 2361, Qwen3.6 3485 at 0.9), as in utils/trace_order/run.sh
#   TP_SIZE     TP ranks per worker, default 2 (Qwen3.6 also 4: 1P1D on 8 GPUs)
#   DRAM_GIB    Mooncake global_segment_size per TP rank, default 100
#   MAX_OUT     cap on each request's output tokens (0 = trace value)
#   AB_CLIENTS  replay's requests in flight, default 1; 0 = unlimited, the
#               trace's timestamps set the rate (Eval-EXP1-new RPM runs)
#   AB_TABLE    signal table instead of the dataset's (the ablation's fixed
#               suffix, make_model_table.py --fixed-suffix)
#   KVPILOT_MASTER_PLACEMENT
#               the Mooncake master's eviction instead of the arm's (empty =
#               LRU): the strata arms leave KVPILOT_PLACEMENT unset, so
#               stratak needs =cachedattention for CachedAttention's DRAM
#               eviction, and cab with = isolates what that eviction is worth
set -euo pipefail
ARM=${1:?usage: run_ab.sh lru|belady|ca|cab|strata|stratat|stratak|incl|incp|excl|exclu|exclw|exclr|exclb|exclbb|exclbm|exclbmb|exclnd tracelab|swe|swe1to2b|swereq|swereqhbm|sweblock|sweblock160|sweblock512|swefile320|tlreq|toolagent|exp1swe|exp1tl|exp1swr|exp1tlr|exp1nsw|exp1ntl|exp3sw<K>|perreq [tag]}
DS=${2:?usage: run_ab.sh lru|belady|ca|cab|strata|stratat|stratak|incl|incp|excl|exclu|exclw|exclr|exclb|exclbb|exclbm|exclbmb|exclnd tracelab|swe|swe1to2b|swereq|swereqhbm|sweblock|sweblock160|sweblock512|swefile320|tlreq|toolagent|exp1swe|exp1tl|exp1swr|exp1tlr|exp1nsw|exp1ntl|exp3sw<K>|perreq [tag]}
TAG=${3:-r1}
case $ARM in lru|belady|ca|cab|strata|stratat|stratak|incl|incp|excl|exclu|exclw|exclr|exclb|exclbb|exclbm|exclbmb|exclnd) ;; *) echo "bad arm $ARM"; exit 1 ;; esac
case $DS in tracelab|swe|swe1to2b|swereq|swereqhbm|sweblock|sweblock160|sweblock512|swefile320|tlreq|toolagent|exp1swe|exp1tl|exp1swr|exp1tlr|exp1nsw|exp1ntl|exp3sw[0-9]|perreq) ;; *) echo "bad dataset $DS"; exit 1 ;; esac

# Repo root on the GPU machine (another checkout: ROOT=/root/q38).
ROOT=${ROOT:-/root/kvpilot}
HERE=$ROOT/utils/placement_ab
SD=$ROOT/vllm-dev/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1
export PYTHONPATH=$ROOT/vllm-dev:$ROOT/lmcache-dev:$ROOT/dynamo-dev/components/src:$ROOT/dynamo-dev/lib/bindings/kvbm/python
export PYTHONUNBUFFERED=1
export NUM_PREFILL_WORKERS=1 NUM_DECODE_WORKERS=${NUM_DECODE_WORKERS:-1}
export KVPILOT_LOAD_STALL=true
export KVPILOT_SSD_OFFLOAD_PATH=${KVPILOT_SSD_OFFLOAD_PATH:-/root/kvpilot-ssd}
export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES=${MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES:-4398046511104}
export MODEL=${MODEL:-/cfs_cloud_code/kiry/model/Qwen/Qwen3-30B-A3B-Instruct-2507}
export TP_SIZE=${TP_SIZE:-2}
# Hybrid models (Qwen3.6, linear attention) run 1536-token blocks at TP 2 and
# 1024 at TP 4: their own signal tables (signal_<trace>_b<block>.json,
# add_next_suffix.py --block <block> --drops-last) and time model (Figure3
# request-safe under raw/qwen3.6, raw/qwen3.6-tp4). Qwen3.8 (qwen4_exp, TP 4,
# block 1024): signal_<trace>_q38.json, time model from raw/qwen3.8-ep (expert parallel).
MODEL_TYPE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]+"/config.json")).get("model_type", ""))' "$MODEL")
if [ "$MODEL_TYPE" = qwen4_exp ]; then
    [ "$TP_SIZE" = 4 ] || { echo "Qwen3.8 runs at TP 4"; exit 1; }
    HYBRID=1 TABLE_SUFFIX=_q38 COEFFS_DEFAULT=fit_times2_qwen3.8-ep_k160.json
elif python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); t=c.get("text_config", c); sys.exit("linear_attention" not in (t.get("layer_types") or []))' "$MODEL"; then
    HYBRID=1
    FP8=$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); t=c.get("text_config", c); print(int(bool(c.get("quantization_config") or t.get("quantization_config"))))' "$MODEL")
    case $TP_SIZE$FP8 in
        21) TABLE_SUFFIX=_q36f8 COEFFS_DEFAULT=fit_times2_qwen3.6-fp8_k160.json ;;
        20) TABLE_SUFFIX=_b1536 COEFFS_DEFAULT=fit_times2_qwen3.6_k160.json ;;
        40) TABLE_SUFFIX=_b1024 COEFFS_DEFAULT=fit_times2_qwen3.6-tp4_k160.json ;;
        *) echo "no Qwen3.6 setup for TP $TP_SIZE (FP8 $FP8)"; exit 1 ;;
    esac
else
    [ "$TP_SIZE" = 2 ] || { echo "Qwen3-30B runs at TP 2"; exit 1; }
    HYBRID=0 TABLE_SUFFIX= COEFFS_DEFAULT=fit_times2_swe.json
fi
# Same compute regime the time model was fitted under (Figure3 request-safe).
export PREFILL_COMPILATION_CONFIG=${PREFILL_COMPILATION_CONFIG-'{"cudagraph_capture_sizes":[64,128,256,512,1024]}'}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.9}

# sweblock is built so HBM and DRAM stay full under blockwise with 600 HBM blocks
# (gen_trace_capacity.py).
[ "$DS" = sweblock ] && HBM_BLOCKS=${HBM_BLOCKS:-600}
HBM_BLOCKS=${HBM_BLOCKS:-}
DRAM_GIB=${DRAM_GIB:-100}
export PREFILL_EXTRA_ARGS="${HBM_BLOCKS:+--num-gpu-blocks-override $HBM_BLOCKS} ${PREFILL_EXTRA_ARGS_MORE:-}"
CFG=$HERE/mooncake-prefiller-${DRAM_GIB}g.yaml
sed "s/^  global_segment_size: .*/  global_segment_size: $((DRAM_GIB * 1024 * 1024 * 1024))  # ${DRAM_GIB}GiB per TP worker/" \
    $SD/configs/mooncake-prefiller-config.yaml > $CFG
export LMCACHE_PREFILL_CFG=$CFG

D=$ROOT/datasets/agent-traces
# RESP: the tool_resp distribution online prediction loads (swe / tracelab).
case $DS in
    tracelab) INPUT=$D/tracelab/tracelab_mooncake_interleaved.jsonl RESP=tracelab ;;
    swe) INPUT=$D/swe-smith-trajectories/swe_mooncake_interleaved.jsonl RESP=swe ;;
    swe1to2b) INPUT=$D/swe-smith-trajectories/swe_hbm1to2_budget220.jsonl RESP=swe ;;
    swereq) INPUT=$ROOT/datasets/req-priority-trace/swe_reqprio.jsonl RESP=swe ;;
    # Every request HBM safe (make_allhbm_table.py): HBM stays full of held blocks.
    swereqhbm) INPUT=$ROOT/datasets/req-priority-trace/swe_reqprio.jsonl RESP=swe
               TABLE=signal_swe_reqprio_allhbm.json ;;
    sweblock) INPUT=$ROOT/datasets/block-priority-trace/swe_blockprio.jsonl RESP=swe ;;
    sweblock160) INPUT=$ROOT/datasets/block-priority-trace/swe_blockprio_k160.jsonl RESP=swe ;;
    sweblock512) INPUT=$ROOT/datasets/block-priority-trace/swe_blockprio_k512.jsonl RESP=swe ;;
    swefile320) INPUT=$ROOT/datasets/block-priority-trace/swe_fileorder_k320.jsonl RESP=swe ;;
    tlreq) INPUT=$ROOT/datasets/req-priority-trace/tracelab_reqprio.jsonl RESP=tracelab ;;
    # First 4000 requests of the Mooncake toolagent trace, sessions and tiers
    # from toolagent_prep.py; it has no tool labels, so offline table only.
    toolagent) INPUT=$ROOT/datasets/mooncake-trace/toolagent_sessions.jsonl RESP=swe ;;
    exp1swe) INPUT=$ROOT/paper-figure/Eval-EXP1/exp1_swe.jsonl RESP=swe
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP1 ;;
    exp1tl) INPUT=$ROOT/paper-figure/Eval-EXP1/exp1_tracelab.jsonl RESP=tracelab
            TABLE_DIR=$ROOT/paper-figure/Eval-EXP1 ;;
    # Eval-EXP1 second round: sessions drawn at random instead of round-robin.
    exp1swr) INPUT=$ROOT/paper-figure/Eval-EXP1/exp1_swe_rand.jsonl RESP=swe
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP1 ;;
    exp1tlr) INPUT=$ROOT/paper-figure/Eval-EXP1/exp1_tl_rand.jsonl RESP=tracelab
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP1 ;;
    exp1nsw) INPUT=$ROOT/paper-figure/Eval-EXP1-new/exp1new_swe.jsonl RESP=swe
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP1-new ;;
    exp1ntl) INPUT=$ROOT/paper-figure/Eval-EXP1-new/exp1new_tracelab.jsonl RESP=tracelab
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP1-new ;;
    exp3sw*) INPUT=$ROOT/paper-figure/Eval-EXP3/exp3_swe_x${DS#exp3sw}.jsonl RESP=swe
             TABLE_DIR=$ROOT/paper-figure/Eval-EXP3 ;;
    perreq) INPUT=$ROOT/paper-figure/Eval-EXP3-perreq/perreq.jsonl RESP=swe
            TABLE_DIR=$ROOT/paper-figure/Eval-EXP3-perreq ;;
esac
# AB_INPUT: replay another file (e.g. the first lines of the trace, for a smoke
# run); the signal table is still signal_<its basename>.json unless the dataset
# names one (TABLE).
INPUT=${AB_INPUT:-$INPUT}

unset KVPILOT_PLACEMENT KVPILOT_OFFLINE_TABLE KVPILOT_TOOL_RESP_DISTRIBUTION_PATH KVPILOT_BELADY_TRACE \
    KVPILOT_EXCL_SHORTFALL KVPILOT_BLOCKWISE_LAYOUT KVPILOT_EXCL_BLOCKING KVPILOT_STRATA
case $ARM in
    # Hybrid: LRU holds a prompt's end state while the trace reuses it, as
    # Belady and the signalled arms do, so the arms differ only in the KV.
    lru) if [ $HYBRID = 1 ]; then export KVPILOT_BELADY_TRACE=$INPUT; fi ;;
    belady) export KVPILOT_PLACEMENT=belady KVPILOT_BELADY_TRACE=$INPUT ;;
    ca|cab) export KVPILOT_PLACEMENT=cachedattention
        export KVPILOT_CA_PREFETCH_GIB=${KVPILOT_CA_PREFETCH_GIB:-$(awk -v g=$DRAM_GIB \
            -v w=${MOONCAKE_EVICTION_HIGH_WATERMARK:-0.9} 'BEGIN { printf "%.2f", g * w }')}
        if [ "$ARM" = cab ]; then
            export PREFILL_EXTRA_ARGS="$PREFILL_EXTRA_ARGS --max-num-seqs ${BATCH_MAX_SEQS:-32}"
        fi
        if [ $HYBRID = 1 ]; then export KVPILOT_BELADY_TRACE=$INPUT; fi ;;
    strata|stratat|stratak) export KVPILOT_STRATA=1 KVPILOT_STRATA_R=${KVPILOT_STRATA_R:-30}
        # stratat: weigh the load by its tier (DRAM / SSD), so the criterion
        # compares times and needs the time model.
        if [ "$ARM" = stratak ]; then export KVPILOT_STRATA_KEEP=1; fi
        if [ "$ARM" = stratat ] || [ "$ARM" = stratak ]; then
            export KVPILOT_STRATA_TIERED=1
            export KVPILOT_TIME_COEFFS_PATH=${KVPILOT_TIME_COEFFS_PATH:-$ROOT/paper-figure/Figure3-request-safe/$COEFFS_DEFAULT}
        fi
        export KVPILOT_CA_PREFETCH_GIB=${KVPILOT_CA_PREFETCH_GIB:-$(awk -v g=$DRAM_GIB \
            -v w=${MOONCAKE_EVICTION_HIGH_WATERMARK:-0.9} 'BEGIN { printf "%.2f", g * w }')}
        export PREFILL_EXTRA_ARGS="$PREFILL_EXTRA_ARGS --max-num-seqs ${STRATA_MAX_SEQS:-32}"
        if [ $HYBRID = 1 ]; then export KVPILOT_BELADY_TRACE=$INPUT; fi ;;
    incl) export KVPILOT_PLACEMENT=inclusive-safe-reqwise ;;
    incp) export KVPILOT_PLACEMENT=inclusive-penalty-reqwise ;;
    excl) export KVPILOT_PLACEMENT=exclusive-penalty-reqwise ;;
    exclu) export KVPILOT_PLACEMENT=exclusive-penalty-reqwise-unblocking ;;
    exclw) export KVPILOT_PLACEMENT=exclusive-penalty-reqwise-unblocking KVPILOT_EXCL_SHORTFALL=wait ;;
    exclr) export KVPILOT_PLACEMENT=exclusive-penalty-reqwise-unblocking KVPILOT_EXCL_SHORTFALL=drop ;;
    exclb) export KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking ;;
    exclbb) export KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking
        export PREFILL_EXTRA_ARGS="$PREFILL_EXTRA_ARGS --max-num-seqs ${BATCH_MAX_SEQS:-32}" ;;
    exclbm) export KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking KVPILOT_BLOCKWISE_LAYOUT=maxhbm ;;
    exclbmb) export KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking KVPILOT_BLOCKWISE_LAYOUT=maxhbm \
                 KVPILOT_EXCL_BLOCKING=1 ;;
    exclnd) export KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking-noevict ;;
esac
case $ARM in incl|incp|excl|exclu|exclw|exclr|exclb|exclbb|exclbm|exclbmb|exclnd)
    export KVPILOT_TIME_COEFFS_PATH=${KVPILOT_TIME_COEFFS_PATH:-$ROOT/paper-figure/Figure3-request-safe/$COEFFS_DEFAULT} ;;
esac
export KVPILOT_ONLINE_PREDICT=${KVPILOT_ONLINE_PREDICT:-0}
if [ "$ARM" != lru ] && [ "$ARM" != belady ] && [ "$ARM" != ca ] && [ "$ARM" != cab ] && [ "$ARM" != strata ] && [ "$ARM" != stratat ] && [ "$ARM" != stratak ]; then
    if [ "$KVPILOT_ONLINE_PREDICT" = 1 ]; then
        export KVPILOT_TOOL_RESP_DISTRIBUTION_PATH=$ROOT/paper-figure/algorithm/resp_length_dist_$RESP.json
        export KVPILOT_TIME_COEFFS_PATH=${KVPILOT_TIME_COEFFS_PATH:-$ROOT/paper-figure/Figure3-request-safe/$COEFFS_DEFAULT}
    else
        export KVPILOT_OFFLINE_TABLE=${AB_TABLE:-${TABLE_DIR:-$HERE}/${TABLE:-signal_$(basename "$INPUT" .jsonl)$TABLE_SUFFIX.json}}
        [ -f "$KVPILOT_OFFLINE_TABLE" ] || { echo "missing $KVPILOT_OFFLINE_TABLE"; exit 1; }
    fi
fi

NAME=pab-$DS-$ARM-$TAG
L=$SD/dynamo-log/${NAME}-logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }

cd $SD
bash dynamo_script.sh cleanforce >/dev/null 2>&1 || true
for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)" -le 100 ] && break
    sleep 5
done
say "setup $NAME arm=$ARM ds=$DS hbm_blocks=${HBM_BLOCKS:-default} dram=${DRAM_GIB}GiB/rank max_out=${MAX_OUT:-0} ssd_read_gibps=${KVPILOT_SSD_READ_GIBPS:-off} coeffs=${KVPILOT_TIME_COEFFS_PATH:-default}"
# Worker ports (e.g. 51400) sit inside the ephemeral range, so a setup can
# lose a bind race to an unrelated outgoing connection; retry on a clean slate.
ok=0
for attempt in 1 2 3; do
    if bash dynamo_script.sh setup $NAME > /tmp/$NAME-setup.out 2>&1; then ok=1; break; fi
    say "setup attempt $attempt failed: $(grep -ho 'EADDRINUSE[^,]*\|RuntimeError: [^\n]*' $L/prefill-0.log 2>/dev/null | head -1)"
    bash dynamo_script.sh cleanforce >/dev/null 2>&1 || true
    sleep 20
done
[ "$ok" = 1 ] || { say "SETUP FAILED"; tail -30 /tmp/$NAME-setup.out; exit 1; }
n=$(grep -c "KVPilot placement=" $L/prefill-0.log || true)
say "repo-code check: $n"
[ "$n" -gt 0 ] || { say "ABORT: stock vLLM"; bash dynamo_script.sh cleanforce; exit 1; }
say "prefill: $(grep -ho 'KVPilot placement=[a-z-]*\|KVPilot CachedAttention end states held by trace: [^ ]*\|KVPilot strata R=[^ ]*\|KVPilot placement off[^,]*\|KVPilot heap: [A-Za-z+]*\|shortfall=[a-z]*\|layout=[a-z]* blocking=[01]\|prealloc=[0-9]* blocks' $L/prefill-0.log | sort | uniq -c | tr '\n' ' ')"
say "master: $(grep -ho 'KVPilot placement=[a-z-]*' $L/mooncake_master.log | head -1)"
say "$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' $L/prefill-0.log)"
{
    echo "arm=$ARM ds=$DS tag=$TAG hbm_blocks=${HBM_BLOCKS:-default} dram_gib=$DRAM_GIB max_out=${MAX_OUT:-0}"
    echo "trace=$INPUT"
    env | grep -E '^(KVPILOT|MOONCAKE|LMCACHE|PREFILL|GPU_MEM|NUM_)' | sort
} > $L/run.out
# -p 1 released at the first token → one prefill at a time, no P queue;
# TTFT ≈ prefill + fixed P→D. A session's next round waits for the previous one.
python3 $ROOT/vllm-dev/benchmarks/multi_turn/mooncake_trace_replay.py \
    -i $INPUT -m $MODEL -u http://localhost:8000 -p ${AB_CLIENTS:-1} --release-at-first-token \
    --vocab-size "$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); print(c.get("text_config", c)["vocab_size"])' "$MODEL")" --forced-output \
    ${MAX_OUT:+--max-output-tokens $MAX_OUT} \
    > $L/benchmark.log 2>&1 || say "replay exited non-zero"
say "replay done ($(grep -c '^\[ok \]' $L/benchmark.log) ok, $(grep -c '^\[ERR\]' $L/benchmark.log) err)"
say "placement applied: $(grep -c 'KVPilot placement applied' $L/prefill-0.log || true)  kvp-evict: $(grep -c 'KVPILOT-EVICT' $L/mooncake_master.log || true)  writebacks: $(grep -c 'KVPilot writeback req=.* values=' $L/prefill-0.log || true)  excl jobs: $(grep -c 'KVPilot exclusive job=' $L/prefill-0.log || true)"
say "mooncake: $(tail -1 $L/mooncake_master.log | grep -o 'Mem Storage: [^|]*') $(tail -1 $L/mooncake_master.log | grep -o 'Eviction: [^,]*')"
say "ssd used: $(du -sh $KVPILOT_SSD_OFFLOAD_PATH | cut -f1)"
bash dynamo_script.sh cleanforce >/dev/null 2>&1 || true
say "done $NAME"
