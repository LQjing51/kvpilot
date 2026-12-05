# Unblocking exclusive storage 的收益

- `capacity.pdf`：(a) 稳态某一行 inclusive 和 KVPilot 的 HBM + DRAM 各容纳多少个不同的块（inclusive 的副本 = 两层都有的块），(b) 平均 TTFT，(c) prompt token 的来源（HBM / DRAM / SSD）
- `perreq-ttft-breakdown.pdf`：逐请求造的场景（HBM 只剩 suffix 的空间），理想 / Wait / KVPilot 的 TTFT 拆成计算、exposed load、exposed store

## 配置

- 2026-11-30，Taiji-GPU-2，HEAD `1dc6136` 之上未提交的改动：`vllm-dev/vllm/v1/core/{kvpilot_exclusive,kvpilot_placement,kvpilot_blockwise,kv_cache_manager,kvpilot_snapshot}.py`、`vllm-dev/vllm/v1/core/sched/scheduler.py`、`lmcache-dev/lmcache/v1/kvpilot_exclusive.py`、`lmcache-dev/lmcache/integration/vllm/vllm_v1_adapter.py`、`vllm-dev/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`、`dynamo-dev/.../pd_connector.py`、`utils/placement_ab/run_ab.sh`
- Qwen3-30B-A3B TP2，1P1D
- capacity：Eval-EXP1-new 的 SWE trace（`Eval-EXP1-new/rpm/q30/180/exp1new_swe.jsonl`，不扩充），RPM 180，HBM 2361 块，DRAM 100 GiB/rank，阈值 1%（`Eval-EXP1-new/coeffs_q30_t1.json`），decode 截到 16 token，每 100 行一次快照（`KVPILOT_SNAPSHOT_EVERY=100`）
  - `raw/capacity/incp`：`inclusive-penalty-reqwise`
  - `raw/capacity/exclb`：KVPilot（`exclusive-penalty-blockwise-unblocking`），不开副本预申请，配置同 EXP1
- perreq：Eval-EXP3-perreq 的 trace（prefix 4K–64K × suffix 64 / 256 / 1K，各 3 次；HBM 600 块，填充请求把 HBM 填到只剩 suffix 的空间），一次一个请求，decode 2 token
  - `ideal`：没有填充请求（`perreq_ideal.jsonl`），HBM 够
  - `wait`：`exclusive-penalty-reqwise-unblocking` + `KVPILOT_EXCL_SHORTFALL=wait`，留预留，不够就等写回
  - `kvpilot`：`exclusive-penalty-reqwise-unblocking`，预留 + 借块（pipeline），预申请 128 块副本
  - `ideal`、`wait` 是 Eval-EXP3-perreq 的 `raw/ideal`、`raw/wait`（2026-11-29）

## 复现

```bash
# GPU 上
setsid nohup bash run_capacity.sh incp exclb > /root/exu-cap.log 2>&1 < /dev/null &
cd ../Eval-EXP3-perreq && bash run.sh prealloc2:exclu:perreq:KVPILOT_EXCL_PREALLOC_BLOCKS=128
# 本地：raw/perreq/kvpilot = Eval-EXP3-perreq/raw/prealloc2
python3 plot.py
# 只重画逐请求分解图
python3 plot.py --perreq-only
```

## 口径

- TTFT = `KVPilot prefill ... done=` − replay 的 `sent=`；capacity 只算预热之后（行号 ≥ 202）两臂共有的行
- 快照：`KVPilot snapshot`，HBM = 块池里缓存的块，DRAM = Mooncake 里该块最后一层有完整副本；选中间一半行里较空的那一层最满的那一行
- 命中：HBM = `hit=`，DRAM / SSD = `dram=` 按 `prelookup retrieve ... ssd_tokens=` 拆；「需要 DRAM」= 判据表 `own_tier` 为 DRAM 的行
- perreq 每格取 3 次的中位数；计算 = e2e − `gpu_stall`；exposed load：ideal / wait 是自己的 `gpu_stall`，KVPilot 取 ideal 同一格的；exposed store：wait 是 `blocked=`，KVPilot 是比 ideal 多出来的 stall（forward 线程上借块的准备 + 写出拷贝拖慢的 load）；frontend 和 lookup（TTFT − e2e − blocked）只打印不画
- perreq 绘图时，同一 prefix/suffix 配置下三组 Compute 段均使用 Ideal 的计算时间；exposed load/store、坐标范围和样式不变。柱高是对齐计算基准后的值，不是原始实测 TTFT。脚本分别打印原始统计与对齐后的柱值，原始日志不改。
