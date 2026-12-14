# Eval-EXP3（历史实验）

旧目录：`paper-figure/Eval-EXP3/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 实验三：exclusive 存储的收益（SWE ×2，Qwen3-30B，RPM 180）

- `blocks-held-snapshot.pdf`：稳态的某一行（两组的 HBM、DRAM 都 ≥ 96% 满），上：HBM + DRAM 里不同的块（只在 HBM /
  两层都有 = inclusive 的副本 / 只在 DRAM）；下：DRAM 里的块按它的 session 需要哪层分，虚线是需要 DRAM 的块总数。
- `blocks-held-over-time.pdf`：预热后每个快照的不同块数，虚线是 HBM + DRAM 容量，点线是上图选的那一行。
- `incl-vs-excl.pdf`：inclusive-penalty-reqwise 对 exclusive-penalty-reqwise-unblocking：平均 TTFT、prompt token
  从哪层命中、本轮判为 DRAM 层的请求的 prefix 从哪层读。
- `incl-vs-excl-x1.pdf`：同上，不扩充的 SWE trace（真机，见配置最后一条），另加 KVPilot 完整版
  （exclusive-penalty-blockwise-unblocking）一根柱子。
- `alloc-strategies.pdf`：同一个 exclusive 放置，HBM 分配缺块时重算 / 等待 / 流水换入换出：平均 TTFT（prefill、
  等 HBM、排队）和总命中率。

另有两张模拟（不是实测），由 `simulate_alloc.py` 画：blockwise 放置、`-p 1`（decode 用 trace 原长度）下三种分配做法的
预测，`sim/alloc-strategies-q38-x1-blockwise-p1.pdf` 是 Qwen3.8 + EXP1-new 的 SWE trace，`sim/alloc-strategies-q30-x2-blockwise-p1.pdf`
是 Qwen3-30B + 本目录的 SWE ×2。脚本先用能对上的真机组校准模拟器（打印模拟 / 实测），再出预测。

## 配置

- 2026-11-26/27，Taiji-GPU-2（8 × H20），1P1D，P `--max-num-seqs 1`；dynamo + LMCache + Mooncake（DRAM + SSD）。
- HEAD `1dc6136`；相对 HEAD 和本实验相关的改动：`vllm-dev/vllm/v1/core/`（`kvpilot_placement.py`、`kvpilot_exclusive.py`、
  `kvpilot_inclusive.py`、`kv_cache_manager.py`、`sched/scheduler.py`、新文件 `kvpilot_snapshot.py`）、
  `vllm-dev/.../kv_connector/v1/lmcache_connector.py`、`lmcache-dev/lmcache/`（`v1/kvpilot_placement.py`、
  `v1/lookup_client/lmcache_lookup_client.py`、`integration/vllm/vllm_v1_adapter.py`、`v1/storage_backend/remote_backend.py`、
  `connector/instrumented_connector.py`、`connector/mooncakestore_connector.py`）、`dynamo-dev/.../pd_connector.py`、
  `utils/placement_ab/run_ab.sh`、`vllm-dev/tests/v1/core/test_kvpilot_exclusive.py`，以及 EXP1-Final 已列的改动。
- Qwen3-30B-A3B-Instruct-2507 TP 2；默认容量：HBM 2361 块（512 token），DRAM 每 rank 100 GiB、水位 0.9（3840 块）。
- 时间模型 `coeffs_q30_t1.json`（= `../Eval-EXP1-new/coeffs_q30_t1.json`，阈值 1%），判据离线表
  `signal_exp3_swe_x2.json`（`utils/placement_ab/make_model_table.py`）。
- Trace（`make_trace.py 2`）：`../Eval-EXP1-new/exp1new_swe.jsonl` 每个 session 复制 2 份，副本的 hash id 全部
  + 1e8（各自的 prompt，连 system prompt 也不共享），每行连着发两份：3000 条、248 个 session、16,496 个不同的块，
  同一 session 两轮之间的请求数翻倍。到达同 EXP1：预热 404 条（每类 session 第一次复用之前）按模拟里 LRU 一次一条的
  发出时刻（506 s），之后 RPM 180 泊松（seed 0）。K = 1 时和 `../Eval-EXP1-new/rpm/q30/180/` 逐行相同。
  回放 `-p 0`，decode 截到 16 token。
- 四组（`run_ab.sh` 的 arm，只差下面的开关）：
  - `incp`：`KVPILOT_PLACEMENT=inclusive-penalty-reqwise`
  - `exclu`（流水）：`exclusive-penalty-reqwise-unblocking`
  - `exclw`（等待）：同上 + `KVPILOT_EXCL_SHORTFALL=wait`
  - `exclr`（重算）：同上 + `KVPILOT_EXCL_SHORTFALL=drop`
  三种分配做法的区别见 `docs/kv-placement.md`「缺块时的三种做法」。
- 所有组 `KVPILOT_SNAPSHOT_EVERY=100`（`docs/observability.md`「HBM / DRAM 快照」）。
- 不扩充（`raw/x1/`）：`../Eval-EXP1-new/raw-pool/swe/q30/1/180/{incp,exclu,exclb}` 原样拷来（`exclb` =
  `KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking`，`run.out` 和 `exclu` 只差这一行），2026-11-26 在同一台机器上跑的
  pool 消融 1× 那一档。trace 是 `../Eval-EXP1-new/rpm/q30/180/exp1new_swe.jsonl`（1500 条，= `make_trace.py 1` 的输出），
  判据表 `signal_exp1new_swe.json`（和 `make_trace.py 1` 的表 `own_tier` 逐行相同）；容量、水位、时间模型、RPM、decode
  截断和上面相同（两边 `run.out` 只差 trace、判据表和时间模型的路径（系数文件内容相同）、快照开关，以及 pool 消融
  显式设了 `MOONCAKE_EVICTION_HIGH_WATERMARK=0.9000`，默认也是 0.9）。代码是 EXP3 改动之前的，没有快照，
  exclusive 的缺块处理就是现在的默认 `lend`。

## 复现

```bash
python3 make_trace.py 2                       # trace、带时间戳的 rpm/180/ 副本、判据表
python3 simulate.py                           # 模拟四组（选 K 时看了 1/2/3，先 make_trace.py 1 / 3）
# GPU 上（同步代码后），日志归档到 raw/x2/180/<arm>/
setsid nohup bash run_exp3.sh 2 180 exclr exclw exclu incp > /root/exp3.log 2>&1 < /dev/null &
REP=r2 setsid nohup bash run_exp3.sh 2 180 incp exclu > /root/exp3-r2.log 2>&1 < /dev/null &
# 本地
ssh Taiji-GPU-2 'cd /root/kvpilot/paper-figure/Eval-EXP3 && tar czf - raw/x2/180' | tar xzf -
cp rpm/180/exp3_swe_x2.jsonl signal_exp3_swe_x2.json raw/x2/
mkdir -p raw/x1/180 && cp -R ../Eval-EXP1-new/raw-pool/swe/q30/1/180/{incp,exclu,exclb} raw/x1/180/
cp ../Eval-EXP1-new/rpm/q30/180/exp1new_swe.jsonl ../Eval-EXP1-new/signal_exp1new_swe.json raw/x1/
python3 plot.py
```

## 口径

- 只算预热之后的行（第 404 行起，2596 条；不扩充的第 202 行起，1298 条），各组按 trace 行号对齐；配对差 ± 95% 区间按 50 条一批的批均值算。
- TTFT = P 日志 `KVPilot prefill ... done=` − `benchmark.log` 的 `sent=`，含排队。prefill = `e2e`；等 HBM = `blocked=`
  （第一次分配失败到准入）；排队及其他 = TTFT − prefill − 等 HBM。
- 命中：`hit`（HBM）、`dram` 里 `KVPilot prelookup retrieve ... ssd_tokens=`（各 TP rank 取大，按层的比例计）的部分算 SSD，
  其余 DRAM；除以 prompt token 总数。总命中率 = 三者之和，其余是重算的。
- 需要 DRAM 的请求：判据表里 `own_tier == "DRAM"` 的行（上一轮的判据给这一轮定的层，1342 条；不扩充的 671 条）；只看它们的 prefix 从哪层读。
- 快照（`KVPilot snapshot`）：`hbm` = HBM 里缓存着的被跟踪过的块；`dram` = 最后一层在 Mooncake 有完整内存副本的 chunk；
  `both` = 两者都有；不同的块 = `hbm + dram − both`。需要的层 = `dram_need`（`HBM` 含 `pending`），需要 DRAM 的总数 =
  `all_need["DRAM"]`。选的行：预热后的中间一半（第 1053–2351 行）里两组 HBM、DRAM 填充率的最小值最大的一行。
- 快照图和时间序列用重复的一次（`incp-r2`、`exclu-r2`），其余图用第一次；两次的 TTFT 也都打印。

## 注意

- 第一次的四组快照查的是第 0 层：inclusive 的 SSD 命中写回 DRAM 时，第一层的读常常早于副本分配（这组写回 682 万个值，
  撤销 10.9 万个），这些 chunk 第 0 层不在 DRAM、其余层在，于是 inclusive 的 `dram`、`both` 少数了（DRAM 只有
  1500–3500 块，而 master 的 `mem_objects` 一直约 3837 块）。改成查最后一层后重跑了 `incp`、`exclu`（`-r2`），DRAM 和
  master 对上（3500–3880 块）。第一次的快照不用。exclusive 不写回，两次的快照基本一样。
- 重算组过载：prefill 被重算拉到 442 ms，P 排队发散；回放按行序发、同一 session 等上一轮结束，所以实际只发到
  131/min（其余三组 178/min），平均 TTFT 是被这样限流之后的。
- 快照查询时 scheduler 停着，每次 100–170 ms，每 100 行一次，四组相同。
- 结尾约 300 行 session 陆续结束，exclusive 的 HBM 不再满（时间序列最右边下降）。
