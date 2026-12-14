# Eval-EXP1-batch（历史实验）

旧目录：`paper-figure/Eval-EXP1-batch/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 放开 batch 的两个臂：Strata 与 KVPilot

Eval-EXP1-Final 的 18 个点上，再跑两个把 `--max-num-seqs` 放开到 32 的臂：

- **Strata**（`strata`）：论文 baseline，LRU 放置 + Algorithm 1 组 batch + 排队时的存储预取。
- **KVPilot + batch**（`exclbb`）：和 Eval-EXP1-Final 里的 KVPilot（`exclb`）同一策略
  （`exclusive-penalty-blockwise-unblocking`），只是不再一次一个请求。

Strata 的 Algorithm 1 本身就是组 batch，所以本目录的 **KVPilot 一律指开 batch 的那次运行**
（`exclbb`），图上就写 KVPilot，不画 batch=1 的 `exclb`（那是 Eval-EXP1-Final 的主结果）。
和 Eval-EXP1-Final 的三个 batch=1 baseline（LRU、CachedAttention、Belady）画在一起，五个臂；
trace 和判据表完全相同。`table.py` 仍把 `exclb` 列出来，方便看成批本身的影响。

- `ttft-mean-p90-vs-rpm.pdf`：通栏，2 行 × 6 列，第一行平均 TTFT、第二行 P90 TTFT；按模型分组，
  每个模型两列（SWE、TraceLab），模型名写在它两列的下方。横轴 RPM，每个 RPM 五根柱子。
- `exposed-load-swe-q30-rpm60.pdf`：单栏小图（1.6 × 1.5 in），SWE / Qwen3-30B / RPM 60 一个点，
  一根柱一个策略，纵轴是每条请求的 exposed load 毫秒数，线性轴。
- `cache-hit-swe-q30-rpm60.pdf`：同一个点的单栏小图（1.7 × 1.7 in），prompt token 中命中
  HBM / DRAM / SSD 的比例。

后两张裁到内容边界（策略名斜着写，出界多少跟着字体走，固定边距不合适），所以宽度不是整数。

```bash
python3 plot.py                                   # 三张图，并打印图上每一个数字
python3 table.py                                  # 18 个点 × 6 个臂的 TTFT 均值 / P90
python3 exposed_load.py raw/swe/q30/300/exclbb/prefill-0.log.gz   # 单个运行的 exposed load 与命中
```

## 配置

- 2026-12-03 至 12-04，两台 8 × H20（约 2.2 TB 内存）：Taiji-GPU、Taiji-GPU-2。1P1D，dynamo + LMCache +
  Mooncake（DRAM + SSD）。模型、KV 容量、时间模型、判据表、trace、回放方式、每个点的 RPM 全部沿用
  [Eval-EXP1-Final](../Eval-EXP1-Final/README.md)，只改 `--max-num-seqs`。
- 一个点的两个臂不一定在同一台机器上跑（两台同型号；同机 LRU 与旧机器差 4%，prefill 只差 0.7 ms，见
  `docs/kv-placement.md`「strata」）。
- HEAD `1dc6136`；相对 HEAD 改动的文件见 `git status`，和本实验直接相关的是：
  `vllm-dev/vllm/v1/core/kvpilot_strata.py`（新）、`vllm-dev/vllm/v1/core/sched/scheduler.py`、
  `vllm-dev/vllm/v1/core/kv_cache_manager.py`、`lmcache-dev/lmcache/v1/cache_engine.py`、
  `lmcache-dev/lmcache/integration/vllm/vllm_v1_adapter.py`、`utils/placement_ab/run_ab.sh`。
- 臂的开关见 `docs/kv-placement.md`：「strata」一节（`KVPILOT_STRATA`、`KVPILOT_STRATA_R=30`、
  `STRATA_MAX_SEQS`）和 exclusive 一节（`exclbb` = `exclb` + `BATCH_MAX_SEQS`，默认都是 32）。

## 复现

```bash
# GPU 上，一次一个点，日志归档到 Eval-EXP1-new/raw-rpm/<trace>/<model>/<rpm>/<arm>/
cd /root/kvpilot/paper-figure/Eval-EXP1-new
setsid nohup bash run_rpm.sh swe q30 60,180,300 exclbb > /root/exp1new-exclbb.log 2>&1 < /dev/null &
# 本地：拉回 raw/<trace>/<model>/<rpm>/<arm>/，然后
python3 plot.py    # 约 50 s，六个臂 × 18 个点的日志
```

## 口径

- **batch=1 的三个 baseline 直接读 `../Eval-EXP1-Final/raw/`**，没有拷进本目录（500 MB）。那边是冻结的论文图
  目录，和本目录一起改才会变。
- **TTFT**：P 的 `KVPilot prefill ... done=` 减客户端发出时刻（排队算在内），跳过预热段（SWE 前 202 行、
  TraceLab 前 96 行），五个臂按 trace 行取共同行后再统计。
- **exposed load**：`gpu_stall`，每条请求的均值。同一步合并加载的请求各自都记了整步的 `gpu_stall`，
  按请求求和会重复计，所以按 LMCache 的 `KVPilot load req=A+B+C` 行分组、每步只数一次（`plot.py` 的
  `exposed()`，`exposed_load.py` 对单个日志做同样的事）。对一次一条的臂没有副作用。去重后只有**总量**
  准确：几个请求确实在同时等同一批数据，摊回单个请求没有意义，图上的「每条请求」是总量除以请求数。
- **命中**：`prompt` / `hit`（HBM）/ `dram`（加载），其中 SSD 部分来自每个请求自己的
  `prelookup retrieve ... ssd_tokens=`（取各 TP rank 的最大值），DRAM = 加载 − SSD。按请求记，成批不影响。
  和 Eval-EXP1-Final 的 cache-hit 图不同，这里五个臂**全是实测**，LRU 不用模拟值，所以 LRU 那根
  （SWE / Qwen3-30B / RPM 60：HBM 22.0 / DRAM 0.0 / SSD 73.5%）和那张图上的不一样。

## 结果

`table.py` 的输出（TTFT 均值 / P90，毫秒）。KVPilot + batch 在 18 个点里 17 个最低：

| 子图 | RPM | LRU | CA | Belady | KVPilot | Strata | KVPilot+b |
|---|---|---|---|---|---|---|---|
| SWE Qwen3-30B | 60 | 241/622 | 234/613 | 215/617 | 179/575 | 236/618 | **180/577** |
| | 180 | 400/813 | 359/732 | 339/766 | 258/659 | 366/768 | **249/663** |
| | 300 | 2408/4173 | 832/1537 | 817/1643 | 430/801 | 652/1150 | **373/771** |
| SWE Qwen3.6-FP8 | 100 | 128/284 | 131/285 | 124/275 | 121/266 | 127/281 | **120/263** |
| | 300 | 184/361 | 180/359 | 175/346 | 168/337 | 170/341 | **157/314** |
| | 500 | 454/859 | 388/718 | 383/730 | 349/643 | 253/456 | **221/410** |
| SWE Qwen3.8 | 60 | 206/404 | 206/406 | 194/381 | **185/374** | 214/418 | 204/393 |
| | 180 | 294/560 | 286/520 | 264/505 | **248/469** | 291/578 | 285/554 |
| | 300 | 844/1676 | 564/1048 | 591/1264 | 467/894 | **439/831** | 515/961 |
| TraceLab Qwen3-30B | 40 | 722/1581 | 702/1562 | 652/1516 | 596/1491 | 716/1572 | **587/1384** |
| | 70 | 1046/2668 | 976/2470 | 919/2420 | 835/2255 | 998/2530 | **808/2175** |
| | 100 | 1993/4738 | 1533/3751 | 1427/3506 | 1217/3206 | 1457/3640 | **1111/2946** |
| TraceLab Qwen3.6-FP8 | 60 | 258/517 | 257/509 | 250/503 | 240/492 | 254/506 | **237/478** |
| | 150 | 406/1049 | 399/1005 | 389/1018 | 371/954 | 385/959 | **353/873** |
| | 240 | 1024/2613 | 862/2114 | 838/2079 | 709/1796 | 625/1572 | **561/1455** |
| TraceLab Qwen3.8 | 40 | 513/863 | 495/859 | 462/824 | **439/778** | 505/911 | 467/848 |
| | 80 | 753/2245 | 717/2150 | 686/2096 | **646/2041** | 732/2100 | 687/2160 |
| | 120 | 1331/3672 | 1160/3311 | 1125/3252 | 1036/3129 | 1257/3608 | **1030/3131** |

- **Strata 在 18 个点里 16 个比 KVPilot（batch=1）差**，在 Qwen3-30B 上和 CachedAttention、Belady 一个量级：
  成批缩短排队，但 LRU 放置下 60%+ 的 prompt token 要从 SSD 读，几个请求的 SSD 加载叠在同一步里，
  每个请求的 prefill 被拉长。例外是两个点（SWE Qwen3.6 RPM 500、TraceLab Qwen3.6 RPM 240），那里排队
  占 TTFT 的大头而混合模型每步固定开销大，成批摊薄的收益盖过了放置的劣势——KVPilot + batch 在这两点
  又把它反超（253 → 221、625 → 561）。
- **成批对 KVPilot 的收益随每步固定开销走**：Qwen3-30B 和 Qwen3.6（TP 2）上 −8%～−21%，Qwen3.8（TP 4）上
  −1%～+10%，三个点里两个反而变慢。
- **SWE Qwen3.8 RPM 300 是唯一 Strata 最低的点**（439，KVPilot batch=1 467，KVPilot + batch 515）。拆开看
  （行 ≥202 的均值）：

  | | TTFT | prefill | 排队 | 等 HBM | exposed load（去重） |
  |---|---|---|---|---|---|
  | KVPilot（batch=1） | 509 | 152 | 357 | 0.0 ms | 3.75 s |
  | KVPilot + batch | 565 | 312 | 253 | 13.6 ms（60 条） | 4.47 s |
  | Strata | 489 | 321 | 167 | 0.0 ms | 13.78 s |

  成批把每个请求的 prefill 从 152 拉到 312 ms，排队只省回 104 ms，净亏。Strata 排队更短（167 ms）是因为
  它不做 exclusive 的准入：KVPilot + batch 有 60 条请求在等 HBM。Strata 的 exposed load 是 KVPilot 的
  3.7 倍，但在这个点上没有转化成 TTFT 优势以外的代价。

## 期间修掉的三个 bug

都只在成批时触发，`docs/kv-placement.md` 里有对应的说明。

1. **混合模型最后一个块边界被切开**（Strata SWE Qwen3.6 RPM 300 崩溃）：成批时一步的 token 预算是共享的，
   最后一个块边界之后的尾巴可能跨两步算完，`kvpilot_take_end_state` 就拿不到边界上的状态。
   `_mamba_block_aligned_split` 改成：已进入尾巴而这一步装不下整个尾巴时给 0，下一步再算。
2. **判据早到被丢弃**（KVPilot + batch，SWE Qwen3-30B RPM 300 丢 5 次）：成批后 P 的一步更长，D 端判据
   可能先于释放到达，找不到 head 就被丢掉，那条请求的整块 prompt 一直钉在 HBM（最多 239 块，HBM 的 10%）。
   现在先暂存、释放后再应用。按「已钉住多少块」分窗口比较，TTFT 没有变差，所以修复前的点没有重跑。
3. **加载计划过期**（KVPilot + batch，三个 Qwen3.8 点崩溃）：exclusive 下查询时在 HBM 的块在计划里地址记 0
   （下层没有副本）；等到真正调度时这个块被借给别的请求、写回了 DRAM，vLLM 的前缀命中缩短，加载范围
   往前覆盖到它，于是把空指针交给 `cudaMemcpyBatchAsync`，worker 崩溃。现在前缀缩短就重做查询，
   并在加载前检查计划里每个块都有来源。
