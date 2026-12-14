# Eval-EXP1-Final（历史实验）

旧目录：`paper-figure/Eval-EXP1-Final/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 不同请求速率下的 TTFT：LRU / CachedAttention / Belady / KVPilot

- `ttft-mean-p90-vs-rpm.pdf`：通栏一张，2 行 × 6 列，第一行平均 TTFT、第二行 P90 TTFT；按模型分组（Qwen3-30B、
  Qwen3.6-35B、Qwen3.8-Flash-125B），每个模型两列（SWE、TraceLab），模型名写在它两列的下方。横轴 RPM，每个 RPM
  四根柱子。
- `exposed-load-vs-rpm.pdf`：同样的通栏 6 列，一行，纵轴是 exposed load 占 prefill 时间的比例。
- SWE、RPM 300（三个模型都跑了这一档）：
  - `ttft-cdf-swe-rpm300.pdf`：每个模型一个子图，四个策略的 TTFT CDF。
  - `cache-hit-swe-rpm300.pdf`：每个模型四根柱子（四个策略），prompt token 中命中 HBM / DRAM / SSD 的比例，策略名斜着写。
    LRU 那根是模拟值（加了 warm-DRAM 会话的 trace，见口径），另外三根是实测。CachedAttention 的 DRAM 命中来自排队时的
    预取，模拟器对它偏乐观，所以用实测；它的 HBM 命中（20–22%）是实测 trace 上 LRU 的值，比 LRU 那根的模拟值
    （16–19%）高，因为两者 trace 不同。
  - `load-vs-compute-per-request-swe-rpm300-qwen3-30b.pdf`：Qwen3-30B 上每个策略一个子图。纵轴是每条请求的加载时间
    是计算时间的几倍（Load / compute），请求按它从小到大排开，横轴是请求的百分位。曲线和 1× 线之间填色：1× 以上（红）
    是加载比计算长、GPU 要等加载；1× 以下（蓝）是加载被计算盖住；0× 是没有加载（前缀全命中 HBM）。超过 4× 的
    画在顶上；三类请求的占比 `plot.py` 打印，图上不标。
  - `exposed-load-per-request-swe-rpm300-qwen3-30b-{linear,piecewise,power}.pdf`：Qwen3-30B，一个子图，纵轴是每条请求的
    exposed load，每个策略的请求各自按它从小到大排开，横轴是请求的百分位；四个策略叠在一起，KVPilot 画在最前。exposed
    load 为 0 的请求（没有加载）画在底边上。三张只差坐标轴：`linear` 线性；`piecewise` 分段线性，横轴 0–50% 占 30% 宽度、纵轴 0–40 ms 占一半
    高度；`power` 横轴取平方、纵轴取平方根。每个策略的 exposed load 总和、相对 LRU 的变化和分位 `plot.py` 打印。
  - `exposed-load-per-request-swe-rpm300-qwen3-30b-panels.pdf`：同上，线性坐标轴，每个策略一个子图（同 load / compute
    那张的排法），曲线下方填红，四个子图共用纵轴，画到四者的最大值。

## 配置

- 2026-11-25 至 11-26，1P1D，P `--max-num-seqs 1`；dynamo + LMCache + Mooncake（DRAM + SSD）。两台同配置的机器
  （8 × H20、约 2.2 TB 内存），一个子图的 LRU、Belady、KVPilot 在同一台上跑：Taiji-GPU 跑 SWE 三个子图和 TraceLab Qwen3-30B，
  Taiji-GPU-2 跑 TraceLab Qwen3.6-FP8、Qwen3.8。CachedAttention 的 18 个点 2026-12-03 至 12-04 在新分配的 Taiji-GPU
  上跑（旧 Taiji-GPU 已释放，同型号），每个子图里它和另外三个不在同一台机器上。
- HEAD `1dc6136`；相对 HEAD：`vllm-dev/vllm/v1/core/kv_cache_manager.py`（unblocking 的预留加上状态组数，见注意）、
  `vllm-dev/vllm/v1/core/kvpilot_exclusive.py`（注释）、`utils/placement_ab/run_ab.sh`（`AB_CLIENTS`）、
  `datasets/block-priority-trace/sim_placement.py`（模拟器按到达时间发）、`datasets/synthetic-trace/make_synth.py`、
  `datasets/synthetic-trace/make_real_mix.py`（新）、`paper-figure/Eval-EXP1-new/`（新）。
- 模型：Qwen3-30B-A3B-Instruct-2507 TP 2；Qwen3.6-35B-A3B-FP8 TP 2；Qwen3.8-Flash-Next-FP8 TP 4。都开专家并行，
  KV 用模型原 dtype。KV 容量（按 token 对齐到 Qwen3-30B）、时间模型、判据表、trace 的构造见 `../Eval-EXP1-new/README.md`。
- 策略（`run_ab.sh` 的 arm）：
  - LRU（`lru`）：`KVPILOT_PLACEMENT` 不设。混合模型上 LRU 也按 trace 保留会话的线性注意力状态（`KVPILOT_BELADY_TRACE`），
    和另外两个一样，三者只差 KV 的放置。
  - Belady（`belady`）：`KVPILOT_PLACEMENT=belady`。
  - KVPilot（`exclb`）：`KVPILOT_PLACEMENT=exclusive-penalty-blockwise-unblocking`，阈值 1%
    （`../Eval-EXP1-new/coeffs_<model>_t1.json`）；判据用离线表（`KVPILOT_OFFLINE_TABLE`，oracle），
    下一轮后缀按 trace 原始输出长度算。
  - CachedAttention（`ca`）：`KVPILOT_PLACEMENT=cachedattention`，预取窗口
    `KVPILOT_CA_PREFETCH_GIB` 取每 rank 水位以下全部 DRAM（`run_ab.sh` 默认：Qwen3-30B 90、Qwen3.6 18.9、
    Qwen3.8 24.3 GiB）。机制见 `docs/kv-placement.md`「cachedattention」。`plot.py` 在一个子图三档 RPM 都有 `ca`
    时才画它（SWE RPM 300 的几张图要三个模型都有）。
- Trace：`../Eval-EXP1-new/exp1new_{swe,tracelab}.jsonl`（各 1500 条），每个 RPM 一份带时间戳的副本
  `../Eval-EXP1-new/rpm/<model>/<rpm>/exp1new_<trace>.jsonl`（`simulate_rpm.py` 写）：预热段按模拟里 LRU
  一次一条时的发出时刻，之后按 RPM 泊松到达（seed 0）；四个策略用同一份。
- 回放：`mooncake_trace_replay.py -p 0`（不限在途数），按行序发，同一会话等上一轮结束再发。
  decode 输出截到 16 token（`MAX_OUT=16`，`--forced-output`）。
- RPM：每个子图按模拟里 LRU 的排队程度取三档，最低档基本不排队、最高档排队严重，等间隔，整条 trace 都回放：

  | 子图 | RPM | LRU 排队占 TTFT（模拟） | LRU 利用率（模拟） |
  |---|---|---|---|
  | SWE Qwen3-30B | 60 / 180 / 300 | 16 / 44 / 75% | 0.17 / 0.51 / 0.86 |
  | SWE Qwen3.6-FP8 | 100 / 300 / 500 | 13 / 38 / 71% | 0.17 / 0.50 / 0.84 |
  | SWE Qwen3.8 | 60 / 180 / 300 | 12 / 38 / 75% | 0.17 / 0.52 / 0.87 |
  | TraceLab Qwen3-30B | 40 / 70 / 100 | 35 / 54 / 72% | 0.29 / 0.50 / 0.71 |
  | TraceLab Qwen3.6-FP8 | 60 / 150 / 240 | 21 / 49 / 76% | 0.19 / 0.47 / 0.75 |
  | TraceLab Qwen3.8 | 40 / 80 / 120 | 33 / 55 / 75% | 0.22 / 0.44 / 0.66 |

## 复现

```bash
cd paper-figure/Eval-EXP1-new
python3 simulate_rpm.py swe q36f8 100,300,500     # 写 rpm/ 下的 trace 副本，打印模拟；其余子图同理
# GPU 上（同步代码后），每个子图一条，日志归档到 Eval-EXP1-new/raw-rpm/<trace>/<model>/<rpm>/<arm>/
setsid nohup bash run_rpm.sh swe q36f8 100,300,500 > /root/exp1new-rpm.log 2>&1 < /dev/null &
# 本地：拉回 raw-rpm/，把图里的 RPM 拷进本目录 raw/<trace>/<model>/<rpm>/<arm>/
# cache-hit 图里 LRU 的模拟值（三个模型，几秒）
cd ../Eval-EXP1-dram && python3 hits_rpm.py swe 300 ../Eval-EXP1-Final/raw/sim-lru-hits-exp1dram-swe-rpm300.json
cd ../Eval-EXP1-Final && python3 plot.py
# CachedAttention：GPU 上每个子图补一个臂（同一份 rpm/ 下的 trace），再拷进 raw/<trace>/<model>/<rpm>/ca/
setsid nohup bash run_rpm.sh swe q30 60,180,300 ca > /root/exp1new-rpm-ca.log 2>&1 < /dev/null &   # 在 Eval-EXP1-new 下
# 本地：四个臂的模拟（几十秒，不写文件）
python3 simulate_ca.py
```

## CachedAttention

### 真机：18 个点

2026-12-03 至 12-04 在新分配的 Taiji-GPU 上跑（旧 Taiji-GPU 已释放）；另外三个臂是 11-25/26 旧机器上的，同一子图
混用了两台同型号机器。平均 TTFT（ms），露出加载占 prefill，命中是 prompt token 的比例：

| 子图 | RPM | LRU / CachedAttention / Belady / KVPilot | 露出加载 LRU → CachedAttention | CachedAttention 从 DRAM / SSD |
|---|---|---|---|---|
| SWE Qwen3-30B | 60 | 240.7 / 233.8 / 214.8 / 179.3 | 26.2 → 23.4% | 4.9 / 68.6% |
| | 180 | 399.9 / 358.6 / 339.0 / 258.3 | 26.7 → 20.3% | 12.9 / 60.6% |
| | 300 | 2408.5 / 831.7 / 817.3 / 429.6 | 26.9 → 14.1% | 35.3 / 38.2% |
| SWE Qwen3.6-FP8 | 100 | 127.8 / 131.1 / 124.4 / 120.7 | 4.8 → 4.1% | 10.4 / 62.6% |
| | 300 | 183.8 / 180.5 / 175.3 / 168.2 | 5.1 → 3.2% | 26.1 / 46.9% |
| | 500 | 454.1 / 388.2 / 382.7 / 349.1 | 5.2 → 2.0% | 50.9 / 22.2% |
| SWE Qwen3.8 | 60 | 206.4 / 206.1 / 193.6 / 184.9 | 10.6 → 9.2% | 7.3 / 66.3% |
| | 180 | 293.7 / 285.9 / 264.1 / 248.1 | 11.1 → 7.0% | 22.7 / 50.9% |
| | 300 | 844.2 / 563.6 / 591.1 / 466.9 | 11.7 → 3.9% | 47.2 / 26.4% |
| TraceLab Qwen3-30B | 40 | 722.4 / 702.3 / 651.8 / 596.0 | 20.0 → 18.1% | 10.7 / 73.4% |
| | 70 | 1045.8 / 976.0 / 919.1 / 834.9 | 20.3 → 16.6% | 17.8 / 66.1% |
| | 100 | 1993.2 / 1532.8 / 1427.3 / 1216.6 | 20.5 → 14.5% | 25.0 / 58.6% |
| TraceLab Qwen3.6-FP8 | 60 | 257.8 / 256.6 / 249.6 / 240.3 | 5.6 → 4.6% | 18.7 / 71.3% |
| | 150 | 405.7 / 398.9 / 388.7 / 371.4 | 5.4 → 3.9% | 36.0 / 53.9% |
| | 240 | 1023.8 / 862.1 / 837.5 / 708.6 | 5.7 → 2.5% | 59.6 / 30.2% |
| TraceLab Qwen3.8 | 40 | 513.0 / 495.1 / 462.5 / 439.0 | 13.1 → 11.6% | 18.0 / 72.4% |
| | 80 | 753.0 / 717.3 / 686.3 / 645.8 | 13.6 → 9.8% | 28.8 / 61.3% |
| | 120 | 1330.6 / 1159.7 / 1124.9 / 1035.6 | 13.6 → 7.9% | 42.2 / 47.5% |

- **KVPilot 18 个点平均和 P90 都最低。**
- **CachedAttention 对 LRU**：收益随 RPM 涨。最低档 −3.5%～+2.6%，其中 SWE Qwen3.6 RPM 100（+3.3 ± 3.6 ms）和
  SWE Qwen3.8 RPM 60（−0.2 ± 1.7）分不开；最高档 −12.8%～−65.5%。HBM 命中和 LRU 差不多（SWE 一样，20–22%；
  TraceLab 多 1–3 个点），多出来的主要是排队期间预取进 DRAM 的：DRAM 命中从 LRU 的 0%（SWE）/ 2–11%（TraceLab）
  涨到最高档的 25–60%。最低档几乎不排队，没有预取的机会。
- **CachedAttention 对 Belady**：平均 TTFT Belady 17 个点更低，其中 SWE Qwen3-30B RPM 300 分不开（配对差
  14.3 ± 148.9 ms）；SWE Qwen3.8 RPM 300 CachedAttention 更低（563.6 对 591.1，27.5 ± 77.8，也分不开）。最高档另外
  四个子图 CachedAttention 高 1.4–7.4%。P90 有 6 个点 CachedAttention 更低（SWE Qwen3-30B 三档、SWE Qwen3.6 RPM
  500、SWE Qwen3.8 RPM 300、TraceLab Qwen3.6 RPM 150）。SWE Qwen3.6 RPM 500 的露出加载 CachedAttention 2.0%，四个里
  最低（Belady 2.2、KVPilot 2.3%）：这个模型上四个都在 2% 左右，加载基本被盖住。
- **和模拟比**：模拟里最高档 6 个子图 CachedAttention 都比 Belady 低 3–14%，真机只有 SWE Qwen3.8 低。模拟对它偏乐观
  （预取用前台 loader 的读速、不让路、没有 master 调用的开销，见 `docs/kv-placement.md`）。
- SWE Qwen3.8 RPM 60 第一次起服务时 P / D 的 KV 显存只有 4.17 / 3.29 GiB（新机器上 Qwen3.8 第一次启动，编译缓存是空的，
  见 `docs/gpu-restore.md`），decode 起不来，这一档在 TraceLab Qwen3.8 之后重跑；图里是重跑的。

### SWE Qwen3-30B RPM 300 细看

第 202 行起 1298 条：

| | TTFT 均值 / p50 / p90 | prefill | 露出加载 | prompt token 从 HBM / DRAM / SSD |
|---|---|---|---|---|
| LRU | 2408.5 / 2623.1 / 4173.4 | 172.8 | 26.9% | 22.0 / 0.0 / 73.5% |
| CachedAttention（`raw/swe/q30/300/ca/`） | 831.7 / 771.0 / 1536.8 | 150.4 | 14.1% | 22.0 / 35.3 / 38.2% |
| Belady | 817.3 / 701.1 / 1642.6 | 148.1 | 14.1% | 51.4 / 19.5 / 24.5% |
| KVPilot | 429.6 / 405.3 / 801.4 | 128.3 | 3.4% | 23.2 / 57.1 / 15.3% |

- **和 Belady 打平，路不同**：HBM 命中和 LRU 一样（22%，它只认识已经到达的请求），收益来自排队期间把 SSD 上的 chunk
  读进 DRAM。排队请求的 prefill 138.0 对 Belady 141.0、LRU 170.7 ms，命中 23.5 / 42.0 / 30.0%。预取读到目标的 73%。
- **这个点离饱和很近**：每 200 ms 到一个请求，积压时 P 连着处理一个请求要 LRU 193、Belady 164 ms（相邻两次 prefill
  结束的间隔），几 ms 的服务时间就放大成秒级的排队，所以下面几版之间差得很大。
- **走到这一版的四次**（同一个点，`../Eval-EXP1-new/raw-rpm/swe/q30/300/`）：

  | 版本 | 目录 | TTFT 均值 / p90 | 预取读到目标的 | DRAM / SSD 命中 |
  |---|---|---|---|---|
  | 第一版：每批 2 个 chunk、16 个线程；`track` 同步调 master | `ca-v1` | 1923.7 / 3704.9 | 43% | 20.4 / 53.1% |
  | 64 个线程、每批 4 个、master 调用挪到后台；前台从 SSD 加载开始到 forward 取走最后一层都让路 | `ca-v2` | 1413.6 / 2820.2 | 62% | 29.5 / 44.0% |
  | 同上，不让路（`KVPILOT_CA_PREFETCH_YIELD=0`） | `ca-noyield` | 1692.5 / 3691.7 | 87% | 43.0 / 30.5% |
  | 同上，只在前台 SSD loader 还有读没完成时让路（现在的） | `ca` | 831.7 / 1536.8 | 73% | 35.3 / 38.2% |

  - 第一版：预取读时每 rank 约 3 GiB/s，跟不上到达；scheduler 线程上每个请求在 prefill 之外多约 7 ms。
  - `ca-v2`：读时每 rank 5.4 GiB/s（两 rank 约 10.7，接近两块盘的峰值），scheduler 线程上每个请求约 0.2 ms；但让路
    让到 forward 取走最后一层，389 个从 SSD 加载的请求让了 128 s，前台真正读盘只有 84 s，预取平均要等 0.67 s 才轮到。
  - `ca-noyield`：读得最多，但积压最重的那一段（第 3 个四分之一）前台从 SSD 加载变慢（374 对 200 ms），排队放大，
    均值反而比 `ca-v2` 差（那一段 3526 对 2406 ms）。
  - `ca`：让路只在前台真正读盘时（`SsdLayerwiseLoader.reading`），总共让了 28 s，预取平均 0.19 s 就轮到；四个四分之一
    段都比前两版好（616 / 836 / 1104 / 771 ms）。
- **模拟**（`simulate_ca.py`）对这一版的预测是 476.5 ms、Belady 523.0：模拟低估了这个点的排队（LRU 模拟 798、实测
  2408 ms），但 CachedAttention 和 Belady 打平这一点和实测一致。

### 模拟

`simulate_ca.py`（`sim_placement.py` 的 `ca`，到达时间同 `simulate_rpm.py`，每批 4 个 chunk）。平均 TTFT（ms），每个
子图的最低档和最高档 RPM：

| 子图 | RPM | LRU | CachedAttention | Belady | KVPilot |
|---|---|---|---|---|---|
| SWE Qwen3-30B | 60 / 300 | 238.5 / 797.7 | 229.4 / 476.5 | 210.6 / 523.0 | 181.1 / 357.4 |
| SWE Qwen3.6-FP8 | 100 / 500 | 127.6 / 380.6 | 126.3 / 310.6 | 122.7 / 326.7 | 118.4 / 286.5 |
| SWE Qwen3.8 | 60 / 300 | 211.4 / 743.9 | 207.9 / 464.3 | 195.8 / 537.1 | 187.0 / 426.4 |
| TraceLab Qwen3-30B | 40 / 100 | 735.0 / 1680.5 | 706.5 / 1301.5 | 663.2 / 1337.4 | 609.6 / 1167.2 |
| TraceLab Qwen3.6-FP8 | 60 / 240 | 253.9 / 834.1 | 250.8 / 658.8 | 242.6 / 679.0 | 234.1 / 611.4 |
| TraceLab Qwen3.8 | 40 / 120 | 519.1 / 1383.7 | 504.4 / 1113.3 | 474.9 / 1153.2 | 452.2 / 1042.3 |

- 18 个点 KVPilot 都最低。CachedAttention 低档接近 LRU，中档在 LRU 和 Belady 之间，最高档超过 Belady；真机前两条
  一样，最高档只有 SWE Qwen3.8 低于 Belady、SWE Qwen3-30B 打平（见上文）。
- 模拟里和 Belady 打平是两条路：CachedAttention 的 HBM 命中和 LRU 一样（SWE RPM 300 三个模型约 20–22%），收益全在
  排队请求上——等待期间把它们只在 SSD 上的 chunk 读进 DRAM；Belady 靠 HBM（45–52%）。SWE Qwen3-30B RPM 300：排队
  请求的 prefill CachedAttention 118.1 对 Belady 125.3 ms；到达时 P 空闲的请求 261.8（同 LRU 的 257.5）对 204.9 ms。
  排队时间主要由积压期间服务的请求决定，所以平均 prefill 高 5 ms（151.7 对 146.3），排队却更短（294.6 对 345.7）。
- 我们的 Belady 只管淘汰、不预取：它是淘汰顺序的上界，不是预取策略的上界。
- 预取窗口一半 DRAM 和全部结果相同：已预取、还没被调度的最多约 315 块（TraceLab Qwen3.6 RPM 240，水位以下 1290
  块），受 SSD 带宽限制。

## 口径

- TTFT = prefill 结束（P 日志 `KVPilot prefill ... done=`）− 客户端发出（`benchmark.log` 的 `sent=`），含在 P 排队的时间。
- 只算预热之后的行（SWE 第 202 行起，TraceLab 第 96 行起，即每类会话第一次被复用之后），四个策略按 trace 行号对齐。
- `plot.py` 打印的配对差 ± 95% 区间：逐条请求的差，每 50 条一批取批均值算区间。
- 命中：P 日志 `KVPilot prefill` 的 `hit`（HBM）、`dram`（从下层加载的 token），其中 SSD 的是
  `KVPilot prelookup retrieve ... ssd_tokens=`（各 TP rank 取最大），其余是 DRAM；`new` 是计算的。按 token 求和后除以
  prompt token 总数。
- cache-hit 图的 LRU：`raw/sim-lru-hits-exp1dram-swe-rpm300.json`，由 `../Eval-EXP1-dram/hits_rpm.py` 模拟。trace 是
  `../Eval-EXP1-dram/exp1dram_swe.jsonl`（`make_real_mix.py` 加了 `dram` 类会话：复用得够勤，LRU 下还留在 DRAM、
  但已不在 HBM，于是 LRU 也命中 DRAM），不是实测用的 `exp1new_swe.jsonl`；到达时间同 `simulate_rpm.py`（RPM 300，
  seed 0），只算预热（第 240 行）之后。LRU 只看访问顺序，结果和一次发一条时相同。同一个模拟器在实测 trace 上的 LRU
  （`../Eval-EXP1-new/sim_results.md`）和实测的 HBM / DRAM / SSD 三个模型都一致到 0.1%；实测值 `plot.py` 照常打印，
  标 `not drawn`。
- Exposed load 占 prefill 时间：P 日志 `KVPilot prefill` 的 `gpu_stall` 之和 / `e2e` 之和（预热之后的行）。`e2e` 是这条
  请求 prefill 开始到结束，`gpu_stall` 是其中 GPU 等加载的时间，两者都不含排队。
- Load / compute：加载时间 = `KVPilot load ... load=`（LMCache 打的加载本身在 GPU 时间线上的跨度，不管有没有被计算
  盖住；各 TP rank 取最大，没有加载记 0），计算时间 = prefill e2e − `gpu_stall`（不含排队）。
- 逐请求的 exposed load：这条请求 P 日志 `KVPilot prefill` 的 `gpu_stall`。

## 注意

- KVPilot 的预留（unblocking 每步后保持空闲的块）原来只算一个 chunk 的 KV，混合模型的 chunk 还要每个状态组一个状态块；
  Qwen3.8 SWE RPM 60 上 P 因此永久卡住（`docs/kv-placement.md`「混合模型的预留含状态块」，日志
  `../Eval-EXP1-new/raw-rpm/swe/q38/60/exclb-hang/`）。2026-11-26 起预留 = chunk 的 KV 块 + 状态组数，此后跑的
  KVPilot 组（SWE Qwen3.8、TraceLab Qwen3.6、Qwen3.8 及 Qwen3-30B 两个子图）用这一版。SWE Qwen3.6 的三组 KVPilot
  在此之前跑完，预留 6 块（新版是 6 + 状态组数），不重跑；这三组的 `chunk_wait` 都是 0，出问题的那条路径没走到过。
  LRU、Belady 不用预留，不受影响；Qwen3-30B 没有状态组，预留不变。
- `raw/<...>/<arm>/`：`run_exp1new.sh` 归档的 `benchmark.log`、`run.out`、`prefill-0.log.gz`、`decode-0.log.gz`、
  `mooncake_master.kvpilot.log.gz`（归档时只留 `KVPILOT-EVICT|KVPILOT-EXCL|placement=` 行），以及 2026-11-26 从 GPU 的
  `dynamo-log/pab-exp1n{sw,tl}-<arm>-<model>-r<rpm>-logs/` 补拉的 `frontend.log.gz`、`disagg_router.log.gz`、完整的
  `mooncake_master.log.gz`（补拉前核对过那里的 `benchmark.log` 和归档的一致）。卡死那组的 GPU 目录已被重跑覆盖，
  只有归档的 5 个文件（`../Eval-EXP1-new/raw-rpm/swe/q38/60/exclb-hang/`）。`ca` 的这三个文件是每个子图跑完当即在
  GPU 上打包进归档的。
- decode 截短：回放把 trace 行里的 `tool_calls` 渲染成 `<function=NAME></function>` 再用填充补到 16 token。这两份 trace
  的行没带 `tool_calls`，所以输出全是填充，长度和一次工具调用的名字相当。判据表按行号查，不受截短影响。
- 平均和 P90 的 18 个点都是 LRU > Belady > KVPilot（CachedAttention 的位置见「CachedAttention」）。P99 没画：它由最慢的约 1% 请求（每组 13–14 条）决定，波动大，
  18 个点 KVPilot 都低于 LRU，但有 3 个点略高于 Belady（SWE Qwen3.6 RPM 500：1125 对 1087 ms；SWE Qwen3.8 RPM 60：
  605 对 604；TraceLab Qwen3.8 RPM 80：5330 对 5253）。
- SWE Qwen3-30B RPM 300 的 LRU 在饱和边缘（模拟利用率 0.86）：按时间四等分的平均 TTFT 0.96 / 1.28 / 3.90 / 3.50 s，
  排队中后段积压；Belady、KVPilot 平稳。这一档 KVPilot 的降幅（实测 82%，模拟 55%）主要来自 LRU 的排队放大。
- SWE Qwen3.6-FP8 上 KVPilot 的 TPOT 比另外两组高约 25–30%（exclusive 的后台写），不影响 TTFT，也没拖慢发送
  （实际 RPM 都达标）。
