# Eval-EXP1-new（历史实验）

旧目录：`paper-figure/Eval-EXP1-new/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# Eval-EXP1-new：SWE、TraceLab 各一个 trace，三个模型上的 LRU / belady / blockwise

目标：每个 trace 在 Qwen3-30B-A3B（TP 2）、Qwen3.6-35B-A3B-FP8（TP 2）、Qwen3.8-Flash-Next（TP 4）上都有
TTFT LRU > belady > exclusive blockwise unblocking。两个 trace 的分布不同。blockwise 和 inclusive req /
exclusive req unblocking 之间不比（2026-11-25 起）。

| 文件 | 内容 |
|---|---|
| `exp1new_swe.jsonl` | SWE trace，1500 条，K = 90（前四分之一里的 session 数） |
| `exp1new_tracelab.jsonl` | TraceLab trace，1500 条，K = 70 |
| `coeffs_<q30\|q36f8\|q38>_t1.json` | 三个模型的时间模型：Figure3 的系数（`fit_times2_swe.json`、`fit_times2_qwen3.6-fp8_k160.json`、`fit_times2_qwen3.8-ep_k160.json`），只把 `thresh` 从 0.05 改成 0.01 |
| `signal_exp1new_<swe\|tracelab>{,_q36f8,_q38}.json` | 判据表：Qwen3-30B / Qwen3.6 FP8 TP2 / Qwen3.8（`utils/placement_ab/make_model_table.py`，用上面的系数） |
| `simulate.py` | 两个 trace × 三个模型 × 三个策略的模拟，打印并写 `sim_results.md` |
| `sim_results.md` | `simulate.py` 的输出 |
| `run_exp1new.sh` | GPU 上一个模型、一个 trace 的若干组（`utils/placement_ab/run_ab.sh`，数据集 `exp1nsw` / `exp1ntl`），日志归档到 `raw/<swe\|tracelab>/<q30\|q36f8\|q38>/<arm>/` |
| `run_all.sh` | 18 组依次跑：SWE 再 TraceLab，每个 trace 上 Qwen3.6 FP8、Qwen3.8、Qwen3-30B，各 LRU、belady、blockwise |
| `plot.py` | 从 `raw/` 出 `exp1new-ttft.pdf`、`exp1new-exposed-load.pdf`、`exp1new-token-source.pdf`，打印图上每个数和相邻两组的配对差 |
| `simulate_rpm.py` | RPM 实验：给一个模型写带到达时间戳的 trace（`rpm/<model>/<rpm>/exp1new_<ds>.jsonl`）并模拟三个策略 |
| `run_rpm.sh` | GPU 上一个模型、一个 trace 的各 RPM × 策略（默认三个；`RPM=<n> run_exp1new.sh`），日志归档到 `raw-rpm/<ds>/<model>/<rpm>/<arm>/` |
| `run_rpm_all.sh` | 一台机器的子图队列（每个参数一个子图），等机器上已在跑的 `run_rpm.sh` 结束再开始 |
| `plot_rpm.py` | 从 `raw-rpm/` 出 `exp1new-rpm-ttft-mean.pdf`、`exp1new-rpm-ttft-p99.pdf`（横轴 RPM，每个 RPM 三根柱子，每个 trace × 模型一个子图） |
| `exp1new_swe_k<45\|180\|360>.jsonl` | Session 并发实验的 SWE trace：同时活着 K 个 session（K = 90 就是 `exp1new_swe.jsonl`） |
| `signal_exp1new_swe_k<K>.json` | 上面三份 trace 在 Qwen3-30B 上的判据表 |
| `simulate_ablation.py` | 消融：Qwen3-30B 上 HBM、DRAM 同乘一个倍数，模拟 incp / exclu / exclb（和 LRU、belady），写 `sim_ablation.json` |
| `run_pool.sh` | GPU 上消融的队列：各倍数依次跑一个 RPM 的若干策略（`POOL=<f> RPM=<n> run_exp1new.sh`），日志归档到 `raw-pool/<ds>/<model>/<f>/<rpm>/<arm>/` |

## Trace

`datasets/synthetic-trace/make_real_mix.py`：三类会话按固定循环轮流发，同类会话之间轮询；每轮的长度、输出、
hash 都是数据集里的原值，只有发送顺序是排出来的。数据集里没有的那类用合成会话（同 `make_synth.py`，hash id
从 10,000,000 起，不和数据集的冲突）。窗口指只取会话里 prompt 落在这个范围内的轮次。

| | SWE（warm : keep : hide = 6 : 3 : 1） | TraceLab（3 : 4 : 1） |
|---|---|---|
| warm | 12 × SWE，prompt < 12K，窗口内 ≥ 20 轮且 ≥ 70% 每轮增长 ≤ 512 | 12 × 合成：6K + 0–3K 起，每轮 +128，不结束 |
| keep | 60 × SWE，28–64K，≥ 10 轮且 ≥ 80% 增长 ≤ 512 | 48 × TraceLab，32–96K，≥ 6 轮且 ≥ 50% 增长 ≤ 512 |
| hide | 18 × 合成：40K + 0–3K 起，每轮 +2560，16 轮 | 10 × TraceLab，32–128K，≥ 6 轮且 ≥ 70% 增长 2–5K |
| 合成轮次 | 10% | 37% |

窗口用完的会话由同类的下一个接替，它的第一轮算整个 prompt。合成会话的输出 16 token。

```bash
cd datasets/synthetic-trace
python3 make_real_mix.py --dataset swe --out ../../paper-figure/Eval-EXP1-new/exp1new_swe.jsonl
python3 make_real_mix.py --dataset tracelab --out ../../paper-figure/Eval-EXP1-new/exp1new_tracelab.jsonl
cd ../../paper-figure/Eval-EXP1-new && python3 simulate.py
for t in swe tracelab; do
  python3 ../../utils/placement_ab/make_model_table.py exp1new_$t.jsonl coeffs_q30_t1.json signal_exp1new_$t.json --block 512
  python3 ../../utils/placement_ab/make_model_table.py exp1new_$t.jsonl coeffs_q36f8_t1.json signal_exp1new_${t}_q36f8.json --block 1536 --drops-last
  python3 ../../utils/placement_ab/make_model_table.py exp1new_$t.jsonl coeffs_q38_t1.json signal_exp1new_${t}_q38.json --block 1024 --drops-last
done
```

GPU 上（同步代码后）：

```bash
cd /root/kvpilot/paper-figure/Eval-EXP1-new
setsid nohup bash run_all.sh > /root/exp1new-all.log 2>&1 < /dev/null &
# 本地拉回日志、出图
ssh Taiji-GPU 'cd /root/kvpilot/paper-figure/Eval-EXP1-new && tar czf - raw' | tar xzf -
python3 plot.py
```

## 模拟配置

- HEAD `1dc6136`，相对 HEAD：`datasets/synthetic-trace/make_synth.py`（改）、`make_real_mix.py`（新）。
- 模拟器 `datasets/block-priority-trace/sim_placement.py`，容量取 `datasets/synthetic-trace/sim_synth.py` 的；
  next suffix 取各模型判据表里的（按该模型的块对齐、混合模型去掉最后一个 token，和 P 侧拿到的一样）。
- 容量同 Eval-EXP1 第二轮，按 token 对齐到 Qwen3-30B：HBM 2361 块（512）/ 787 块（1536）+ 每个活跃 session 3 块状态 /
  1180 块（1024）+ 4 块状态；DRAM 每 rank 100 / 21 / 27 GiB，水位 0.9（约 2.0M token）；SSD 不限。
- 时间模型：`coeffs_<model>_t1.json`（blockwise 阈值 1%），模拟和运行（`KVPILOT_TIME_COEFFS_PATH`）用同一份。
- 回放：串行，一条请求在上一条出首 token、且本 session 上一轮结束后发出；TPOT 14 ms。
- 预热：到每类会话第一次被复用为止的请求不计（SWE 202 条，TraceLab 96 条）。

## RPM 实验

上面是一次只发一条（`-p 1`，P 不排队）。RPM 实验让请求按到达时间发、不限在途数，P（`--max-num-seqs 1`）排队，
看 prefill 时间的差别经排队放大多少。

- 到达：预热段（每类 session 第一次复用之前，各 session 首轮要整段算）按模拟里 LRU 单发时的发出时刻，不留积压；
  之后按 RPM 泊松到达（seed 0）。三个策略用同一份时间戳。回放仍按行序发、同 session 等上一轮结束（队首阻塞），
  和模拟一致；实测发送速率按 `sent=` 核对（SWE Qwen3.6 RPM 400：402）。
- decode 输出截到 16 token（`MAX_OUT=16`，`--forced-output` 的填充），不让 decode 和同 session 的等待成瓶颈。
  判据表按 trace 行号查，下一轮后缀仍是 trace 原始输出算出来的，和实际 decode 了多少无关（D 侧日志的 `decode_len`
  是截后的，离线判据不用它）。
- 每个子图三档 RPM，按模拟里 LRU 的排队程度（排队时间占 TTFT 的比例）定：最低档基本不排队，最高档排队严重
  （约 75%，LRU 利用率再往上会过载），中间一档取正中；RPM 和间隔都是 10 的倍数，每档都回放整条 trace。
  完全不排队要低到 10–20 RPM（prefill 时间重尾，首轮整段算的请求一条几秒），整条 trace 要回放两小时，所以最低档
  取到回放 40 分钟以内：TraceLab 的 Qwen3-30B / Qwen3.8 能力低，最低档 40 已有约三分之一的排队。

  | 子图 | RPM | LRU 排队占 TTFT | LRU 利用率 |
  |---|---|---|---|
  | SWE Qwen3-30B | 60 / 180 / 300 | 16 / 44 / 75% | 0.17 / 0.51 / 0.86 |
  | SWE Qwen3.6 | 100 / 300 / 500 | 13 / 38 / 71% | 0.17 / 0.50 / 0.84 |
  | SWE Qwen3.8 | 60 / 180 / 300 | 12 / 38 / 75% | 0.17 / 0.52 / 0.87 |
  | TraceLab Qwen3-30B | 40 / 70 / 100 | 35 / 54 / 72% | 0.29 / 0.50 / 0.71 |
  | TraceLab Qwen3.6 | 60 / 150 / 240 | 21 / 49 / 76% | 0.19 / 0.47 / 0.75 |
  | TraceLab Qwen3.8 | 40 / 80 / 120 | 33 / 55 / 75% | 0.22 / 0.44 / 0.66 |

  SWE Qwen3.6 先跑过 400 / 450 / 500，400 和 450 留在 `raw-rpm/` 但不进图（`plot_rpm.py` 的 `RPMS`）。
  `sim_rpm.json`：每个点的模拟（`simulate_rpm.py` 写），`plot_rpm.py` 和实测并排打印。
- 2026-11-26 跑完六个子图（每组 1500 条、0 失败），论文图和它用到的日志在 `../Eval-EXP1-Final/`（`plot.py` 只读那里的
  `raw/`）。两台机器，一个子图的三个策略在同一台：Taiji-GPU 跑 SWE 三个和 TraceLab Qwen3-30B，Taiji-GPU-2 跑
  TraceLab Qwen3.6、Qwen3.8。混合模型的 KVPilot 预留改过一次（`../Eval-EXP1-Final/README.md`「注意」），卡死那组的
  日志在 `raw-rpm/swe/q38/60/exclb-hang/`。

```bash
python3 simulate_rpm.py swe q36f8 100,300,500          # 本地：写 rpm/ 下的 trace 并打印模拟（各子图同理）
# GPU 上（同步后），每个参数一个子图，可选第四项指定策略（默认 lru,belady,exclb）
setsid nohup bash run_rpm_all.sh "swe q36f8 100,300,500" "swe q38 60,180,300 lru,belady" > /root/exp1new-rpm.log 2>&1 < /dev/null &
# 本地
ssh Taiji-GPU 'cd /root/kvpilot/paper-figure/Eval-EXP1-new && tar czf - raw-rpm' | tar xzf -
python3 plot_rpm.py
```

## 消融：pool 大小

Qwen3-30B 上比较 inclusive-penalty-reqwise（`incp`）、exclusive-penalty-reqwise-unblocking（`exclu`）、
exclusive-penalty-blockwise-unblocking（`exclb`），HBM 块数和 DRAM 水位以下的可用部分同乘 1 / 0.8 / 0.5 / 0.2：

| pool | HBM | Mooncake 段 | 水位 | 可用 DRAM |
|---|---|---|---|---|
| 1 | 2361 块 | 100 GiB/rank | 0.9 | 90 GiB |
| 0.8 | 1888 | 82 | 0.878 | 72 |
| 0.5 | 1180 | 55 | 0.818 | 45 |
| 0.2 | 472 | 28 | 0.643 | 18 |

- 水位以上固定留 10 GiB/rank（和 1× 相同）：exclusive 把借给加载的 HBM 块里的 KV 写进这部分。最初段大小和水位一起
  按倍数缩（0.2× 是 20 GiB、水位 0.9，只剩 2 GiB），0.2× 的 `exclu` 在第 767 条写回 56K token 时 Mooncake
  `BatchPutStart ... insufficient space`，LMCache `got no DRAM replica` 报错，P 退出，后面全 500；这一版的 0.2×
  `incp` 也因写入被拒、DRAM 副本少而慢（457.8 对 398.7 ms）。两组留在 `raw-pool/swe/q30/0.2/180/incp-dram20/`、
  `exclu-dram20-crash/`（含完整 `mooncake_master.log.gz`），不进结果，0.2× 三组按上表重跑。可用 DRAM 和模拟的口径
  （水位 × 段大小）一致。

- RPM 按模拟选（`simulate_ablation.py`）：每个 trace 取 pool 缩小后仍不饱和、差距最大的一档，SWE 180、TraceLab 70。
  SWE 300、TraceLab 100 在 0.5× / 0.2× 下 P 的利用率到 0.95 / 0.84 以上，排队失控。
- 到达时间用 RPM 实验那份 trace（`rpm/q30/<rpm>/`），各倍数相同。
- 0.2× 的 HBM（241,664 token）装不下 Qwen3-30B 默认的 262,144 token，vLLM 拒绝启动，这一档 P 加
  `--max-model-len 241664`（trace 最长 66K）；其余倍数不加。
- 2026-11-26 在 Taiji-GPU-2 上跑完 SWE（RPM 180，12 组各 1500 条、0 失败）。1× 的 `exclb` 和主实验同配置，
  逐请求配对差 +0.5 ± 1.8 ms（258.7 对 258.3 ms）。

```bash
python3 simulate_ablation.py swe                       # 本地：模拟，写 sim_ablation.json
# GPU 上（同步后）
setsid nohup bash run_pool.sh swe q30 180 0.2,0.5,0.8,1 incp,exclu,exclb > /root/exp1new-pool.log 2>&1 < /dev/null &
# 本地
ssh Taiji-GPU-2 'cd /root/kvpilot/paper-figure/Eval-EXP1-new && tar czf - raw-pool' | tar xzf -
```

## Session 并发

Qwen3-30B、SWE，RPM 固定，横轴是同时活着的 session 数 K（原 trace 是 90：warm 12 + keep 60 + hide 18）。

- Trace：`make_real_mix.py` 的三类槽位都乘 K / 90，行数也乘 K / 90（`--n`），每个 session 用到的轮数不变
  （keep 约 7.5 轮，窗口至少 10 轮，所以 keep、hide 都不换人，首轮全在预热段；只有 warm 中途换人，和原 trace 一样）。
  K 取 15 的倍数槽位才是整数。K = 90 的参数生成的就是 `exp1new_swe.jsonl`，这一档直接用 RPM 实验的
  `raw-rpm/swe/q30/<rpm>/`。上限来自 keep：SWE 里符合 keep 条件的会话 336 个，K = 450 够、540 不够。
- 不用「同一批 1500 条请求只改顺序」：trace 里一共 124 个 session，keep、hide 在 K = 90 时已全部同时开着，往上只能加
  warm（最多 124，模拟和 90 几乎一样）；往下 keep、hide 只能分批跑，后几批的首轮（整段 32–54K，2.5–6 s）挤在统计区里
  一起到，P 的积压盖过放置的差别（K = 45、RPM 180：LRU 排队 841 ms，K = 90 是 159 ms）。
- 到达、预热、口径同 RPM 实验（`simulate_rpm.py`）；预热段按 K 变长（每类 session 第一次复用为止）。
- RPM 180：各档 LRU 利用率 0.39–0.52，不饱和；RPM 300 下 LRU 在饱和边缘，RPM 60 回放太长。2026-11-29 生成了
  K = 45 / 180 / 360 的 trace、判据表和 `rpm/q30/180/` 下的副本，GPU 上还没跑；K = 90 用 `raw-rpm/swe/q30/180/`。

模拟（平均 TTFT ms，LRU / belady / blockwise；回放时间含预热段）：

| K | 槽位 warm / keep / hide | 行数 | 预热 | RPM 60 | RPM 180 | RPM 300 | 回放（RPM 60 / 180 / 300） |
|---|---|---|---|---|---|---|---|
| 45 | 6 / 30 / 9 | 750 | 104 | 197 / 193 / 186 | 271 / 266 / 256 | 402 / 394 / 382 | 13 / 6 / 4 min |
| 90 | 12 / 60 / 18 | 1500 | 202 | 239 / 211 / 181 | 358 / 304 / 246 | 798 / 523 / 357 | 26 / 11 / 9 min |
| 180 | 24 / 120 / 36 | 3000 | 404 | 241 / 232 / 192 | 380 / 358 / 280 | 997 / 864 / 450 | 52 / 23 / 17 min |
| 360 | 48 / 240 / 72 | 6000 | 801 | 244 / 240 / 219 | 372 / 364 / 325 | 974 / 901 / 595 | 104 / 46 / 34 min |

K = 45 时工作集基本放得下，三者接近；K = 90 起 LRU 已有约 74% 的 prompt token 从 SSD 读，再加并发也不怎么变，
belady、blockwise 随 K 增大向它靠拢。RPM 300 下 LRU 利用率 0.86–0.87，在饱和边缘。

```bash
cd datasets/synthetic-trace
for K in 45 180 360; do
  python3 make_real_mix.py --dataset swe --warm $((12*K/90)) --keep $((60*K/90)) --hide $((18*K/90)) --n $((1500*K/90)) \
    --out ../../paper-figure/Eval-EXP1-new/exp1new_swe_k$K.jsonl
  python3 ../../utils/placement_ab/make_model_table.py ../../paper-figure/Eval-EXP1-new/exp1new_swe_k$K.jsonl \
    ../../paper-figure/Eval-EXP1-new/coeffs_q30_t1.json ../../paper-figure/Eval-EXP1-new/signal_exp1new_swe_k$K.json --block 512
done
cd ../../paper-figure/Eval-EXP1-new
for K in 45 180 360; do python3 simulate_rpm.py swe_k$K q30 180; done    # 写 rpm/q30/180/exp1new_swe_k<K>.jsonl
# GPU 上（同步后），日志归档到 raw-rpm/swe_k<K>/q30/180/<arm>/
setsid nohup bash run_rpm_all.sh "swe_k45 q30 180" "swe_k180 q30 180" "swe_k360 q30 180" > /root/exp1new-conc.log 2>&1 < /dev/null &
# 本地
ssh <GPU> 'cd /root/kvpilot/paper-figure/Eval-EXP1-new && tar czf - raw-rpm/swe_k*' | tar xzf -
```

## 口径

- TTFT = prefill 结束 − 发出（RPM 实验含在 P 排队的时间）；p50 / p99 按请求。
- prefill 前 = TTFT − prefill e2e（准入前开销、排队、等 HBM 空间）。
- exposed load = 时间模型下按实际前缀来源算的 prefill 时间 − 前缀全在 HBM 的 prefill 时间（对应实测的 `gpu_stall`）。
- prefill 计算 = prefill e2e − exposed load；exclusive / blockwise 含不写穿省下的时间（`excl_save`）。
- HBM / DRAM / SSD = prompt token 中从该层复用的比例；重算 = 其余（新 token 和没复用上的部分）。
- 回放 = 模拟中最后一条的发出时间。

## 注意

- 混合模型的 DRAM 若按字节给（100 GiB，Qwen3.6 约 9.4M token），整个工作集都放得进 DRAM，三个策略几乎没差别；
  所以沿用按 token 对齐。
- 第一次开跑时 blockwise 读的是 Figure3 的系数，阈值 5%（模拟按 1%）：SWE Qwen3.6 blockwise 实测 105.7 ms，
  按 5% 模拟也是 105.7、前缀来源对得上，比 1% 的模拟慢 2–3 ms。这组留在 `raw/swe/q36f8/exclb-t5/`；LRU、belady
  不用时间模型，那两组照用。
- `run_exp1new.sh` 每组用 `setsid -w` 起 `run_ab.sh`：dynamo 的启动脚本在任一 worker 退出时 `kill -TERM 0`，
  不单独成组会连带杀掉整批（2026-11-25 第一次开跑时 LRU 组的 P 挂掉，`run_all.sh` 跟着没了）。
- 那次 P 挂掉是因为合成会话的 `hash_ids` 少了：后缀超过两块时只切到上一轮预留的长度，hide 每轮少约 3 个 id，
  引擎算出的整块比 trace 多，LRU 按 trace 判断状态去留时报错。修好后 `make_real_mix.py` 检查每行 hash 覆盖全部整块；
  之前用旧 trace 跑完的 SWE Qwen3.6 blockwise 一组已删。


# Eval-EXP1-new 模拟结果（blockwise 阈值 1%）

由 `python3 simulate.py` 生成，口径见 README。时间单位 ms。

## SWE（exp1new_swe.jsonl，1500 条，预热 202 条不计）

| 模型 | 策略 | TTFT avg | p50 | p99 | prefill 前 | prefill 计算 | exposed load avg | p99 | 占 TTFT | HBM | DRAM | SSD | 重算 | 回放 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B TP2 | LRU | 200.3 | 89.3 | 783.3 | 28.9 | 127.6 | 43.8 | 215.7 | 21.9% | 22.0% | 0.0% | 73.5% | 4.5% | 11 min |
| Qwen3-30B-A3B TP2 | belady | 177.3（-11.5%） | 89.3 | 765.5 | 31.0 | 127.6 | 18.7 | 201.1 | 10.6% | 52.2% | 18.8% | 24.5% | 4.5% | 11 min |
| Qwen3-30B-A3B TP2 | blockwise | 154.4（-22.9%） | 85.1 | 756.8 | 26.2 | 126.1 | 2.0 | 12.6 | 1.3% | 23.0% | 56.1% | 16.4% | 4.5% | 11 min |
| Qwen3.6-35B-A3B-FP8 TP2 | LRU | 111.3 | 89.1 | 349.2 | 10.4 | 94.6 | 6.3 | 36.9 | 5.7% | 19.9% | 0.0% | 73.0% | 7.1% | 8 min |
| Qwen3.6-35B-A3B-FP8 TP2 | belady | 107.4（-3.5%） | 82.4 | 335.2 | 10.4 | 94.6 | 2.4 | 32.0 | 2.2% | 45.5% | 23.0% | 24.4% | 7.1% | 8 min |
| Qwen3.6-35B-A3B-FP8 TP2 | blockwise | 103.8（-6.7%） | 77.7 | 337.3 | 10.4 | 91.3 | 2.1 | 14.5 | 2.0% | 7.4% | 61.6% | 24.0% | 7.1% | 8 min |
| Qwen3.8-Flash-Next TP4 | LRU | 185.5 | 162.6 | 503.4 | 12.5 | 151.9 | 21.1 | 108.3 | 11.4% | 20.6% | 0.0% | 73.6% | 5.8% | 11 min |
| Qwen3.8-Flash-Next TP4 | belady | 172.6（-6.9%） | 135.8 | 469.8 | 12.5 | 151.9 | 8.2 | 89.9 | 4.8% | 46.3% | 23.2% | 24.7% | 5.8% | 11 min |
| Qwen3.8-Flash-Next TP4 | blockwise | 165.2（-10.9%） | 129.8 | 473.2 | 12.5 | 150.4 | 2.3 | 19.5 | 1.4% | 25.6% | 61.6% | 7.1% | 5.8% | 11 min |

## TraceLab（exp1new_tracelab.jsonl，1500 条，预热 96 条不计）

| 模型 | 策略 | TTFT avg | p50 | p99 | prefill 前 | prefill 计算 | exposed load avg | p99 | 占 TTFT | HBM | DRAM | SSD | 重算 | 回放 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B TP2 | LRU | 474.2 | 350.5 | 3317.7 | 45.9 | 348.0 | 80.3 | 409.9 | 16.9% | 9.8% | 1.4% | 82.7% | 6.1% | 19 min |
| Qwen3-30B-A3B TP2 | belady | 424.7（-10.4%） | 220.6 | 3317.7 | 50.3 | 348.0 | 26.4 | 280.0 | 6.2% | 45.0% | 24.2% | 24.6% | 6.1% | 18 min |
| Qwen3-30B-A3B TP2 | blockwise | 391.1（-17.5%） | 176.0 | 3256.8 | 42.6 | 344.5 | 4.0 | 20.2 | 1.0% | 16.2% | 54.9% | 22.8% | 6.1% | 17 min |
| Qwen3.6-35B-A3B-FP8 TP2 | LRU | 200.9 | 126.9 | 1418.2 | 14.5 | 173.6 | 12.7 | 64.9 | 6.3% | 1.9% | 8.7% | 81.8% | 7.6% | 12 min |
| Qwen3.6-35B-A3B-FP8 TP2 | belady | 192.3（-4.3%） | 113.1 | 1418.2 | 14.5 | 173.6 | 4.1 | 43.1 | 2.1% | 39.9% | 28.4% | 24.0% | 7.6% | 12 min |
| Qwen3.6-35B-A3B-FP8 TP2 | blockwise | 187.7（-6.5%） | 106.8 | 1386.7 | 15.4 | 168.3 | 4.0 | 19.1 | 2.1% | 5.3% | 59.7% | 27.5% | 7.6% | 12 min |
| Qwen3.8-Flash-Next TP4 | LRU | 349.3 | 222.7 | 3278.0 | 18.2 | 282.7 | 48.4 | 233.7 | 13.9% | 1.8% | 9.1% | 82.3% | 6.8% | 16 min |
| Qwen3.8-Flash-Next TP4 | belady | 316.8（-9.3%） | 164.2 | 3278.0 | 18.2 | 282.7 | 15.9 | 157.3 | 5.0% | 41.1% | 28.0% | 24.0% | 6.8% | 16 min |
| Qwen3.8-Flash-Next TP4 | blockwise | 305.2（-12.6%） | 150.8 | 3228.8 | 18.3 | 280.3 | 6.7 | 37.6 | 2.2% | 15.4% | 59.7% | 18.0% | 6.8% | 15 min |
