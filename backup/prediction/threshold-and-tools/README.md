# Eval-EXP2（历史实验）

旧目录：`paper-figure/Eval-EXP2/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 实验二：存储敏感度预测的有效性（SWE + Qwen3-30B；图 2 另有 TraceLab）

- 时间模型的准确度：在 EXP1 的 LRU RPM 60 一组（1,500 条请求，522 条有加载）上单独拟合的时间模型
  （`raw/coeffs_q30_lru60.json`）对这一组的实测 compute / load 时间，每条请求用它实际的 suffix 和 HBM / DRAM / SSD 构成：
  - `time-model-accuracy-lru-rpm60-sorted.pdf`：请求按实测时间排序后的百分位（横轴同 EXP1
    `load-vs-compute-per-request`），纵轴是时间，实测与模型各一条线，等粗、不透明，实测在上。

  LRU 的加载全部来自 SSD，所以这组只验证 compute 和 SSD 加载。
- `tool-response-by-type.pdf`：每种工具的 tool response，SWE、TraceLab 的 held-out 全量各一个子图，箱线图，每种工具
  只用最靠近中位数的 50% 样本。
- `tool-response-by-type-full.pdf`：同上，用每种工具的全部样本。
- `tool-response-by-type-top20.pdf`、`tool-response-by-type-top20-full.pdf`：同上两张，每个数据集 20 个 tool type。
- `tool-response-by-type-top20-pick10-full.pdf`：从这 20 个里每个数据集挑 10 个箱子（全部样本的 P25–P75）重叠最少的，
  顺序不变。挑法：对数坐标下比 0.15 个数量级还窄的箱子按 0.15 算；任意两个被选中的中位数至少相差 0.1 个数量级；在满足这条的
  组合里取「两两重叠长度 / 较窄箱子宽度」之和最小的，并列时取中位数最小间隔更大的、再取样本更多的。
- `target-vs-actual-compute-sorted.pdf`：有 tool call 的请求按下一轮实测 compute 排序后的百分位为横轴，实测 compute
  连成线，target load time（kNN P20）画成点；子图标注 target > actual+1% 的比例（图上写 “xx% above”）；q 0.5 / 0.8 / 0.95。
- `threshold-sensitivity.pdf`：阈值 0.5–1 下 target load time 的均值、load 盖不住计算的请求比例、blockwise 直接放置
  所需的 HBM / DRAM / SSD 峰值空间（hide / 无 label 用 avg suffix）。
- `threshold-sensitivity-space-hide-submit.pdf`：只画空间子图；hide（无 label）按 **submit** 的 tool-resp 分位放，place 阈值 1%。
- `threshold-sensitivity-space-hide-submit-t3.pdf`：同上，place 阈值 **3%**。
- `threshold-sensitivity-space-hide-submit-t5.pdf`：同上，place 阈值 **5%**。

## 配置

- 2026-11-26，本地离线计算，不跑新实验。HEAD `1dc6136`；相对 HEAD：`paper-figure/Eval-EXP2/`（新）。
- Trace：`raw/exp1new_swe.jsonl`、`raw/exp1new_tracelab.jsonl`（= `../Eval-EXP1-new/` 下的同名文件，各 1500 条，构造见
  那里的 README）。TraceLab 的 trace 只用来从全量里去掉它用到的会话（图 2 的 held-out）。
- 时间模型：
  - 图 1、图 3：`raw/coeffs_q30_lru60.json`，`fit_time_model.py` 只在 EXP1 的 LRU RPM 60 一组上拟合，目标是这组误差最小
    （公式见下）。
  - 图 4：`raw/coeffs_q30_t1.json`（= `../Eval-EXP1-new/coeffs_q30_t1.json`：Figure3 的 `fit_times2_swe.json`，`thresh`
    改成 0.01），即 EXP1 运行时 KVPilot 用的那份。
- 实测：EXP1 里这条 trace 在 Qwen3-30B 上的 9 组（RPM 60 / 180 / 300 × LRU / Belady / KVPilot），配置见
  `../Eval-EXP1-Final/README.md`。图 1、图 3 只用 LRU RPM 60 这一组（时间模型也在这组上拟合）。日志不复制，`plot.py` 直接读
  `../Eval-EXP1-Final/raw/swe/q30/<rpm>/<arm>/prefill-0.log.gz`。
- Tool 响应分布（held-out），`prep.py` 写成 `raw/tool-resp-hist-{swe,tracelab}.json`（按精确 token 数计数）：
  - SWE：`datasets/agent-traces/swe-smith-trajectories/swe_full.jsonl`（全量 SWE-smith，gitignore）去掉 trace 所用 104 个
    task instance 的全部轨迹后的 664,175 对（同 instance 的其他轨迹前几轮和 trace 完全相同，一并去掉）。
  - TraceLab：`datasets/agent-traces/tracelab/tracelab_all.jsonl`（全量，gitignore）去掉 trace 所用 89 个会话后的
    41,679 对。标签用 2026-11-26 按 SWE 规则重新生成的版本（`docs/datasets.md`「TraceLab」）。
- trace 每行的 tool type 由 `prep.py` 按 (input, output, hash_ids) 回查源会话得到（`raw/tool-labels-{swe,tracelab}.json`；
  合成的 SWE hide、TraceLab warm 会话没有）。

## 复现

```bash
cd paper-figure/Eval-EXP2
python3 prep.py             # 需要本地的 swe_full.jsonl、tracelab_all.jsonl；raw/ 里已有产物，可跳过
python3 fit_time_model.py   # 读 ../Eval-EXP1-Final 的 LRU RPM 60 日志，写 raw/coeffs_q30_lru60.json
python3 plot.py
```

## 口径

- 原时间模型（`vllm-dev/vllm/v1/core/kvpilot_time_model.py`，图 4 用）和 blockwise 放置（`kvpilot_blockwise.py` 的 `safe_suffix`、`place`）
  在 `plot.py` 里冻结了一份。
- **LRU RPM 60 拟合的时间模型**（`fit_time_model.py`）：
  - compute = 公式 × 修正。公式按 prefill chunk 累加：每个 chunk 按它的 cudagraph 尺寸（超过 1,024 为 eager）各有一个常数、
    一个对上下文 q 的斜率、一个对 n·(q + n/2) 的系数，eager 另有一个对 n 的系数；这组数据里不足 100 个 chunk 的尺寸（64、128）
    和下一个更大的尺寸（256）共用参数。修正 = 形状最近的 8 条请求（按 log(1 + prefix)、log(suffix) 的距离）「实测 / 公式」比值的
    中位数。计算某条 trace 行的 compute 时，修正排除这一行自己的实测（图 1 每条请求、图 3 的下一轮），不用它自己的测量预测它。
  - load：SSD 的斜率、截距在这组的加载上重拟合（这组的加载全部来自 SSD）；DRAM 加载、首层、重叠等参数沿用
    `coeffs_q30_t1.json`。
- **图 1**：LRU RPM 60 的全部请求（load 只算有加载的）。prefix = `prompt − new`，suffix = `new`，DRAM / SSD token = P 日志 `dram`
  拆成 `ssd_tokens`（各 TP rank 取大）和其余。实测 compute = `e2e − gpu_stall`；实测 load = `KVPilot load ... load=`（各 TP
  rank 取大）。模型 compute、load 见上。图上标的是 WAPE（Weighted Absolute Percentage Error）= Σ|模型 − 实测| / Σ实测，
  即按实测时间加权的相对误差；`plot.py` 另外打印逐条相对误差的中位数、p90 和偏差，以及只从 DRAM / 含 SSD 的拆分。
- **tool type**：本轮输出的 tool calls 用 `+` 连起来（同在线判据 `kvpilot_signal`）；tool response = 下一轮 input − 本轮 input
  − 本轮 output（同 `paper-figure/algorithm/resp_length_distribution.py`），负的丢掉；decode = trace 的 `output_length`（原始
  输出长度，不是回放截到的 16）。held-out 里没出现过的 tool type 用全部 tool type 混合的分布（同在线判据）。
- **95% 下界** q：tool response 分布里满足 P(S ≥ s) ≥ 95% 的最大 s。下一轮 suffix 的下界 = input mod 512 + decode + q
  （decode 实例不存 KV，这两部分下一轮都要重算，放置时已知）。
- **图 2**：两个数据集各取 held-out 里样本最多的 10 个（`-top20` 是 20 个）tool type（不含无 tool call 的轮；一轮调用多个工具的组合标签如
  `Read+Read` 也算一个 type），从左到右按样本数递减。SWE：python / view / str_replace / create / grep / find / rm / submit /
  pip / ls；TraceLab：Read / grep / Edit / python / find / Read+Read / Write / ls / git / Read+Read+Read。轴上的名字：
  Bash 命令统一写成 `bash:<程序>`，编辑器子命令去掉 `str_replace_editor:` 前缀；连续重复的写成「名字*次数」，不同的用
  `+` 连，不区分是同一次 Bash 调用里串的程序还是一轮里的多次调用（`Read+Read+Read` → `Read*3`，`bash:pip+python` →
  `bash:pip+python`，`Bash:grep+grep` 和 `Bash:grep+Bash:grep` 都是 `bash:grep*2`）。每种 type 先取按长度排序最靠近中位数的 50%（整体的 P25–P75 之间），
  箱子是这些样本的 P25–P75，粗线是中位数，须是 P10–P90，换算到整体即箱子 P37.5–P62.5、须 P30–P70，中位数不变。
  `-full` 用全部样本：箱子 P25–P75、须 P10–P90。两份的数字（含每个 type 的样本数）都由 `plot.py` 打印。
- **图 3**：有 tool call、下一轮在预热之后（行号 ≥ 202，同 EXP1）的 1,134 条。target load time = 拟合模型
  `FIT.compute(..., ratio_q=0.2)`：公式 × 形状最近 8 条「实测/公式」比值的 **P20**（图 1 仍用中位数 P50；这里故意低估，
  换单边不超实测），suffix = input mod 512 + decode + tool-resp 分位 q（子图 0.5 / 0.8 / 0.95）；
  actual compute = 下一轮在 LRU RPM 60 里的 `e2e − gpu_stall`。每个子图标注 target > actual+1% 的比例；
  `plot.py` 另打印 target ≤ actual、> 1.1× 和分位。
- **图 4**，每个阈值下每一轮按 blockwise 放置：先取最少的 HBM 块使其余全在 DRAM 时 safe，再取最多的 SSD 块；safe =
  (e2e − compute) / compute < 1%，在 suffix 下界处算。
  - 有 tool call 的轮用 tool type 分布在该阈值的下界；没有 tool type 的轮（合成的 hide 会话，trace 的 10%）和会话的最后
    一轮（放置时不知道是最后一轮）用默认 suffix = input mod 512 + decode + held-out 全部 tool response 的均值（719 token），
    不随阈值变。只是这里的建模，实现代码（`kvpilot_signal` 对没有 tool call 的轮不给判据）没改。
  - Target load time = 下界处的 compute 时间，取均值；load-blocked = 用下一轮的实际 suffix 算，这样放置下
    (e2e − compute) / compute ≥ 1% 的请求比例。两者都只算图 3 那 1,134 条。
  - 空间：按 trace 行序，一个会话持有它最近一轮放的块，直到下一轮取走；不做被动淘汰，结束了的会话最后一轮一直占着它
    放的位置。取第 202–1301 行的峰值：从第 1302 行起 trace 截断，还在跑的 90 个会话的最后一轮陆续到来（它们的槽之后没有
    新会话），都按默认 suffix 放，到 trace 末尾 DRAM 6,958 块、与阈值无关，不是稳态。一块 = 512 token × 96 KiB = 48 MiB
    （两个 TP rank）；容量同 EXP1：HBM 2,361 块（110.7 GiB），DRAM 每 rank 100 GiB、水位 0.9（3,840 块，180 GiB）。
  - 竖点线：KVPilot 用的 0.95。

## 注意

- SWE 的 EXP1 trace 是挑过的会话：keep 会话按「≥ 80% 的轮增长 ≤ 512」挑出，tool response 比 held-out 偏短，95% 下界在
  trace 上的覆盖率 python 88.3%、str_replace 90.0%（图 3、4 用的是这条 trace）。
- 图 4 是时间模型 + 放置规则的离线计算。DRAM 需求在所有阈值下都超过容量（trace 本来就让工作集超过 HBM + DRAM，SSD 才有
  命中），真机上超出的部分由 master 按 penalty 沉到 SSD。
- hide 会话实际每轮 suffix 约 2,770 token，默认 suffix 只有约 1,000：按实际 suffix 能放 SSD 的块，按默认 suffix 落在了
  DRAM，图 4 的 SSD 因此几乎为 0。
- 结束了的会话最后一轮（按默认 suffix 都落在 DRAM）到第 1302 行累计 624 块（29 GiB），随 trace 变长继续增加。
- 在线判据（`kvpilot_signal.OnlinePredictor`）的分布按 10 token 分桶、取桶中点，这里用精确长度：分桶时 grep 等的下界落在
  桶中点 25，而大量响应恰好 21 token（空输出加模板），覆盖率会被低估到 72%。
