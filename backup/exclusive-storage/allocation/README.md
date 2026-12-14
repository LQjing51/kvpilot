# Eval-EXP3-perreq（历史实验）

旧目录：`paper-figure/Eval-EXP3-perreq/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 逐请求：HBM 缺块时等待 vs 流水换入换出

- `ttft-breakdown.pdf`：每个 suffix 一个子图，横轴 prefix，每个 prefix 三根柱子（理想 / 等待 / 流水），
  TTFT 拆成计算、露出的加载、露出的写出、写出的分配（流水组借块的 PutStart）；三组用花纹区分。柱子是 prefill 的
  `e2e` 加等待组的 `blocked`，不含「其余」（三组相同，只打印）。

## 配置

- 2026-11-29，Taiji-GPU-2（8 × H20），1P1D，Qwen3-30B-A3B-Instruct-2507 TP 2，P `--max-num-seqs 1`。
- HEAD `1dc6136`；相对 HEAD：本目录（新）、`utils/placement_ab/run_ab.sh`（`perreq` 数据集），其余同
  `../Eval-EXP3/README.md`（`KVPILOT_EXCL_SHORTFALL` 等）。vLLM 没有为这个实验改动。
- 放置都是 `exclusive-penalty-reqwise-unblocking`，预留默认的 16 块（一个 prefill chunk）：
  - 理想（`ideal`）：`exclu`，trace 不含填充请求，HBM 一直有空间，只有加载；
  - 等待（`wait`）：`exclw`（`KVPILOT_EXCL_SHORTFALL=wait`），缺的块先写到 DRAM 再准入；
  - 流水（`pipeline`）：`exclu`，缺的块从 held 块里借，旧 KV 在这次加载里写到 DRAM。
- HBM 600 块（512 token），DRAM 每 rank 300 GiB、水位 0.9（填充写下去的块留在水位以下，不往 SSD 沉），SSD offload 开。
- 时间模型 `coeffs_q30_t1.json`（= `../Eval-EXP3/coeffs_q30_t1.json`，阈值 1%），判据离线表
  `signal_<trace>.json`（`make_trace.py` 写，按行号）。decode 2 token，回放 `-p 0`，按 trace 的时间戳发。
- 网格：prefix 4K / 8K / 16K / 32K / 64K × suffix 64 / 256 / 1K / 4K，每格 3 次，60 个格子。每格三条请求
  （`make_trace.py`）：
  - W：新 session 的第一轮，只有 prefix；判据的下一轮 suffix 写成 2048，时间模型对这些 prefix 都放 DRAM，写下去后
    离开 HBM。
  - F：填充，新 session 的第一轮，下一轮 suffix 写成 1（HBM），held 在 HBM、是唯一的副本。大小按块数算好，补预留时把
    多出的写下去，T 打进来时 HBM 正好只空 16 块（第一格把整个池子填满）。
  - T：W 的下一轮，prefix + S 个新 token，没有下一轮。prefix 从 DRAM 加载，要 P / 512 块，suffix 要 ⌈S / 512⌉ 块，
    16 块空闲不够的部分等待 / 流水各自腾出来。4K prefix 加任何 suffix 都不超过 16 块，这一行不缺块。
  - 前一条估计结束（时间模型 × 1.15）后隔 2 s 再发下一条，P 上不排队。
- `perreq.jsonl` 三种请求都有（等待、流水），`perreq_ideal.jsonl` 只有 W 和 T、时间相同（理想）。

## 复现

```bash
python3 make_trace.py                     # trace、判据表、cells_<trace>.json
# GPU 上（传上 run_ab.sh 和本目录后），三组依次各起一次服务，日志归档到 raw/<组>/
setsid nohup bash run.sh > /root/perreq.log 2>&1 < /dev/null &
# 本地
ssh Taiji-GPU-2 'cd /root/kvpilot/paper-figure/Eval-EXP3-perreq && tar czf - raw' | tar xzf -
cp cells_perreq*.json perreq*.jsonl signal_perreq*.json raw/
python3 plot.py
```

## 口径

- 只看 T（`cells_<trace>.json` 的行），每格取 3 次的中位数（服务起来后第一次从 DRAM 加载偏慢：第一格第一次的露出加载理想组 6.8 ms、等待组 51 ms，其余两次 3.5–4.8 ms）；`plot.py` 也逐条打印，并核对 T 的 prefix 全部来自 DRAM
  （`hit=0`、`dram` = prefix）、借出的块数（`KVPilot exclusive evict ... blocks=`）。
- TTFT = P 日志 `KVPilot prefill ... done=` − `benchmark.log` 的 `sent=`。
- 计算 = `e2e − gpu_stall`。
- 露出的加载 = `gpu_stall`（理想、等待）；流水取同一格理想组的 `gpu_stall`（不超过它自己的）。
- 露出的写出：等待 = `blocked=`（从第一次分配失败到准入，等 held 块写到 DRAM，含后台 writer 的分配和拷贝）；
  流水 = `gpu_stall` − 露出的加载，再拆成两段：写出的分配 = `KVPilot exclusive evict ... put_start_ms`（加载开始前
  在 forward 线程上给借出块分配 DRAM 副本，两个 TP rank 取大，不超过这部分 stall），其余算拷贝（每层 scatter 前
  等这层写完）。
- 其余 = TTFT − `e2e` − `blocked`：发出到 prefill 开始之间、除去等 HBM 的时间。前端转发 2–8 ms，P 收到后给 prompt
  算 hash、向 Mooncake 查 prefix 每个 chunk 每层的副本，到 LMCache 查完（`need to load` 那一行）4K 时 7 ms、64K 时
  57 ms。三组相同，图上不画，`plot.py` 照常打印。

## 注意

- 等待和流水组里，T 准入后预留被它用掉，后台会把 16 块 held 块写下去补预留，和 T 的加载同时走 PCIe；理想组没有这一步。
  这部分写出算在两组的 `gpu_stall` 里（等待组的露出加载因此比理想组多一点），流水组的「露出的写出」也含它。
