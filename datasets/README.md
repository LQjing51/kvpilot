# 数据集与实验输入

端到端实验直接回放 [experiments/common/rpm/](../experiments/common/rpm/) 中带时间戳的 18 份 JSONL。它们和基础 trace、系数、判据表一起随代码保存。

## 哪些步骤需要 datasets

- **重画主实验或回放现成的端到端负载**：不需要 `datasets/`。绘图读取实验目录的本地 `raw/` 和已有模拟结果。消融实验使用 SWE 的 RPM 输入；独占存储的容量实验使用 SWE / Q30 / 180 RPM，逐请求实验使用 [per-request/](../experiments/exclusive-storage/per-request/) 的专用输入。
- **从基础 trace 重新生成 RPM 时间戳**：需要 `synthetic-trace/sim_synth.py` 和 `block-priority-trace/sim_placement.py`，不需要全量对话。
- **重新选择会话或制作预测实验的工具分布**：需要 `swe_full.jsonl` 和 `tracelab_all.jsonl`。只有从头预处理时才需要原始对话或压缩包。
- **重跑动机实验、重新标定模型**：图 5 用 `req-priority-trace/`，混合模型标定用 `block-priority-trace/` 的 K=160 输入。它们和主实验的 RPM 输入不同。

## 原始下载与全量转换

`agent-traces/` 随仓库提供 TraceLab 原始下载、两份全量转换结果和生成脚本。SWE 原始对话 `swe_smith_all.jsonl` 仅在本地保存。字段、tokenizer、过滤规则和前缀校验见 [数据处理说明](../docs/datasets.md)。

`swe_full.jsonl` 超过 GitHub 单文件限制，以 `swe_full.jsonl.gz` 入库。新克隆后，若需重选 SWE 会话或运行 `experiments/prediction/prep.py`，在仓库根目录解压一次（保留压缩包）：

```bash
gzip -dk datasets/agent-traces/swe-smith-trajectories/swe_full.jsonl.gz
```

- `swe-smith-trajectories/`：将 [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) 的 8 个 `tool-*.parquet` 按原顺序合并为 `swe_smith_all.jsonl`，其中有对话原文。`prepare_swe_trace.py` 规范化消息、套模板、分词并建立前缀树。全量 `swe_full.jsonl` 有 701,515 条请求。标定用的 `swe_mooncake.jsonl` 可用 `--min-unique-kv-gib 400` 另行生成。
- `tracelab/`：保留 [TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) 的 `syfi_coding_trace.jsonl.gz`。`prepare_tracelab_trace.py` 按会话过滤、重建前缀并提取调用类型，得到全量 `tracelab_all.jsonl`（47,270 条）。另保留默认 2,000 条的 `tracelab_mooncake.jsonl` 和 `tracelab_mooncake_interleaved.jsonl`，供工具分布与回放使用。

仅当需要从原始数据重做预处理时，从仓库根目录运行以下命令。第一条需要先准备 `swe_smith_all.jsonl`。

```bash
(cd datasets/agent-traces/swe-smith-trajectories && python3 prepare_swe_trace.py --num-requests 0 --out swe_full.jsonl)
(cd datasets/agent-traces/tracelab && python3 prepare_tracelab_trace.py --num-requests 0 --out tracelab_all.jsonl)
```

## 保留的派生输入

- `synthetic-trace/make_real_mix.py`：从两份全量数据选择指定长度和增长速度的会话，按类交错回放。SWE 的 hide 会话与 TraceLab 的 warm 会话是合成的，分别约占 10% 和 37% 的轮次。输出各 1,500 条，具体参数见 [common](../experiments/common/README.md)。`sim_synth.py` 提供模型容量和模拟配置。
- `req-priority-trace/`：`swe_reqprio.jsonl`、`tracelab_reqprio.jsonl` 与 `gen_trace.py`。用于图 5 的 LRU 实验和时间模型标定，不是图 12 的工作负载。
- `block-priority-trace/`：`swe_blockprio_k160.jsonl` 供两个混合模型标定；`gen_trace_capacity.py`、`search_trace.py` 用于生成和选取；`sim_placement.py` 也是 RPM 生成、warm-DRAM 模拟和逐请求实验依赖。
- `mooncake-trace/toolagent_trace.jsonl`：`vllm-dev` 下 `dynamo_script.sh benchmark` 的默认输入，也是标定脚本的可选示例。主实验不使用 Mooncake 示例或百炼数据。

`experiments/prediction/prep.py` 使用全量数据排除评估中的 SWE task instance 和 TraceLab 会话，构造 held-out 工具响应分布。`experiments/exclusive-storage/per-request/` 单独保存构造的逐请求输入。它们都不应替换主实验的 RPM trace。
