# 数据集与实验输入

直接回放使用 [experiments/common/rpm/](../experiments/common/rpm/) 中带时间戳的 18 份 JSONL。它们和基础 trace、系数、判据表一起随代码保存。只有重做预处理、重新选取会话或生成工具分布时才需要下面的全量文件。

## 原始下载与全量转换

在 `agent-traces/` 下保留原始输入、生成脚本和全量转换结果。原始下载与全量 JSONL 不入 Git。字段、tokenizer、过滤规则和前缀校验见 [数据处理说明](../docs/datasets.md)。

- `swe-smith-trajectories/`：将 [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) 的 8 个 `tool-*.parquet` 按原顺序合并为 `swe_smith_all.jsonl`，其中有对话原文。`prepare_swe_trace.py` 规范化消息、套模板、分词并建立前缀树。全量 `swe_full.jsonl` 有 701,515 条请求。标定用的 `swe_mooncake.jsonl` 可用 `--min-unique-kv-gib 400` 另行生成。
- `tracelab/`：保留 [TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) 的 `syfi_coding_trace.jsonl.gz`。`prepare_tracelab_trace.py` 按会话过滤、重建前缀并提取调用类型，得到全量 `tracelab_all.jsonl`（47,270 条）。另保留默认 2,000 条的 `tracelab_mooncake.jsonl` 和 `tracelab_mooncake_interleaved.jsonl`，供工具分布与回放使用。

从仓库根目录运行：

```bash
(cd datasets/agent-traces/swe-smith-trajectories && python3 prepare_swe_trace.py --num-requests 0 --out swe_full.jsonl)
(cd datasets/agent-traces/tracelab && python3 prepare_tracelab_trace.py --num-requests 0 --out tracelab_all.jsonl)
```

## 保留的派生输入

- `synthetic-trace/make_real_mix.py`：从两份全量数据选择指定长度和增长速度的会话，按类交错回放。SWE 的 hide 会话与 TraceLab 的 warm 会话是合成的，分别约占 10% 和 37% 的轮次。输出各 1,500 条，具体参数见 [common](../experiments/common/README.md)。`sim_synth.py` 提供模型容量和模拟配置。
- `req-priority-trace/`：`swe_reqprio.jsonl`、`tracelab_reqprio.jsonl` 与 `gen_trace.py`。用于图 5 的 LRU 实验和时间模型标定，不是图 12 的工作负载。
- `block-priority-trace/`：`swe_blockprio_k160.jsonl` 供两个混合模型标定；`gen_trace_capacity.py`、`search_trace.py` 用于生成和选取；`sim_placement.py` 也是 RPM 生成、warm-DRAM 模拟和逐请求实验依赖。
- `mooncake-trace/toolagent_trace.jsonl`：仅作为 `vllm-dev` 下 `dynamo_script.sh benchmark` 的默认输入。主实验不使用 Mooncake 示例或百炼数据。

`experiments/prediction/prep.py` 使用全量数据排除评估中的 SWE task instance 和 TraceLab 会话，构造 held-out 工具响应分布。`experiments/exclusive-storage/per-request/` 单独保存构造的逐请求输入。它们都不应替换主实验的 RPM trace。
