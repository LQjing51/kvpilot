# 图 12–14：端到端性能

在本目录运行 `python3 plot.py`。`raw/<swe|tracelab>/<q30|q36f8|q38>/<rpm>/<策略>/` 统一存放 18 个配置 × 5 个策略。每组含 `benchmark.log` 和 `prefill-0.log.gz`。SWE 丢弃前 202 条，TraceLab 丢弃前 96 条，五个策略必须各自包含其余全部 1,298 / 1,404 行。

- 图 12 `ttft-mean-p90-vs-rpm.pdf`：TTFT = prefill `done` − 客户端 `sent`，单位 ms。按 trace 行号关联，输出 mean 与 P90。
- 图 13 `exposed-load-swe-pair.pdf`：SWE、RPM 300，q30 和 q38，`sum(gpu_stall) / sum(e2e)`。
- 图 14 `cache-hit-swe-pair.pdf`：同一配置下的 HBM、DRAM、SSD 命中 token 数除以全部 prompt token。保留原实验绘图逻辑：vLLM 柱使用 `warm-dram/` 的模拟结果，其他四组实测。脚本也会打印实测的 vLLM。`python3 warm-dram/hits_rpm.py swe 300` 可独立复算模拟。

## 来源与采集

原 `Eval-EXP1-Final` 提供 `lru`、`ca`、`belady`、`exclb`；`Eval-EXP1-batch1-all` 提供 `strata-bs1` 及 TraceLab / q30 / 80、120 的全部五组。没有使用旧的 70、100 RPM 替代这两个点。

1P1D，prefill batch=1，q30 和 q36f8 为 TP2，q38 为 TP4。`exclb` 为 `exclusive-penalty-blockwise-unblocking`，原运行使用离线下一轮 suffix 表。各模型参数和六组 RPM 见 [common](../common/README.md)。

GPU 重新采集示例：在 `experiments/common/` 执行 `bash run_rpm.sh swe q30 60,180,300`。各组串行运行，`strata` 使用 `STRATA_MAX_SEQS=1`，归档名 `strata-bs1`。旧四策略与 batch 对照见 [backup](../../backup/end-to-end/)。
