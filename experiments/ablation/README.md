# 图 15：消融实验

在本目录运行 `python3 plot.py`，读取 `raw/<模型>/<rpm>/<配置>/{benchmark.log,prefill-0.log.gz}`，输出 `ablation.pdf`。SWE、1P1D、1% 放置阈值。三个模型各三档 RPM，与 [端到端实验](../end-to-end/README.md) 一致。以行号 ≥ 202 的公共请求计算 TTFT，即 prefill `done` 减客户端 `sent`。

1. `origin`：固定平均 suffix，优先放高层，阻塞写回。
2. `pred`：改为 trace 给出的实际下一轮 suffix（离线 oracle 表）。
3. `unblock`：增加预留和流水线写回。
4. `minhbm`：最小化高层占用，沿用同配置端到端实验的 `exclb`。

GPU 重新采集前三组的示例：`RPM=180 bash run.sh q30`。第四组取 `../end-to-end/raw/swe/q30/180/exclb/` 的原始文件，放入 `raw/q30/180/minhbm/`。固定平均 suffix 表为本目录的 `signal_*_mean.json`；其余输入见 [common](../common/README.md)。

5% 阈值对照只保留[说明和绘图](../../backup/ablation/threshold-5/README.md)。
