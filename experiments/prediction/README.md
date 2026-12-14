# 图 10、16、17：需求预测

在本目录运行 `python3 plot.py`。保留原实验算法。需要本地 `raw/` 的 8 个输入文件，以及 [端到端](../end-to-end/README.md) 的 `../end-to-end/raw/swe/q30/60/lru/`，不用重复拷贝该组日志。

- 图 10 `tool-response-by-type-top20-pick10-full.pdf`：排除 trace 使用的 SWE task instance 和 TraceLab session。每条 trace 按调用组合统计响应长度，在样本量最高的 20 类中选择 10 类箱体重叠较少的类型。箱体是全部样本 P25–P75，须是 P10–P90。
- 图 16 `time-model-accuracy-lru-rpm60-sorted.pdf`：在 SWE / Qwen3-30B / LRU / 60 RPM 上拟合并评估。实际 compute 为 `e2e − gpu_stall`，load 取对应日志。计算 1,500 条，含加载 522 条。按实测时间排序，误差为 WAPE。
- 图 17 `target-vs-actual-compute-sorted.pdf`：1,134 个预热后、标签有效且复用完整的下一轮请求；使用 0.5、0.8、0.95 三个分位条件，比较预测预算与实测计算时间，统计超过实测 1% 的比例。

`raw/` 包含两个基础 trace、两份系数、两份标签与两份直方图。重新生成时先从 `../common/` 复制 `exp1new_{swe,tracelab}.jsonl` 和 `coeffs_q30_t1.json` 到 `raw/`，再运行 `python3 prep.py` 和 `python3 fit_time_model.py`。前者需要[全量转换数据](../../datasets/README.md)，后者使用上述 60 RPM 日志。旧阈值曲线与工具分布变体见 [backup](../../backup/prediction/threshold-and-tools/README.md)。
