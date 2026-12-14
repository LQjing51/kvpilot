# 实验索引

主实验保留本地原始数据 `raw/`、运行说明、`plot.py` 和 PDF。重画不依赖论文仓库。

端到端实验直接回放 [common/rpm/](common/rpm/) 下的 `<模型>/<RPM>/exp1new_<swe|tracelab>.jsonl`，例如 [SWE / Q30 / 180 RPM](common/rpm/q30/180/exp1new_swe.jsonl)。两份不带回放时间的基础 trace 在 [common/](common/)。重建输入才需要 [datasets/](../datasets/README.md) 的全量数据。

- [common](common/README.md)：两个工作负载、18 组 RPM 输入、模型参数、判据表、共用运行器及 `paperstyle.py`。
- [motivation](motivation/README.md)：图 5–7，LRU 等待、计算与加载、存储边界。
- [end-to-end](end-to-end/README.md)：图 12–14，90 组运行的 TTFT、露出加载和缓存命中率。
- [ablation](ablation/README.md)：图 15，四个增量配置。
- [prediction](prediction/README.md)：图 10、16、17，工具响应长度、时间模型和预算预测。共用端到端 SWE / q30 / 60 / LRU 的日志。
- [exclusive-storage](exclusive-storage/README.md)：图 18–19，有效容量与逐请求流水线。
- [backup](backup/README.md)：历史实验的说明、绘图源码和图件，不含原始数据。

## 本机复现

需要 Python 3、NumPy、Matplotlib。重新拟合边界时间模型还需 SciPy。进入具体实验目录执行：

```bash
python3 plot.py
```

`raw/` 是本地归档，不随 Git 推送。换机器时从已有归档按原路径恢复。可在仓库根目录单独打包或解包：

```bash
tar -czf ../kvpilot-raw.tar.gz experiments/*/raw experiments/motivation/*/raw
# 在干净的目标仓库根目录
tar -xzf ../kvpilot-raw.tar.gz
```

`plot.py` 仅离线计算并写本目录的 PDF。重新采集请另用一份干净工作区，避免覆盖历史输入。GPU 端配置见 [benchmark](../docs/benchmark.md)，一个节点一次只跑一个实验。
