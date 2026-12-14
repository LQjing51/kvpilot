# 实验索引

这里保存代码仓库中的实验记录和绘图口径，重画不依赖论文仓库。示意图不在本目录。各实验保留原始采集文件 `raw/`、校验清单 `raw.sha256`、运行说明、`plot.py` 和原有 PDF。

- [common](common/README.md)：两个工作负载、18 组 RPM 输入、模型参数、判据表、共用运行器及 `paperstyle.py`。
- [motivation](motivation/README.md)：图 5–7，LRU 等待、计算与加载、存储边界。
- [end-to-end](end-to-end/README.md)：图 12–14，90 组运行的 TTFT、露出加载和缓存命中率。
- [ablation](ablation/README.md)：图 15，四个增量配置。
- [prediction](prediction/README.md)：图 10、16、17，工具响应长度、时间模型和预算预测。共用端到端 SWE / q30 / 60 / LRU 的日志。
- [exclusive-storage](exclusive-storage/README.md)：图 18–19，有效容量与逐请求流水线。

## 本机复现

需要 Python 3、NumPy、Matplotlib。重新拟合边界时间模型还需 SciPy。进入具体实验目录执行：

```bash
shasum -a 256 -c raw.sha256
python3 plot.py
```

`raw/` 是本地归档，不随 Git 推送。换机器时从已有归档按原路径恢复，再校验；校验清单不能代替数据。可在仓库根目录单独打包或解包：

```bash
tar -czf ../kvpilot-raw.tar.gz experiments/*/raw experiments/motivation/*/raw
# 在干净的目标仓库根目录
tar -xzf ../kvpilot-raw.tar.gz
```

`plot.py` 仅离线计算并写本目录的 PDF。重新采集请另用一份干净工作区，避免覆盖历史输入。GPU 端配置见 [benchmark](../docs/benchmark.md)，一个节点一次只跑一个实验。旧对照组见 [backup](../backup/README.md)。
