# 图 7：存储边界与时间模型标定

同一前缀分别复用 HBM、DRAM、SSD，匹配 `[1]`、`[2]`、`[4]` 的 prefill 记录。Qwen3-30B 使用 TP2、512-token 块，`raw/swe/part0` 和 `part1` 分别对应 0–1999 和 2000–5139 行。

本机运行 `python3 plot.py`。它用 `fit_times.py` 对 `raw/swe/` 重拟合，比较 `fit_times_swe.json`，按 5% 露出阈值求各前缀下可隐藏 DRAM / SSD 加载的最小 suffix，输出 `model_safe_boundary.pdf`。

## 运行时模型

`fit_times2.py` 使用另一套运行时模型。以下命令会覆盖系数文件，重画边界图不需要执行。三个模型的实际运行参数保存在 [common](../../common/README.md)。

```bash
python3 fit_times2.py --datasets swe swe_reqprio swe_hbm1to2 --out fit_times2_swe.json
python3 fit_times2.py --raw raw/qwen3.6-fp8 --datasets swe_blockprio_k160 --block 1536 --align --out fit_times2_qwen3.6-fp8_k160.json
python3 fit_times2.py --raw raw/qwen3.8-ep --datasets swe_blockprio_k160 --block 1024 --align --out fit_times2_qwen3.8-ep_k160.json
```

`make_trace.py` 和 `run_one.sh` 用于构造和采集网格。其他硬件配置与旧模型对照见[标定历史](../../../backup/motivation/request-safe/README.md)。
