# 共用实验输入

`exp1new_swe.jsonl` 和 `exp1new_tracelab.jsonl` 是实际使用的基础 trace。保留旧文件名是因为运行器按文件名选择 `signal_*.json`。每份 1,500 条，SWE 有 90 个并发会话槽，TraceLab 有 70 个；warm / keep / hide 的调度比例分别为 6:3:1 和 3:4:1。输入来源见 [datasets](../../datasets/README.md)。

`coeffs_*_t1.json` 来自 [时间模型标定](../motivation/storage-boundary/README.md)，将放置阈值设为 0.01。`signal_*` 是基于 trace 下一轮 suffix 的离线判据。`rpm/<模型>/<速率>/` 保存共享的时间戳回放文件。预热按 LRU 模拟串行发出，之后用 seed 0 生成泊松到达；回放时同一 session 内保序，输出截至 16 token。

## 重新生成

已保留全部输入，无需为了绘图执行下面的命令。若要重建，在此目录执行，写回同名文件：

```bash
for t in swe tracelab; do
  python3 ../../datasets/synthetic-trace/make_real_mix.py --dataset "$t" --out "exp1new_$t.jsonl"
  python3 ../../utils/placement_ab/make_model_table.py "exp1new_$t.jsonl" coeffs_q30_t1.json "signal_exp1new_$t.json" --block 512
  python3 ../../utils/placement_ab/make_model_table.py "exp1new_$t.jsonl" coeffs_q36f8_t1.json "signal_exp1new_${t}_q36f8.json" --block 1536 --drops-last
  python3 ../../utils/placement_ab/make_model_table.py "exp1new_$t.jsonl" coeffs_q38_t1.json "signal_exp1new_${t}_q38.json" --block 1024 --drops-last
done
python3 simulate_rpm.py swe q30 60,180,300
python3 simulate_rpm.py swe q36f8 100,300,500
python3 simulate_rpm.py swe q38 60,180,300
python3 simulate_rpm.py tracelab q30 40,80,120
python3 simulate_rpm.py tracelab q36f8 60,150,240
python3 simulate_rpm.py tracelab q38 40,80,120
```

`simulate_rpm.py --dry-run` 只模拟，不写 trace 或 `sim_rpm.json`。该 JSON 是模拟汇总，不是实测数据。GPU 端 `run_rpm.sh` 调用 `run_exp1new.sh` 和 `utils/placement_ab/run_ab.sh`，见[端到端实验](../end-to-end/README.md)。
