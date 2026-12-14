# 共用工具

- `placement_ab/`：`run_ab.sh` 按策略和 trace 启动一轮服务、压测并归档，`run_series.sh` 串行调用。`make_model_table.py` 生成离线判据表；`dram_miss_sim.py` 供生成请求优先级负载使用。`exposed_load.py` 分析合批后的加载等待。
- `prediction/`：`resp_length_distribution.py` 和两份 `resp_length_dist_*.json` 供在线预测使用；与 [prediction](../experiments/prediction/README.md) 的 held-out 直方图不同。
- `trace_order/`、`trace_select/`：会话顺序、分层命中模拟、选择时间模型标定子集。`compare_workload.py` 比较请求集合与发送顺序。
- `run_demo.sh`、`plot_pools.sh`、`plot_hbm_pool_distribution.py`：演示服务、HBM 分布与诊断。
- `h2d_bw/`、`hbm_dram_bw/`、`moe_bench/`：带宽和模型内核微测，按需在 GPU 节点运行。

单个实验独有的运行和绘图脚本放在 [experiments](../experiments/README.md)，跨框架正确性检查放在 [tests](../tests/README.md)。
