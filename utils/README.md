# 共用工具

- `placement_ab/`：`run_ab.sh` 按策略和 trace 启动一轮服务、压测并归档，`run_series.sh` 串行调用。`make_model_table.py` 生成离线判据表；`dram_miss_sim.py` 供生成请求优先级负载使用。`exposed_load.py` 分析合批后的加载等待。
- `prediction/`：`resp_length_distribution.py` 和两份 `resp_length_dist_*.json` 供在线预测使用；与 [prediction](../experiments/prediction/README.md) 的 held-out 直方图不同。
- `trace_order/`、`trace_select/`：会话顺序、分层命中模拟、选择时间模型标定子集。`compare_workload.py` 比较请求集合与发送顺序。
- `run_demo.sh`、`plot_pools.sh`、`plot_hbm_pool_distribution.py`：演示服务、HBM 分布与诊断。
- `h2d_bw/`、`hbm_dram_bw/`、`moe_bench/`：带宽和模型内核微测，按需在 GPU 节点运行。

单个实验独有的运行和绘图脚本放在 [experiments](../experiments/README.md)。

## 跨框架验证

这里保存可独立运行的正确性检查和测试输入，不保存历史日志。脚本依赖 GPU 和本地编译的扩展，部分脚本会重启服务。不要在有实验运行的机器上执行。

- [ssd_load_check](ssd_load_check/README.md)：`test_loader.py` 检查 C++ SSD loader、DRAM/SSD 混合命中与写回；`make_trace*.py` 和 `run*.sh` 构造端到端场景；`analyze*.py`、`mixed_model.py` 核对日志和加载时间。`bench` 与 `bench-dram` 用于图 6 的带宽测试。
- [hybrid_check](hybrid_check/)：`run_check.sh` 配置 1P1D；`check_state_reuse.py` 比较混合模型冷算与从不同层复用状态时的输出。具体条件见 [kv-placement](../docs/kv-placement.md)。

框架自带测试与 KVPilot 的局部单测留在原目录，例如 `vllm-dev/tests/v1/core/test_kvpilot_*.py`、`lmcache-dev/tests/v1/test_kvpilot_*.py` 和 `Mooncake/mooncake-store/tests/`。
