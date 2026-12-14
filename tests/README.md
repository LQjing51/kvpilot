# 跨框架验证

这里保存可独立运行的正确性检查和测试输入，不保存历史日志。脚本依赖 GPU 和本地编译的扩展，部分脚本会重启服务。不要在有实验运行的机器上执行。

- [ssd_load_check](ssd_load_check/README.md)：`test_loader.py` 检查 C++ SSD loader、DRAM/SSD 混合命中与写回；`make_trace*.py` 和 `run*.sh` 构造端到端场景；`analyze*.py`、`mixed_model.py` 核对日志和加载时间。`bench` 与 `bench-dram` 用于图 6 的带宽测试。
- [hybrid_check](hybrid_check/)：`run_check.sh` 配置 1P1D；`check_state_reuse.py` 比较混合模型冷算与从不同层复用状态时的输出。具体条件见 [kv-placement](../docs/kv-placement.md)。

框架自带测试与 KVPilot 的局部单测留在原目录，例如 `vllm-dev/tests/v1/core/test_kvpilot_*.py`、`lmcache-dev/tests/v1/test_kvpilot_*.py` 和 `Mooncake/mooncake-store/tests/`。
