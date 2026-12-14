# KVPilot 文档索引

研究项目：**Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving（BraidKV）**（iSING Lab, HKUST）。

目标是让 KV cache 从 DRAM 加载的耗时被 prefill 计算完全掩盖。核心论点是现有系统按
「复用概率」（LRU / reuse prediction）放置 KV blocks，没有区分请求是 **load-bound**
还是 **compute-bound**——前者若 KV 不在 HBM 会导致 GPU 空等，后者占着 HBM 却没有收益。

## 从哪读起

| 你想做什么 | 读这个 |
|---|---|
| 理解项目在解决什么问题、成本模型怎么来的 | [concepts.md](concepts.md) |
| 起服务、跑压测、调压力参数、nsys / 时区 | [benchmark.md](benchmark.md) |
| GPU 机器重新分配后恢复环境（同步 + 编译） | [gpu-restore.md](gpu-restore.md) |
| 搞清楚请求是怎么发出去的、chat template 归谁套 | [request-paths.md](request-paths.md) |
| 处理 agent trace、跑离线验证、生成查表 | [datasets.md](datasets.md) |
| 改 KV placement / eviction 代码 | [kv-placement.md](kv-placement.md) |
| 量测 exposed load（`gpu_stall`）、HBM 分布 | [observability.md](observability.md) |
| 碰到反直觉的现象，怀疑踩坑了 | [pitfalls.md](pitfalls.md) |
| 做论文图：目录怎么存才能复现、OSDI 画图风格 | [evalution/figure-guidelines.md](evalution/figure-guidelines.md) |
| 找飞书设计文档 | [references.md](references.md) |

**环境变量没有单独的文档**：每个开关记在它所控制的功能那一篇里，因为开关的含义离开
功能上下文就不成立，分开写必然会和实现漂移。找不到某个变量时按功能归属去翻——
placement 类（`KVPILOT_PLACEMENT` / `KVPILOT_ONLINE_PREDICT` / `KVPILOT_OFFLINE_TABLE` 等）
在 [kv-placement.md](kv-placement.md)，观测类（`GET_HBM_POOL_DISTRIBUTION` /
`KVPILOT_LOAD_STALL`）在 [observability.md](observability.md)，其余（加载路径、nsys、
`TZ`、worker 数）在 [benchmark.md](benchmark.md)。

## 仓库与工具

五个上游快照、版本和差异命令见 [根目录说明](../README.md)。
[datasets](../datasets/README.md) 解释输入的来源和筛选；
[experiments](../experiments/README.md) 索引主实验、原始日志和绘图命令；
[backup](../backup/README.md) 仅存历史图件、绘图代码和当时的说明。

- [utils](../utils/README.md)：跨实验共用的回放、判据表、模拟与分析工具。
- [tests](../tests/README.md)：SSD 加载与混合模型状态复用检查。框架内部的单测仍在各自的 tests 目录。
- [论文图规范](evalution/figure-guidelines.md)：原始数据归档与绘图样式。绘图在本机完成。

## 工作约定

- 除非明确要求，**不要在 GPU 机器上起服务、跑测试**。
- 除非明确要求，**不要把修改后的代码同步到 GPU 机器**。
- 同步命令见 [benchmark.md](benchmark.md)。
- 在运行 benchmark 测试时，你检查 log 运行成功之后，你就可以空出时间来做其他的工作（10分钟回去看一次即可），而不是一直等待测试结束
- Monitor 请求不需要经过我批准，直接运行即可
