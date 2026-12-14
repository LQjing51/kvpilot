# KVPilot / BraidKV

**Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving**。代码和环境变量沿用开发名 `KVPilot`。在 HBM、DRAM 和 SSD 之间按请求的加载带宽需求放置 KV 块，并将写回、加载与计算流水化。

## 从哪里开始

- [experiments/](experiments/README.md)：按研究问题组织的实验、原始日志校验清单、绘图代码和 PDF。先看 [端到端实验](experiments/end-to-end/README.md)。
- [datasets/](datasets/README.md)：SWE、TraceLab 的来源、预处理、实际回放输入及校准 trace。
- [utils/](utils/README.md)：多个实验共用的运行器、判据表生成及分析工具。
- [tests/](tests/README.md)：独立的跨框架正确性验证。框架单测仍在原项目中。
- [docs/](docs/README.md)：[部署与回放](docs/benchmark.md)、[放置策略](docs/kv-placement.md)、[指标定义](docs/observability.md)。
- [backup/](backup/README.md)：历史实验的图件、绘图源码和说明，不含原始日志。

## 上游基线

五个项目均按普通子目录管理。`upstream/<目录名>` 指向将该上游快照导入本仓库的提交，不是原项目的提交号。

- `vllm-dev/`：vLLM 0.23.0。调度、块管理、策略、回放和模型适配。
- `lmcache-dev/`：LMCache 0.4.6。逐层加载、SSD loader、GPU connector。
- `Mooncake/`：Mooncake 0.3.10.post2。DRAM、SSD 存储后端。
- `dynamo-dev/`：Dynamo 1.3.1。Prefill / Decode 编排与信号传递。
- `sglang/`：[SGLang v0.5.23](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90)，上游提交 `297e54fd105e974cdf401e5b4d20253a22c16f90`。参考实现，不在上述实验的运行路径上。

```bash
git diff --stat upstream/vllm-dev HEAD -- vllm-dev
git diff --stat upstream/sglang HEAD -- sglang
git rev-parse upstream/sglang:sglang  # 6808ffdc5b74696986b08aa4fc41b35ed5a44b81
```

Mooncake 自身的两个 `extern/` 依赖仍是子模块，需要时运行 `git submodule update --init`。
项目代码和回放 trace 在 Git 中；原始下载与本地 `raw/` 归档单独保管。仅克隆代码无法直接重算 GPU 实验结果。
