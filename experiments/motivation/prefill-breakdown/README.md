# 图 5：LRU 的 prefill 时间拆分

Qwen3-30B-A3B-Instruct-2507，H20，1P1D、TP2、block 512，HBM 2361 块，DRAM 100 GiB/rank，SSD offload。2026-11-11/12 采集。输入是 `datasets/req-priority-trace/` 下的两份 trace，以 `-p 1` 回放。

在本目录运行 `python3 plot.py`。脚本读取 `raw/swereq-lru/` 和 `raw/tlreq-lru/` 的 `prefill-0.log.gz`，按 trace 行号匹配。计算 = `e2e - gpu_stall`；露出加载占比 = `sum(gpu_stall) / sum(e2e)`。SWE 5,252 条，TraceLab 2,267 条。输出 `lru_breakdown.pdf`。

早期请求优先级对照及当时配置见 [历史记录](../../../backup/placement/request-priority/README.md)。
