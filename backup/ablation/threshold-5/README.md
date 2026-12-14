# Eval-EXP-ablation（历史实验）

旧目录：`paper-figure/Eval-EXP-ablation/`。仅保留说明、出图源码及已有图件；下文为当时记录，旧路径、依赖和采集命令不再维护。此处不含原始日志。

# 消融：从 Origin 一步步加到 KVPilot

- `ablation.pdf`：每个模型一个 panel、三档 RPM，每档四根柱子（平均 TTFT；P90 只打印），依次加 suffix 预测、unblocking、LowerTierFirst（minHBM），蓝色是 KVPilot 相对 Origin 的加速比
- `ablation-t5.pdf`：同上，前三个臂的 safe 界改成 5%（`raw-t5/`，三个模型、三档 RPM），LowerTierFirst 仍是 EXP1 的 1%

| 臂 | suffix | 放置 | HBM 不够时 | run_ab |
|---|---|---|---|---|
| `origin`（Origin） | 固定：trace 的 next suffix 均值 | maxHBM | 阻塞：不留预留、不借块，等写回 | `exclbmb` + `AB_TABLE` |
| `pred` | 预测（oracle next suffix） | maxHBM | 阻塞 | `exclbmb` |
| `unblock` | 预测 | maxHBM | 预留 + 借块（pipeline） | `exclbm` |
| `minhbm`（LowerTierFirst，KVPilot） | 预测 | minHBM | 预留 + 借块 | Eval-EXP1-new 的 `raw-rpm/swe/<model>/<rpm>/exclb`，原样拷贝到 `raw/<model>/<rpm>/minhbm` |

## 配置

- 2026-11-30，Taiji-GPU-2，HEAD `1dc6136` 之上未提交的改动：`vllm-dev/vllm/v1/core/{kvpilot_exclusive,kvpilot_placement,kvpilot_blockwise,kv_cache_manager}.py`（`kv_cache_manager.free` 只把已结束的请求交给 KVPilot：阻塞臂在混合模型上会抢占，原来会崩；Qwen3.6 RPM 300 的 `origin`、`pred` 和 Qwen3.8 RPM 180 的 `origin` 是修复后重跑的）、`vllm-dev/vllm/v1/core/sched/scheduler.py`、`lmcache-dev/lmcache/v1/kvpilot_exclusive.py`、`lmcache-dev/lmcache/integration/vllm/vllm_v1_adapter.py`、`utils/placement_ab/{run_ab.sh,make_model_table.py}`；`minhbm` 是 Eval-EXP1-new 当时的代码（2026-11-25），这些改动在默认开关下不改变它的行为
- trace、容量、时间模型同 Eval-EXP1-new 的 RPM 实验（`run_exp1new.sh`）：SWE（`Eval-EXP1-new/rpm/<model>/<rpm>/exp1new_swe.jsonl`），1P1D，decode 输出截到 16 token，阈值 1%（`Eval-EXP1-new/coeffs_<model>_t1.json`）
  - Qwen3-30B-A3B TP2，RPM 60 / 180 / 300，HBM 2361 块，DRAM 100 GiB/rank
  - Qwen3.6-35B-A3B-FP8 TP2，RPM 100 / 300 / 500，HBM 787 + 3×90 块，DRAM 21 GiB/rank
  - Qwen3.8-Flash-Next-FP8 TP4，RPM 60 / 180 / 300，HBM 1180 + 4×90 块，DRAM 27 GiB/rank
- maxHBM：`KVPILOT_BLOCKWISE_LAYOUT=maxhbm`，同一目标下 HBM 最多（不放 DRAM，HBM 最少、其余全放 SSD 仍 safe）；阻塞：`KVPILOT_EXCL_BLOCKING=1`；不开副本预申请
- 5% 的三个臂：`THRESH=5`，P 端读 `coeffs_<model>_t5.json`（1% 那份只把 `thresh` 改成 0.05），判据表不变（P 端只用它的 next suffix 和有没有下一轮），日志在 `raw-t5/<model>/<rpm>/<arm>/`
- 固定 suffix 的判据表 `signal_exp1new_swe{,_q36f8,_q38}_mean.json`：均值 904 / 1373 / 1151 token

## 复现

```bash
# 判据表（本地）
E=../Eval-EXP1-new T=../../utils/placement_ab/make_model_table.py
python3 $T $E/exp1new_swe.jsonl $E/coeffs_q30_t1.json signal_exp1new_swe_mean.json --block 512 --fixed-suffix mean
python3 $T $E/exp1new_swe.jsonl $E/coeffs_q36f8_t1.json signal_exp1new_swe_q36f8_mean.json --block 1536 --drops-last --fixed-suffix mean
python3 $T $E/exp1new_swe.jsonl $E/coeffs_q38_t1.json signal_exp1new_swe_q38_mean.json --block 1024 --drops-last --fixed-suffix mean
# GPU 上，每个模型每档 RPM 一次，三个臂依次跑
for m in q30:180 q36f8:300 q38:180 q30:300 q36f8:500 q38:300 q30:60 q36f8:100 q38:60; do
  RPM=${m#*:} bash run.sh ${m%:*} > /root/abl-${m%:*}-${m#*:}.log 2>&1
done
# 5%：for m in q36f8:300 q36f8:500 q36f8:100 q30:180 q38:180 q30:300 q38:300 q30:60 q38:60; do THRESH=5 RPM=${m#*:} bash run.sh ${m%:*}; done
# 本地：raw/<model>/<rpm>/minhbm = Eval-EXP1-new/raw-rpm/swe/<model>/<rpm>/exclb
python3 plot.py
```

## 口径

- TTFT = `KVPilot prefill ... done=` − replay 的 `sent=`，预热之后（行号 ≥ 202）、各臂共有的行
- 等 HBM = `blocked=`；prefill = `e2e=`；exposed load = `gpu_stall=`；queue/other = TTFT − e2e − blocked
- 命中：HBM = `hit=`，DRAM / SSD = `dram=` 按 `prelookup retrieve ... ssd_tokens=` 拆
- 每一步的配对差：同一行 TTFT 之差，95% 区间按 50 条一批的批均值算
