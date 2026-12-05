"""Simulated LRU / belady / blockwise on the two Eval-EXP1-new traces and the
three models: TTFT, exposed load and where the prompt tokens come from.

    python3 simulate.py [thresh]   # default: the runs' 1%; prints the tables, writes sim_results.md
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "datasets/synthetic-trace"))
import sim_synth as ss  # noqa: E402

sp = ss.sp
TRACES = (("SWE", HERE / "exp1dram_swe.jsonl"), ("TraceLab", HERE / "exp1dram_tracelab.jsonl"))
MODELS = ("qwen3-30b", "qwen3.6-fp8", "qwen3.8")
NAMES = {"qwen3-30b": "Qwen3-30B-A3B TP2", "qwen3.6-fp8": "Qwen3.6-35B-A3B-FP8 TP2",
         "qwen3.8": "Qwen3.8-Flash-Next TP4"}
ARMS = (("lru", "LRU"), ("belady", "belady"), ("exclb", "blockwise"))
# The runs' time models (run_exp1new.sh): Figure3's coefficients with the
# blockwise threshold at 1%. An argument overrides the threshold.
COEFFS = {"qwen3-30b": "q30", "qwen3.6-fp8": "q36f8", "qwen3.8": "q38"}
# Each model's next suffix as its P side gets it: the signal table's (block
# aligned, a hybrid's last token left to D), not the trace's 512-token hashes.
TABLE = {"qwen3-30b": "", "qwen3.6-fp8": "_q36f8", "qwen3.8": "_q38"}


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def warm_up(rows):
    """Requests before every kind's sessions alive from the start have been
    reused once (their first turns compute the whole prompt)."""
    live = len(set(r["session_id"] for r in rows[: len(rows) // 4]))
    seen, rep = set(), {}
    for i, r in enumerate(rows):
        k = r["session_id"].split("-")[0]
        if r["session_id"] in seen:
            rep.setdefault(k, i)
        seen.add(r["session_id"])
    return live, max(live, max(rep.values()))


def main():
    thresh = float(sys.argv[1]) if len(sys.argv) > 1 else None
    out = []
    for ds, path in TRACES:
        rows = [json.loads(x) for x in open(path)]
        live, warm = warm_up(rows)
        out.append(f"## {ds}（{path.name}，{len(rows)} 条，预热 {warm} 条不计）\n")
        out.append("| 模型 | 策略 | TTFT avg | p50 | p99 | prefill 前 | prefill 计算 | exposed load avg | p99 | "
                   "占 TTFT | HBM | DRAM | SSD | 重算 | 回放 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for model in MODELS:
            prof = sp.PROFILES[model]
            blocks, states, dram = ss.CAP[model]
            M = sp.tm.TimeModel.load(str(HERE / f"coeffs_{COEFFS[model]}_t1.json"), prof["block"])
            if thresh is not None:
                M.thresh = thresh
            B = prof["block"]
            table = json.load(open(HERE / f"signal_{path.stem}{TABLE[model]}.json"))
            nxt = [table[str(i)]["next_suffix"] for i in range(len(rows))]
            reqs = sp.make_reqs(rows, nxt, prof)
            base = None
            for arm, name in ARMS:
                recs = [r for r in sp.Sim(arm, reqs, M, blocks + states * live,
                                          int(sp.WATERMARK * dram / prof["block_gib"]), 16,
                                          sp.default_cost(14.0, prof), prof).run() if r["i"] >= warm]
                ttft = [r["ttft"] for r in recs]
                exp = [M.e2e(r["p"], r["s"], r["dram"] * B, r["ssd"] * B) - M.compute(r["p"], r["s"])
                       for r in recs]
                n = sum(rows[r["i"]]["input_length"] for r in recs)
                hit = {k: sum(r[k] for r in recs) * B / n * 100 for k in ("hbm", "dram", "ssd")}
                t = st.mean(ttft)
                base = base or t
                gain = "" if arm == "lru" else f"（{t / base * 100 - 100:+.1f}%）"
                before = st.mean(r["ttft"] - r["e2e"] for r in recs)
                comp = st.mean(r["e2e"] for r in recs) - st.mean(exp)
                out.append(f"| {NAMES[model]} | {name} | {t:.1f}{gain} | {pct(ttft, .5):.1f} | "
                           f"{pct(ttft, .99):.1f} | {before:.1f} | {comp:.1f} | "
                           f"{st.mean(exp):.1f} | {pct(exp, .99):.1f} | "
                           f"{st.mean(exp) / t * 100:.1f}% | {hit['hbm']:.1f}% | {hit['dram']:.1f}% | "
                           f"{hit['ssd']:.1f}% | {100 - sum(hit.values()):.1f}% | "
                           f"{max(r['sent'] for r in recs) / 6e4:.0f} min |")
        out.append("")
    text = "\n".join(out)
    print(text)
    (HERE / "sim_results.md").write_text(
        f"# Eval-EXP1-new 模拟结果（blockwise 阈值 {(thresh or 0.01) * 100:g}%）\n\n由 `python3 simulate.py"
        f"{'' if thresh is None else f' {thresh:g}'}` 生成，"
        "口径见 README。时间单位 ms。\n\n" + text)


if __name__ == "__main__":
    main()
