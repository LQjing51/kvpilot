"""Simulated TTFT of the four arms (LRU, CachedAttention, Belady, KVPilot) at
this figure's RPMs, before CachedAttention's runs: Eval-EXP1-new's traces,
capacities, coefficients and Poisson arrivals (simulate_rpm.py, seed 0),
datasets/block-priority-trace/sim_placement.py. Writes nothing.

    python3 simulate_ca.py [swe/q30 tracelab/q38 ...]   # default every panel

Per point and arm: mean / P90 TTFT over the lines after the warm-up, mean
prefill queueing and prefill time (also split: requests that queued behind
a prefill, and those that found the prefill side idle), the prompt tokens'
HBM / DRAM / SSD hits;
for CachedAttention also how many requests queued behind a prefill, the
chunks prefetched for them and the prefetches cut short by their start.
"""
import json
import random
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Eval-EXP1-new"))
import simulate as base  # noqa: E402

sp = base.sp
MODEL = {"q30": "qwen3-30b", "q36f8": "qwen3.6-fp8", "q38": "qwen3.8"}
RPMS = {("swe", "q30"): (60, 180, 300), ("swe", "q36f8"): (100, 300, 500),
        ("swe", "q38"): (60, 180, 300), ("tracelab", "q30"): (40, 70, 100),
        ("tracelab", "q36f8"): (60, 150, 240), ("tracelab", "q38"): (40, 80, 120)}
ARMS = (("lru", "LRU"), ("ca", "CachedAttention"), ("belady", "Belady"), ("exclb", "KVPilot"))


def main():
    panels = [tuple(p.split("/")) for p in sys.argv[1:]] or list(RPMS)
    for ds, m in panels:
        path = base.HERE / f"exp1new_{ds}.jsonl"
        model = MODEL[m]
        rows = [json.loads(x) for x in open(path)]
        live, warm = base.warm_up(rows)
        prof = sp.PROFILES[model]
        blocks, states, dram_gib = base.ss.CAP[model]
        hbm, dram = blocks + states * live, int(sp.WATERMARK * dram_gib / prof["block_gib"])
        M = sp.tm.TimeModel.load(str(base.HERE / f"coeffs_{m}_t1.json"), prof["block"])
        table = json.load(open(base.HERE / f"signal_{path.stem}{base.TABLE[model]}.json"))
        capped = [dict(r, output_length=min(r["output_length"], 16)) for r in rows]
        reqs = sp.make_reqs(capped, [table[str(i)]["next_suffix"] for i in range(len(rows))], prof)

        def run(arm, arrivals=None):
            sim = sp.Sim(arm, reqs, M, hbm, dram, 16, sp.default_cost(14.0, prof), prof, arrivals)
            return [r for r in sim.run() if r["i"] >= warm], sim.stats

        # The warm-up goes out as LRU sends it one at a time (simulate_rpm.py).
        closed = sp.Sim("lru", reqs, M, hbm, dram, 16, sp.default_cost(14.0, prof), prof).run()
        print(f"{ds} / {base.NAMES[model]}: warm-up {warm} lines, HBM {hbm}, DRAM {dram} blocks")
        for rpm in RPMS[(ds, m)]:
            rng = random.Random(0)
            t = closed[warm]["sent"]
            arrivals = [r["sent"] for r in closed[:warm]]
            for _ in rows[warm:]:
                arrivals.append(t)
                t += rng.expovariate(rpm / 60000)
            print(f"  RPM {rpm}")
            for arm, label in ARMS:
                rs, stats = run(arm, arrivals)
                ttft = [r["ttft"] for r in rs]
                tot = [sum(r[k] for r in rs) for k in ("hbm", "dram", "ssd")]
                prompt = sum(r["p"] + r["s"] for r in rs) / prof["block"]
                extra = ""
                if arm == "ca":
                    extra = (f"  queued {stats['ca_queued']}, prefetched {stats['ca_prefetched']} chunks,"
                             f" cut {stats['ca_prefetch_cut']}")
                queued = [r["e2e"] for r in rs if r["queue"] > 1]
                idle = [r["e2e"] for r in rs if r["queue"] <= 1]
                print(f"    {label:15s} TTFT mean {st.mean(ttft):7.1f} p90 {base.pct(ttft, .9):7.1f}"
                      f" | queue {st.mean(r['queue'] for r in rs):6.1f} prefill {st.mean(r['e2e'] for r in rs):6.1f}"
                      f" (queued {len(queued)}: {st.mean(queued):6.1f}, idle {len(idle)}: {st.mean(idle):6.1f})"
                      f" | hits HBM/DRAM/SSD " + "/".join(f"{100 * x / prompt:4.1f}" for x in tot) + "%" + extra)


if __name__ == "__main__":
    main()
