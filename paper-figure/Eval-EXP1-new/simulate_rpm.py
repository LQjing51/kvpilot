"""RPM runs of Eval-EXP1-new: writes the trace with arrival timestamps for one
model and simulates LRU / belady / blockwise on it.

    python3 simulate_rpm.py <swe|tracelab|swe_k<K>> <q30|q36f8|q38> <rpm,rpm,...> [--max-out 16]

swe_k<K>: exp1new_swe_k<K>.jsonl, the SWE trace with K sessions alive (README,
"Session 并发"); its signal table and RPM copies go by that name.
rpm/<model>/<rpm>/exp1new_<ds>.jsonl: the trace with `timestamp` (ms) set
(--minutes cuts it after the warm-up; the runs use whole traces).
Its warm-up lines (sessions' first turns compute their whole prompts) go out
when LRU sends them one at a time in the simulation, so they leave no
backlog; after them Poisson arrivals at the rate (seed 0). The file keeps
the trace's name so run_ab.sh finds the same signal tables (the next suffix
stays the trace's, whatever the decode outputs). Decode output is capped at
--max-out tokens (run_exp1new.sh RPM=... sets MAX_OUT the same).
Prints, per RPM and placement, the TTFT (prefill done - sent) mean / p50 /
p99 and the mean prefill queueing over the lines after the warm-up, and keeps
them in sim_rpm.json ("<ds>/<model>/<rpm>" -> arm -> [mean, p50, p99]) for
plot_rpm.py to set against the runs.
"""
import argparse
import json
import random
import statistics as st

import simulate as base

sp = base.sp
MODEL = {"q30": "qwen3-30b", "q36f8": "qwen3.6-fp8", "q38": "qwen3.8"}
ARMS = (("lru", "LRU"), ("belady", "belady"), ("exclb", "blockwise"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="swe / tracelab / swe_k<K>")
    ap.add_argument("model", choices=MODEL)
    ap.add_argument("rpms")
    ap.add_argument("--max-out", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="simulate only, write no trace")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="after the warm-up, keep at most rpm x minutes requests (0: all)")
    a = ap.parse_args()
    path = base.HERE / f"exp1new_{a.dataset}.jsonl"
    model = MODEL[a.model]
    rows = [json.loads(x) for x in open(path)]
    live, warm = base.warm_up(rows)
    prof = sp.PROFILES[model]
    blocks, states, dram_gib = base.ss.CAP[model]
    hbm, dram = blocks + states * live, int(sp.WATERMARK * dram_gib / prof["block_gib"])
    M = sp.tm.TimeModel.load(str(base.HERE / f"coeffs_{a.model}_t1.json"), prof["block"])
    table = json.load(open(base.HERE / f"signal_{path.stem}{base.TABLE[model]}.json"))
    capped = [dict(r, output_length=min(r["output_length"], a.max_out)) for r in rows]
    reqs = sp.make_reqs(capped, [table[str(i)]["next_suffix"] for i in range(len(rows))], prof)

    def run(arm, arrivals=None, n=len(rows)):
        sub = reqs if n == len(rows) else sp.make_reqs(capped[:n], [r["next_suffix"] for r in reqs[:n]], prof)
        return sp.Sim(arm, sub, M, hbm, dram, 16, sp.default_cost(14.0, prof), prof, arrivals).run()

    closed = run("lru")
    service = st.mean(r["e2e"] + r["blocked"] for r in closed if r["i"] >= warm)
    print(f"{a.dataset} / {base.NAMES[model]}: output capped at {a.max_out}, warm-up {warm} lines "
          f"(sent until {closed[warm]['sent'] / 1e3:.0f} s); LRU prefill {service:.1f} ms per request, "
          f"{60000 / service:.0f} RPM at most")
    sim_path = base.HERE / "sim_rpm.json"
    sims = json.load(open(sim_path)) if sim_path.exists() else {}
    for rpm in map(int, a.rpms.split(",")):
        # A low rate would take hours over the whole trace: keep its first
        # rpm x minutes requests after the warm-up (the replay's file is cut
        # the same, so Belady's next uses end there too).
        n = warm + (min(len(rows) - warm, round(rpm * a.minutes)) if a.minutes else len(rows) - warm)
        rng = random.Random(a.seed)
        t = closed[warm]["sent"]
        arrivals = [r["sent"] for r in closed[:warm]]
        for _ in rows[warm:n]:
            arrivals.append(t)
            t += rng.expovariate(rpm / 60000)
        out = base.HERE / "rpm" / a.model / str(rpm) / path.name
        if not a.dry_run:
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                f.writelines(json.dumps(dict(r, timestamp=round(ms))) + "\n" for r, ms in zip(rows[:n], arrivals))
        line, point = [], {}
        for arm, name in ARMS:
            recs = [r for r in run(arm, arrivals, n) if r["i"] >= warm]
            ttft = [r["ttft"] for r in recs]
            point[arm] = [round(st.mean(ttft), 1), round(base.pct(ttft, .5), 1), round(base.pct(ttft, .99), 1)]
            line.append(f"{name} {st.mean(ttft):6.1f}/{base.pct(ttft, .5):6.1f}/{base.pct(ttft, .99):7.1f}"
                        f" queue {st.mean(r['queue'] + r['blocked'] for r in recs):6.1f}")
        sims[f"{a.dataset}/{a.model}/{rpm}"] = point
        print(f"  RPM {rpm} (LRU utilization {rpm * service / 60000:.2f}, {n - warm} requests after the warm-up, "
              f"replay {t / 6e4:.1f} min): "
              + "  ".join(line) + f"  -> {out.relative_to(base.HERE)}")

    sim_path.write_text(json.dumps(sims, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
