"""Ablation of KVPilot's placement on Qwen3-30B, simulated: inclusive-penalty-
reqwise (incp), exclusive-penalty-reqwise-unblocking (exclu) and exclusive-
penalty-blockwise-unblocking (exclb), with LRU and belady for reference, at
the HBM and DRAM pools both scaled by each factor.

    python3 simulate_ablation.py <swe|tracelab> [--scales 1,0.8,0.5,0.2] [--rpms 60,180,300]

Arrivals are the runs' timestamped traces (rpm/q30/<rpm>/exp1new_<ds>.jsonl,
simulate_rpm.py), the same at every scale. Prints per scale and RPM each
arm's TTFT mean / p90, prefill e2e, the prefill worker's utilization (time
from start to done over the arrival span) and where the prompt came from,
then the paired TTFT differences incp -> exclu -> exclb (mean +- 95% half-
width over 50-request batch means); keeps them in sim_ablation.json
("<ds>/<scale>/<rpm>" -> {arm: {...}, "gap": {...}}).
"""
import argparse
import json
import statistics as st

import simulate as base
import simulate_rpm as srpm

sp = base.sp
ARMS = ("lru", "belady", "incp", "exclu", "exclb")
GAPS = (("incp", "exclu"), ("exclu", "exclb"))
RPMS = {"swe": "60,180,300", "tracelab": "40,70,100"}


def ci(d, batch=50):
    nb = len(d) // batch
    means = [st.mean(d[i * batch:(i + 1) * batch]) for i in range(nb)]
    return st.mean(d), 1.96 * st.stdev(means) / nb ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=srpm.DS)
    ap.add_argument("--scales", default="1,0.8,0.5,0.2")
    ap.add_argument("--rpms")
    a = ap.parse_args()
    model, short = srpm.MODEL["q30"], "q30"
    path = base.HERE / srpm.DS[a.dataset]
    rows = [json.loads(x) for x in open(path)]
    live, warm = base.warm_up(rows)
    prof = sp.PROFILES[model]
    blocks, states, dram_gib = base.ss.CAP[model]
    hbm0, dram0 = blocks + states * live, int(sp.WATERMARK * dram_gib / prof["block_gib"])
    M = sp.tm.TimeModel.load(str(base.HERE / f"coeffs_{short}_t1.json"), prof["block"])
    table = json.load(open(base.HERE / f"signal_{path.stem}{base.TABLE[model]}.json"))
    capped = [dict(r, output_length=min(r["output_length"], 16)) for r in rows]
    reqs = sp.make_reqs(capped, [table[str(i)]["next_suffix"] for i in range(len(rows))], prof)
    out_path = base.HERE / "sim_ablation.json"
    sims = json.load(open(out_path)) if out_path.exists() else {}
    for rpm in map(int, (a.rpms or RPMS[a.dataset]).split(",")):
        timed = [json.loads(x) for x in open(base.HERE / "rpm" / short / str(rpm) / srpm.DS[a.dataset])]
        if [r["session_id"] for r in timed] != [r["session_id"] for r in rows]:
            raise SystemExit(f"rpm/{short}/{rpm}: not the trace's lines")
        arrivals = [float(r["timestamp"]) for r in timed]
        span = arrivals[-1] - arrivals[warm]
        for scale in map(float, a.scales.split(",")):
            hbm, dram = int(hbm0 * scale), int(dram0 * scale)
            point, res = {}, {}
            print(f"\n{a.dataset} / Qwen3-30B / pool {scale:g}x (HBM {hbm}, DRAM {dram} blocks) / RPM {rpm}: "
                  f"lines >= {warm}")
            for arm in ARMS:
                recs = {r["i"]: r for r in sp.Sim(arm, reqs, M, hbm, dram, 16, sp.default_cost(14.0, prof), prof,
                                                  arrivals).run() if r["i"] >= warm}
                res[arm] = recs
                v = list(recs.values())
                ttft = [r["ttft"] for r in v]
                n = sum(rows[i]["input_length"] for i in recs)
                p = {"mean": round(st.mean(ttft), 1), "p90": round(base.pct(ttft, .9), 1),
                     "e2e": round(st.mean(r["e2e"] for r in v), 1),
                     "util": round(sum(r["ttft"] - r["queue"] for r in v) / span, 3)}
                p.update({k: round(sum(r[k] for r in v) * prof["block"] / n, 4) for k in ("hbm", "dram", "ssd")})
                point[arm] = p
                print(f"  {arm:7s} TTFT mean {p['mean']:7.1f}  p90 {p['p90']:7.1f}  prefill e2e {p['e2e']:6.1f}  "
                      f"util {p['util']:.2f}  HBM/DRAM/SSD " + "/".join(f"{100 * p[k]:4.1f}"
                                                                         for k in ("hbm", "dram", "ssd")) + "%")
            keys = sorted(res["lru"])
            point["gap"] = {}
            for x, y in GAPS:
                m, h = ci([res[x][k]["ttft"] - res[y][k]["ttft"] for k in keys])
                point["gap"][f"{x}-{y}"] = [round(m, 1), round(h, 1)]
                print(f"  {y} faster than {x} by {m:+7.1f} +- {h:5.1f} ms ({m / point[x]['mean'] * 100:+5.1f}%)")
            sims[f"{a.dataset}/{scale:g}/{rpm}"] = point
            out_path.write_text(json.dumps(sims, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
