"""Where LRU's prompt tokens come from (HBM / DRAM / SSD) on one trace at one
RPM, simulated for the three models with simulate_rpm.py's arrivals.

    python3 hits_rpm.py <swe|tracelab> <rpm> [out.json]

Prints LRU / belady / blockwise; out.json gets LRU's shares of the prompt
tokens after the warm-up: {"q30": {"hbm": .., "dram": .., "ssd": ..}, ...}.
"""
import argparse
import json
import random

import simulate as base
import simulate_rpm as srpm

sp = base.sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=srpm.DS)
    ap.add_argument("rpm", type=int)
    ap.add_argument("out", nargs="?")
    ap.add_argument("--max-out", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    path = base.HERE / srpm.DS[a.dataset]
    rows = [json.loads(x) for x in open(path)]
    live, warm = base.warm_up(rows)
    n = sum(r["input_length"] for r in rows[warm:])
    lru = {}
    for short, model in srpm.MODEL.items():
        prof = sp.PROFILES[model]
        blocks, states, dram_gib = base.ss.CAP[model]
        hbm, dram = blocks + states * live, int(sp.WATERMARK * dram_gib / prof["block_gib"])
        M = sp.tm.TimeModel.load(str(base.HERE / f"coeffs_{short}_t1.json"), prof["block"])
        table = json.load(open(base.HERE / f"signal_{path.stem}{base.TABLE[model]}.json"))
        capped = [dict(r, output_length=min(r["output_length"], a.max_out)) for r in rows]
        reqs = sp.make_reqs(capped, [table[str(i)]["next_suffix"] for i in range(len(rows))], prof)

        def run(arm, arrivals=None):
            return sp.Sim(arm, reqs, M, hbm, dram, 16, sp.default_cost(14.0, prof), prof, arrivals).run()

        closed = run("lru")
        rng = random.Random(a.seed)
        t = closed[warm]["sent"]
        arrivals = [r["sent"] for r in closed[:warm]]
        for _ in rows[warm:]:
            arrivals.append(t)
            t += rng.expovariate(a.rpm / 60000)
        print(f"{a.dataset} / {base.NAMES[model]} / RPM {a.rpm}: lines >= {warm}")
        for arm, name in srpm.ARMS:
            recs = [r for r in run(arm, arrivals) if r["i"] >= warm]
            hit = {k: sum(r[k] for r in recs) * prof["block"] / n for k in ("hbm", "dram", "ssd")}
            print(f"  {name:9s} HBM / DRAM / SSD hits "
                  + " / ".join(f"{100 * v:4.1f}" for v in hit.values())
                  + f"% of prompt tokens, {100 * (1 - sum(hit.values())):.1f}% computed")
            if arm == "lru":
                lru[short] = {k: round(v, 4) for k, v in hit.items()}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(lru, f, indent=1)
            f.write("\n")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
