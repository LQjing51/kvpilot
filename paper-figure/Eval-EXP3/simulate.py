"""Simulated Eval-EXP3 on the expanded SWE traces (make_trace.py), Qwen3-30B
at default capacity (HBM 2361 blocks, DRAM 100 GiB/rank at watermark 0.9):

    python3 simulate.py [--ks 2] [--rpm 180] [--arms incp,exclu,exclw,exclr]

Each K needs its trace first (python3 make_trace.py <K> --rpm <rpm>).

Arms (datasets/block-priority-trace/sim_placement.py, plus two variants):
  incp   inclusive-penalty-reqwise
  exclu  exclusive-penalty-reqwise-unblocking: an admission short of HBM
         borrows held blocks for its loaded prefix (pipelined swap out / in)
  exclw  the same reserve, but a short admission waits for held blocks to be
         written to DRAM
  exclr  the same reserve, but a short admission drops held blocks without
         writing them (their KV is recomputed when next needed)

Prints per K each arm's TTFT, where the prompt came from (and the total hit
rate), the exclusive allocation stats, and the HBM / DRAM content at a few
steady-state lines: blocks in each, in both (replicas), and by the tier the
sessions need them in.
"""
import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "datasets/block-priority-trace"))
import sim_placement as sp  # noqa: E402
import make_trace as mt  # noqa: E402

PROF = mt.PROF


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


class Sim(sp.Sim):
    def __init__(self, arm, *a, snap_lines=(), **k):
        super().__init__({"exclw": "exclu", "exclr": "exclu"}.get(arm, arm), *a, **k)
        self.arm = arm
        if arm in ("exclw", "exclr"):
            # The reserve (set for exclu) stays; no lending.
            self.lend_ok = False
        self.admitting = False
        self.snap_lines = set(snap_lines)
        self.snaps = {}

    def step(self, q):
        self.admitting = True
        r = super().step(q)
        if q["i"] in self.snap_lines:
            self.snaps[q["i"]] = self.snapshot()
        return r

    def release(self, q, F, arrival):
        self.admitting = False
        return super().release(q, F, arrival)

    def demote(self, n, own, at):
        if self.arm == "exclr" and self.admitting:
            picked = self.pick(n, own)
            for c in picked:
                self.hdrop(c)
            self.stats["dropped"] += len(picked)
            return at, len(picked)
        return super().demote(n, own, at)

    def need(self, c):
        if c not in self.claim:
            return "none"
        if self.pending_claim(c):
            return "pending"
        return self.required(c) or "none"

    def snapshot(self):
        hbm, dram = set(self.hbm), set(self.dram)
        return {"hbm": len(hbm), "dram": len(dram), "both": len(hbm & dram),
                "hbm_need": Counter(self.need(c) for c in hbm),
                "dram_need": Counter(self.need(c) for c in dram),
                "dram_wanted": sum(1 for c in self.claim if self.need(c) == "DRAM"),
                "dram_wanted_in": sum(1 for c in self.claim if self.need(c) == "DRAM" and c in dram),
                "hbm_wanted": sum(1 for c in self.claim if self.need(c) == "HBM")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="2")
    ap.add_argument("--rpm", type=int, default=180)
    ap.add_argument("--arms", default="incp,exclu,exclw,exclr")
    a = ap.parse_args()
    M = sp.tm.TimeModel.load(str(mt.COEFFS), PROF["block"])
    dram_cap = int(sp.WATERMARK * mt.DRAM_GIB / PROF["block_gib"])
    for k in map(int, a.ks.split(",")):
        name = f"exp3_swe_x{k}"
        rows = [json.loads(x) for x in open(HERE / "rpm" / str(a.rpm) / f"{name}.jsonl")]
        table = json.load(open(HERE / f"signal_{name}.json"))
        warm = mt.warm_up(rows)
        capped = [dict(r, output_length=min(r["output_length"], mt.MAX_OUT)) for r in rows]
        reqs = sp.make_reqs(capped, [table[str(i)]["next_suffix"] for i in range(len(rows))], PROF)
        arrivals = [float(r["timestamp"]) for r in rows]
        print(f"\nK={k}: {len(rows)} lines, warm-up {warm}; HBM {mt.HBM}, DRAM {dram_cap} blocks; RPM {a.rpm}")
        lines = [warm + (len(rows) - warm) * f // 4 for f in (1, 2, 3)]
        for arm in a.arms.split(","):
            sim = Sim(arm, reqs, M, mt.HBM, dram_cap, 16, sp.default_cost(14.0, PROF), PROF, arrivals,
                      snap_lines=lines)
            recs = [r for r in sim.run() if r["i"] >= warm]
            n = sum(rows[r["i"]]["input_length"] for r in recs)
            hits = [sum(r[t] for r in recs) * PROF["block"] / n for t in ("hbm", "dram", "ssd")]
            ttft = [r["ttft"] for r in recs]
            print(f"  {arm:6s} TTFT {st.mean(ttft):6.1f} p90 {pct(ttft, .9):6.1f}  e2e "
                  f"{st.mean(r['e2e'] for r in recs):6.1f}  blocked {st.mean(r['blocked'] for r in recs):5.1f}  "
                  f"queue {st.mean(r['queue'] for r in recs):6.1f}  hits H/D/S "
                  + "/".join(f"{100 * h:4.1f}" for h in hits) + f" = {100 * sum(hits):4.1f}%  "
                  + " ".join(f"{s}={v}" for s, v in sorted(sim.stats.items())
                             if s in ("lend", "lent", "blocked", "demoted", "dropped", "reserve_demote", "spilled")))
            for line in lines:
                s = sim.snaps[line]
                print(f"    line {line}: HBM {s['hbm']} DRAM {s['dram']} both {s['both']} distinct "
                      f"{s['hbm'] + s['dram'] - s['both']} | HBM by need {dict(s['hbm_need'])} | DRAM by need "
                      f"{dict(s['dram_need'])} | DRAM-needed {s['dram_wanted']} ({s['dram_wanted_in']} in DRAM), "
                      f"HBM-needed {s['hbm_wanted']}")


if __name__ == "__main__":
    main()
