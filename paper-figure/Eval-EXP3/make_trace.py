"""Eval-EXP3's trace: Eval-EXP1-new's SWE trace with every session copied K
times, so K times as many sessions are alive at once and HBM / DRAM can hold
much less of what their next turns need.

    python3 make_trace.py <K> [--rpm 180] [--seed 0]

Writes, in this directory:
  exp3_swe_x<K>.jsonl          each line of ../Eval-EXP1-new/exp1new_swe.jsonl
                               K times in a row, copy c of session s named
                               "s#c" with every hash id + c * OFFSET (its own
                               prompts, its own system prompt)
  rpm/<rpm>/exp3_swe_x<K>.jsonl  the same lines with arrival timestamps (ms):
                               the warm-up lines (until every session kind's
                               first reuse) when LRU, one request at a time,
                               sends them in the simulation; then Poisson at
                               the rate (as ../Eval-EXP1-new/simulate_rpm.py)
  signal_exp3_swe_x<K>.json    the signal table (utils/placement_ab/
                               make_model_table.py, coeffs_q30_t1.json)
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "datasets/block-priority-trace"))
import sim_placement as sp  # noqa: E402

SOURCE = ROOT / "paper-figure/Eval-EXP1-new/exp1new_swe.jsonl"
COEFFS = HERE / "coeffs_q30_t1.json"
# Larger than any hash id in the source (synthetic ones start at 10,000,000).
OFFSET = 100_000_000
MAX_OUT = 16
PROF = sp.PROFILES["qwen3-30b"]
HBM, DRAM_GIB = 2361, 100


def expand(rows, k):
    if max(max(r["hash_ids"]) for r in rows) >= OFFSET:
        raise SystemExit("hash ids reach OFFSET")
    out = []
    for r in rows:
        for c in range(k):
            out.append(dict(r, session_id=f"{r['session_id']}#{c}",
                            hash_ids=[h + c * OFFSET for h in r["hash_ids"]]))
    return out


def warm_up(rows):
    """Lines before every session kind (warm / keep / hide) is first reused:
    the sessions alive from the start compute their first turns whole."""
    seen, first = set(), {}
    for i, r in enumerate(rows):
        kind = r["session_id"].split("-")[0]
        if r["session_id"] in seen:
            first.setdefault(kind, i)
        seen.add(r["session_id"])
    return max(first.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int)
    ap.add_argument("--rpm", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = expand([json.loads(x) for x in open(SOURCE)], a.k)
    name = f"exp3_swe_x{a.k}"
    path = HERE / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = HERE / f"signal_{name}.json"
    subprocess.run([sys.executable, str(ROOT / "utils/placement_ab/make_model_table.py"),
                    str(path), str(COEFFS), str(table), "--block", "512"], check=True)
    warm = warm_up(rows)
    nxt = json.load(open(table))
    capped = [dict(r, output_length=min(r["output_length"], MAX_OUT)) for r in rows]
    reqs = sp.make_reqs(capped, [nxt[str(i)]["next_suffix"] for i in range(len(rows))], PROF)
    M = sp.tm.TimeModel.load(str(COEFFS), PROF["block"])
    dram = int(sp.WATERMARK * DRAM_GIB / PROF["block_gib"])
    closed = sp.Sim("lru", reqs, M, HBM, dram, 16, sp.default_cost(14.0, PROF), PROF).run()
    rng = random.Random(a.seed)
    t = closed[warm]["sent"]
    arrivals = [r["sent"] for r in closed[:warm]]
    for _ in rows[warm:]:
        arrivals.append(t)
        t += rng.expovariate(a.rpm / 60000)
    out = HERE / "rpm" / str(a.rpm) / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(dict(r, timestamp=round(ms))) + "\n" for r, ms in zip(rows, arrivals)))
    print(f"{path.name}: {len(rows)} lines, {len(set(r['session_id'] for r in rows))} sessions, "
          f"{len(set(h for r in rows for h in r['hash_ids']))} distinct blocks; warm-up {warm} lines "
          f"(sent until {arrivals[warm] / 1e3:.0f} s); RPM {a.rpm}: replay {arrivals[-1] / 6e4:.1f} min -> "
          f"{out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
