"""Eval-EXP1-Final's 18 points with the batched arms: mean / P90 TTFT
(plot.py's measure: prefill done - send, lines after the warm-up, matched
across the arms present). Batched arms (strata, exclbb) from
Eval-EXP1-batch/raw/<ds>/<model>/<rpm>/<arm>/."""
import gzip
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "Eval-EXP1-Final/raw"
BATCH = ROOT / "Eval-EXP1-batch/raw"
DATASETS = (("swe", 202), ("tracelab", 96))
MODELS = ("q30", "q36f8", "q38")
RPMS = {("swe", "q30"): (60, 180, 300), ("swe", "q36f8"): (100, 300, 500),
        ("swe", "q38"): (60, 180, 300), ("tracelab", "q30"): (40, 70, 100),
        ("tracelab", "q36f8"): (60, 150, 240), ("tracelab", "q38"): (40, 80, 120)}
COLS = (("lru", "LRU", FINAL), ("ca", "CA", FINAL), ("belady", "Belady", FINAL),
        ("exclb", "KVPilot", FINAL), ("strata", "Strata", BATCH), ("exclbb", "KVPilot+b", BATCH))
NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+)")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(d):
    sent = {int(m[1]): float(m[2]) for l in open(d / "benchmark.log", errors="replace") if (m := OK.match(l))}
    out = {}
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        for m in PRE.finditer(line):
            k = int(m[2])
            if k in sent:
                out[k] = (float(m[9]) - sent[k]) * 1e3
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


print(f"{'point':22s} | " + " | ".join(f"{l:>13s}" for _, l, _ in COLS))
for ds, warm in DATASETS:
    for m in MODELS:
        for rpm in RPMS[(ds, m)]:
            runs = {}
            for a, _, base in COLS:
                d = base / ds / m / str(rpm) / a
                if (d / "prefill-0.log.gz").exists():
                    runs[a] = load(d)
            if "strata" not in runs and "exclbb" not in runs:
                continue
            # A run cut short (fewer lines) would shrink the common set: match
            # each batched arm with the batch-1 arms on its own lines.
            base_keys = set.intersection(*(set(runs[a]) for a in ("lru", "belady", "exclb")))
            cells = []
            for a, _, _ in COLS:
                if a not in runs:
                    cells.append(f"{'-':>13s}")
                    continue
                keys = sorted(k for k in base_keys & set(runs[a]) if k >= warm)
                t = [runs[a][k] for k in keys]
                short = "*" if len(keys) < len([k for k in base_keys if k >= warm]) else " "
                cells.append(f"{st.mean(t):6.0f}/{pct(t, .9):5.0f}{short}")
            print(f"{ds:8s} {m:5s} {rpm:4d}       | " + " | ".join(cells))
print("mean/P90 ms; * = that arm has fewer lines than the batch-1 arms")
