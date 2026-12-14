"""Per-request wait vs pipeline: TTFT breakdown per prefix and suffix.

    python3 plot.py

Reads raw/<ideal|wait|pipeline|prealloc>/ (benchmark.log, prefill-0.log.gz) and
raw/cells_<trace>.json (the test requests' lines); prints every number on the
figure, per cell (median over the repeats: a service's first load from DRAM
is slow) and per request, and writes ttft-breakdown.pdf.

Per test request, times in ms:
  compute        prefill e2e - gpu_stall
  exposed load   gpu_stall (ideal, wait); pipeline (with or without prealloc):
                 the ideal run's for the same cell, at most its own gpu_stall
  exposed store  wait: blocked= (waiting for held blocks to be written to
                 DRAM); pipeline: gpu_stall - exposed load, split into the
                 lent blocks' PutStart (allocating their DRAM replicas on the
                 forward thread before the load, slower TP rank) and the rest
                 (their copy)
  other          TTFT - e2e - blocked: the frontend and the lookup (hashing the
                 prompt, asking Mooncake for every prefix chunk's replicas),
                 the same in every arm; printed, not drawn
The bars are e2e + blocked (TTFT without `other`).
"""
import gzip
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

RAW = HERE / "raw"
ARMS = (("ideal", "Ideal", "perreq_ideal"), ("wait", "Wait", "perreq"), ("pipeline", "Pipeline", "perreq"),
        ("prealloc", "Pipeline + prealloc", "perreq"))
PIPELINES = ("pipeline", "prealloc")
BLOCK, RESERVE = 512, 16
# The trace also has suffix 4096; the figure leaves it out.
SUFFIXES = (64, 256, 1024)

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+) blocked=([\d.]+)ms")
EVICT = re.compile(r"KVPilot exclusive evict req=(\S+) blocks=(\d+) .*?put_start_ms=([\d.]+) copied_ms=([\d.]+)"
                   r"(?: failed=\d+ prealloc=(\d+))?")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(arm, trace):
    """Test line -> request dict, over the cells of `trace`."""
    d = RAW / arm
    cells = {int(k): v for k, v in json.load(open(RAW / f"cells_{trace}.json")).items()}
    sent = {int(m[1]): float(m[2]) for x in open(d / "benchmark.log", errors="replace") if (m := OK.match(x))}
    out, rid_line, lent = {}, {}, defaultdict(list)
    for x in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        if m := EVICT.search(x):
            lent[m[1]].append((int(m[2]), float(m[3]), float(m[4]), int(m[5] or 0)))
        elif (m := PRE.search(x)) and int(m[2]) in cells:
            k = int(m[2])
            rid_line[m[1]] = k
            out[k] = dict(cells[k], ttft=(float(m[9]) - sent[k]) * 1e3, e2e=float(m[7]), stall=float(m[8]),
                          blocked=float(m[10]), prompt=int(m[3]), new=int(m[4]), hit=int(m[5]),
                          loaded=int(m[6]))
    for rid, k in rid_line.items():
        ev = lent.get(rid, [])
        out[k]["lent"] = max((b for b, _, _, _ in ev), default=0)
        out[k]["put_ms"] = max((p for _, p, _, _ in ev), default=0.0)
        out[k]["prealloc"] = min((n for _, _, _, n in ev), default=0)
    missing = set(cells) - set(out)
    if missing:
        raise SystemExit(f"{arm}: no prefill line for test lines {sorted(missing)[:5]}...")
    return out


runs = {arm: load(arm, trace) for arm, _, trace in ARMS if (RAW / arm / "prefill-0.log.gz").exists()}
by_cell = {arm: defaultdict(list) for arm in runs}
for arm, reqs in runs.items():
    for r in reqs.values():
        by_cell[arm][(r["prefix"], r["suffix"])].append(r)
prefixes = sorted({p for p, _ in next(iter(by_cell.values()))})
suffixes = [s for s in SUFFIXES if any(c[1] == s for c in next(iter(by_cell.values())))]

print("per request: arm prefix suffix rep | TTFT e2e stall blocked | hit / loaded tokens | lent blocks (of them "
      "preallocated), PutStart ms")
for arm, reqs in runs.items():
    for k in sorted(reqs):
        r = reqs[k]
        short = r["prefix"] // BLOCK + -(-r["suffix"] // BLOCK) - RESERVE
        flag = "" if r["hit"] == 0 and r["loaded"] == r["prefix"] else "  <- prefix not all from DRAM"
        print(f"  {arm:8s} {r['prefix'] // 1024:2d}K {r['suffix']:4d} {r['rep']} | {r['ttft']:7.1f} {r['e2e']:7.1f} "
              f"{r['stall']:6.1f} {r['blocked']:6.1f} | {r['hit']}/{r['loaded']} | short {max(short, 0)}, lent "
              f"{r['lent']} ({r['prealloc']}), put {r['put_ms']:.1f}{flag}")

mean = {arm: {c: {k: st.median(r[k] for r in rs) for k in ("ttft", "e2e", "stall", "blocked", "put_ms")}
              for c, rs in cells.items()} for arm, cells in by_cell.items()}
parts = {}
print("\nper cell, median over repeats (ms): compute + exposed load + exposed store (copy + PutStart) + other "
      "= TTFT")
for p in prefixes:
    for s in suffixes:
        c = (p, s)
        line = []
        for arm, label, _ in ARMS:
            if arm not in mean:
                continue
            m = mean[arm][c]
            comp = m["e2e"] - m["stall"]
            if arm in PIPELINES and "ideal" in mean:
                load_ = min(m["stall"], mean["ideal"][c]["stall"])
                alloc = min(m["put_ms"], m["stall"] - load_)
                copy = m["stall"] - load_ - alloc
            else:
                load_, copy, alloc = m["stall"], m["blocked"], 0.0
            other = m["ttft"] - m["e2e"] - m["blocked"]
            parts[(arm, c)] = (comp, load_, copy, alloc, other)
            line.append(f"{label} {m['ttft']:6.1f} = {comp:6.1f} + {load_:5.1f} + {copy + alloc:5.1f} "
                        f"({copy:4.1f} + {alloc:4.1f}) + {other:5.1f}")
        print(f"  {p // 1024:2d}K / {s:4d}: " + " | ".join(line))

# One panel per suffix; per prefix a bar per arm, stacked compute / exposed
# load / exposed store / other; arms told apart by hatch.
COMPS = (("Compute", COMPUTE), ("Exposed load", LOAD), ("Exposed store", VIOLET),
         ("Store allocation", MAGENTA))
HATCH = {"ideal": "....", "wait": "////", "pipeline": "\\\\\\\\", "prealloc": None}
arms = [(a, label) for a, label, _ in ARMS if a in mean]
fig, axes = plt.subplots(1, len(suffixes), figsize=(FULL, 1.55), gridspec_kw={"wspace": 0.32})
w = 0.8 / len(arms)
for ax, s in zip(axes, suffixes):
    for j, (arm, label) in enumerate(arms):
        for i, p in enumerate(prefixes):
            x = i + (j - (len(arms) - 1) / 2) * w
            bottom = 0
            for v, (name, color) in zip(parts[(arm, (p, s))][:len(COMPS)], COMPS):
                ax.bar(x, v, w, bottom=bottom, color=color, hatch=HATCH[arm], edgecolor="black", linewidth=0.3)
                bottom += v
    ax.set_ylim(0, 1.08 * max(sum(parts[(a, (p, s))][:len(COMPS)]) for a, _ in arms for p in prefixes))
    ax.set_xticks(range(len(prefixes)), [f"{p // 1024}K" for p in prefixes])
    ax.set_xlim(-0.6, len(prefixes) - 0.4)
    ax.set_title(f"Suffix {s}", fontsize=7, pad=2)
    ax.set_xlabel("Prefix", labelpad=1)
axes[0].set_ylabel("TTFT (ms)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black", lw=0.3) for _, c in COMPS] + \
          [plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=0.3, hatch=HATCH[a]) for a, _ in arms]
labels = [n for n, _ in COMPS] + [label for _, label in arms]
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=len(labels),
           handlelength=1.2, handletextpad=0.3, columnspacing=0.9)
fig.savefig(HERE / "ttft-breakdown.pdf")
plt.close(fig)
print("wrote ttft-breakdown.pdf")
