"""Eval-EXP1-new under a request rate: TTFT mean and p99 per RPM for LRU,
Belady and KVPilot (blockwise, threshold 1%), one panel per trace and model.

    python3 plot_rpm.py

Reads raw-rpm/<swe|tracelab>/<model>/<rpm>/<arm>/ (benchmark.log,
prefill-0.log.gz). TTFT = prefill done - client send (queueing at the
prefill worker included), over the lines after the warm-up (simulate.py's),
matched across an RPM's arms by trace line. Prints every number on the
figures, the simulation's (sim_rpm.json, simulate_rpm.py) beside them, and
the paired differences of adjacent placements; writes

  exp1new-rpm-ttft-mean.pdf  mean TTFT
  exp1new-rpm-ttft-p99.pdf   p99 TTFT
"""
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

BATCH = 50  # requests per batch for the paired 95% intervals
DATASETS = (("swe", "SWE", 202), ("tracelab", "TraceLab", 96))
MODELS = (("q30", "Qwen3-30B"), ("q36f8", "Qwen3.6-FP8"), ("q38", "Qwen3.8"))
ARMS = (("lru", "LRU"), ("belady", "Belady"), ("exclb", "KVPilot"))
# Each panel's RPMs (README): LRU barely queueing to queueing heavily, evenly
# spaced; runs at other RPMs in raw-rpm/ (SWE Qwen3.6 400, 450) are left off.
RPMS = {("swe", "q36f8"): (100, 300, 500), ("swe", "q38"): (60, 180, 300),
        ("swe", "q30"): (60, 180, 300), ("tracelab", "q36f8"): (60, 150, 240),
        ("tracelab", "q38"): (40, 80, 120), ("tracelab", "q30"): (40, 70, 100)}
STYLE = {"lru": (SERIES[1], HATCHES[0]), "belady": (SERIES[2], HATCHES[1]), "exclb": (OURS, None)}

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+)")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(d):
    """line -> (ttft, prefill e2e, exposed load) of one run."""
    sent = {int(m[1]): float(m[2]) for line in open(d / "benchmark.log", errors="replace")
            if (m := OK.match(line))}
    out = {}
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        for m in PRE.finditer(line):
            k = int(m[2])
            if k in sent:
                out[k] = ((float(m[9]) - sent[k]) * 1e3, float(m[7]), float(m[8]))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def paired(a, b, keys):
    """Mean of a - b over keys and its 95% half-width from BATCH-request batch means."""
    d = [a[k][0] - b[k][0] for k in keys]
    nb = len(d) // BATCH
    means = [statistics.mean(d[i * BATCH:(i + 1) * BATCH]) for i in range(nb)]
    return statistics.mean(d), 1.96 * statistics.stdev(means) / nb ** 0.5


# stats[(ds, model)][rpm][arm] = (mean, p99)
stats = defaultdict(dict)
SIM = json.load(open(HERE / "sim_rpm.json")) if (HERE / "sim_rpm.json").exists() else {}
for ds, ds_name, warm in DATASETS:
    for model, model_name in MODELS:
        top = HERE / "raw-rpm" / ds / model
        if not top.is_dir():
            continue
        for rd in sorted((top / str(p) for p in RPMS[(ds, model)] if (top / str(p)).is_dir()),
                         key=lambda p: int(p.name)):
            runs = {a: load(rd / a) for a, _ in ARMS if (rd / a / "prefill-0.log.gz").exists()}
            if len(runs) < len(ARMS):
                print(f"\n{ds_name} / {model_name} / RPM {rd.name}: incomplete, have {sorted(runs)}")
                continue
            keys = sorted(k for k in set.intersection(*(set(r) for r in runs.values())) if k >= warm)
            print(f"\n{ds_name} / {model_name} / RPM {rd.name}: lines >= {warm}, {len(keys)} requests")
            s = {}
            sim = SIM.get(f"{ds}/{model}/{rd.name}", {})
            for a, label in ARMS:
                ttft = [runs[a][k][0] for k in keys]
                e2e = statistics.mean(runs[a][k][1] for k in keys)
                stall = statistics.mean(runs[a][k][2] for k in keys)
                s[a] = (statistics.mean(ttft), pct(ttft, .99))
                print(f"  {label:8s} TTFT mean {s[a][0]:7.1f} p50 {pct(ttft, .5):7.1f} p99 {s[a][1]:7.1f} ms "
                      f"({s[a][0] / s['lru'][0] * 100 - 100:+5.1f}% mean, {s[a][1] / s['lru'][1] * 100 - 100:+5.1f}% p99 "
                      f"vs LRU) | prefill e2e {e2e:6.1f}, exposed load {stall:5.1f}, queue + before prefill "
                      f"{s[a][0] - e2e:6.1f}"
                      + (f" | sim mean {sim[a][0]:7.1f} p99 {sim[a][2]:7.1f}" if a in sim else ""))
            for (slow, sl), (fast, fl) in zip(ARMS, ARMS[1:]):
                m, h = paired(runs[slow], runs[fast], keys)
                print(f"  {fl} faster than {sl} by {m:+.1f} +- {h:.1f} ms")
            stats[(ds, model)][int(rd.name)] = s


def figure(idx, ylabel, out):
    fig, axes = plt.subplots(len(DATASETS), len(MODELS), figsize=(FULL, 2 * PANEL_H + 0.9),
                             gridspec_kw={"wspace": 0.3, "hspace": 0.7})
    drawn, n = [], 0
    for r, (ds, ds_name, _) in enumerate(DATASETS):
        for c, (model, model_name) in enumerate(MODELS):
            ax = axes[r][c]
            s = stats.get((ds, model))
            if not s:
                ax.set_visible(False)
                continue
            rpms = sorted(s)
            w = 0.26
            for j, (a, label) in enumerate(ARMS):
                color, hatch = STYLE[a]
                vals = [s[p][a][idx] for p in rpms]
                ax.bar([x + (j - 1) * w for x in range(len(rpms))], vals, w, color=color, hatch=hatch,
                       edgecolor="black", linewidth=0.4, label=label)
            for x, p in enumerate(rpms):
                v, base = s[p]["exclb"][idx], s[p]["lru"][idx]
                ax.text(x + w, v, f"{v / base * 100 - 100:+.0f}%", ha="left", va="bottom", fontsize=5)
            ax.set_xticks(range(len(rpms)))
            ax.set_xticklabels([str(p) for p in rpms])
            ax.set_xlabel("RPM")
            ax.set_ylim(0, max(s[p]["lru"][idx] for p in rpms) * 1.15)
            ax.set_ylabel(ylabel)
            panel_label(ax, f"({'abcdef'[n]}) {ds_name}, {model_name}")
            drawn.append(ax)
            n += 1
    top_legend(fig, drawn[:1])
    fig.savefig(HERE / out, bbox_inches="tight")
    print(f"wrote {out}")


if stats:
    print()
    figure(0, "Mean TTFT (ms)", "exp1new-rpm-ttft-mean.pdf")
    figure(1, "P99 TTFT (ms)", "exp1new-rpm-ttft-p99.pdf")
