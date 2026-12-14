"""Ablation: from Origin to KVPilot one step at a time, Eval-EXP1-new's SWE
trace, each model at three RPMs.

    python3 plot.py

Reads raw/<model>/<rpm>/<arm>/ (benchmark.log, prefill-0.log.gz), and with
raw-t5/ the maxHBM arms at a 5% bound (run.sh THRESH=5):

  origin   fixed suffix (the trace's mean next suffix) + maxHBM + blocking
  pred     + suffix prediction (the oracle next suffix)
  unblock  + unblocking (reserve, lend)
  minhbm   + LowerTierFirst (minHBM): KVPilot (exclusive-penalty-blockwise-unblocking),
           Eval-EXP1-new's run (raw-rpm/swe/<model>/<rpm>/exclb, copied)

TTFT = prefill done - client send, over the lines after the warm-up, matched
across the arms of a model and RPM by trace line. Prints every number on the figure, the
TTFT's parts (queue and the rest before the prefill, waiting for HBM, prefill
e2e, its exposed load), where the prompt tokens came from, and each step's
paired difference; writes ablation.pdf (mean TTFT, a panel per model, a
group per RPM; p90 printed only) and, the first three arms from raw-t5/ and
KVPilot's from raw/, ablation-t5.pdf.
"""
import gzip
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
RAW_T5 = HERE / "raw-t5"
WARM = 202  # Eval-EXP1-new's SWE warm-up (simulate.py)
BATCH = 50
MODELS = (("q30", "Qwen3-30B", (60, 180, 300)), ("q36f8", "Qwen3.6-FP8", (100, 300, 500)),
          ("q38", "Qwen3.8", (60, 180, 300)))
STEPS = (("origin", "Origin"), ("pred", "+ Prediction"), ("unblock", "+ Unblocking"), ("minhbm", "+ LowerTierFirst"))

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+) blocked=([\d.]+)ms")
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(d):
    """line -> request (ms; hbm / dram / ssd tokens) of one run."""
    sent = {int(m[1]): float(m[2]) for x in open(d / "benchmark.log", errors="replace") if (m := OK.match(x))}
    reqs, rid_line, ssd = {}, {}, defaultdict(int)
    for x in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        if "KVPilot" not in x:
            continue
        for m in RET.finditer(x):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        if m := PRE.search(x):
            k = int(m[2])
            if k in sent:
                rid_line[m[1]] = k
                reqs[k] = dict(ttft=(float(m[9]) - sent[k]) * 1e3, e2e=float(m[7]), stall=float(m[8]),
                               blocked=float(m[10]), prompt=int(m[3]), hbm=int(m[5]), loaded=int(m[6]))
    for rid, k in rid_line.items():
        r = reqs[k]
        r["ssd"] = min(ssd.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
    return reqs


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def paired(a, b, keys):
    """Mean of a - b TTFT over keys and its 95% half-width over batch means."""
    d = [a[k]["ttft"] - b[k]["ttft"] for k in keys]
    nb = len(d) // BATCH
    means = [st.mean(d[i * BATCH:(i + 1) * BATCH]) for i in range(nb)]
    return st.mean(d), 1.96 * st.stdev(means) / nb ** 0.5



def ablation(arm_dir, out, bound):
    """Every model and RPM with all four arms (arm_dir(model, rpm, arm)):
    print the numbers, draw `out`."""
    print(f"\n===== {out}: the maxHBM arms at {bound}, LowerTierFirst at 1%")
    # stats[model][rpm][arm] = (mean, p90)
    stats = {}
    for model, name, rpms in MODELS:
        for rpm in rpms:
            dirs = {a: arm_dir(model, rpm, a) for a, _ in STEPS}
            arms = [a for a, _ in STEPS if (dirs[a] / "prefill-0.log.gz").exists()]
            if len(arms) < len(STEPS):
                print(f"\n{name}, RPM {rpm}: have {arms}; skipped")
                continue
            runs = {a: load(dirs[a]) for a in arms}
            keys = sorted(k for k in set.intersection(*(set(runs[a]) for a in arms)) if k >= WARM)
            print(f"\n{name}, SWE, RPM {rpm}: lines >= {WARM}, {len(keys)} requests")
            s = {}
            for a, label in STEPS:
                v = [runs[a][k] for k in keys]
                ttft = [r["ttft"] for r in v]
                prompt = sum(r["prompt"] for r in v)
                s[a] = (st.mean(ttft), pct(ttft, .9))
                print(f"  {label:16s} TTFT mean {s[a][0]:6.1f} p50 {pct(ttft, .5):6.1f} p90 {s[a][1]:6.1f} p99 "
                      f"{pct(ttft, .99):7.1f} = queue/other {st.mean(r['ttft'] - r['e2e'] - r['blocked'] for r in v):6.1f}"
                      f" + HBM wait {st.mean(r['blocked'] for r in v):5.1f} + prefill {st.mean(r['e2e'] for r in v):6.1f}"
                      f" (exposed load {st.mean(r['stall'] for r in v):5.2f}) | hits HBM / DRAM / SSD "
                      + " / ".join(f"{100 * sum(r[t] for r in v) / prompt:4.1f}" for t in ("hbm", "dram", "ssd")))
            for (slow, sl), (fast, fl) in zip(STEPS, STEPS[1:]):
                m, hw = paired(runs[slow], runs[fast], keys)
                print(f"  {fl:16s} {-m:+6.1f} +- {hw:.1f} ms ({100 * (s[fast][0] / s[slow][0] - 1):+5.1f}% mean, "
                      f"{100 * (s[fast][1] / s[slow][1] - 1):+5.1f}% p90)")
            print(f"  KVPilot / Origin: {s['origin'][0] / s['minhbm'][0]:.2f}x mean, "
                  f"{s['origin'][1] / s['minhbm'][1]:.2f}x p90")
            stats.setdefault(model, {})[rpm] = s
    if not stats:
        return
    shown = [(m, n, [r for r in rpms if r in stats[m]]) for m, n, rpms in MODELS if m in stats]
    widths = [len(r) for _, _, r in shown]
    # Single column: a narrow panel per model, a two-row legend above.
    fig, axes = plt.subplots(1, len(shown), figsize=(COL * sum(widths) / 9, 1.3),
                             gridspec_kw={"wspace": 0.42, "width_ratios": widths}, squeeze=False)
    w = 0.84 / len(STEPS)
    for c, (model, name, rpms) in enumerate(shown):
        ax = axes[0][c]
        top = 0
        for g, rpm in enumerate(rpms):
            vals = [stats[model][rpm][a][0] for a, _ in STEPS]
            top = max(top, max(vals))
            for j, v in enumerate(vals):
                color, hatch = (OURS, None) if j == len(STEPS) - 1 else (BASELINES[j], HATCHES[j])
                ax.bar(g + (j - (len(STEPS) - 1) / 2) * w, v, w, color=color, hatch=hatch, edgecolor="black",
                       linewidth=0.25, label=STEPS[j][1] if c == 0 and g == 0 else None)
            ax.annotate(f"{vals[0] / vals[-1]:.2f}\u00d7", (g, max(vals)), xytext=(0, 1.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=OURS)
        ax.set_ylim(0, 1.22 * top)
        ax.set_xticks(range(len(rpms)), [str(x) for x in rpms], fontsize=6)
        ax.tick_params(axis="y", labelsize=6, pad=1.5)
        ax.tick_params(axis="x", pad=1.5)
        ax.set_xlim(-0.55, len(rpms) - 0.45)
        ax.set_title(name, fontsize=6.5, pad=1.5)
    axes[0][0].set_ylabel("Mean TTFT (ms)", labelpad=1)
    fig.supxlabel("RPM", fontsize=7, y=-0.07)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2, fontsize=6,
               handlelength=1.1, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1, labelspacing=0.25)
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"\nwrote {out}")


ablation(lambda m, r, a: RAW / m / str(r) / a, "ablation.pdf", "1%")
if RAW_T5.is_dir():
    ablation(lambda m, r, a: (RAW if a == "minhbm" else RAW_T5) / m / str(r) / a, "ablation-t5.pdf", "5%")
