"""Eval-EXP1 final: mean and P90 TTFT vs RPM for LRU, CachedAttention, Belady
and KVPilot (blockwise, threshold 1%) on the two traces and three models; and,
for SWE at RPM 300, the TTFT CDF, where the prompt tokens came from, and the
load against the compute per request.

    python3 plot.py
    python3 plot.py --cache-hit-only

Reads raw/<swe|tracelab>/<q30|q36f8|q38>/<rpm>/<lru|ca|belady|exclb>/
(benchmark.log, prefill-0.log.gz). TTFT = prefill done - client send
(queueing at the prefill worker included), over the lines after the warm-up,
matched across an RPM's arms by trace line. A panel is drawn once all its
RPMs x arms are in raw/; CachedAttention, added later, joins a panel once all
its RPMs have it (and the SWE RPM 300 figures once every model has it).
Prints every number on the figures and the paired differences of adjacent
placements; writes

  ttft-mean-p90-vs-rpm.pdf          mean TTFT over P90 TTFT, per model its two traces
  exposed-load-vs-rpm.pdf           exposed load (gpu_stall) over prefill e2e, same panels
  ttft-cdf-swe-rpm300.pdf           TTFT CDF, one panel per model
  cache-hit-swe-rpm300.pdf          prompt tokens hit in HBM / DRAM / SSD (LRU simulated
                                    with warm-DRAM sessions, raw/sim-lru-hits-*.json)
  load-vs-compute-per-request-swe-rpm300-qwen3-30b.pdf
                                    per request on Qwen3-30B, load time over compute time
  exposed-load-per-request-swe-rpm300-qwen3-30b-{linear,piecewise,power}.pdf
                                    per request on Qwen3-30B, exposed load (gpu_stall),
                                    axes linear / squeezed piecewise linearly / by a power
  exposed-load-per-request-swe-rpm300-qwen3-30b-panels.pdf
                                    the same on linear axes, a panel per policy
"""
import argparse
import gzip
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

BATCH = 50  # requests per batch for the paired 95% intervals
# Warm-up: the lines before every session class is first reused (sessions'
# first turns compute their whole prompts), left out.
DATASETS = (("swe", "SWE", 202), ("tracelab", "TraceLab", 96))
MODELS = (("q30", "Qwen3-30B"), ("q36f8", "Qwen3.6-35B"), ("q38", "Qwen3.8-Flash-125B"))
ARMS = (("lru", "LRU"), ("ca", "CachedAttention"), ("belady", "Belady"), ("exclb", "KVPilot"))
# Arms a panel is drawn without.
OPTIONAL = {"ca"}
RPMS = {("swe", "q30"): (60, 180, 300), ("swe", "q36f8"): (100, 300, 500),
        ("swe", "q38"): (60, 180, 300), ("tracelab", "q30"): (40, 70, 100),
        ("tracelab", "q36f8"): (60, 150, 240), ("tracelab", "q38"): (40, 80, 120)}
STYLE = {"lru": (SERIES[1], HATCHES[0]), "belady": (SERIES[2], HATCHES[1]),
         "ca": (SERIES[3], HATCHES[2]), "exclb": (OURS, None)}
# The per-request figures: one trace and one RPM all three models ran.
FOCUS = ("swe", 300)
TIERS = (("hbm", "HBM", HBM, "//"), ("dram", "DRAM", DRAM, "\\\\"), ("ssd", "SSD", SSD, "xx"))

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+)")
# One line per TP rank, each counting the same tokens.
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
LOAD = re.compile(rf"KVPilot load req=(\S+) tokens=(\d+) {NOT_NEXT}load=([\d.]+)ms")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(d):
    """line -> dict(ttft, e2e, stall, prompt, new, hbm, dram, ssd, load) of one
    run, times in ms. hbm: prompt tokens hit in HBM; dram / ssd: loaded from
    there; new: computed; load: the load's own duration (slowest TP rank),
    whether the compute hid it or not; stall: the part it did not (gpu_stall)."""
    sent = {int(m[1]): float(m[2]) for line in open(d / "benchmark.log", errors="replace")
            if (m := OK.match(line))}
    out, rid_line, ssd, ld = {}, {}, defaultdict(int), defaultdict(float)
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        for m in RET.finditer(line):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        for m in LOAD.finditer(line):
            ld[m[1]] = max(ld[m[1]], float(m[3]))
        for m in PRE.finditer(line):
            k = int(m[2])
            if k in sent:
                rid_line[m[1]] = k
                out[k] = dict(ttft=(float(m[9]) - sent[k]) * 1e3, e2e=float(m[7]), stall=float(m[8]),
                              prompt=int(m[3]), new=int(m[4]), hbm=int(m[5]), loaded=int(m[6]))
    for rid, k in rid_line.items():
        r = out[k]
        r["ssd"] = min(ssd.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
        r["load"] = ld.get(rid, 0.0)
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def paired(a, b, keys):
    """Mean of a - b over keys and its 95% half-width from BATCH-request batch means."""
    d = [a[k]["ttft"] - b[k]["ttft"] for k in keys]
    nb = len(d) // BATCH
    means = [statistics.mean(d[i * BATCH:(i + 1) * BATCH]) for i in range(nb)]
    return statistics.mean(d), 1.96 * statistics.stdev(means) / nb ** 0.5


def plot_cache_hits(focus, focus_keys, tag):
    # LRU from the warm-DRAM simulation, the other policies as run.
    arms = [(a, label) for a, label in ARMS if all(a in focus[m] for m, _ in MODELS)]
    with open(HERE / "raw" / f"sim-lru-hits-exp1dram-{tag}.json") as source:
        sim_lru = json.load(source)
    width, plot_height = 3.5, 0.89
    bottom_margin, top_margin = 0.67, 0.20
    height = plot_height + bottom_margin + top_margin
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.135, right=0.99, bottom=bottom_margin / height,
                        top=1 - top_margin / height)
    policy_step, angle = 1.1, 35
    group_step = len(arms) * policy_step + 0.4
    for group, (model, model_name) in enumerate(MODELS):
        keys = focus_keys[model]
        for j, (a, label) in enumerate(arms):
            run = focus[model][a]
            prompt = sum(run[k]["prompt"] for k in keys)
            ran = [sum(run[k][t] for k in keys) / prompt for t, *_ in TIERS]
            shares = [sim_lru[model][t] for t, *_ in TIERS] if a == "lru" else ran
            bottom = 0.0
            for v, (t, name, color, hatch) in zip(shares, TIERS):
                ax.bar(group * group_step + j * policy_step, v, 0.8, bottom=bottom, color=color,
                       hatch=hatch, edgecolor="black", linewidth=0.4,
                       label=name if group == j == 0 else None)
                bottom += v
            for what, vs in ((("simulated, warm DRAM", shares), ("run, not drawn", ran)) if a == "lru"
                             else (("run", ran),)):
                print(f"  {model_name:12s} {label:15s} HBM / DRAM / SSD hits "
                      + " / ".join(f"{100 * v:4.1f}" for v in vs)
                      + f"% of prompt tokens, {100 * (1 - sum(vs)):.1f}% computed ({what})")
    ax.set_xticks([g * group_step + j * policy_step
                   for g in range(len(MODELS)) for j in range(len(arms))],
                  [label for _ in MODELS for _, label in arms],
                  rotation=angle, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, (len(MODELS) - 1) * group_step + (len(arms) - 1) * policy_step + 0.6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Cache hit rate", labelpad=2)
    legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3,
                       handlelength=1.2, handletextpad=0.3, columnspacing=1,
                       borderaxespad=0.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Match rpm_grid: model labels sit axes.labelpad below the policy labels.
    pt = fig.dpi / 72
    low = min(label.get_window_extent(renderer).y0 for label in ax.get_xticklabels())
    labels = []
    for group, (_, model_name) in enumerate(MODELS):
        mid = group * group_step + (len(arms) - 1) * policy_step / 2
        x = fig.transFigure.inverted().transform(ax.transData.transform((mid, 0)))[0]
        labels.append(fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / fig.bbox.height,
                               model_name, ha="center", va="top",
                               fontsize=plt.rcParams["axes.labelsize"]))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Tilted labels are parallel lines policy_step apart along x.
    gap = (ax.transData.transform((policy_step, 0))[0] - ax.transData.transform((0, 0))[0]) / pt
    if gap * math.sin(math.radians(angle)) < 1.2 * plt.rcParams["xtick.labelsize"]:
        raise ValueError("Cache-hit policy labels overlap")
    for label in labels + ax.get_xticklabels() + ax.get_yticklabels() + legend.get_texts() + [ax.yaxis.label]:
        box = label.get_window_extent(renderer)
        if not (0 <= box.x0 < box.x1 <= fig.bbox.width
                and 0 <= box.y0 < box.y1 <= fig.bbox.height):
            raise ValueError(f"Label outside figure: {label.get_text()}")
    out = f"cache-hit-{tag}.pdf"
    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cache-hit-only", action="store_true",
                    help="regenerate only the cache-hit figure")
args = parser.parse_args()
if args.cache_hit_only:
    ds, rpm = FOCUS
    warm = next(warm for dataset, _, warm in DATASETS if dataset == ds)
    cache_focus, cache_keys = {}, {}
    for model, _ in MODELS:
        d = HERE / "raw" / ds / model / str(rpm)
        runs = {a: load(d / a) for a, _ in ARMS
                if a not in OPTIONAL or (d / a / "prefill-0.log.gz").exists()}
        cache_focus[model] = runs
        cache_keys[model] = sorted(k for k in set.intersection(*(set(r) for r in runs.values()))
                                  if k >= warm)
    plot_cache_hits(cache_focus, cache_keys, f"{ds}-rpm{rpm}")
    sys.exit(0)


# ---- mean and P90 TTFT vs RPM ----

# stats[(ds, model)][rpm][arm] = {mean, p90} TTFT and exposed (exposed load
# over prefill e2e, both summed over the requests), finished panels only
stats = {}
# focus[model][arm] = the run at FOCUS, focus_keys[model] = its lines
focus, focus_keys = {}, {}
for ds, ds_name, warm in DATASETS:
    for model, model_name in MODELS:
        dirs = [HERE / "raw" / ds / model / str(p) for p in RPMS[(ds, model)]]
        ran = {a for a, _ in ARMS if all((d / a / "prefill-0.log.gz").exists() for d in dirs)}
        if not ran >= {a for a, _ in ARMS} - OPTIONAL:
            print(f"{ds_name} / {model_name}: not drawn, missing "
                  + ", ".join(a for a, _ in ARMS if a not in ran and a not in OPTIONAL))
            continue
        arms = [(a, label) for a, label in ARMS if a in ran]
        stats[(ds, model)] = {}
        for d in dirs:
            runs = {a: load(d / a) for a, _ in arms}
            keys = sorted(k for k in set.intersection(*(set(r) for r in runs.values())) if k >= warm)
            print(f"\n{ds_name} / {model_name} / RPM {d.name}: lines >= {warm}, {len(keys)} requests")
            s = {}
            for a, label in arms:
                ttft = [runs[a][k]["ttft"] for k in keys]
                e2e = statistics.mean(runs[a][k]["e2e"] for k in keys)
                stall = statistics.mean(runs[a][k]["stall"] for k in keys)
                s[a] = {"mean": statistics.mean(ttft), "p90": pct(ttft, .9)}
                print(f"  {label:15s} TTFT " + ", ".join(
                          f"{m} {s[a][m]:7.1f} ({s[a][m] / s['lru'][m] * 100 - 100:+5.1f}%)" for m in s[a])
                      + f" ms (vs LRU) | p50 {pct(ttft, .5):7.1f} | prefill e2e {e2e:6.1f}, "
                      f"exposed load {stall:5.1f} ({100 * stall / e2e:4.1f}% of it), "
                      f"queue + before prefill {s[a]['mean'] - e2e:6.1f}")
                s[a]["exposed"] = stall / e2e
            for (slow, sl), (fast, fl) in zip(arms, arms[1:]):
                m, h = paired(runs[slow], runs[fast], keys)
                print(f"  {fl} faster than {sl} by {m:+.1f} +- {h:.1f} ms")
            stats[(ds, model)][int(d.name)] = s
            if (ds, int(d.name)) == FOCUS:
                focus[model], focus_keys[model] = runs, keys


LEGEND = dict(handlelength=1.2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)


def legend_above(ax):
    """One row of the axes' handles just above it."""
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(lab), **LEGEND)


def legend_over(fig, axes, above=0.0):
    """One row of the axes' handles (every label once, in ARMS order) above a
    row of axes, `above` points higher (over column titles)."""
    seen = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    order = {label: i for i, (_, label) in enumerate(ARMS)}
    lab = sorted(seen, key=lambda label: order.get(label, len(order)))
    h = [seen[label] for label in lab]
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    y = axes[0].get_position().y1 + above / 72 / fig.get_figheight()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, y), ncol=len(lab), **LEGEND)


def draw(ax, s, metric):
    """Bars of one TTFT statistic: a group per RPM, a bar per placement."""
    s = {p: {a: v[metric] for a, v in arms.items()} for p, arms in s.items()}
    rpms = sorted(s)
    arms = [(a, label) for a, label in ARMS if a in s[rpms[0]]]
    w = 0.9 / len(arms)
    for j, (a, label) in enumerate(arms):
        color, hatch = STYLE[a]
        ax.bar([x + (j - (len(arms) - 1) / 2) * w for x in range(len(rpms))], [s[p][a] for p in rpms], w,
               color=color, hatch=hatch, edgecolor="black", linewidth=0.4, label=label)
    ax.set_xticks(range(len(rpms)), [str(p) for p in rpms])
    ax.set_xlim(-0.6, len(rpms) - 0.4)
    ax.set_ylim(0, max(max(s[p].values()) for p in rpms) * 1.12)


def rpm_grid(out, rows, height):
    """Bars vs RPM, a row per (statistic, y label, y formatter): per model
    (named once below) its two traces side by side; the rows share each
    column's RPMs."""
    cols = [(m, ds, ds_name) for m, _ in MODELS for ds, ds_name, _ in DATASETS]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(FULL, height), squeeze=False,
                             gridspec_kw={"wspace": 0.36, "hspace": 0.1})
    fig.subplots_adjust(left=0.06, right=0.995)
    for r, (metric, ylabel, fmt) in enumerate(rows):
        for c, (model, ds, ds_name) in enumerate(cols):
            ax = axes[r][c]
            if r == 0:
                ax.set_title(ds_name, fontsize=7, pad=2)
            if (ds, model) not in stats:
                ax.set_visible(False)
                continue
            draw(ax, stats[(ds, model)], metric)
            if fmt:
                ax.yaxis.set_major_formatter(fmt)
            if r < len(rows) - 1:
                ax.tick_params(labelbottom=False)
        axes[r][0].set_ylabel(ylabel)
    # Each model's name once under its columns, axes.labelpad below the tick
    # labels; "RPM" left of the first column's tick labels.
    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    W, H = fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi
    low = min(t.get_window_extent(rend).y0 for ax in axes[-1] for t in ax.get_xticklabels() if t.get_text())
    n = len(DATASETS)
    for i, (_, model_name) in enumerate(MODELS):
        x = (axes[-1][i * n].get_position().x0 + axes[-1][i * n + n - 1].get_position().x1) / 2
        fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / H, model_name, ha="center", va="top",
                 fontsize=plt.rcParams["axes.labelsize"])
    first = [t.get_window_extent(rend) for t in axes[-1][0].get_xticklabels() if t.get_text()]
    fig.text((min(b.x0 for b in first) - plt.rcParams["axes.labelpad"] * pt) / W,
             (sum(b.y0 + b.y1 for b in first) / 2 / len(first)) / H, "RPM", ha="right", va="center",
             fontsize=plt.rcParams["xtick.labelsize"])
    legend_over(fig, list(axes[0]), above=10)
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


if stats:
    print()
    rpm_grid("ttft-mean-p90-vs-rpm.pdf", (("mean", "Mean TTFT (ms)", None), ("p90", "P90 TTFT (ms)", None)), 2.2)
    rpm_grid("exposed-load-vs-rpm.pdf", (("exposed", "Exposed load\n(% of prefill)", PercentFormatter(1.0, decimals=0)),),
             1.3)

# ---- SWE at RPM 300: TTFT CDF, cache hits, load vs compute per request ----

def xlabel_under(fig, axes, text):
    """One x label centred under a row of axes, axes.labelpad below their
    tick labels."""
    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    low = min(t.get_window_extent(rend).y0 for ax in axes for t in ax.get_xticklabels() if t.get_text())
    x = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / (fig.get_figheight() * fig.dpi), text,
             ha="center", va="top", fontsize=plt.rcParams["axes.labelsize"])


if len(focus) == len(MODELS):
    tag = f"{FOCUS[0]}-rpm{FOCUS[1]}"
    print(f"\n{dict((d, n) for d, n, _ in DATASETS)[FOCUS[0]]} at RPM {FOCUS[1]}")
    # The arms every model ran at FOCUS.
    arms = [(a, label) for a, label in ARMS if all(a in focus[m] for m, _ in MODELS)]

    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.5, 1.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (model, model_name) in zip(axes, MODELS):
        keys = focus_keys[model]
        for j, (a, label) in enumerate(arms):
            xs = sorted(focus[model][a][k]["ttft"] for k in keys)
            ys = [(n + 1) / len(xs) for n in range(len(xs))]
            marks = [int(q * (len(xs) - 1)) for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
            ax.plot(xs, ys, color=STYLE[a][0], marker=MARKERS[j], markevery=marks, label=label,
                    drawstyle="steps-post")
            print(f"  {model_name:12s} {label:15s} TTFT p10 / p50 / p90 / p99 "
                  + " / ".join(f"{pct(xs, q):7.1f}" for q in (.1, .5, .9, .99)) + " ms")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(model_name, fontsize=7, pad=2)
        lo, hi = ax.get_xlim()
        if math.floor(math.log10(hi)) - math.ceil(math.log10(lo)) < 1:
            # Fewer than two decades in range: label 1-3-10 (near even on a log axis).
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
    axes[0].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("CDF")
    axes[1].set_xlabel("TTFT (ms)")
    legend_over(fig, list(axes), above=10)
    out = f"ttft-cdf-{tag}.pdf"
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")

    plot_cache_hits(focus, focus_keys, tag)

    # Per request on Qwen3-30B: the load's own time over the compute time,
    # requests sorted by it; above 1x the GPU waited on the load, 0 no load.
    model, model_name = MODELS[0]
    clip = 4.0  # y axis top: a larger ratio is drawn at it
    keys = focus_keys[model]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.5 * len(arms) / 3, 1.05), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (a, label) in zip(axes, arms):
        run = focus[model][a]
        r = sorted(run[k]["load"] / (run[k]["e2e"] - run[k]["stall"]) for k in keys)
        x = [(i + 0.5) / len(r) for i in range(len(r))]
        y = [min(v, clip) for v in r]
        ax.fill_between(x, y, 1, where=[v > 1 for v in y], color=WAIT, linewidth=0, step="mid")
        ax.fill_between(x, y, 1, where=[v <= 1 for v in y], color=COMPUTE, alpha=0.55, linewidth=0, step="mid")
        ax.plot(x, y, color="black", linewidth=0.6, drawstyle="steps-mid")
        ax.axhline(1, color="black", linewidth=0.6)
        over = sum(1 for v in r if v > 1) / len(r)
        none = sum(1 for k in keys if run[k]["load"] == 0) / len(r)
        under = 1 - over - none
        ax.text(0.04, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        print(f"  {model_name} {label:15s} load > compute {100 * over:4.1f}% / 0 < load <= compute "
              f"{100 * under:4.1f}% / no load {100 * none:4.1f}% of requests; load / compute max {r[-1]:.1f}x")
    axes[0].set_ylim(-0.05, clip)
    axes[0].set_yticks(range(int(clip) + 1))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}\u00d7"))
    axes[0].set_ylabel("Load / compute")
    xlabel_under(fig, list(axes), "Request percentile")
    out = f"load-vs-compute-per-request-{tag}-{model_name.lower()}.pdf"
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")

    # Per request on Qwen3-30B: its exposed load, each policy's requests sorted
    # by it, the policies overlaid in ARMS order so KVPilot is in front; a
    # request with none (no load) is at 0. Once on linear axes; then twice with
    # both axes squeezed where little is drawn (low percentiles, high ms) to
    # spread KVPilot's few ms, piecewise linearly and by a power.
    exposed = {a: sorted(focus[model][a][k]["stall"] for k in keys) for a, _ in arms}
    for a, label in arms:
        r = exposed[a]
        shown = [v for v in r if v > 0]
        print(f"  {model_name} {label:15s} exposed load {sum(r):,.0f} ms in total"
              + (f" ({100 * sum(r) / sum(exposed['lru']) - 100:+.1f}% vs LRU)" if a != "lru" else "")
              + f"; none in {100 * (1 - len(shown) / len(r)):4.1f}% of requests, the rest p50 / p90 / max "
              f"{pct(shown, .5):.1f} / {pct(shown, .9):.1f} / {shown[-1]:.1f} ms")
    top = max(r[-1] for r in exposed.values()) * 1.05

    def piecewise(xp, fp):
        return lambda v: np.interp(v, xp, fp), lambda v: np.interp(v, fp, xp)

    root = (lambda v: np.sqrt(np.clip(v, 0, None)), np.square)
    same = (lambda v: v, lambda v: v)
    # name: (x scale, x ticks, y scale, y ticks)
    scales = {"linear": (same, [0, 0.5, 1], same, [0, 100, 200, 300]),
              "piecewise": (piecewise([0, 0.5, 1], [0, 0.3, 1]), [0, 0.5, 0.75, 1],
                            piecewise([0, 40, top], [0, 0.5, 1]), [0, 20, 40, 100, 200, 300]),
              "power": (root[::-1], [0, 0.5, 0.75, 0.9, 1], root, [0, 10, 50, 100, 200, 300])}
    x = [(i + 0.5) / len(keys) for i in range(len(keys))]
    for name, (xscale, xticks, yscale, yticks) in scales.items():
        fig, ax = plt.subplots(figsize=(1.6, 1.6))
        ax.set_box_aspect(1)
        for a, label in arms:
            ax.fill_between(x, exposed[a], 0, step="mid", color=STYLE[a][0], linewidth=0, label=label)
        # Every edge over every fill, so each policy's stays visible.
        for a, _ in arms:
            ax.plot(x, exposed[a], color="black", linewidth=0.6, drawstyle="steps-mid")
        ax.set_xscale("function", functions=xscale)
        ax.set_yscale("function", functions=yscale)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel("Exposed load (ms)")
        ax.set_xlabel("Request percentile")
        ax.legend(loc="upper left", **dict(LEGEND, handlelength=1.0, borderaxespad=0.3))
        out = f"exposed-load-per-request-{tag}-{model_name.lower()}-{name}.pdf"
        fig.savefig(HERE / out)
        plt.close(fig)
        print(f"wrote {out}")

    # The same on linear axes, a panel per policy as the load / compute figure,
    # each with its total and the change from LRU's.
    fig, axes = plt.subplots(1, len(arms), figsize=(3.5 * len(arms) / 3, 1.05), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (a, label) in zip(axes, arms):
        ax.fill_between(x, exposed[a], 0, color=WAIT, linewidth=0, step="mid")
        ax.plot(x, exposed[a], color="black", linewidth=0.6, drawstyle="steps-mid")
        ax.text(0.04, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        change = ("baseline" if a == "lru"
                  else f"{100 * sum(exposed[a]) / sum(exposed['lru']) - 100:.1f}%".replace("-", "\u2212"))
        ax.text(0.5, 0.5, f"GPU stalls\n{sum(exposed[a]):,.0f} ms\n({change})", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.5, linespacing=1.3)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylim(-top / 80, top)
    axes[0].set_yticks(range(0, int(top) + 1, 100))
    axes[0].set_ylabel("Exposed\nload (ms)")
    xlabel_under(fig, list(axes), "Request percentile")
    out = f"exposed-load-per-request-{tag}-{model_name.lower()}-panels.pdf"
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")
