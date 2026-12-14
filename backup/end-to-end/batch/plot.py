"""Eval-EXP1 with Strata: its Algorithm 1 forms batches, so KVPilot runs
batched here too (the figures' KVPilot is that run), next to the batch-1
baselines of Eval-EXP1-Final.

    python3 plot.py

Reads this directory's raw/<swe|tracelab>/<q30|q36f8|q38>/<rpm>/<strata|exclbb>/
and Eval-EXP1-Final's raw/.../<lru|ca|belady>/ (the same points, same traces;
not copied here, they are 500 MB). Prints every number on the figures and
writes

  ttft-mean-p90-vs-rpm.pdf          mean TTFT over P90 TTFT, per model its two traces
  exposed-load-swe-q30-rpm60.pdf    exposed load per request (ms), one panel
  cache-hit-swe-q30-rpm60.pdf       prompt tokens hit in HBM / DRAM / SSD, one panel

The last two are single-column panels of one point (SWE, Qwen3-30B, RPM 60).
"""
import gzip
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

BATCH1 = HERE.parent / "Eval-EXP1-Final" / "raw"
BATCHED = HERE / "raw"
# Warm-up: the lines before every session class is first reused, left out.
DATASETS = (("swe", "SWE", 202), ("tracelab", "TraceLab", 96))
MODELS = (("q30", "Qwen3-30B"), ("q36f8", "Qwen3.6-35B"), ("q38", "Qwen3.8-Flash-125B"))
ARMS = (("lru", "LRU", BATCH1), ("ca", "CachedAttention", BATCH1),
        ("belady", "Belady", BATCH1), ("strata", "Strata", BATCHED),
        ("exclbb", "KVPilot", BATCHED))
STYLE = {"lru": (SERIES[1], HATCHES[0]), "ca": (SERIES[2], HATCHES[1]),
         "belady": (SERIES[3], HATCHES[2]), "strata": (SERIES[4], HATCHES[3]),
         "exclbb": (OURS, None)}
RPMS = {("swe", "q30"): (60, 180, 300), ("swe", "q36f8"): (100, 300, 500),
        ("swe", "q38"): (60, 180, 300), ("tracelab", "q30"): (40, 70, 100),
        ("tracelab", "q36f8"): (60, 150, 240), ("tracelab", "q38"): (40, 80, 120)}
FOCUS = ("swe", "q30", 60)  # the two single-panel figures
TIERS = (("hbm", "HBM", HBM, "//"), ("dram", "DRAM", DRAM, "\\\\"), ("ssd", "SSD", SSD, "xx"))

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+)")
# One line per TP rank, each counting the same tokens.
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
# A batched step loads several requests at once and reports them joined by '+'.
LOAD = re.compile(r"KVPilot load req=(\S+) tokens=")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load(d):
    """(line -> dict(ttft, e2e, stall, prompt, new, hbm, dram, ssd), groups of
    lines loaded in one step) of a run, times in ms. hbm: prompt tokens hit in
    HBM; dram / ssd: loaded from there; new: computed; stall: the load time
    the compute did not hide (gpu_stall)."""
    sent = {int(m[1]): float(m[2]) for line in open(d / "benchmark.log", errors="replace")
            if (m := OK.match(line))}
    out, rid_line, ssd, shared = {}, {}, defaultdict(int), []
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        for m in RET.finditer(line):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        for m in LOAD.finditer(line):
            if "+" in m[1]:
                shared.append(m[1].split("+"))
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
    groups = [sorted({rid_line[r] for r in g if r in rid_line}) for g in shared]
    return out, [g for g in groups if len(g) > 1]


def exposed(run, groups, keys):
    """Mean exposed load per request (ms). A step several prefills loaded in
    charges each of them its whole stall, so the requests of one batched load
    count once (LMCache reports them as one load)."""
    keyset, seen, total = set(keys), set(), 0.0
    for g in groups:
        g = [k for k in g if k in keyset]
        if len(g) < 2 or any(k in seen for k in g):
            continue
        seen.update(g)
        total += max(run[k]["stall"] for k in g)
    total += sum(run[k]["stall"] for k in keys if k not in seen)
    return total / len(keys), len(seen)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


# ---- read every point ----

# stats[(ds, model)][rpm][arm] = mean / p90 TTFT and exposed load per request
stats = {}
focus, focus_keys = {}, {}  # the runs at FOCUS, per model
for ds, ds_name, warm in DATASETS:
    for model, model_name in MODELS:
        stats[(ds, model)] = {}
        for rpm in RPMS[(ds, model)]:
            runs = {a: load(base / ds / model / str(rpm) / a) for a, _, base in ARMS}
            keys = sorted(k for k in set.intersection(*(set(r) for r, _ in runs.values()))
                          if k >= warm)
            print(f"\n{ds_name} / {model_name} / RPM {rpm}: lines >= {warm}, {len(keys)} requests")
            s = {}
            for a, label, _ in ARMS:
                run, groups = runs[a]
                ttft = [run[k]["ttft"] for k in keys]
                e2e = statistics.mean(run[k]["e2e"] for k in keys)
                mean_stall, batched = exposed(run, groups, keys)
                naive = statistics.mean(run[k]["stall"] for k in keys)
                s[a] = {"mean": statistics.mean(ttft), "p90": pct(ttft, .9), "exposed": mean_stall}
                print(f"  {label:16s} TTFT " + ", ".join(
                          f"{m} {s[a][m]:7.1f} ({s[a][m] / s['lru'][m] * 100 - 100:+6.1f}%)"
                          for m in ("mean", "p90"))
                      + f" ms (vs LRU) | prefill {e2e:6.1f} | exposed load {mean_stall:6.2f} ms/req"
                      + (f" (per request {naive:6.2f}, {batched} in shared steps)" if batched else ""))
            stats[(ds, model)][rpm] = s
            if (ds, model, rpm) == FOCUS:
                focus = {a: runs[a][0] for a, _, _ in ARMS}
                focus_keys = keys

# ---- bars vs RPM ----

LEGEND = dict(handlelength=1.2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)


def legend_over(fig, axes, above=0.0):
    """One row of the axes' handles (every label once, in ARMS order) above a
    row of axes, `above` points higher."""
    seen = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    order = {label: i for i, (_, label, _) in enumerate(ARMS)}
    lab = sorted(seen, key=lambda label: order.get(label, len(order)))
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    y = axes[0].get_position().y1 + above / 72 / fig.get_figheight()
    fig.legend([seen[label] for label in lab], lab, loc="lower center",
               bbox_to_anchor=((x0 + x1) / 2, y), ncol=len(lab), **LEGEND)


def draw(ax, s, metric):
    """A group of bars per RPM, a bar per placement."""
    rpms = sorted(s)
    w = 0.92 / len(ARMS)
    ax.set_ylim(0, max(v[metric] for p in rpms for v in s[p].values()) * 1.12)
    for j, (a, label, _) in enumerate(ARMS):
        color, hatch = STYLE[a]
        ax.bar([x + (j - (len(ARMS) - 1) / 2) * w for x in range(len(rpms))],
               [s[p][a][metric] for p in rpms], w, color=color, hatch=hatch,
               edgecolor="black", linewidth=0.4, label=label)
    ax.set_xticks(range(len(rpms)), [str(p) for p in rpms])
    ax.set_xlim(-0.6, len(rpms) - 0.4)


def tilted_arms(ax, angle=35, step=1.0):
    """Policy names under the bars, tilted; raises if they would overlap."""
    ax.set_xticks([j * step for j in range(len(ARMS))], [label for _, label, _ in ARMS],
                  rotation=angle, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.6 * step, (len(ARMS) - 1 + 0.6) * step)
    ax.figure.canvas.draw()
    # Tilted labels are parallel lines `step` apart along x.
    pt = ax.figure.dpi / 72
    gap = (ax.transData.transform((step, 0))[0] - ax.transData.transform((0, 0))[0]) / pt
    if gap * math.sin(math.radians(angle)) < 1.2 * plt.rcParams["xtick.labelsize"]:
        raise ValueError("Policy labels overlap")


def shown(ax):
    """The axes' drawn labels: the locator also makes tick labels outside the
    view limits, which are never drawn."""
    lo, hi = ax.get_ylim()
    return ([t for t in ax.get_xticklabels() if t.get_text()]
            + [t for v, t in zip(ax.get_yticks(), ax.get_yticklabels()) if lo <= v <= hi]
            + [ax.yaxis.label])


def inside_figure(fig, texts):
    fig.canvas.draw()
    for t in texts:
        box = t.get_window_extent(fig.canvas.get_renderer())
        if not (0 <= box.x0 < box.x1 <= fig.bbox.width and 0 <= box.y0 < box.y1 <= fig.bbox.height):
            raise ValueError(f"Label outside figure: {t.get_text()!r}")


def rpm_grid(out, rows, height):
    """Bars vs RPM, a row per (statistic, y label, y formatter): per model
    (named once below) its two traces side by side."""
    cols = [(m, ds, ds_name) for m, _ in MODELS for ds, ds_name, _ in DATASETS]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(FULL, height), squeeze=False,
                             gridspec_kw={"wspace": 0.38, "hspace": 0.1})
    fig.subplots_adjust(left=0.06, right=0.995)
    for r, (metric, ylabel, fmt) in enumerate(rows):
        for c, (model, ds, ds_name) in enumerate(cols):
            ax = axes[r][c]
            if r == 0:
                ax.set_title(ds_name, fontsize=7, pad=2)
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
    low = min(t.get_window_extent(rend).y0 for ax in axes[-1] for t in ax.get_xticklabels()
              if t.get_text())
    n = len(DATASETS)
    for i, (_, model_name) in enumerate(MODELS):
        x = (axes[-1][i * n].get_position().x0 + axes[-1][i * n + n - 1].get_position().x1) / 2
        fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / H, model_name, ha="center",
                 va="top", fontsize=plt.rcParams["axes.labelsize"])
    first = [t.get_window_extent(rend) for t in axes[-1][0].get_xticklabels() if t.get_text()]
    fig.text((min(b.x0 for b in first) - plt.rcParams["axes.labelpad"] * pt) / W,
             (sum(b.y0 + b.y1 for b in first) / 2 / len(first)) / H, "RPM", ha="right",
             va="center", fontsize=plt.rcParams["xtick.labelsize"])
    legend_over(fig, list(axes[0]), above=10)
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


print()
rpm_grid("ttft-mean-p90-vs-rpm.pdf",
         (("mean", "Mean TTFT (ms)", None), ("p90", "P90 TTFT (ms)", None)), 2.2)

# ---- one point, single column: exposed load, and where the tokens came from ----

ds, model, rpm = FOCUS
ds_name = dict((d, n) for d, n, _ in DATASETS)[ds]
model_name = dict(MODELS)[model]
tag = f"{ds}-{model}-rpm{rpm}"
print(f"\n{ds_name} / {model_name} / RPM {rpm}, single-column panels")

# A bar per policy, the same colors as the TTFT figure; no legend, the policy
# names are under the bars.
width, plot_height = 1.75, 1.00
margins = dict(left=0.44, right=0.03, bottom=0.50, top=0.04)  # inches
height = plot_height + margins["bottom"] + margins["top"]
fig, ax = plt.subplots(figsize=(width, height))
fig.subplots_adjust(left=margins["left"] / width, right=1 - margins["right"] / width,
                    bottom=margins["bottom"] / height, top=1 - margins["top"] / height)
vs = [stats[(ds, model)][rpm][a]["exposed"] for a, _, _ in ARMS]
for j, ((a, label, _), v) in enumerate(zip(ARMS, vs)):
    color, hatch = STYLE[a]
    ax.bar(j, v, 0.72, color=color, hatch=hatch, edgecolor="black", linewidth=0.4)
    print(f"  {label:16s} exposed load {v:5.2f} ms/req")
tilted_arms(ax)
ax.set_ylim(0, max(vs) * 1.1)
ax.set_ylabel("Exposed load (ms)", labelpad=2)
inside_figure(fig, shown(ax))
out = f"exposed-load-{tag}.pdf"
# Cropped to the content (savefig.bbox "tight"): the tilted names leave the
# panel, how far depends on the font, so no fixed bottom margin is right.
fig.savefig(HERE / out)
plt.close(fig)
print(f"wrote {out}")

# Stacked shares of the prompt tokens, legend on top.
plot_height = 1.00
margins = dict(left=0.46, right=0.03, bottom=0.50, top=0.18)
height = plot_height + margins["bottom"] + margins["top"]
fig, ax = plt.subplots(figsize=(width, height))
fig.subplots_adjust(left=margins["left"] / width, right=1 - margins["right"] / width,
                    bottom=margins["bottom"] / height, top=1 - margins["top"] / height)
for j, (a, label, _) in enumerate(ARMS):
    run = focus[a]
    prompt = sum(run[k]["prompt"] for k in focus_keys)
    shares = [sum(run[k][t] for k in focus_keys) / prompt for t, *_ in TIERS]
    bottom = 0.0
    for v, (t, name, color, hatch) in zip(shares, TIERS):
        ax.bar(j, v, 0.72, bottom=bottom, color=color, hatch=hatch, edgecolor="black",
               linewidth=0.4, label=name if j == 0 else None)
        bottom += v
    print(f"  {label:16s} HBM / DRAM / SSD " + " / ".join(f"{100 * v:4.1f}" for v in shares)
          + f"% of prompt tokens, {100 * (1 - sum(shares)):4.1f}% computed")
tilted_arms(ax)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.5, 1])
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_ylabel("Cache hit rate", labelpad=2)
legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, handlelength=1.0,
                   handletextpad=0.25, columnspacing=0.6, borderaxespad=0.15)
fig.canvas.draw()
inside_figure(fig, shown(ax) + legend.get_texts())
out = f"cache-hit-{tag}.pdf"
fig.savefig(HERE / out)
plt.close(fig)
print(f"wrote {out}")
