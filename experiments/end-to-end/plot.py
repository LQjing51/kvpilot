"""Figures 12–14 from the 90 archived runs. See README.md for the simulated LRU hit bar."""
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
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from paperstyle import *  # noqa: E402,F403

RAW = HERE / "raw"

DATASETS = (("swe", "SWE", 202), ("tracelab", "TraceLab", 96))
MODELS = (("q30", "Qwen3-30B"), ("q36f8", "Qwen3.6-35B"), ("q38", "Qwen3.8-Flash-125B"))

RPMS = {
    ("swe", "q30"): (60, 180, 300),
    ("swe", "q36f8"): (100, 300, 500),
    ("swe", "q38"): (60, 180, 300),
    ("tracelab", "q30"): (40, 80, 120),
    ("tracelab", "q36f8"): (60, 150, 240),
    ("tracelab", "q38"): (40, 80, 120),
}
ARMS = (
    ("lru", "vLLM"), ("ca", "CachedAttention"), ("strata-bs1", "Strata"),
    ("belady", "Belady"), ("exclb", "KVPilot"),
)
STYLE = {
    "lru": (SERIES[1], HATCHES[0]),
    "ca": (SERIES[3], HATCHES[2]),
    "strata-bs1": (SERIES[4], HATCHES[3]),
    "belady": (SERIES[2], HATCHES[1]),
    "exclb": (OURS, None),
}
SHORT_LABEL = {
    "lru": "vLLM",
    "ca": "CA",
    "strata-bs1": "Strata",
    "belady": "Belady",
    "exclb": "KVPilot",
}
TIERS = (("hbm", "HBM", HBM, "//"), ("dram", "DRAM", DRAM, "\\\\"), ("ssd", "SSD", SSD, "xx"))
# Single-column pair: two same-size PDFs placed side by side in LaTeX.
PAIR = (("q30", 300, "Qwen3-30B"), ("q38", 300, "Qwen3.8"))
PAIR_W, PAIR_H = 1.62, 1.42
PAIR_MARGIN = (0.40, 0.50, 0.05, 0.16)  # left, bottom, right, top (in)
# vLLM hit rates in the pair: LRU simulated on the warm-DRAM trace
# (warm-dram/hits_rpm.py swe 300 <out>), so LRU also hits DRAM.
SIM_LRU = HERE / "warm-dram" / "sim-lru-hits-exp1dram-swe-rpm300.json"

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(
    rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
    rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+)"
)
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load_run(d: Path):
    bench = d / "benchmark.log"
    pref = d / "prefill-0.log.gz"
    sent = {}
    with open(bench, errors="replace") as f:
        for line in f:
            m = OK.match(line)
            if m:
                sent[int(m[1])] = float(m[2])
    if not sent:
        raise ValueError(f"No successful sends: {bench}")
    out, rid_line, ssd_by_rid = {}, {}, defaultdict(int)
    with gzip.open(pref, "rt", errors="replace") as f:
        for line in f:
            for m in RET.finditer(line):
                ssd_by_rid[m[1]] = max(ssd_by_rid[m[1]], int(m[2]))
            for m in PRE.finditer(line):
                k = int(m[2])
                if k in sent:
                    rid_line[m[1]] = k
                    out[k] = dict(
                        ttft=(float(m[9]) - sent[k]) * 1e3,
                        e2e=float(m[7]),
                        stall=float(m[8]),
                        prompt=int(m[3]),
                        new=int(m[4]),
                        hbm=int(m[5]),
                        loaded=int(m[6]),
                    )
    for rid, k in rid_line.items():
        r = out[k]
        r["ssd"] = min(ssd_by_rid.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def collect():
    stats = defaultdict(lambda: defaultdict(dict))
    for ds, ds_name, warm in DATASETS:
        for model, model_name in MODELS:
            for rpm in RPMS[ds, model]:
                folder = RAW / ds / model / str(rpm)
                runs = {arm: load_run(folder / arm) for arm, _ in ARMS}
                keys = list(range(warm, 1500))
                for arm, _ in ARMS:
                    missing = set(keys) - runs[arm].keys()
                    if missing:
                        raise ValueError(f"{folder / arm}: missing {len(missing)} requests")
                    ttft = [runs[arm][k]["ttft"] for k in keys]
                    e2e = statistics.mean(runs[arm][k]["e2e"] for k in keys)
                    stall = statistics.mean(runs[arm][k]["stall"] for k in keys)
                    prompt_sum = sum(runs[arm][k]["prompt"] for k in keys)
                    hbm_rate = sum(runs[arm][k]["hbm"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    dram_rate = sum(runs[arm][k]["dram"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    ssd_rate = sum(runs[arm][k]["ssd"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    stats[(ds, model)][rpm][arm] = dict(
                        mean=statistics.mean(ttft),
                        p50=pct(ttft, 0.5),
                        p90=pct(ttft, 0.9),
                        e2e=e2e,
                        stall=stall,
                        exposed=(stall / e2e) if e2e > 0 else 0.0,
                        hbm=hbm_rate,
                        dram=dram_rate,
                        ssd=ssd_rate,
                        n=len(keys),
                    )
    return stats


def draw_panel(ax, panel, rpms, metric):
    w = 0.85 / len(ARMS)
    ymax = 0.0
    for j, (arm, label) in enumerate(ARMS):
        color, hatch = STYLE[arm]
        xs, ys = [], []
        for idx, rpm in enumerate(rpms):
            if rpm in panel and arm in panel[rpm]:
                val = panel[rpm][arm][metric]
                xs.append(idx + (j - (len(ARMS) - 1) / 2) * w)
                ys.append(val)
                ymax = max(ymax, val)
        ax.bar(xs, ys, w, color=color, hatch=hatch, edgecolor="black", linewidth=0.4, label=label)
    ax.set_xticks(range(len(rpms)), [str(p) for p in rpms])
    ax.set_xlim(-0.58, len(rpms) - 0.42)
    ax.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)


def rpm_grid(stats, stem, rows, height, rpms):
    cols = [(m, ds, ds_name) for m, _ in MODELS for ds, ds_name, _ in DATASETS]
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(FULL, height), squeeze=False,
        gridspec_kw={"wspace": 0.36, "hspace": 0.14},
    )
    fig.subplots_adjust(left=0.065, right=0.995)
    for r, (metric, ylabel, fmt) in enumerate(rows):
        for c, (model, ds, ds_name) in enumerate(cols):
            ax = axes[r][c]
            draw_panel(ax, stats.get((ds, model), {}), rpms[(ds, model)], metric)
            if fmt:
                if isinstance(fmt, PercentFormatter) and 0 < ax.get_ylim()[1] < 0.045:
                    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
                else:
                    ax.yaxis.set_major_formatter(fmt)
            if r < len(rows) - 1:
                ax.tick_params(labelbottom=False)
        axes[r][0].set_ylabel(ylabel)

    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    W, H = fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi
    low = min(t.get_window_extent(rend).y0 for ax in axes[-1] for t in ax.get_xticklabels() if t.get_text())
    n = len(DATASETS)
    for c, (_, _, ds_name) in enumerate(cols):
        x = (axes[-1][c].get_position().x0 + axes[-1][c].get_position().x1) / 2
        fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / H, ds_name,
                 ha="center", va="top", fontsize=7)
    y_model = axes[0][0].get_position().y1 + 3.0 / 72 / fig.get_figheight()
    model_texts = []
    for i, (_, model_name) in enumerate(MODELS):
        x = (axes[0][i * n].get_position().x0 + axes[0][i * n + n - 1].get_position().x1) / 2
        model_texts.append(fig.text(
            x, y_model, model_name,
            ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"],
        ))
    first = [t.get_window_extent(rend) for t in axes[-1][0].get_xticklabels() if t.get_text()]
    fig.text(
        (min(b.x0 for b in first) - plt.rcParams["axes.labelpad"] * pt) / W,
        (sum(b.y0 + b.y1 for b in first) / 2 / len(first)) / H,
        "RPM", ha="right", va="center", fontsize=plt.rcParams["xtick.labelsize"],
    )
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    high = max(t.get_window_extent(rend).y1 for t in model_texts)
    handles = [
        Patch(facecolor=STYLE[a][0], hatch=STYLE[a][1], edgecolor="black", linewidth=0.4, label=label)
        for a, label in ARMS
    ]
    x0, x1 = axes[0][0].get_position().x0, axes[0][-1].get_position().x1
    y = (high + 2.5 * pt) / H
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, y),
        ncol=len(handles), handlelength=1.2, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2,
    )
    fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {stem}.pdf")


def pair_axes():
    fig = plt.figure(figsize=(PAIR_W, PAIR_H))
    l, b, r, t = PAIR_MARGIN
    ax = fig.add_axes((l / PAIR_W, b / PAIR_H, 1 - (l + r) / PAIR_W, 1 - (b + t) / PAIR_H))
    step = len(ARMS) + 0.8
    xs = [[g * step + j for j in range(len(ARMS))] for g in range(len(PAIR))]
    return fig, ax, xs


def pair_finish(fig, ax, xs, stem):
    flat = [x for g in xs for x in g]
    ax.set_xticks(flat, [SHORT_LABEL[a] for _ in PAIR for a, _ in ARMS],
                  rotation=50, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(flat[0] - 0.6, flat[-1] + 0.6)
    l, _, r, _ = PAIR_MARGIN
    ax.yaxis.set_label_coords(-0.27 / (PAIR_W - l - r), 0.5)
    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    low = min(t.get_window_extent(rend).y0 for t in ax.get_xticklabels() if t.get_text())
    for g, (_, _, name) in enumerate(PAIR):
        mid = (xs[g][0] + xs[g][-1]) / 2
        x = fig.transFigure.inverted().transform(ax.transData.transform((mid, 0)))[0]
        fig.text(x, (low - 2 * pt) / fig.bbox.height, name, ha="center", va="top", fontsize=6.5)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {stem}.pdf")


def pair_panels(stats, fmt):
    panels = [stats[("swe", model)][rpm] for model, rpm, _ in PAIR]
    for (_, rpm, name), panel in zip(PAIR, panels):
        print(f"  SWE {name} RPM {rpm}: " + " | ".join(f"{SHORT_LABEL[a]} {fmt(panel[a])}" for a, _ in ARMS))
    return panels


def exposed_pair(stats, stem="exposed-load-swe-pair"):
    fig, ax, xs = pair_axes()
    panels = pair_panels(stats, lambda s: f"{100*s['exposed']:.1f}%")
    for g, panel in enumerate(panels):
        for j, (arm, _) in enumerate(ARMS):
            val = panel[arm]["exposed"]
            ax.bar(xs[g][j], val, 0.78, color=WAIT, hatch=STYLE[arm][1], edgecolor="black", linewidth=0.4)
            if arm == "exclb":
                ax.text(xs[g][j], val + 0.006, f"{100*val:.1f}%", ha="center", va="bottom",
                        rotation=90, fontsize=5.5)
    ax.set_ylim(0, 0.30)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Exposed load")
    pair_finish(fig, ax, xs, stem)


def cache_hit_pair(stats, stem="cache-hit-swe-pair"):
    fig, ax, xs = pair_axes()
    panels = pair_panels(stats, lambda s: f"HBM/DRAM/SSD {100*s['hbm']:.1f}/{100*s['dram']:.1f}/{100*s['ssd']:.1f}%")
    with open(SIM_LRU) as f:
        sim_all = json.load(f)
    sim = [sim_all[model] for model, _, _ in PAIR]
    for (_, rpm, name), s in zip(PAIR, sim):
        print(f"  SWE {name} RPM {rpm}: vLLM drawn from {SIM_LRU.name} HBM/DRAM/SSD "
              + "/".join(f"{100*s[k]:.1f}" for k, *_ in TIERS) + "% (measured vLLM above not drawn)")
    for g, panel in enumerate(panels):
        for j, (arm, _) in enumerate(ARMS):
            bottom = 0.0
            for key, name, color, hatch in TIERS:
                val = sim[g][key] if arm == "lru" else panel[arm][key]
                ax.bar(xs[g][j], val, 0.78, bottom=bottom, color=color, hatch=hatch,
                       edgecolor="black", linewidth=0.4, label=name if g == 0 and j == 0 else None)
                bottom += val
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Cache hit rate")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0,
              handletextpad=0.3, columnspacing=0.7, borderaxespad=0.15)
    pair_finish(fig, ax, xs, stem)


def main():
    stats = collect()
    for ds, ds_name, _ in DATASETS:
        for model, model_name in MODELS:
            for rpm in sorted(stats[(ds, model)]):
                m = stats[(ds, model)][rpm]
                if not m:
                    continue
                parts = []
                for arm, short in (("lru", "vLLM"), ("ca", "CA"), ("strata-bs1", "Strata"), ("belady", "Belady"), ("exclb", "KVPilot")):
                    if arm in m:
                        v = m[arm]
                        parts.append(f"{short}={v['mean']:6.1f}/{v['p90']:6.1f}")
                print(f"  {ds_name:8s} {model_name:16s} RPM {rpm:3d}: " + " | ".join(parts))
    rpm_grid(stats, "ttft-mean-p90-vs-rpm",
             (("mean", "Mean TTFT (ms)", None), ("p90", "P90 TTFT (ms)", None)), 2.45, RPMS)
    exposed_pair(stats)
    cache_hit_pair(stats)


if __name__ == "__main__":
    main()
