"""Eval-EXP1 (batch + noqueue, RPM 100/300/500): incremental & final EXP1 plots.

    python3 plot.py

Reads raw/<swe|tracelab>/<q30|q36f8|q38>/<100|300|500>/<arm>/
where <arm> is one of:
  lru-b-noqueue     LRU (batch=32, noqueue)
  cab-noqueue       CachedAttention (batch=32, noqueue)
  stratat-noqueue   Strata (tiered R, batch=32, noqueue)
  belady-b-noqueue  Belady (batch=32, noqueue)
  exclbb-noqueue    KVPilot (exclusive blockwise, batch=32, noqueue)

Draws all available data points incrementally (empty panels shown as placeholders)
and writes PDF:
  ttft-mean-p90-vs-rpm.pdf
  exposed-load-vs-rpm.pdf
  cache-hit-vs-rpm.pdf
  cache-hit-swe-rpm300.pdf
"""
import bisect
import gzip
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
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

DATASETS = (("swe", "SWE", 202), ("tracelab", "TraceLab", 96))
MODELS = (("q30", "Qwen3-30B"), ("q36f8", "Qwen3.6-35B"), ("q38", "Qwen3.8-Flash-125B"))
RPMS = (100, 300, 500)
ARMS = (
    ("lru-b-noqueue", "LRU"),
    ("cab-noqueue", "CachedAttention"),
    ("stratat-noqueue", "Strata"),
    ("belady-b-noqueue", "Belady"),
    ("exclbb-noqueue", "KVPilot"),
)
STYLE = {
    "lru-b-noqueue": (SERIES[1], HATCHES[0]),
    "cab-noqueue": (SERIES[3], HATCHES[2]),
    "stratat-noqueue": (SERIES[4], HATCHES[3]),
    "belady-b-noqueue": (SERIES[2], HATCHES[1]),
    "exclbb-noqueue": (OURS, None),
}
SHORT_LABEL = {
    "lru-b-noqueue": "LRU",
    "cab-noqueue": "CA",
    "stratat-noqueue": "Strata",
    "belady-b-noqueue": "Belady",
    "exclbb-noqueue": "KVPilot",
}
TIERS = (("hbm", "HBM", HBM, "//"), ("dram", "DRAM", DRAM, "\\\\"), ("ssd", "SSD", SSD, "xx"))

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(
    rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
    rf"e2e=([\d.]+)ms waits=(\d+) steps=(\d+) gpu_stall=([\d.]+)ms done=([\d.]+)"
)
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")


def load_run(d: Path):
    """line -> dict(ttft, e2e, stall, raw_stall, prompt, new, hbm, dram, ssd) in ms.

    Under batching, every request in a forward step waits for the same GPU load
    stall, but scheduler.py only charges requests with dram > 0. We group
    co-batched requests by their `done` timestamp (< 5 ms apart) and assign the
    step's stall to co-batched `dram == 0` requests too, so every request in a
    stalled batch counts its full exposed load.
    """
    bench = d / "benchmark.log"
    pref = d / "prefill-0.log.gz"
    if not (bench.exists() and pref.exists()):
        return None
    sent = {}
    with open(bench, errors="replace") as f:
        for line in f:
            m = OK.match(line)
            if m:
                sent[int(m[1])] = float(m[2])
    if not sent:
        return None
    rows = []
    ssd_by_rid = defaultdict(int)
    with gzip.open(pref, "rt", errors="replace") as f:
        for line in f:
            for m in RET.finditer(line):
                ssd_by_rid[m[1]] = max(ssd_by_rid[m[1]], int(m[2]))
            for m in PRE.finditer(line):
                rows.append((
                    m[1],           # req id
                    int(m[2]),      # trace line
                    int(m[3]),      # prompt tokens
                    int(m[4]),      # new tokens
                    int(m[5]),      # hbm hit tokens
                    int(m[6]),      # loaded (dram+ssd) tokens
                    float(m[7]),    # e2e ms
                    int(m[9]),      # steps
                    float(m[10]),   # logged gpu_stall ms
                    float(m[11]),   # done epoch s
                ))
    if not rows:
        return None

    # Group consecutive finished prefills from the same forward step (< 5 ms).
    batches = []
    for r in rows:
        if batches and abs(r[9] - batches[-1][0][9]) < 0.005:
            batches[-1].append(r)
        else:
            batches.append([r])

    out = {}
    batch_dones = [b[0][9] for b in batches]
    for i, b in enumerate(batches):
        # Step stall: exact from any 1-step dram>0 member; else max(stall/steps) of dram>0 members.
        single_stalls = [x[8] for x in b if x[5] > 0 and x[7] == 1]
        if single_stalls:
            step_stall = max(single_stalls)
        else:
            multi_stalls = [x[8] / max(x[7], 1) for x in b if x[5] > 0]
            step_stall = max(multi_stalls) if multi_stalls else 0.0
        for rid, k, prompt, new, hbm, loaded, e2e, steps, raw_stall, done in b:
            if k not in sent:
                continue
            # Remove vLLM V1 async-scheduling wait for the previous in-flight batch:
            # earliest earlier batch still running when this request was scheduled.
            sched_t = done - e2e / 1e3
            j = bisect.bisect_right(batch_dones, sched_t, 0, i)
            actual_start = batch_dones[j] if j < i else sched_t
            exec_ms = max(0.0, (done - actual_start) * 1e3)
            stall = raw_stall if loaded > 0 else step_stall
            ssd_tok = min(ssd_by_rid.get(rid, 0), loaded)
            dram_tok = loaded - ssd_tok
            out[k] = dict(
                ttft=(done - sent[k]) * 1e3,
                e2e=exec_ms,
                raw_e2e=e2e,
                stall=stall,
                raw_stall=raw_stall,
                batch_id=i,
                step_stall=step_stall,
                sent=sent[k],
                done=done,
                prompt=prompt,
                new=new,
                hbm=hbm,
                dram=dram_tok,
                ssd=ssd_tok,
            )
    return out if out else None


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def collect():
    # stats[(ds, model)][rpm][arm] = dict(mean, p90, p50, e2e, stall, exposed, n)
    stats = defaultdict(lambda: defaultdict(dict))
    total_found = 0
    for ds, ds_name, warm in DATASETS:
        for model, model_name in MODELS:
            for rpm in RPMS:
                d = HERE / "raw" / ds / model / str(rpm)
                runs = {}
                for arm, _ in ARMS:
                    r = load_run(d / arm)
                    if r is not None:
                        runs[arm] = r
                        total_found += 1
                if not runs:
                    continue
                # Match across all available arms for this (ds, model, rpm)
                keys = sorted(k for k in set.intersection(*(set(r) for r in runs.values())) if k >= warm)
                if not keys:
                    continue
                for arm, label in ARMS:
                    if arm not in runs:
                        continue
                    run = runs[arm]
                    ttft = [run[k]["ttft"] for k in keys]
                    e2e = statistics.mean(run[k]["e2e"] for k in keys)
                    stall = statistics.mean(run[k]["stall"] for k in keys)
                    # Unique forward batches across post-warmup keys -> total GPU stall / serving makespan
                    batch_stalls = {run[k]["batch_id"]: run[k]["step_stall"] for k in keys}
                    total_gpu_stall_s = sum(batch_stalls.values()) / 1e3
                    makespan_s = max(run[k]["done"] for k in keys) - min(run[k]["sent"] for k in keys)
                    stall_frac = (stall / e2e) if e2e > 0 else 0.0
                    prompt_sum = sum(run[k]["prompt"] for k in keys)
                    hbm_rate = sum(run[k]["hbm"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    dram_rate = sum(run[k]["dram"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    ssd_rate = sum(run[k]["ssd"] for k in keys) / prompt_sum if prompt_sum else 0.0
                    stats[(ds, model)][rpm][arm] = dict(
                        mean=statistics.mean(ttft),
                        p50=pct(ttft, 0.5),
                        p90=pct(ttft, 0.9),
                        e2e=e2e,
                        stall=stall,
                        gpu_stall_s=total_gpu_stall_s,
                        makespan_s=makespan_s,
                        exposed=stall_frac,
                        hbm=hbm_rate,
                        dram=dram_rate,
                        ssd=ssd_rate,
                        n=len(keys),
                    )
    return stats, total_found


def print_summary(stats, total_found):
    print(f"Loaded {total_found}/90 runs in {HERE / 'raw'}")
    for ds, ds_name, _ in DATASETS:
        for model, model_name in MODELS:
            panel = stats.get((ds, model), {})
            if not panel:
                continue
            for rpm in sorted(panel):
                arms_map = panel[rpm]
                n = next(iter(arms_map.values()))["n"]
                print(f"\n{ds_name} / {model_name} / RPM {rpm} (n={n}):")
                for arm, label in ARMS:
                    if arm not in arms_map:
                        continue
                    v = arms_map[arm]
                    print(
                        f"  {label:16s} mean={v['mean']:7.1f} p50={v['p50']:7.1f} p90={v['p90']:7.1f} ms | "
                        f"exec={v['e2e']:6.1f} stall={v['stall']:5.1f} ({100*v['exposed']:4.1f}%) | "
                        f"GPU_stall={v['gpu_stall_s']:5.2f}s | "
                        f"hit H/D/S={100*v['hbm']:4.1f}/{100*v['dram']:4.1f}/{100*v['ssd']:4.1f}%"
                    )


def draw_panel(ax, panel, metric, all_arms):
    w = 0.85 / len(all_arms)
    ymax = 0.0
    for j, (arm, label) in enumerate(all_arms):
        color, hatch = STYLE[arm]
        xs, ys = [], []
        for idx, rpm in enumerate(RPMS):
            if rpm in panel and arm in panel[rpm]:
                val = panel[rpm][arm][metric]
                xs.append(idx + (j - (len(all_arms) - 1) / 2) * w)
                ys.append(val)
                ymax = max(ymax, val)
        # Always draw an invisible placeholder handle on the first axis if needed for legend
        ax.bar(
            xs, ys, w,
            color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
            label=label,
        )
    ax.set_xticks(range(len(RPMS)), [str(p) for p in RPMS])
    ax.set_xlim(-0.58, len(RPMS) - 0.42)
    if ymax > 0:
        ax.set_ylim(0, ymax * 1.15)
    else:
        ax.set_ylim(0, 1)
        ax.text(1.0, 0.5, "pending", ha="center", va="center", fontsize=6, color=MUTED)


def rpm_grid(stats, total_found, stem, rows, height):
    cols = [(m, ds, ds_name) for m, _ in MODELS for ds, ds_name, _ in DATASETS]
    fig, axes = plt.subplots(
        len(rows), len(cols), figsize=(FULL, height), squeeze=False,
        gridspec_kw={"wspace": 0.36, "hspace": 0.14},
    )
    fig.subplots_adjust(left=0.065, right=0.995)
    for r, (metric, ylabel, fmt) in enumerate(rows):
        for c, (model, ds, ds_name) in enumerate(cols):
            ax = axes[r][c]
            panel = stats.get((ds, model), {})
            draw_panel(ax, panel, metric, ARMS)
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
    # Trace names centered under each column at the bottom
    for c, (_, _, ds_name) in enumerate(cols):
        x = (axes[-1][c].get_position().x0 + axes[-1][c].get_position().x1) / 2
        fig.text(
            x, (low - plt.rcParams["axes.labelpad"] * pt) / H, ds_name,
            ha="center", va="top", fontsize=7,
        )
    # Model names on top, centered across each model's two columns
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

    # Legend in ARMS order across the top (above model names)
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
    print(f"wrote {stem}.pdf ({total_found}/90 runs)")


def cache_hit_grid(stats, total_found, stem="cache-hit-vs-rpm"):
    cols = [(m, ds, ds_name) for m, _ in MODELS for ds, ds_name, _ in DATASETS]
    nrows = len(RPMS)
    fig, axes = plt.subplots(
        nrows, len(cols), figsize=(FULL, 3.25), squeeze=False,
        gridspec_kw={"wspace": 0.14, "hspace": 0.16},
    )
    fig.subplots_adjust(left=0.075, right=0.995)
    for r, rpm in enumerate(RPMS):
        for c, (model, ds, ds_name) in enumerate(cols):
            ax = axes[r][c]
            panel = stats.get((ds, model), {}).get(rpm, {})
            for j, (arm, _) in enumerate(ARMS):
                if arm not in panel:
                    continue
                bottom = 0.0
                for key, name, color, hatch in TIERS:
                    val = panel[arm][key]
                    ax.bar(
                        j, val, 0.72, bottom=bottom,
                        color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    )
                    bottom += val
            ax.set_xticks(range(len(ARMS)), [SHORT_LABEL[a] for a, _ in ARMS],
                          rotation=38, ha="right", rotation_mode="anchor", fontsize=5.8)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.set_xlim(-0.6, len(ARMS) - 0.4)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            if c > 0:
                ax.tick_params(labelleft=False)
            if r < nrows - 1:
                ax.tick_params(labelbottom=False)
        axes[r][0].set_ylabel(f"RPM {rpm}\nHit rate", fontsize=6.8)

    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    H = fig.get_figheight() * fig.dpi
    low = min(t.get_window_extent(rend).y0 for ax in axes[-1] for t in ax.get_xticklabels() if t.get_text())
    n = len(DATASETS)
    for c, (_, _, ds_name) in enumerate(cols):
        x = (axes[-1][c].get_position().x0 + axes[-1][c].get_position().x1) / 2
        fig.text(
            x, (low - plt.rcParams["axes.labelpad"] * pt) / H, ds_name,
            ha="center", va="top", fontsize=7,
        )
    y_model = axes[0][0].get_position().y1 + 3.0 / 72 / fig.get_figheight()
    model_texts = []
    for i, (_, model_name) in enumerate(MODELS):
        x = (axes[0][i * n].get_position().x0 + axes[0][i * n + n - 1].get_position().x1) / 2
        model_texts.append(fig.text(
            x, y_model, model_name,
            ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"],
        ))

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    high = max(t.get_window_extent(rend).y1 for t in model_texts)
    handles = [
        Patch(facecolor=color, hatch=hatch, edgecolor="black", linewidth=0.4, label=name)
        for _, name, color, hatch in TIERS
    ]
    x0, x1 = axes[0][0].get_position().x0, axes[0][-1].get_position().x1
    y = (high + 2.5 * pt) / H
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, y),
        ncol=len(handles), handlelength=1.2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2,
    )
    fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {stem}.pdf ({total_found}/90 runs)")


def cache_hit_swe300(stats, stem="cache-hit-swe-rpm300"):
    width, plot_height = 4.2, 0.95
    bottom_margin, top_margin = 0.68, 0.22
    height = plot_height + bottom_margin + top_margin
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.115, right=0.99, bottom=bottom_margin / height,
                        top=1 - top_margin / height)
    policy_step, angle = 1.05, 35
    group_step = len(ARMS) * policy_step + 0.55
    for g, (model, _) in enumerate(MODELS):
        panel = stats.get(("swe", model), {}).get(300, {})
        for j, (arm, _) in enumerate(ARMS):
            if arm not in panel:
                continue
            bottom = 0.0
            for key, name, color, hatch in TIERS:
                val = panel[arm][key]
                ax.bar(
                    g * group_step + j * policy_step, val, 0.78, bottom=bottom,
                    color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=name if g == 0 and j == 0 else None,
                )
                bottom += val
    ax.set_xticks(
        [g * group_step + j * policy_step for g in range(len(MODELS)) for j in range(len(ARMS))],
        [SHORT_LABEL[a] for _ in MODELS for a, _ in ARMS],
        rotation=angle, ha="right", rotation_mode="anchor",
    )
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(-0.6, (len(MODELS) - 1) * group_step + (len(ARMS) - 1) * policy_step + 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Cache hit rate", labelpad=2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    fig.canvas.draw()
    rend, pt = fig.canvas.get_renderer(), fig.dpi / 72
    low = min(t.get_window_extent(rend).y0 for t in ax.get_xticklabels() if t.get_text())
    for g, (_, model_name) in enumerate(MODELS):
        mid = g * group_step + (len(ARMS) - 1) * policy_step / 2
        x = fig.transFigure.inverted().transform(ax.transData.transform((mid, 0)))[0]
        fig.text(x, (low - plt.rcParams["axes.labelpad"] * pt) / fig.bbox.height,
                 model_name, ha="center", va="top", fontsize=plt.rcParams["axes.labelsize"])
    fig.savefig(HERE / f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {stem}.pdf")


def main():
    stats, total_found = collect()
    print_summary(stats, total_found)
    if total_found == 0:
        return
    print()
    rpm_grid(
        stats, total_found, "ttft-mean-p90-vs-rpm",
        (("mean", "Mean TTFT (ms)", None), ("p90", "P90 TTFT (ms)", None)),
        2.45,
    )
    rpm_grid(
        stats, total_found, "exposed-load-vs-rpm",
        (("exposed", "Exposed load\n(% of prefill)", PercentFormatter(1.0, decimals=0)),),
        1.45,
    )
    cache_hit_grid(stats, total_found)
    cache_hit_swe300(stats)


if __name__ == "__main__":
    main()
