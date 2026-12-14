"""Eval-EXP3: benefits of exclusive storage, SWE x2 on Qwen3-30B at RPM 180.

    python3 plot.py

Reads raw/x2/180/<arm>/ and <arm>-r2/ (benchmark.log, prefill-0.log.gz) and
raw/x2/signal_exp3_swe_x2.json; for the unexpanded trace raw/x1/180/<arm>/
and raw/x1/signal_exp1new_swe.json (Eval-EXP1-new's pool-1 ablation runs,
the same setup on the SWE trace itself). Prints every number on the figures
and writes

  blocks-held-snapshot.pdf   at one steady-state line (HBM and DRAM both full in
                             both arms): the distinct blocks HBM and DRAM hold
                             (inclusive's replicas = blocks in both), and what
                             DRAM holds by the tier its sessions need (the r2
                             runs of incp / exclu, see REPEAT)
  blocks-held-over-time.pdf  the distinct blocks at every snapshot
  incl-vs-excl.pdf           mean TTFT, where the prompt tokens came from, and
                             where the requests needing DRAM read their prefix
  incl-vs-excl-x1.pdf        the same on the unexpanded trace, with KVPilot in
                             full (exclusive-penalty-blockwise-unblocking)
  alloc-strategies.pdf       recompute / wait / pipeline: mean TTFT (prefill,
                             waiting for HBM, queueing) and the total hit rate
"""
import ast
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
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

K, RPM = 2, 180
RAW = HERE / "raw" / f"x{K}"
# Lines before every session kind is first reused (make_trace.warm_up).
WARM = 404
# The unexpanded trace (K = 1): its warm-up and signal table.
RAW1, WARM1, TABLE1 = HERE / "raw" / "x1", 202, "signal_exp1new_swe.json"
HBM_BLOCKS = 2361
# 100 GiB per TP rank under the 0.9 watermark, 48 MiB a block (two ranks).
DRAM_BLOCKS = int(2 * 100 * 0.9 * 1024 / 48)
BATCH = 50

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+) blocked=([\d.]+)ms")
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
SNAP = re.compile(r"KVPilot snapshot line=(\d+) hbm=(\d+) hbm_untracked=(\d+) dram=(\d+) both=(\d+) "
                  r"tracked=(\d+) hbm_need=(\{.*?\}) dram_need=(\{.*?\}) all_need=(\{.*?\}) query_ms=([\d.]+)")
STATS = re.compile(r"KVPilot exclusive heads=.*? stats=(\{.*\})")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")

INCL = (("incp", "Inclusive"), ("exclu", "Exclusive"))
# The unexpanded trace's figure adds KVPilot in full (blockwise placement).
INCL1 = INCL + (("exclb", "KVPilot"),)
ALLOC = (("exclr", "Recompute"), ("exclw", "Wait"), ("exclu", "Pipeline"))
TIERS = (("hbm", "HBM", AQUA, "//"), ("dram", "DRAM", YELLOW, "\\\\"), ("ssd", "SSD", MAGENTA, "xx"))


def load(d):
    """One run directory: line -> request dict (times in ms; hbm / dram / ssd /
    new tokens), the snapshots by line, the last exclusive stats."""
    sent = {int(m[1]): float(m[2]) for line in open(d / "benchmark.log", errors="replace")
            if (m := OK.match(line))}
    reqs, rid_line, ssd, snaps, stats = {}, {}, defaultdict(int), {}, {}
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        if "KVPilot" not in line:
            continue
        for m in RET.finditer(line):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        if m := PRE.search(line):
            k = int(m[2])
            if k in sent:
                rid_line[m[1]] = k
                reqs[k] = dict(ttft=(float(m[9]) - sent[k]) * 1e3, e2e=float(m[7]), stall=float(m[8]),
                               blocked=float(m[10]), prompt=int(m[3]), new=int(m[4]), hbm=int(m[5]),
                               loaded=int(m[6]))
        elif m := SNAP.search(line):
            snaps[int(m[1])] = dict(hbm=int(m[2]), untracked=int(m[3]), dram=int(m[4]), both=int(m[5]),
                                    tracked=int(m[6]), hbm_need=ast.literal_eval(m[7]),
                                    dram_need=ast.literal_eval(m[8]), all_need=ast.literal_eval(m[9]),
                                    query_ms=float(m[10]))
        elif m := STATS.search(line):
            stats = ast.literal_eval(m[1])
    for rid, k in rid_line.items():
        r = reqs[k]
        r["ssd"] = min(ssd.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
    return reqs, snaps, stats


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def paired(a, b, keys):
    """Mean of a - b TTFT over keys and its 95% half-width over batch means."""
    d = [a[k]["ttft"] - b[k]["ttft"] for k in keys]
    nb = len(d) // BATCH
    means = [statistics.mean(d[i * BATCH:(i + 1) * BATCH]) for i in range(nb)]
    return statistics.mean(d), 1.96 * statistics.stdev(means) / nb ** 0.5


def hits(run, keys):
    prompt = sum(run[k]["prompt"] for k in keys)
    return {t: sum(run[k][t] for k in keys) / prompt for t, *_ in TIERS}


def bar_style(j, n):
    """The j-th of n bars: the last one is ours (solid), the others baselines."""
    return (OURS, None) if j == n - 1 else (BASELINES[j], HATCHES[j])


table = json.load(open(RAW / f"signal_exp3_swe_x{K}.json"))
arms = sorted({a for a, _ in INCL + ALLOC if (RAW / str(RPM) / a / "prefill-0.log.gz").exists()})
runs = {a: load(RAW / str(RPM) / a) for a in arms}
keys = sorted(k for k in set.intersection(*(set(runs[a][0]) for a in arms)) if k >= WARM)
print(f"SWE x{K}, Qwen3-30B, RPM {RPM}: arms {arms}, lines >= {WARM}: {len(keys)} requests")
for a in arms:
    reqs, snaps, stats = runs[a]
    v = [reqs[k] for k in keys]
    h = hits(reqs, keys)
    print(f"  {a:6s} TTFT mean {statistics.mean(r['ttft'] for r in v):7.1f} p50 {pct([r['ttft'] for r in v], .5):7.1f} "
          f"p90 {pct([r['ttft'] for r in v], .9):7.1f} | prefill e2e {statistics.mean(r['e2e'] for r in v):6.1f} "
          f"(exposed load {statistics.mean(r['stall'] for r in v):5.1f}) blocked {statistics.mean(r['blocked'] for r in v):5.1f} "
          f"| hits HBM/DRAM/SSD " + "/".join(f"{100 * h[t]:4.1f}" for t, *_ in TIERS)
          + f" = {100 * sum(h.values()):4.1f}% | snapshots {len(snaps)}, query {statistics.mean(s['query_ms'] for s in snaps.values()) if snaps else 0:.0f} ms")
    if stats:
        print("         stats " + " ".join(f"{s}={stats[s]}" for s in
                                     ("lend_reqs", "lent", "demote_written", "reserve_demote", "drop_reqs",
                                      "dropped", "drop_no_fit", "chunk_wait") if s in stats))

# ---- the snapshot: one line where HBM and DRAM are full in both arms ----

# The first runs' snapshots asked DRAM about layer 0, which an SSD hit's
# load-through often misses (inclusive undercounted); the r2 runs ask about
# the last layer and give the snapshots. Their TTFT is a repeat.
REPEAT = "r2"
incl = [a for a, _ in INCL if a in runs]
snaps = {a: load(RAW / str(RPM) / f"{a}-{REPEAT}") for a, _ in INCL
         if (RAW / str(RPM) / f"{a}-{REPEAT}" / "prefill-0.log.gz").exists()}
if len(snaps) == 2:
    print(f"\nrepeat ({REPEAT}), the same lines")
    for a, (reqs, _, _) in snaps.items():
        h = hits(reqs, keys)
        m, hw = paired(reqs, runs[a][0], keys)
        print(f"  {a:6s} TTFT mean {statistics.mean(reqs[k]['ttft'] for k in keys):7.1f} ({m:+.1f} +- {hw:.1f} ms "
              f"vs the first run) | hits HBM/DRAM/SSD " + "/".join(f"{100 * h[t]:4.1f}" for t, *_ in TIERS))
    m, hw = paired(snaps["incp"][0], snaps["exclu"][0], keys)
    print(f"  exclusive faster than inclusive by {m:+.1f} +- {hw:.1f} ms")
if len(snaps) == 2:
    common = sorted(set(snaps["incp"][1]) & set(snaps["exclu"][1]))
    print(f"\nsnapshots (HBM {HBM_BLOCKS}, DRAM {DRAM_BLOCKS} blocks): line: per arm HBM / DRAM / both / distinct")
    fill = {}
    for line in common:
        s = [snaps[a][1][line] for a in incl]
        fill[line] = min(min((x["hbm"] + x["untracked"]) / HBM_BLOCKS, x["dram"] / DRAM_BLOCKS) for x in s)
        print(f"  {line:5d}: " + " | ".join(f"{a} {x['hbm']}+{x['untracked']} / {x['dram']} / {x['both']} / "
                                         f"{x['hbm'] + x['dram'] - x['both']}" for a, x in zip(incl, s))
              + f"  (fullest tier {100 * fill[line]:.0f}%)")
    # Steady state: the middle half of the lines after the warm-up (before it
    # sessions start; after it the trace ends and sessions drain).
    lo, hi = WARM + (len(table) - WARM) // 4, WARM + 3 * (len(table) - WARM) // 4
    line = max((ln for ln in common if lo <= ln <= hi), key=lambda ln: fill[ln])
    print(f"  chosen line {line} (fullest in lines {lo}-{hi}): both tiers >= {100 * fill[line]:.0f}% full "
          f"in both arms")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 1.7), gridspec_kw={"hspace": 1.25})
    ys = {a: len(INCL) - 1 - j for j, (a, _) in enumerate(INCL)}
    parts = (("HBM only", AQUA, "//"), ("HBM and DRAM (replica)", WAIT, None), ("DRAM only", YELLOW, "\\\\"))
    for a, label in INCL:
        s = snaps[a][1][line]
        vals = (s["hbm"] - s["both"], s["both"], s["dram"] - s["both"])
        left = 0
        for v, (name, color, hatch) in zip(vals, parts):
            ax1.barh(ys[a], v, 0.6, left=left, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                     label=name if a == INCL[0][0] else None)
            left += v
        ax1.annotate(f"{left:,}", (left, ys[a]), xytext=(2, 0), textcoords="offset points", ha="left",
                     va="center", fontsize=6.5)
        print(f"  {label:9s} HBM only {vals[0]}, in both {vals[1]}, DRAM only {vals[2]}: {left} distinct "
              f"(HBM {s['hbm']} + {s['untracked']} untracked, DRAM {s['dram']})")
    ax1.set_xlabel("Blocks held in HBM and DRAM", labelpad=1)

    # Blocks needed in SSD or by no one (under 1% of DRAM here) are printed only.
    needs = (("DRAM", "Needed in DRAM", YELLOW, "\\\\"), ("HBM", "Needed in HBM", AQUA, "//"))
    for a, label in INCL:
        s = snaps[a][1][line]
        dn = s["dram_need"]
        vals = {"DRAM": dn.get("DRAM", 0), "HBM": dn.get("HBM", 0) + dn.get("pending", 0)}
        vals["other"] = s["dram"] - vals["DRAM"] - vals["HBM"]
        left = 0
        for key, name, color, hatch in needs:
            ax2.barh(ys[a], vals[key], 0.6, left=left, color=color, hatch=hatch, edgecolor="black",
                     linewidth=0.4, label=name if a == INCL[0][0] else None)
            left += vals[key]
        want = s["all_need"].get("DRAM", 0)
        ax2.plot([want, want], [ys[a] - 0.38, ys[a] + 0.38], color=INK, linestyle=":", linewidth=1.0,
                 label="All needed in DRAM" if a == INCL[0][0] else None)
        print(f"  {label:9s} DRAM holds {vals['DRAM']} needed in DRAM, {vals['HBM']} needed in HBM (pending "
              f"{dn.get('pending', 0)}), {vals['other']} other; {want} blocks needed in DRAM in all "
              f"({100 * vals['DRAM'] / want:.0f}% of them in DRAM)")
    ax2.set_xlabel("Blocks in DRAM", labelpad=1)
    for ax in (ax1, ax2):
        ax.set_yticks([ys[a] for a, _ in INCL], [label for _, label in INCL])
        ax.set_ylim(-0.6, len(INCL) - 0.4)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6, handlelength=1.2,
                  columnspacing=0.7, handletextpad=0.3, borderaxespad=0.15)
    ax1.set_xlim(0, 1.13 * max(snaps[a][1][line]["hbm"] + snaps[a][1][line]["dram"] - snaps[a][1][line]["both"]
                               for a, _ in INCL))
    fig.savefig(HERE / "blocks-held-snapshot.pdf")
    plt.close(fig)
    print("wrote blocks-held-snapshot.pdf")

    # The same counts at every snapshot after the warm-up: the snapshot's line
    # is not a lucky one.
    fig, ax = plt.subplots(figsize=(2.4, 1.2))
    steady = [ln for ln in common if WARM <= ln]
    for j, (a, label) in enumerate(INCL):
        color = OURS if a == "exclu" else BASELINES[0]
        ys_ = [snaps[a][1][ln]["hbm"] + snaps[a][1][ln]["dram"] - snaps[a][1][ln]["both"] for ln in steady]
        ax.plot(steady, ys_, color=color, marker=MARKERS[j], markersize=2.5, label=label)
        rep = [snaps[a][1][ln]["both"] for ln in steady if lo <= ln <= hi]
        dist = [y for ln, y in zip(steady, ys_) if lo <= ln <= hi]
        print(f"  {label:9s} lines {lo}-{hi}: distinct {min(dist)}-{max(dist)} (mean {statistics.mean(dist):.0f}), "
              f"replicas {min(rep)}-{max(rep)} (mean {statistics.mean(rep):.0f})")
    ax.axhline(HBM_BLOCKS + DRAM_BLOCKS, color=MUTED, linestyle="--", linewidth=0.8)
    ax.axvline(line, color=MUTED, linestyle=":", linewidth=0.8)
    ax.set_ylim(0, 1.15 * (HBM_BLOCKS + DRAM_BLOCKS))
    ax.set_xlabel("Trace line")
    ax.set_ylabel("Distinct blocks")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    fig.savefig(HERE / "blocks-held-over-time.pdf")
    plt.close(fig)
    print("wrote blocks-held-over-time.pdf")

# ---- TTFT, hits, and the requests that need DRAM ----

def incl_vs_excl(runs, keys, table, out, arms=INCL):
    """Mean TTFT, hits, and where the requests needing DRAM read their prefix,
    per arm (inclusive first, ours last); runs: arm -> load(), keys: the lines."""
    print(f"\n{' vs '.join(label for _, label in arms)} -> {out} ({len(keys)} requests)")
    for a, label in arms:
        v = [runs[a][0][k] for k in keys]
        print(f"  {label:9s} TTFT mean {statistics.mean(r['ttft'] for r in v):6.1f} p90 "
              f"{pct([r['ttft'] for r in v], .9):6.1f} | prefill e2e {statistics.mean(r['e2e'] for r in v):6.1f} "
              f"(exposed load {statistics.mean(r['stall'] for r in v):4.1f}) | queue and other "
              f"{statistics.mean(r['ttft'] - r['e2e'] - r['blocked'] for r in v):6.1f} ms")
    for (slow, sl), (fast, fl) in zip(arms, arms[1:]):
        m, hw = paired(runs[slow][0], runs[fast][0], keys)
        print(f"  {fl} faster than {sl} by {m:+.1f} +- {hw:.1f} ms")
    if len(arms) > 2:
        m, hw = paired(runs[arms[0][0]][0], runs[arms[-1][0]][0], keys)
        print(f"  {arms[-1][1]} faster than {arms[0][1]} by {m:+.1f} +- {hw:.1f} ms")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(3.4 + 0.45 * (len(arms) - 2), 1.3),
                                        gridspec_kw={"wspace": 1.0})
    tops = []
    for j, (a, label) in enumerate(arms):
        color, hatch = bar_style(j, len(arms))
        mean = statistics.mean(runs[a][0][k]["ttft"] for k in keys)
        tops.append(mean)
        ax1.bar(j, mean, 0.6, color=color, hatch=hatch, edgecolor="black", linewidth=0.4)
        ax1.annotate(f"{mean:.0f}", (j, mean), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6.5)
    ax1.set_ylim(0, 1.2 * max(tops))
    ax1.set_ylabel("Mean TTFT (ms)")
    for ax, sel, name in ((ax2, keys, "all requests"),
                          (ax3, [k for k in keys if table[str(k)]["own_tier"] == "DRAM"], "needing DRAM")):
        for j, (a, label) in enumerate(arms):
            h = hits(runs[a][0], sel)
            if ax is ax3:
                # Of the prefix only: how much of it DRAM served.
                tot = sum(h.values())
                h = {t: v / tot for t, v in h.items()}
            bottom = 0
            for t, tname, color, hatch in TIERS:
                ax.bar(j, h[t], 0.6, bottom=bottom, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                       label=tname if j == 0 and ax is ax2 else None)
                bottom += h[t]
            print(f"  {label:9s} {name:14s} ({len(sel)} requests) HBM / DRAM / SSD "
                  + " / ".join(f"{100 * h[t]:4.1f}" for t, *_ in TIERS)
                  + ("% of the prefix" if ax is ax3 else "% of prompt tokens"))
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_ylabel("Hit rate")
    ax3.set_ylabel("Prefix source")
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(range(len(arms)), [label if label == "KVPilot" else label[:4] + "." for _, label in arms],
                      rotation=45 if len(arms) > 2 else 0, ha="right" if len(arms) > 2 else "center",
                      rotation_mode="anchor")
        ax.set_xlim(-0.6, len(arms) - 0.4)
    top_legend(fig, [ax2])
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


if len(incl) == 2:
    incl_vs_excl(runs, keys, table, "incl-vs-excl.pdf")
runs1 = {a: load(RAW1 / str(RPM) / a) for a, _ in INCL1}
keys1 = sorted(k for k in set.intersection(*(set(r[0]) for r in runs1.values())) if k >= WARM1)
incl_vs_excl(runs1, keys1, json.load(open(RAW1 / TABLE1)), "incl-vs-excl-x1.pdf", INCL1)

# ---- allocation strategies ----

alloc = [a for a, _ in ALLOC if a in runs]
if len(alloc) == len(ALLOC):
    print("\nallocation when HBM is short (same exclusive placement, reserve)")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.3, 1.35), gridspec_kw={"wspace": 0.45})
    parts = (("Prefill", COMPUTE, None), ("Wait for HBM", WAIT, None), ("Queue and other", GRID, None))
    means = {a: statistics.mean(runs[a][0][k]["ttft"] for k in keys) for a, _ in ALLOC}
    # A bar past twice the next tallest is cut at the axis top, its value on it.
    top = 2 * sorted(means.values())[-2]
    for j, (a, label) in enumerate(ALLOC):
        v = [runs[a][0][k] for k in keys]
        e2e = statistics.mean(r["e2e"] for r in v)
        blocked = statistics.mean(r["blocked"] for r in v)
        rest = means[a] - e2e - blocked
        bottom = 0
        for val, (name, color, hatch) in zip((e2e, blocked, rest), parts):
            ax1.bar(j, val, 0.6, bottom=bottom, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=name if j == 0 else None)
            bottom += val
        text = f"{bottom / 1000:.1f} s" if bottom > top else f"{bottom:.0f}"
        ax1.annotate(text, (j, min(bottom, top)), xytext=(0, -1.5 if bottom > top else 1.5),
                     textcoords="offset points", ha="center", va="top" if bottom > top else "bottom",
                     fontsize=6.5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none")
                     if bottom > top else None)
        h = hits(runs[a][0], keys)
        b = 0
        for t, tname, color, hatch in TIERS:
            ax2.bar(j, h[t], 0.6, bottom=b, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=tname if j == 0 else None)
            b += h[t]
        ax2.annotate(f"{100 * b:.1f}%", (j, b), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6.5)
        print(f"  {label:9s} TTFT {bottom:7.1f} = prefill {e2e:6.1f} + wait for HBM {blocked:5.1f} + queue/other "
              f"{rest:7.1f} ms | hit rate {100 * b:4.1f}% (HBM / DRAM / SSD "
              + " / ".join(f"{100 * h[t]:4.1f}" for t, *_ in TIERS) + ")")
    for (slow, sl), (fast, fl) in zip(ALLOC, ALLOC[1:]):
        m, hw = paired(runs[slow][0], runs[fast][0], keys)
        print(f"  {fl} faster than {sl} by {m:+.1f} +- {hw:.1f} ms")
    ax1.set_ylabel("Mean TTFT (ms)")
    ax1.set_ylim(0, top)
    ax2.set_ylabel("Hit rate")
    ax2.set_ylim(0, 1.12)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(ALLOC)), [label for _, label in ALLOC], rotation=20, ha="right",
                      rotation_mode="anchor")
        ax.set_xlim(-0.6, len(ALLOC) - 0.4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(parts), fontsize=6,
                  handlelength=1.0, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.2)
    fig.savefig(HERE / "alloc-strategies.pdf")
    plt.close(fig)
    print("wrote alloc-strategies.pdf")
