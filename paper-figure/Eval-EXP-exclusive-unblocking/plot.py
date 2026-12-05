"""Benefits of unblocking exclusive storage, Qwen3-30B-A3B at TP 2.

    python3 plot.py
    python3 plot.py --perreq-only

Capacity: raw/capacity/<incp|exclb>/ (benchmark.log, prefill-0.log.gz),
Eval-EXP1-new's SWE trace at RPM 180, and its signal table
raw/capacity/signal_exp1new_swe.json; inclusive-penalty-reqwise against
KVPilot (exclusive-penalty-blockwise-unblocking).

  capacity.pdf             (a) at one steady-state line (the emptier of HBM
                           and DRAM fullest) the distinct blocks HBM and DRAM
                           hold, inclusive's replicas = blocks in both; (b)
                           mean TTFT; (c) where the prompt tokens came from.
                           Printed too: what DRAM holds by the tier its
                           sessions need, where the requests needing DRAM
                           read their prefix

Allocation: raw/perreq/<ideal|wait|kvpilot>/ and raw/perreq/cells_<trace>.json
(the scripted requests, one at a time, HBM holding only the suffix's room).

  perreq-ttft-breakdown.pdf  per prefix and suffix: compute, exposed load and
                           exposed store; compute aligned to Ideal, exposed
                           components unchanged (not raw measured TTFT)

Prints every number on the figures.
"""
import argparse
import ast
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
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paperstyle import *  # noqa: E402,F403

RAW = HERE / "raw"
NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms done=([\d.]+) blocked=([\d.]+)ms")
RET = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
SNAP = re.compile(r"KVPilot snapshot line=(\d+) hbm=(\d+) hbm_untracked=(\d+) dram=(\d+) both=(\d+) "
                  r"tracked=(\d+) hbm_need=(\{.*?\}) dram_need=(\{.*?\}) all_need=(\{.*?\}) query_ms=([\d.]+)")
EVICT = re.compile(r"KVPilot exclusive evict req=(\S+) blocks=(\d+) .*?put_start_ms=([\d.]+) copied_ms=([\d.]+)"
                   r"(?: failed=\d+ prealloc=(\d+))?")
OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")
BATCH = 50

# ---- capacity ----------------------------------------------------------------

CAP = (("incp", "Inclusive"), ("exclb", "KVPilot"))
# Eval-EXP1-new's SWE warm-up (simulate.py).
WARM = 202
HBM_BLOCKS = 2361
# 100 GiB per TP rank under the 0.9 watermark, 48 MiB a block (two ranks).
DRAM_BLOCKS = int(2 * 100 * 0.9 * 1024 / 48)
TIERS = (("hbm", "HBM", AQUA, "//"), ("dram", "DRAM", YELLOW, "\\\\"), ("ssd", "SSD", MAGENTA, "xx"))


def load(d):
    """One run: line -> request (ms; hbm / dram / ssd / new tokens), the
    snapshots by line."""
    sent = {int(m[1]): float(m[2]) for x in open(d / "benchmark.log", errors="replace") if (m := OK.match(x))}
    reqs, rid_line, ssd, snaps = {}, {}, defaultdict(int), {}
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
                               blocked=float(m[10]), prompt=int(m[3]), new=int(m[4]), hbm=int(m[5]),
                               loaded=int(m[6]))
        elif m := SNAP.search(x):
            snaps[int(m[1])] = dict(hbm=int(m[2]), untracked=int(m[3]), dram=int(m[4]), both=int(m[5]),
                                    hbm_need=ast.literal_eval(m[7]), dram_need=ast.literal_eval(m[8]),
                                    all_need=ast.literal_eval(m[9]))
    for rid, k in rid_line.items():
        r = reqs[k]
        r["ssd"] = min(ssd.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
    return reqs, snaps


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def paired(a, b, keys):
    """Mean of a - b TTFT over keys and its 95% half-width over batch means."""
    d = [a[k]["ttft"] - b[k]["ttft"] for k in keys]
    nb = len(d) // BATCH
    means = [st.mean(d[i * BATCH:(i + 1) * BATCH]) for i in range(nb)]
    return st.mean(d), 1.96 * st.stdev(means) / nb ** 0.5


def hits(run, keys):
    prompt = sum(run[k]["prompt"] for k in keys)
    return {t: sum(run[k][t] for k in keys) / prompt for t, *_ in TIERS}


def bar_style(j, n):
    """The j-th of n bars: the last one is ours (solid), the others baselines."""
    return (OURS, None) if j == n - 1 else (BASELINES[j], HATCHES[j])


def capacity():
    if not all((RAW / "capacity" / a / "prefill-0.log.gz").exists() for a, _ in CAP):
        print("capacity: runs missing, skipped")
        return
    table = json.load(open(RAW / "capacity" / "signal_exp1new_swe.json"))
    runs = {a: load(RAW / "capacity" / a) for a, _ in CAP}
    keys = sorted(k for k in set.intersection(*(set(runs[a][0]) for a, _ in CAP)) if k >= WARM)
    print(f"capacity: SWE, RPM 180, lines >= {WARM}: {len(keys)} requests")
    for a, label in CAP:
        v = [runs[a][0][k] for k in keys]
        h = hits(runs[a][0], keys)
        print(f"  {label:9s} TTFT mean {st.mean(r['ttft'] for r in v):6.1f} p50 {pct([r['ttft'] for r in v], .5):6.1f} "
              f"p90 {pct([r['ttft'] for r in v], .9):6.1f} | prefill e2e {st.mean(r['e2e'] for r in v):6.1f} "
              f"(exposed load {st.mean(r['stall'] for r in v):4.1f}) waiting for HBM "
              f"{st.mean(r['blocked'] for r in v):4.1f} | queue and other "
              f"{st.mean(r['ttft'] - r['e2e'] - r['blocked'] for r in v):6.1f} | hits HBM / DRAM / SSD "
              + " / ".join(f"{100 * h[t]:4.1f}" for t, *_ in TIERS) + f" = {100 * sum(h.values()):4.1f}%")
    m, hw = paired(runs["incp"][0], runs["exclb"][0], keys)
    print(f"  KVPilot faster than inclusive by {m:+.1f} +- {hw:.1f} ms")

    # The snapshot: the line in the middle half after the warm-up (sessions
    # start before it and drain after it) where the emptier tier is fullest.
    common = sorted(set(runs["incp"][1]) & set(runs["exclb"][1]))
    fill = {ln: min(min((s["hbm"] + s["untracked"]) / HBM_BLOCKS, s["dram"] / DRAM_BLOCKS)
                    for s in (runs[a][1][ln] for a, _ in CAP)) for ln in common}
    lo, hi = WARM + (len(table) - WARM) // 4, WARM + 3 * (len(table) - WARM) // 4
    line = max((ln for ln in common if lo <= ln <= hi), key=lambda ln: fill[ln])
    print(f"\nsnapshots (HBM {HBM_BLOCKS}, DRAM {DRAM_BLOCKS} blocks), {len(common)} common; chosen line {line} "
          f"(fullest in lines {lo}-{hi}): both tiers >= {100 * fill[line]:.0f}% full in both runs")
    for a, label in CAP:
        s = runs[a][1][line]
        print(f"  {label:9s} HBM {s['hbm'] + s['untracked']} / {HBM_BLOCKS} blocks, DRAM {s['dram']} / {DRAM_BLOCKS}")
    for a, label in CAP:
        dist = [runs[a][1][ln]["hbm"] + runs[a][1][ln]["dram"] - runs[a][1][ln]["both"]
                for ln in common if lo <= ln <= hi]
        rep = [runs[a][1][ln]["both"] for ln in common if lo <= ln <= hi]
        print(f"  {label:9s} lines {lo}-{hi}: distinct {min(dist)}-{max(dist)} (mean {st.mean(dist):.0f}), "
              f"replicas {min(rep)}-{max(rep)} (mean {st.mean(rep):.0f})")

    for a, label in CAP:
        s = runs[a][1][line]
        dn = s["dram_need"]
        want = s["all_need"].get("DRAM", 0)
        need_hbm = dn.get("HBM", 0) + dn.get("pending", 0)
        print(f"  {label:9s} DRAM holds {dn.get('DRAM', 0)} needed in DRAM, {need_hbm} needed in HBM (pending "
              f"{dn.get('pending', 0)}), {s['dram'] - dn.get('DRAM', 0) - need_hbm} other; {want} needed in DRAM "
              f"in all ({100 * dn.get('DRAM', 0) / max(want, 1):.0f}% of them in DRAM)")
    sel = [k for k in keys if table[str(k)]["own_tier"] == "DRAM"]
    for a, label in CAP:
        h = hits(runs[a][0], sel)
        tot = sum(h.values())
        print(f"  {label:9s} requests needing DRAM ({len(sel)}): prefix from HBM / DRAM / SSD "
              + " / ".join(f"{100 * h[t] / tot:4.1f}" for t, *_ in TIERS) + "%")

    # (a) distinct blocks at the snapshot, (b) mean TTFT, (c) hit rate.
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(3.33, 1.35), gridspec_kw={"wspace": 0.95})
    parts = (("HBM", AQUA, "//"), ("Replica", WAIT, None), ("DRAM", YELLOW, "\\\\"))
    tops = []
    for j, (a, label) in enumerate(CAP):
        s = runs[a][1][line]
        vals = (s["hbm"] - s["both"], s["both"], s["dram"] - s["both"])
        bottom = 0
        for v, (name, color, hatch) in zip(vals, parts):
            ax1.bar(j, v, 0.6, bottom=bottom, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=None if name in ("HBM", "DRAM") else "HBM and DRAM (replica)")
            bottom += v
        tops.append(bottom)
        ax1.annotate(f"{bottom:,}", (j, bottom), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6)
        print(f"  {label:9s} line {line}: HBM only {vals[0]}, in both {vals[1]}, DRAM only {vals[2]}: {bottom} "
              f"distinct (HBM {s['hbm']} + {s['untracked']} untracked, DRAM {s['dram']})")
    print(f"  KVPilot holds {tops[1] - tops[0]:+,} distinct blocks ({100 * (tops[1] / tops[0] - 1):+.0f}%)")
    ax1.set_ylim(0, 1.2 * max(tops))
    ax1.set_ylabel("Blocks held")
    means = []
    for j, (a, label) in enumerate(CAP):
        color, hatch = bar_style(j, len(CAP))
        mean = st.mean(runs[a][0][k]["ttft"] for k in keys)
        means.append(mean)
        ax2.bar(j, mean, 0.6, color=color, hatch=hatch, edgecolor="black", linewidth=0.4)
        ax2.annotate(f"{mean:.0f}", (j, mean), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6)
    ax2.set_ylim(0, 1.2 * max(means))
    ax2.set_ylabel("Mean TTFT (ms)")
    for j, (a, label) in enumerate(CAP):
        h = hits(runs[a][0], keys)
        bottom = 0
        for t, tname, color, hatch in TIERS:
            ax3.bar(j, h[t], 0.6, bottom=bottom, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=tname if j == 0 else None)
            bottom += h[t]
        ax3.annotate(f"{100 * bottom:.0f}%", (j, bottom), xytext=(0, 1.5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6)
    ax3.set_ylim(0, 1.15)
    ax3.set_yticks([0, 0.5, 1.0])
    ax3.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax3.set_ylabel("Hit rate")
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(range(len(CAP)), ["Incl." if a == "incp" else label for a, label in CAP])
        ax.set_xlim(-0.6, len(CAP) - 0.4)
    top_legend(fig, [ax3, ax1])
    fig.savefig(HERE / "capacity.pdf")
    plt.close(fig)
    print("wrote capacity.pdf")


# ---- allocation, per request ----------------------------------------------------

# name, label, the trace its cells come from
PERREQ = (("ideal", "Ideal", "perreq_ideal"), ("wait", "Wait", "perreq"), ("kvpilot", "KVPilot", "perreq"))
BLOCK, RESERVE = 512, 16
# The trace also has suffix 4096; the figure leaves it out.
SUFFIXES = (64, 256, 1024)


def load_perreq(arm, trace):
    """Test line -> request dict, over the cells of `trace`."""
    d = RAW / "perreq" / arm
    cells = {int(k): v for k, v in json.load(open(RAW / "perreq" / f"cells_{trace}.json")).items()}
    sent = {int(m[1]): float(m[2]) for x in open(d / "benchmark.log", errors="replace") if (m := OK.match(x))}
    out, rid_line, lent = {}, {}, defaultdict(list)
    for x in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        if m := EVICT.search(x):
            lent[m[1]].append((int(m[2]), float(m[3]), int(m[5] or 0)))
        elif (m := PRE.search(x)) and int(m[2]) in cells:
            k = int(m[2])
            rid_line[m[1]] = k
            out[k] = dict(cells[k], ttft=(float(m[9]) - sent[k]) * 1e3, e2e=float(m[7]), stall=float(m[8]),
                          blocked=float(m[10]), hit=int(m[5]), loaded=int(m[6]))
    for rid, k in rid_line.items():
        ev = lent.get(rid, [])
        # The slower TP rank's PutStart; preallocated: the fewest of the ranks.
        out[k]["lent"] = max((b for b, _, _ in ev), default=0)
        out[k]["put_ms"] = max((p for _, p, _ in ev), default=0.0)
        out[k]["prealloc"] = min((n for _, _, n in ev), default=0)
    missing = set(cells) - set(out)
    if missing:
        raise SystemExit(f"{arm}: no prefill line for test lines {sorted(missing)[:5]}...")
    return out


def perreq():
    if not all((RAW / "perreq" / a / "prefill-0.log.gz").exists() for a, _, _ in PERREQ):
        print("perreq: runs missing, skipped")
        return
    runs = {a: load_perreq(a, trace) for a, _, trace in PERREQ}
    by_cell = {a: defaultdict(list) for a in runs}
    for a, reqs in runs.items():
        for r in reqs.values():
            by_cell[a][(r["prefix"], r["suffix"])].append(r)
    prefixes = sorted({p for p, _ in by_cell["ideal"]})
    print("\nper request: arm prefix suffix rep | TTFT e2e stall blocked | hit / loaded tokens | lent blocks "
          "(preallocated), PutStart ms")
    for a, reqs in runs.items():
        for k in sorted(reqs):
            r = reqs[k]
            if r["suffix"] not in SUFFIXES:
                continue
            flag = "" if r["hit"] == 0 and r["loaded"] == r["prefix"] else "  <- prefix not all from DRAM"
            print(f"  {a:8s} {r['prefix'] // 1024:2d}K {r['suffix']:4d} {r['rep']} | {r['ttft']:7.1f} "
                  f"{r['e2e']:7.1f} {r['stall']:6.1f} {r['blocked']:6.1f} | {r['hit']}/{r['loaded']} | "
                  f"lent {r['lent']} ({r['prealloc']}), put {r['put_ms']:.1f}{flag}")
    # Median over a cell's repeats: a service's first load from DRAM is slow.
    med = {a: {c: {k: st.median(r[k] for r in rs) for k in ("ttft", "e2e", "stall", "blocked", "put_ms")}
               for c, rs in cells.items()} for a, cells in by_cell.items()}
    parts = {}
    print("\nper cell, median over repeats (ms): compute + exposed load + exposed store = bar; other "
          "(frontend, lookup) printed only")
    for p in prefixes:
        for s in SUFFIXES:
            c = (p, s)
            line = []
            for a, label, _ in PERREQ:
                m = med[a][c]
                comp = m["e2e"] - m["stall"]
                if a == "kvpilot":
                    # The load as ideal's; the stall beyond it the store (the
                    # lend's setup on the forward thread and its copy).
                    load_ = min(m["stall"], med["ideal"][c]["stall"])
                    store = m["stall"] - load_
                else:
                    load_, store = m["stall"], m["blocked"]
                parts[(a, c)] = (comp, load_, store)
                bar = comp + load_ + store
                line.append(f"{label} {bar:6.1f} = {comp:6.1f} + {load_:5.1f} + {store:5.1f} "
                            f"[other {m['ttft'] - m['e2e'] - m['blocked']:5.1f}]")
            print(f"  {p // 1024:2d}K / {s:4d}: " + " | ".join(line))
            i, w, k = (sum(parts[(a, c)]) for a in ("ideal", "wait", "kvpilot"))
            print(f"             over ideal: wait {w - i:+6.1f} ms ({100 * (w / i - 1):+5.1f}%), KVPilot "
                  f"{k - i:+6.1f} ms ({100 * (k / i - 1):+5.1f}%)")

    # Align only the visualized compute component; keep raw statistics above.
    plot_parts = {(a, c): (parts[("ideal", c)][0], values[1], values[2])
                  for (a, c), values in parts.items()}
    print("\nplotted components (ms), compute aligned to Ideal; not raw measured TTFT:")
    for p in prefixes:
        for s in SUFFIXES:
            for a, label, _ in PERREQ:
                comp, load_, store = plot_parts[(a, (p, s))]
                print(f"  {p // 1024:2d}K / {s:4d} {label:7s}: "
                      f"{comp:.3f} + {load_:.3f} + {store:.3f} = {comp + load_ + store:.3f}")

    comps = (("Compute", COMPUTE), ("Exposed load", LOAD), ("Exposed store", VIOLET))
    hatch = {"ideal": "....", "wait": "////", "kvpilot": None}
    # Single column: three narrow panels, a two-row legend above.
    fig, axes = plt.subplots(1, len(SUFFIXES), figsize=(COL, 1.3), gridspec_kw={"wspace": 0.42})
    w = 0.84 / len(PERREQ)
    for ax, s in zip(axes, SUFFIXES):
        for j, (a, label, _) in enumerate(PERREQ):
            for i, p in enumerate(prefixes):
                x = i + (j - (len(PERREQ) - 1) / 2) * w
                bottom = 0
                for v, (name, color) in zip(plot_parts[(a, (p, s))], comps):
                    ax.bar(x, v, w, bottom=bottom, color=color, hatch=hatch[a], edgecolor="black", linewidth=0.25)
                    bottom += v
        ax.set_ylim(0, 1.08 * max(sum(parts[(a, (p, s))]) for a, _, _ in PERREQ for p in prefixes))
        ax.set_xticks(range(len(prefixes)), [str(p // 1024) for p in prefixes], fontsize=6)
        ax.tick_params(axis="y", labelsize=6, pad=1.5)
        ax.tick_params(axis="x", pad=1.5)
        ax.set_xlim(-0.55, len(prefixes) - 0.45)
        ax.set_title(f"Suffix {s}", fontsize=6.5, pad=1.5)
    axes[0].set_ylabel("TTFT (ms)", labelpad=1)
    fig.supxlabel("Prefix (K tokens)", fontsize=7, y=-0.07)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black", lw=0.3) for _, c in comps] + \
              [plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=0.3, hatch=hatch[a]) for a, _, _ in PERREQ]
    labels = [n for n, _ in comps] + [label for _, label, _ in PERREQ]
    # Filled by column: the parts in the first row, the systems in the second.
    order = [0, 3, 1, 4, 2, 5]
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, fontsize=6,
               handlelength=1.1, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1, labelspacing=0.25)
    fig.savefig(HERE / "perreq-ttft-breakdown.pdf")
    plt.close(fig)
    print("wrote perreq-ttft-breakdown.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perreq-only", action="store_true",
                        help="regenerate only the per-request breakdown")
    args = parser.parse_args()
    if not args.perreq_only:
        capacity()
    perreq()
