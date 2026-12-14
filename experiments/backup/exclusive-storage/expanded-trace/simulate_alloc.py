"""Simulated Figure 4 with the blockwise placement: recompute / wait /
pipeline when HBM is short, one request in flight (-p 1, the trace's own
decode lengths, as the EXP1-new -p 1 runs).

    python3 simulate_alloc.py [q38-x1|q30-x2 ...]   # default: both

  q38-x1  Qwen3.8 TP 4 on Eval-EXP1-new's SWE trace: HBM 1180 blocks of 1024 +
          4 state blocks per session alive in the trace's first quarter
          (1540), DRAM 27 GiB per rank (../Eval-EXP1-new/simulate.py)
  q30-x2  Qwen3-30B TP 2 on this directory's SWE x2 trace, default capacity
          (HBM 2361 blocks of 512, DRAM 100 GiB per rank)
DRAM at watermark 0.9; the unblocking reserve as the runs' (one prefill
chunk of KV blocks + the state blocks).
  exclbr  recompute: a short admission frees held blocks unwritten (all or
          nothing; else it waits as exclbw). A hole in a prefix ends the
          hit there (a hybrid model keeps no state to resume from inside a
          prefix, so its turn computes it all).
  exclbw  wait: no lending; held blocks are written to DRAM first.
  exclb   pipeline: lending, as run.
The reqwise versions (exclr / exclw / exclu) are printed for reference.
Checks the simulator first against the runs it can, per config (see CHECKS).
Writes sim/alloc-strategies-<config>-blockwise-p1.pdf.
"""
import gzip
import inspect
import json
import re
import statistics as st
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "paper-figure/Eval-EXP1-new"
FINAL = ROOT / "paper-figure/Eval-EXP1-Final/raw"
sys.path.insert(0, str(ROOT / "datasets/block-priority-trace"))
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
import sim_placement as sp  # noqa: E402
from paperstyle import *  # noqa: E402,F403

TPOT = 14.0
CONFIGS = {
    "q38-x1": dict(prof="qwen3.8", name="Qwen3.8, SWE", trace=E1 / "exp1new_swe.jsonl",
                   table=E1 / "signal_exp1new_swe_q38.json", coeffs=E1 / "coeffs_q38_t1.json",
                   hbm=1180 + 4 * 90, dram_gib=27, reserve=8 + 4, warm=202),
    "q30-x2": dict(prof="qwen3-30b", name="Qwen3-30B, SWE x2", trace=HERE / "exp3_swe_x2.jsonl",
                   table=HERE / "signal_exp3_swe_x2.json", coeffs=HERE / "coeffs_q30_t1.json",
                   hbm=2361, dram_gib=100, reserve=16, warm=404),
}
# Runs to check the simulator against: (label, config overrides, arm, run dir,
# arrivals trace or None for -p 1, decode cap).
CHECKS = {
    "q38-x1": [(f"-p 1 {a}", {}, a, E1 / "raw/swe/q38" / a, None, None) for a in ("lru", "belady")]
              + [(f"RPM {r} exclb", {}, "exclb", FINAL / "swe/q38" / str(r) / "exclb",
                  E1 / "rpm/q38" / str(r) / "exp1new_swe.jsonl", 16) for r in (60, 180, 300)],
    "q30-x2": [(f"x2 RPM 180 {a}", {}, a, HERE / "raw/x2/180" / a, HERE / "raw/x2/exp3_swe_x2.jsonl", 16)
               for a in ("exclr", "exclw", "exclu")]
              + [(f"x1 pool {p} RPM 180 exclb", dict(trace=E1 / "exp1new_swe.jsonl",
                                                     table=E1 / "signal_exp1new_swe.json", warm=202,
                                                     scale=float(p)),
                  "exclb", E1 / "raw-pool/swe/q30" / p / "180" / "exclb",
                  E1 / "rpm/q30/180/exp1new_swe.jsonl", 16) for p in ("1", "0.5")],
}

# The admission's shortfall, with recompute dropping what it lacks instead of
# lending or writing it (the base step would still wait for the next write or
# signal after a drop made room).
_SRC = textwrap.dedent(inspect.getsource(sp.Sim.step))
_OLD = textwrap.indent("""picked = []
if self.lend_ok and short <= P - H:
    picked = self.pick(short, own)
""", " " * 12)
_NEW = textwrap.indent("""picked = []
if self.drop_mode:
    picked = self.pick(short, own)
    if len(picked) == short:
        for c in picked:
            self.hdrop(c)
        self.stats["drop"] += 1
        self.stats["dropped"] += short
        picked = []
elif self.lend_ok and short <= P - H:
    picked = self.pick(short, own)
""", " " * 12)
if _SRC.count(_OLD) != 1:
    raise SystemExit("sim_placement.Sim.step changed: update the recompute patch")
_ns = dict(vars(sp))
exec(_SRC.replace(_OLD, _NEW), _ns)
BASE = {"exclbr": "exclb", "exclbw": "exclb", "exclr": "exclu", "exclw": "exclu"}


class Sim(sp.Sim):
    def __init__(self, arm, *a, **k):
        super().__init__(BASE.get(arm, arm), *a, **k)
        self.drop_mode = arm in ("exclbr", "exclr")
        if arm in ("exclbr", "exclbw", "exclr", "exclw"):
            self.lend_ok = False

    step = _ns["step"]


def run(cfg, arm, arrivals_path=None, cap=None):
    """The simulated requests after the warm-up and the run's stats."""
    prof = sp.PROFILES[cfg["prof"]]
    rows = [json.loads(x) for x in open(arrivals_path or cfg["trace"])]
    if cap:
        rows = [dict(r, output_length=min(r["output_length"], cap)) for r in rows]
    table = json.load(open(cfg["table"]))
    reqs = sp.make_reqs(rows, [table[str(i)]["next_suffix"] for i in range(len(rows))], prof)
    M = sp.tm.TimeModel.load(str(cfg["coeffs"]), prof["block"])
    scale = cfg.get("scale", 1.0)
    dram = int(int(sp.WATERMARK * cfg["dram_gib"] / prof["block_gib"]) * scale)
    s = Sim(arm, reqs, M, int(cfg["hbm"] * scale), dram, cfg["reserve"], sp.default_cost(TPOT, prof), prof,
            [float(r["timestamp"]) for r in rows] if arrivals_path else None)
    recs = [r for r in s.run() if r["i"] >= cfg["warm"]]
    return recs, s.stats, rows


OK = re.compile(r"^\[ok \] idx=(\d+) .*? sent=([\d.]+)")
PRE = re.compile(r"KVPilot prefill req=\S+ line=(\d+) .*? done=([\d.]+) blocked=([\d.]+)ms")
STATS = re.compile(r"KVPilot exclusive heads=.*? stats=(\{.*\})")


def measured(d, warm):
    """Mean TTFT over the lines after the warm-up, the requests that waited
    for HBM, and the last exclusive stats."""
    sent = {int(m[1]): float(m[2]) for x in open(d / "benchmark.log") if (m := OK.match(x))}
    ttft, waited, stats = [], 0, {}
    for x in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        if (m := PRE.search(x)) and int(m[1]) in sent and int(m[1]) >= warm:
            ttft.append((float(m[2]) - sent[int(m[1])]) * 1e3)
            waited += float(m[3]) > 0
        elif m := STATS.search(x):
            stats = eval(m[1])
    return st.mean(ttft), waited, stats


def summary(recs, rows, block):
    n = sum(rows[r["i"]]["input_length"] for r in recs)
    h = {t: sum(r[t] for r in recs) * block / n for t in ("hbm", "dram", "ssd")}
    e2e, blocked, ttft = (st.mean(r[k] for r in recs) for k in ("e2e", "blocked", "ttft"))
    return dict(ttft=ttft, e2e=e2e, blocked=blocked, rest=ttft - e2e - blocked, hits=h)


SHOW = ("lend", "lent", "blocked", "demoted", "drop", "dropped", "reserve_demote")
ARMS = (("exclbr", "Recompute"), ("exclbw", "Wait"), ("exclb", "Pipeline"))
TIERS = (("hbm", "HBM", AQUA, "//"), ("dram", "DRAM", YELLOW, "\\\\"), ("ssd", "SSD", MAGENTA, "xx"))


def main(key):
    cfg = CONFIGS[key]
    block = sp.PROFILES[cfg["prof"]]["block"]
    print(f"\n==== {key}: {cfg['name']}, HBM {cfg['hbm']} blocks of {block}, DRAM {cfg['dram_gib']} GiB/rank, "
          f"reserve {cfg['reserve']}; lines >= {cfg['warm']}")
    print("check against runs: simulated / run")
    for label, over, arm, d, arrivals, cap in CHECKS[key]:
        c = dict(cfg, **over)
        recs, stats, _ = run(c, arm, arrivals, cap)
        t, waited, real = measured(d, c["warm"])
        print(f"  {label:28s} TTFT {st.mean(r['ttft'] for r in recs):7.1f} / {t:7.1f} ms | lent admissions "
              f"{stats['lend']} / {real.get('lend_reqs', 0)}, blocks {stats['lent']} / {real.get('lent', 0)} | "
              f"drops {stats['drop']} / {real.get('drop_reqs', 0)}, blocks {stats['dropped']} / "
              f"{real.get('dropped', 0)} | waited {sum(r['blocked'] > 0 for r in recs)} / {waited}")
    print("-p 1, the trace's decode lengths")
    res = {}
    for arm, label in ARMS + (("exclr", "reqwise recompute"), ("exclw", "reqwise wait"),
                              ("exclu", "reqwise pipeline")):
        recs, stats, rows = run(cfg, arm)
        r = res[arm] = summary(recs, rows, block)
        print(f"  {label:17s} TTFT {r['ttft']:7.1f} = prefill {r['e2e']:6.1f} + wait for HBM {r['blocked']:5.1f} "
              f"+ other {r['rest']:5.1f} ms | hit rate {100 * sum(r['hits'].values()):4.1f}% (HBM / DRAM / SSD "
              + " / ".join(f"{100 * v:4.1f}" for v in r["hits"].values()) + ") | waited "
              f"{sum(x['blocked'] > 0 for x in recs)} | "
              + " ".join(f"{k}={v}" for k, v in sorted(stats.items()) if k in SHOW))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.3, 1.35), gridspec_kw={"wspace": 0.45})
    parts = (("Prefill", COMPUTE, "e2e"), ("Wait for HBM", WAIT, "blocked"), ("Other", GRID, "rest"))
    for j, (arm, label) in enumerate(ARMS):
        r = res[arm]
        bottom = 0
        for name, color, k in parts:
            ax1.bar(j, r[k], 0.6, bottom=bottom, color=color, edgecolor="black", linewidth=0.4,
                    label=name if j == 0 else None)
            bottom += r[k]
        ax1.annotate(f"{bottom:.0f}", (j, bottom), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6.5)
        b = 0
        for t, name, color, hatch in TIERS:
            ax2.bar(j, r["hits"][t], 0.6, bottom=b, color=color, hatch=hatch, edgecolor="black", linewidth=0.4,
                    label=name if j == 0 else None)
            b += r["hits"][t]
        ax2.annotate(f"{100 * b:.1f}%", (j, b), xytext=(0, 1.5), textcoords="offset points", ha="center",
                     va="bottom", fontsize=6.5)
    ax1.set_ylim(0, 1.2 * max(res[a]["ttft"] for a, _ in ARMS))
    ax1.set_ylabel("Mean TTFT (ms)")
    ax2.set_ylabel("Hit rate")
    ax2.set_ylim(0, 1.12)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(ARMS)), [label for _, label in ARMS], rotation=20, ha="right",
                      rotation_mode="anchor")
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6, handlelength=1.0,
                  columnspacing=0.6, handletextpad=0.3, borderaxespad=0.2)
    out = HERE / "sim" / f"alloc-strategies-{key}-blockwise-p1.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    for key in sys.argv[1:] or CONFIGS:
        main(key)
