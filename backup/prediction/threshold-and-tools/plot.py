"""Eval-EXP2: effectiveness of storage-sensitivity prediction, on EXP1's SWE
trace with Qwen3-30B (exp1new_swe.jsonl, time model coeffs_q30_t1.json and
EXP1's runs of them); Fig. 2 on the SWE and TraceLab held-out pairs.

    python3 plot.py

Reads raw/ (the trace, the time model, prep.py's tool labels and held-out
tool-response histograms) and EXP1's nine runs of this trace and model,
../Eval-EXP1-Final/raw/swe/q30/<rpm>/<arm>/prefill-0.log.gz. Prints every
number on the figures; writes

  time-model-accuracy-lru-rpm60-sorted.pdf
                                the time model's compute and load time against
                                the LRU run's at RPM 60, per request with its own
                                suffix and HBM / DRAM / SSD split, request
                                percentile by measured time
  tool-response-by-type.pdf     tool response per tool type over the held-out
                                pairs of SWE and TraceLab, a box plot each over
                                the 50% ranked nearest its median
  tool-response-by-type-full.pdf
                                the same over all of them
  tool-response-by-type-top20{,-full}.pdf
                                the same two with 20 tool types
  tool-response-by-type-top20-pick10-full.pdf
                                the 10 of those 20 whose boxes (all pairs)
                                overlap least
  target-vs-actual-compute-sorted.pdf
                                per request the measured compute (line) and the
                                target load time (dots) at q 0.5 / 0.8 / 0.95,
                                request percentile by measured compute
  threshold-sensitivity.pdf     over the threshold: target load time, requests
                                whose load is not hidden, space per tier under
                                blockwise placement
  threshold-sensitivity-space-hide-submit.pdf
                                space panel alone; unlabeled (hide) turns use
                                the submit tool-response distribution
  threshold-sensitivity-space-hide-submit-t5.pdf
                                the same with place thresh 5%
  threshold-sensitivity-space-hide-submit-t3.pdf
                                the same with place thresh 3%
"""
import gzip
import itertools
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
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "experiments/common"))
from paperstyle import *  # noqa: E402,F403

RUNS = HERE.parent / "Eval-EXP1-Final/raw/swe/q30"
RPMS = (60, 180, 300)
ARMS = ("lru", "belady", "exclb")
# EXP1's warm-up: lines before every session class is first reused.
WARM = 202
BLOCK = 512
QUANTILE = 0.95
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
# EXP1's capacity: HBM blocks; Mooncake DRAM 100 GiB per TP rank at the 0.9
# watermark, a block 24 MiB per rank.
HBM_BLOCKS = 2361
DRAM_BLOCKS = int(0.9 * 100 / (24 / 1024))
BLOCK_GIB = 2 * 24 / 1024
# Fig. 2: per dataset the tool types with the most held-out pairs (turns
# without a tool call left out), most pairs first; (count, figure size, file
# suffix) per version.
FIG2_DATASETS = (("swe", "SWE"), ("tracelab", "TraceLab"))
TOP_TOOLS = ((10, (4.4, 1.45), ""), (20, (6.2, 1.6), "-top20"))
# Fig. 2's box per tool type: over this share of its held-out pairs ranked
# nearest its median.
CENTRAL = 0.5
TIERS = (("HBM", AQUA, "o"), ("DRAM", YELLOW, "s"), ("SSD", MAGENTA, "^"))


# ---- time model: vllm-dev/vllm/v1/core/kvpilot_time_model.py, frozen ----

def compute_features(p, s, chunk, capture, align=None):
    first, rest = [0.0] * 6, [0.0] * 6
    q, left, j = p, s, 0
    last = (p + s) // align * align if align else 0
    while left > 0:
        n = min(left, chunk)
        if q + n < last:
            n = n // align * align
        elif q < last < q + n:
            n = last - q
        out = first if j == 0 else rest
        pad = next((c for c in capture if n <= c), None)
        if pad is not None:
            out[0] += 1.0
            out[2] += pad
        else:
            out[1] += 1.0
            out[3] += n
        out[4] += n * (q + n / 2.0)
        out[5] += q
        q, left, j = q + n, left - n, j + 1
    return first, rest


def softplus(z):
    return z if z > 30.0 else math.log1p(math.exp(z))


class TimeModel:
    COMPUTE = ("d_graph", "d_eager", "b_graph", "b_eager", "a", "e")

    def __init__(self, k):
        self.k, self.comp = k, [k[name] for name in self.COMPUTE]
        self.thresh, self.chunk, self.capture = k["thresh"], k["chunk"], sorted(k["capture"])
        self.align = k.get("align")

    def chunks(self, p, s):
        first, rest = compute_features(p, s, self.chunk, self.capture, self.align)
        dot = lambda f: sum(a * b for a, b in zip(f, self.comp))  # noqa: E731
        return dot(first), dot(rest)

    def compute(self, p, s):
        """Prefill ms with the whole prefix in HBM."""
        return sum(self.chunks(p, s))

    def load(self, dram, ssd):
        """The load's own ms, `dram` / `ssd` prefix tokens from DRAM / SSD."""
        k = self.k
        if ssd:
            return max(k["c_dram"] * (dram + ssd) + k["f_dram"], k["c_ssd"] * ssd + k["f_ssd"])
        return k["c_dram"] * dram + k["f_dram"]

    def e2e(self, p, s, dram, ssd):
        """Prefill ms, `dram` / `ssd` of the p prefix tokens from DRAM / SSD."""
        c0, rest = self.chunks(p, s)
        if not dram and not ssd:
            return c0 + rest
        k = self.k
        first = (k["g_dram"] * dram + k["g_ssd"] * ssd + k["h_ssd"] if ssd
                 else k["g_dram"] * dram + k["h_dram"])
        load = self.load(dram, ssd)
        w = k["omega"] * c0 + k["w0"]
        z = (load + k["F"] - c0 - first - k["k"] * load) / w
        return c0 + first + k["k"] * load + w * softplus(z) + rest


M = TimeModel(json.load(open(HERE / "raw/coeffs_q30_t1.json")))


class FitModel:
    """raw/coeffs_q30_lru60.json (fit_time_model.py): compute and SSD load
    fitted on EXP1's LRU run at RPM 60 alone. Compute: the per-chunk formula
    times the median measured / formula ratio of the k fitted requests
    nearest in shape, a given trace line left out (so a request is never
    predicted from its own measurement)."""

    def __init__(self, k):
        self.k, self.chunk, self.capture = k, k["chunk"], sorted(k["capture"])
        c = k["compute"]
        self.groups = c["groups"]
        self.coef = np.array(c["const"] + c["prefix"] + c["attention"] + [c["eager_token"]])
        kn = k["knn"]
        self.nearest, self.scale = kn["k"], kn["scale"]
        pts = kn["points"]
        self.lines = np.array([pt[0] for pt in pts])
        self.pos = np.array([[math.log1p(pt[1]) / self.scale[0], math.log(pt[2]) / self.scale[1]] for pt in pts])
        self.ratio = np.array([pt[3] for pt in pts])

    def formula(self, p, s):
        """Per chunk: by its cudagraph size's group (eager last), a constant,
        a slope on the context q and one on n * (q + n / 2); eager also n."""
        ng = max(self.groups) + 1
        f = np.zeros(3 * ng + 1)
        q, left = p, s
        while left > 0:
            n = min(left, self.chunk)
            b = next((i for i, c in enumerate(self.capture) if n <= c), len(self.capture))
            g = self.groups[b]
            f[g] += 1
            f[ng + g] += q
            f[2 * ng + g] += n * (q + n / 2)
            if b == len(self.capture):
                f[3 * ng] += n
            q, left = q + n, left - n
        return float((f * self.coef).sum())

    def compute(self, p, s, exclude=None, ratio_q=0.5):
        """Prefill ms with the whole prefix in HBM; `exclude`: a trace line
        whose measurement is not used. `ratio_q`: quantile of the nearest
        measured/formula ratios (0.5 = median; lower = deliberate under-
        estimate for a one-sided target)."""
        d = np.linalg.norm(self.pos - [math.log1p(p) / self.scale[0], math.log(s) / self.scale[1]], axis=1)
        if exclude is not None:
            d[self.lines == exclude] = np.inf
        return self.formula(p, s) * float(np.quantile(self.ratio[np.argsort(d)[:self.nearest]], ratio_q))

    def load(self, dram, ssd):
        return TimeModel.load(self, dram, ssd)


FIT = FitModel(json.load(open(HERE / "raw/coeffs_q30_lru60.json")))


# ---- blockwise placement: vllm-dev/vllm/v1/core/kvpilot_blockwise.py ----

def safe_resp(dist, q):
    """The largest tool response of `dist` ([(tokens, probability)], sorted)
    that at least q of it reaches."""
    above, best = 1.0, dist[0][0]
    for s, p in dist:
        if above >= q - 1e-12:
            best = s
        above -= p
    return best


def place(n, s, thresh=None):
    """(HBM, DRAM, SSD) blocks of a turn's n prompt blocks, safe for a next
    turn of suffix s: the fewest HBM blocks with the rest in DRAM, then the
    most SSD blocks. `thresh`: override M.thresh (figure 4 keeps the default)."""
    lim = M.thresh if thresh is None else thresh
    c = M.compute(n * BLOCK, s)
    safe = lambda d, x: (M.e2e(n * BLOCK, s, d * BLOCK, x * BLOCK) - c) / c < lim  # noqa: E731
    h = next(h for h in range(n + 1) if safe(n - h, 0))
    m = n - h
    x = max(x for x in range(m + 1) if safe(m - x, x))
    return h, m - x, x


# ---- inputs ----

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE_RE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                 rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms")
# One line per TP rank, each counting the same tokens.
RET_RE = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
LOAD_RE = re.compile(rf"KVPilot load req=(\S+) tokens=(\d+) {NOT_NEXT}load=([\d.]+)ms")


def load_run(d):
    """line -> dict(e2e, stall, prompt, new, hbm, dram, ssd, load) of one run,
    times in ms. hbm: prompt tokens hit in HBM; dram / ssd: loaded from there;
    new: computed; load: the load's own duration (slowest TP rank)."""
    out, rid_line, ssd, ld = {}, {}, defaultdict(int), defaultdict(float)
    for line in gzip.open(d / "prefill-0.log.gz", "rt", errors="replace"):
        for m in RET_RE.finditer(line):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        for m in LOAD_RE.finditer(line):
            ld[m[1]] = max(ld[m[1]], float(m[3]))
        for m in PRE_RE.finditer(line):
            rid_line[m[1]] = int(m[2])
            out[int(m[2])] = dict(e2e=float(m[7]), stall=float(m[8]), prompt=int(m[3]), new=int(m[4]),
                                  hbm=int(m[5]), loaded=int(m[6]))
    for rid, k in rid_line.items():
        r = out[k]
        r["ssd"] = min(ssd.get(rid, 0), r["loaded"])
        r["dram"] = r["loaded"] - r["ssd"]
        r["load"] = ld.get(rid, 0.0)
    return out


rows = [json.loads(x) for x in open(HERE / "raw/exp1new_swe.jsonl")]
nxt, last = [None] * len(rows), {}
for i, r in enumerate(rows):
    if r["session_id"] in last:
        nxt[last[r["session_id"]]] = i
    last[r["session_id"]] = i
for i, j in enumerate(nxt):
    # The next turn's prompt extends this one's: its prefix is this turn's
    # full blocks.
    if j is not None and rows[j]["hash_ids"][:rows[i]["input_length"] // BLOCK] != \
            rows[i]["hash_ids"][:rows[i]["input_length"] // BLOCK]:
        raise SystemExit(f"line {j} does not extend line {i}")
def load_hists(ds):
    """label -> {tool response: count} over the dataset's held-out pairs."""
    return {lab: {int(resp): c for resp, c in h.items()}
            for lab, h in json.load(open(HERE / f"raw/tool-resp-hist-{ds}.json")).items()}


def load_labels(ds):
    return {int(k): v for k, v in json.load(open(HERE / f"raw/tool-labels-{ds}.json")).items()}


labels = load_labels("swe")
dist = {lab: sorted((resp, c / sum(h.values())) for resp, c in h.items()) for lab, h in load_hists("swe").items()}


def dist_of(label):
    """A label the held-out trajectories never made uses the mix (as the
    online predictor does)."""
    return dist.get(label, dist["*"])


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def rel_err(pred, meas):
    e = [p / m - 1 for p, m in zip(pred, meas)]
    return statistics.median(abs(x) for x in e), pct([abs(x) for x in e], 0.9), statistics.median(e)


def wape(pred, meas):
    """Weighted absolute percentage error: sum |pred - meas| / sum meas."""
    return sum(abs(p - m) for p, m in zip(pred, meas)) / sum(meas)


def log_ticks(axis, lo, hi):
    """Ticks of a log axis over [lo, hi]: powers of ten over two decades or
    more, 1-2-5 over one, else a few round numbers."""
    if hi / lo >= 10:
        subs = (1.0,) if hi / lo >= 100 else (1.0, 2.0, 5.0)
        axis.set_major_locator(LogLocator(base=10, subs=subs, numticks=12))
    else:
        axis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


LEGEND = dict(handlelength=1.2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
DOT = dict(s=1.5, linewidths=0, rasterized=True)

runs = {(rpm, arm): load_run(RUNS / str(rpm) / arm) for rpm in RPMS for arm in ARMS}
print(f"EXP1 runs of SWE / Qwen3-30B: {len(runs)}, {sum(len(r) for r in runs.values())} requests")


# ---- 1. time model against the runs ----

# The run the time model is compared on: LRU at RPM 60.
TM_RUN = (60, "lru")
TM_PANELS = (("compute", COMPUTE), ("load", LOAD))


def time_model_points(key):
    """[(measured, modeled) compute times, (measured, modeled) load times]
    of run `key`, each request with its own suffix and prefix split, a load
    only for a request that loaded; prints the model's errors."""
    cm, cp, lm, lp, ssd = [], [], [], [], []
    for line, r in runs[key].items():
        cm.append(r["e2e"] - r["stall"])
        cp.append(FIT.compute(r["prompt"] - r["new"], r["new"], exclude=line))
        if r["loaded"]:
            if not r["load"]:
                raise SystemExit("a request loaded tokens but logged no load time")
            lm.append(r["load"])
            lp.append(FIT.load(r["dram"], r["ssd"]))
            ssd.append(r["ssd"] > 0)
    print(f"\n1. time model fitted on {key[1]} RPM {key[0]} (raw/coeffs_q30_lru60.json; each request's compute "
          f"from the others) on that run (WAPE; |err| p50 / p90, bias)")
    for name, meas, pred in (("compute", cm, cp), ("load, all", lm, lp),
                             ("load, DRAM only", [m for m, x in zip(lm, ssd) if not x],
                              [p for p, x in zip(lp, ssd) if not x]),
                             ("load, with SSD", [m for m, x in zip(lm, ssd) if x], [p for p, x in zip(lp, ssd) if x])):
        if not meas:
            print(f"  {name:16s} n=    0")
            continue
        e = rel_err(pred, meas)
        print(f"  {name:16s} n={len(meas):5d}  WAPE {wape(pred, meas) * 100:4.1f}%; {e[0] * 100:.1f}% / "
              f"{e[1] * 100:.1f}%, {e[2] * 100:+.1f}%")
    return [(cm, cp), (lm, lp)]


def time_model_sorted(panels, out):
    """Per request its measured and modeled time, requests sorted by the
    measured one; x is the request percentile (same as EXP1's
    load-vs-compute-per-request)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.4), gridspec_kw={"wspace": 0.42})
    for ax, (meas, pred), (name, color) in zip(axes, panels, TM_PANELS):
        order = sorted(range(len(meas)), key=lambda k: meas[k])
        xs = [(i + 0.5) / len(order) for i in range(len(order))]
        # The measured (monotone) curve over the modeled one, which shows
        # where it zigzags off it.
        for ys, label, c, z in (([meas[k] for k in order], "Measured", MUTED, 3),
                                ([pred[k] for k in order], "Modeled", color, 2)):
            ax.plot(xs, ys, color=c, label=label, zorder=z)
        lo = min(min(meas), min(pred)) / 1.15
        hi = max(max(meas), max(pred)) * 1.15
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        log_ticks(ax.yaxis, lo, hi)
        ax.set_xlim(0, 1)
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylabel(f"{name.capitalize()} time (ms)")
        ax.text(0.4, 0.5, f"WAPE {wape(pred, meas) * 100:.1f}%", transform=ax.transAxes, ha="center",
                va="center", fontsize=6.5)
        ax.legend(loc="upper left", **LEGEND)
    fig.text(0.5, -0.03, "Request percentile", ha="center", va="top",
             fontsize=plt.rcParams["axes.labelsize"])
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


tm_panels = time_model_points(TM_RUN)
time_model_sorted(tm_panels, "time-model-accuracy-lru-rpm60-sorted.pdf")


# ---- 2. tool response by tool type ----

def central(h, share):
    """The `share` of a {value: count} histogram's values ranked nearest its
    median."""
    vals = [v for v in sorted(h) for _ in range(h[v])]
    cut = round(len(vals) * (1 - share) / 2)
    return vals[cut: len(vals) - cut]


def collapse(names):
    """Consecutive repeats written once with their count, the rest joined by
    `+`: [Read, Read, Grep] -> Read*2+Grep."""
    out = []
    for name in names:
        if out and out[-1][0] == name:
            out[-1][1] += 1
        else:
            out.append([name, 1])
    return "+".join(n if k == 1 else f"{n}*{k}" for n, k in out)


def tool_name(label):
    """A tool type's name on the axis. A label joins a turn's calls by `+`,
    and a bash call's programs by `+` too, those without a tool prefix: a
    bash call is written `bash:<programs>`, an editor command without its
    `str_replace_editor:` prefix; repeats as `*count` (Read+Read -> Read*2,
    Bash:grep+grep -> bash:grep*2), different ones joined by `+`."""
    calls = []
    for part in label.split("+"):
        if calls and calls[-1][0] == "bash" and ":" not in part and not part[:1].isupper():
            calls[-1][1].append(part)
        elif part.startswith("str_replace_editor:"):
            calls.append([part[len("str_replace_editor:"):], None])
        elif part.lower().startswith("bash:"):
            calls.append(["bash", [part[len("bash:"):]]])
        else:
            calls.append([part, None])
    return collapse("bash:" + collapse(progs) if tool == "bash" else tool for tool, progs in calls)


def distinct(hists, names, k, min_gap=0.1, min_width=0.15):
    """The k of `names` whose boxes (P25-P75 of all pairs, log10; a box
    narrower than min_width decades widened to it about its median) overlap
    least: the smallest sum over pairs of the overlap over the narrower box,
    among the sets whose medians are min_gap decades apart; a tie goes to the
    larger smallest gap, then to more pairs. In names' order."""
    box, counts = [], [sum(hists[name].values()) for name in names]
    for name in names:
        vals = central(hists[name], 1.0)
        q1, med, q3 = (math.log10(max(pct(vals, q), 1)) for q in (.25, .5, .75))
        if q3 - q1 < min_width:
            q1, q3 = med - min_width / 2, med + min_width / 2
        box.append((q1, med, q3))
    over = [[max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / min(a[2] - a[0], b[2] - b[0]) for b in box]
            for a in box]
    best = None
    for sub in itertools.combinations(range(len(names)), k):
        meds = sorted(box[i][1] for i in sub)
        gap = min(b - a for a, b in zip(meds, meds[1:]))
        if gap < min_gap:
            continue
        total = round(sum(over[i][j] for i, j in itertools.combinations(sub, 2)), 9)
        key = (total, round(-gap, 9), -sum(counts[i] for i in sub))
        if best is None or key < best[:3]:
            best = (*key, sub)
    print(f"    picked {k} of {len(names)}: boxes' overlap {best[0]:.2f} (sum of shares), medians at least "
          f"{-best[1]:.3f} decades apart")
    return [names[i] for i in best[3]]


def tool_response_figure(top_n, size, share, out, pick=None):
    """A box for each of the top_n tool types (or the `pick` of them whose
    boxes overlap least) over the `share` of its held-out pairs ranked
    nearest its median (1: all of them): P25-P75, median, whiskers P10-P90."""
    print(f"\n2. tool response by tool type, held-out pairs: the {top_n} tool types with the most pairs, "
          f"most first; a box over the {100 * share:.0f}% ranked nearest the median (P25-P75, median, whiskers "
          f"P10-P90); the full distribution's P25 / P50 / P75 for reference")
    fig, axes = plt.subplots(1, len(FIG2_DATASETS), figsize=size, sharey=True,
                             gridspec_kw={"wspace": 0.04})
    lo, top = float("inf"), 0
    for ax, (ds, ds_name) in zip(axes, FIG2_DATASETS):
        # Labels with the same name on the axis are one tool type, their
        # histograms added.
        hists, members = defaultdict(lambda: defaultdict(int)), defaultdict(list)
        for lab, h in load_hists(ds).items():
            if lab not in ("", "*"):
                members[tool_name(lab)].append(lab)
                for v, n in h.items():
                    hists[tool_name(lab)][v] += n
        tools = sorted(hists, key=lambda name: -sum(hists[name].values()))[:top_n]
        print(f"  {ds_name}")
        if pick:
            tools = distinct(hists, tools, pick)
        full = {name: central(hists[name], 1.0) for name in tools}
        print(f"    {'':24s} n, drawn | P10 / P25 / P50 / P75 / P90 drawn | full P25 / P50 / P75")
        stats = []
        for tool in tools:
            h = hists[tool]
            vals = central(h, share)
            st = dict(whislo=pct(vals, .1), q1=pct(vals, .25), med=pct(vals, .5), q3=pct(vals, .75),
                      whishi=pct(vals, .9), fliers=[])
            stats.append(st)
            lo, top = min(lo, st["whislo"]), max(top, st["whishi"])
            print(f"    {tool:24s} {sum(h.values()):7d}, {len(vals):6d} | "
                  + " / ".join(f"{st[k]:5d}" for k in ("whislo", "q1", "med", "q3", "whishi"))
                  + " | " + " / ".join(f"{pct(full[tool], q):5d}" for q in (.25, .5, .75))
                  + (f"  (labels: {', '.join(members[tool])})" if len(members[tool]) > 1 else ""))
        ax.bxp(stats, positions=range(len(tools)), widths=0.65, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor=COMPUTE, alpha=0.35, linewidth=0.6),
               medianprops=dict(color="black", linewidth=1.2), whiskerprops=dict(linewidth=0.6),
               capprops=dict(linewidth=0.6))
        ax.set_xticks(range(len(tools)), tools, rotation=45, ha="right",
                      rotation_mode="anchor", fontsize=6)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(tools) - 0.5)
        ax.text(0.03, 0.95, ds_name, transform=ax.transAxes, ha="left", va="top", fontsize=7)
    axes[0].set_yscale("log")
    axes[0].set_ylim(lo / 1.3, top * 1.3)
    axes[0].yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v < 1000 else f"{v / 1000:g}K"))
    axes[0].set_ylabel("Tool response (tokens)")
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


for top_n, size, suffix in TOP_TOOLS:
    tool_response_figure(top_n, size, CENTRAL, f"tool-response-by-type{suffix}.pdf")
    tool_response_figure(top_n, size, 1.0, f"tool-response-by-type{suffix}-full.pdf")
tool_response_figure(20, (4.4, 1.45), 1.0, "tool-response-by-type-top20-pick10-full.pdf", pick=10)


# ---- 3. target compute time against the measured one ----

# The actual compute: the next turn's in the run the time model was fitted
# on, where its whole prefix was reused.
pts, partial = [], 0
for i, r in enumerate(rows):
    j = nxt[i]
    if j is None or j < WARM or not labels.get(i):
        continue
    prefix = r["input_length"] // BLOCK * BLOCK
    nr = runs[TM_RUN][j]
    if nr["prompt"] - nr["new"] != prefix:
        partial += 1
        continue
    pts.append(dict(actual=nr["e2e"] - nr["stall"], prefix=prefix, label=labels[i], line=j,
                    known=r["input_length"] % BLOCK + r["output_length"]))
print(f"\n3. target vs actual compute (time model raw/coeffs_q30_lru60.json, the next turn's own measurement "
      f"left out; actual in {TM_RUN[1]} RPM {TM_RUN[0]}): {len(pts)} next turns after the warm-up; {partial} left "
      f"out (that run did not reuse the whole prefix)")

# Per request, requests sorted by the actual compute, at three q thresholds:
# the target load time is the compute at the q suffix, with the kNN ratio at
# RATIO_Q (below the median) so the target underestimates on purpose.
SORTED_THRESHOLDS = (0.5, 0.8, 0.95)
RATIO_Q = 0.2
order = sorted(pts, key=lambda p: p["actual"])
act = [p["actual"] for p in order]
print(f"  sorted by actual compute, kNN ratio P{100 * RATIO_Q:.0f}: target <= actual, target > actual+1%, "
      f"target > 1.1x actual, target / actual P10 / P50 / P90")
fig, axes = plt.subplots(1, len(SORTED_THRESHOLDS), figsize=(COL, 1.35), sharey=True,
                         gridspec_kw={"wspace": 0.04})
every = list(act)
for ax, q in zip(axes, SORTED_THRESHOLDS):
    tgt = [FIT.compute(p["prefix"], p["known"] + safe_resp(dist_of(p["label"]), q),
                       exclude=p["line"], ratio_q=RATIO_Q)
           for p in order]
    every += tgt
    ratio = [t / a for t, a in zip(tgt, act)]
    under = sum(v <= 1 for v in ratio) / len(ratio)
    over1 = sum(v > 1.01 for v in ratio) / len(ratio)
    print(f"    {q:4.2f}  {100 * under:5.1f}%  {100 * over1:4.1f}%  "
          f"{100 * sum(v > 1.1 for v in ratio) / len(ratio):4.1f}%  "
          + " / ".join(f"{pct(ratio, x):.2f}" for x in (.1, .5, .9)))
    xs = [(i + 0.5) / len(order) for i in range(len(order))]
    ax.scatter(xs, tgt, color=LOAD, label="Target load time", zorder=2, **DOT)
    ax.plot(xs, act, color=MUTED, label="Actual compute", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_xticks([0.25, 0.5, 0.75])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.tick_params(axis="x", labelsize=6)
    ax.text(0.04, 0.95, f"Threshold {q:g}", transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    ax.text(0.04, 0.80, f"{100 * over1:.0f}% above", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.5)
lo, hi = min(every) / 1.15, max(every) * 1.15
axes[0].set_yscale("log")
axes[0].set_ylim(lo, hi)
log_ticks(axes[0].yaxis, lo, hi)
axes[0].set_ylabel("Time (ms)")
fig.text(0.5, -0.03, "Request percentile", ha="center", va="top",
         fontsize=plt.rcParams["axes.labelsize"])
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], lab[::-1], loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=2, markerscale=3, **LEGEND)
fig.savefig(HERE / "target-vs-actual-compute-sorted.pdf")
plt.close(fig)
print("wrote target-vs-actual-compute-sorted.pdf")


# ---- 4. threshold sensitivity ----

# Space is counted from the warm-up to the first turn that ends a session only
# because the trace stops (its slot gets no next session): from there on the
# sessions still running all end, and all their blocks move to their last
# turns' default placement.
first, last_line = {}, {}
for i, r in enumerate(rows):
    first.setdefault(r["session_id"], i)
    last_line[r["session_id"]] = i
slot_last = {}
for s in sorted(first, key=first.get):
    slot_last[s.rsplit("-", 1)[0]] = s
END = min(last_line[s] for s in slot_last.values())


# A turn without a tool type (the synthetic sessions) and a session's last
# turn (placement cannot tell it is the last) are placed at a default suffix:
# the turn's known tokens plus the mean held-out tool response.
DEFAULT_RESP = sum(s * p for s, p in dist["*"])


def layouts(q, by_tool=True, hide="avg"):
    """Each turn's (HBM, DRAM, SSD) blocks at threshold q: a turn with a tool
    call at the suffix q of its tool type's distribution reaches; unlabeled
    turns (hide) use the mean held-out response (`hide="avg"`) or submit's
    q (`hide="submit"`); a labeled last turn still uses the mean. by_tool
    False: one response distribution for every tool type."""
    lay = {}
    for i, r in enumerate(rows):
        known = r["input_length"] % BLOCK + r["output_length"]
        if not labels.get(i):
            resp = safe_resp(dist["submit"], q) if hide == "submit" else DEFAULT_RESP
        elif nxt[i] is None:
            resp = DEFAULT_RESP
        else:
            resp = safe_resp(dist_of(labels[i]) if by_tool else dist["*"], q)
        lay[i] = place(r["input_length"] // BLOCK, known + resp)
    return lay


def peak_space(lay):
    """Peak blocks per tier over lines [WARM, END): a session holds its
    latest turn's blocks until its next turn takes them; no eviction, so an
    ended session's last turn stays. Also the ended sessions' blocks at END."""
    held, tot, peak = {}, [0, 0, 0], [0, 0, 0]
    for i, r in enumerate(rows):
        old = held.get(r["session_id"], (0, 0, 0))
        held[r["session_id"]] = lay[i]
        tot = [t - o + n for t, o, n in zip(tot, old, lay[i])]
        if WARM <= i < END:
            peak = [max(p, t) for p, t in zip(peak, tot)]
    ended = [sum(held[s][t] for s in held if s not in slot_last.values() and last_line[s] < END)
             for t in range(3)]
    return peak, ended


sweep = []
for q in THRESHOLDS:
    lay = layouts(q)
    target, load_t, blocked = [], [], 0
    for i, r in enumerate(rows):
        j = nxt[i]
        if j is None or j < WARM or not labels.get(i):
            continue
        n = r["input_length"] // BLOCK
        h, d, x = lay[i]
        s_q = r["input_length"] % BLOCK + r["output_length"] + safe_resp(dist_of(labels[i]), q)
        s = rows[j]["input_length"] - n * BLOCK
        c = M.compute(n * BLOCK, s)
        target.append(M.compute(n * BLOCK, s_q))
        load_t.append(M.load(d * BLOCK, x * BLOCK) if d or x else 0.0)
        blocked += (M.e2e(n * BLOCK, s, d * BLOCK, x * BLOCK) - c) / c >= M.thresh
    peak, ended = peak_space(lay)
    sweep.append(dict(q=q, target=statistics.mean(target), target_p50=pct(target, .5),
                      load=statistics.mean(load_t), blocked=blocked / len(target), peak=peak, ended=ended,
                      n=len(target)))
print(f"\n4. threshold sweep: {sweep[0]['n']} tool-predicted turns whose next turn is after the warm-up; "
      f"default tool response {DEFAULT_RESP:.0f} tokens; space peak over lines [{WARM}, {END}); capacity HBM "
      f"{HBM_BLOCKS} blocks ({HBM_BLOCKS * BLOCK_GIB:.1f} GiB), DRAM {DRAM_BLOCKS} ({DRAM_BLOCKS * BLOCK_GIB:.1f} GiB)")
for v in sweep:
    print(f"  {100 * v['q']:5.1f}%  target load time mean {v['target']:6.1f} (p50 {v['target_p50']:5.1f}) ms, "
          f"layout's load time mean {v['load']:5.1f} ms, load not hidden {100 * v['blocked']:4.1f}% | peak "
          + " / ".join(f"{name} {b} ({b * BLOCK_GIB:5.1f} GiB)" for (name, *_), b in zip(TIERS, v["peak"]))
          + f" | ended sessions' last turns at line {END}: "
          + " / ".join(f"{name} {b}" for (name, *_), b in zip(TIERS, v["ended"])))
peak, _ = peak_space(layouts(QUANTILE, by_tool=False))
print(f"  no tool type (one distribution for all), {100 * QUANTILE:.0f}%: peak "
      + " / ".join(f"{name} {b}" for (name, *_), b in zip(TIERS, peak)))

fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.35), gridspec_kw={"wspace": 0.36})
xs = list(range(len(THRESHOLDS)))
ours = THRESHOLDS.index(QUANTILE)
for ax in axes:
    ax.set_xticks(xs, [f"{q:g}" for q in THRESHOLDS], fontsize=6)
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.axvline(ours, color=MUTED, linestyle=":", linewidth=0.8)
    ax.set_xlabel("Threshold")
ax = axes[0]
ax.plot(xs, [v["target"] for v in sweep], color=LOAD, marker=MARKERS[0])
ax.set_ylabel("Target load time (ms)")
ax.set_ylim(0, max(v["target"] for v in sweep) * 1.15)
ax.text(ours + 0.1, ax.get_ylim()[1] * 0.97, "KVPilot", color=MUTED, fontsize=6, ha="left", va="top")
ax = axes[1]
ax.plot(xs, [v["blocked"] for v in sweep], color=WAIT, marker=MARKERS[0])
ax.set_ylabel("Load-blocked requests")
ax.set_ylim(0, max(v["blocked"] for v in sweep) * 1.15)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax = axes[2]
for k, (name, color, marker) in enumerate(TIERS):
    ys = [v["peak"][k] * BLOCK_GIB for v in sweep]
    ax.plot(xs, ys, color=color, marker=marker, label=name)
# Each capacity's name at the left, on the side of its line no tier's line runs.
for name, blocks, color, scale, va in (("HBM", HBM_BLOCKS, AQUA, 1.03, "bottom"),
                                       ("DRAM", DRAM_BLOCKS, YELLOW, 0.97, "top")):
    ax.axhline(blocks * BLOCK_GIB, color=color, linestyle="--", linewidth=0.8)
    ax.text(-0.3, blocks * BLOCK_GIB * scale, f"{name} capacity", color=color, fontsize=6, ha="left", va=va)
ax.set_ylabel("Space (GiB)")
ax.set_ylim(0, max(DRAM_BLOCKS, max(max(v["peak"]) for v in sweep)) * BLOCK_GIB * 1.18)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, **LEGEND)
fig.savefig(HERE / "threshold-sensitivity.pdf")
plt.close(fig)
print("wrote threshold-sensitivity.pdf")

# Space panel alone: hide turns as submit; place thresh 1% and 5%.
assert "submit" in dist


def space_figure(place_thresh, tag, title_note):
    sweep_s = []
    for q in THRESHOLDS:
        lay = {}
        for i, r in enumerate(rows):
            known = r["input_length"] % BLOCK + r["output_length"]
            if not labels.get(i):
                resp = safe_resp(dist["submit"], q)
            elif nxt[i] is None:
                resp = DEFAULT_RESP
            else:
                resp = safe_resp(dist_of(labels[i]), q)
            lay[i] = place(r["input_length"] // BLOCK, known + resp, thresh=place_thresh)
        peak, ended = peak_space(lay)
        sweep_s.append(dict(q=q, peak=peak, ended=ended))
    print(f"  space with hide as submit, place thresh {100 * place_thresh:g}%{title_note}:")
    for v in sweep_s:
        print(f"    {100 * v['q']:5.1f}%  peak "
              + " / ".join(f"{name} {b} ({b * BLOCK_GIB:5.1f} GiB)"
                           for (name, *_), b in zip(TIERS, v["peak"]))
              + f" | ended at line {END}: "
              + " / ".join(f"{name} {b}" for (name, *_), b in zip(TIERS, v["ended"])))
    fig, ax = plt.subplots(figsize=(COL, 1.35))
    xs = list(range(len(THRESHOLDS)))
    ours = THRESHOLDS.index(QUANTILE)
    for k, (name, color, marker) in enumerate(TIERS):
        ax.plot(xs, [v["peak"][k] * BLOCK_GIB for v in sweep_s], color=color, marker=marker, label=name)
    for name, blocks, color, scale, va in (("HBM", HBM_BLOCKS, AQUA, 1.03, "bottom"),
                                           ("DRAM", DRAM_BLOCKS, YELLOW, 0.97, "top")):
        ax.axhline(blocks * BLOCK_GIB, color=color, linestyle="--", linewidth=0.8)
        ax.text(-0.3, blocks * BLOCK_GIB * scale, f"{name} capacity", color=color, fontsize=6,
                ha="left", va=va)
    ax.axvline(ours, color=MUTED, linestyle=":", linewidth=0.8)
    ax.set_xticks(xs, [f"{q:g}" for q in THRESHOLDS], fontsize=6)
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Space (GiB)")
    ax.set_ylim(0, max(DRAM_BLOCKS, max(max(v["peak"]) for v in sweep_s)) * BLOCK_GIB * 1.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, **LEGEND)
    out = f"threshold-sensitivity-space-hide-submit{tag}.pdf"
    fig.savefig(HERE / out)
    plt.close(fig)
    print(f"wrote {out}")


space_figure(M.thresh, "", "")
space_figure(0.03, "-t3", "")
space_figure(0.05, "-t5", "")
