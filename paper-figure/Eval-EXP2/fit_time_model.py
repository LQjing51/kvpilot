"""A time model fitted on one run alone, EXP1's Qwen3-30B / SWE / LRU at RPM
60 (1,500 requests), for the smallest error on it. coeffs_q30_t1.json (the
Figure3 request-safe fit EXP1 ran with) is left as it is.

    python3 fit_time_model.py

Reads ../Eval-EXP1-Final/raw/swe/q30/60/lru/prefill-0.log.gz and
raw/coeffs_q30_t1.json; writes raw/coeffs_q30_lru60.json:

  compute   per prefill chunk of n tokens after q (chunks of `chunk`): by the
            cudagraph size n runs at (or eager past the largest), a constant,
            a slope on q and one on n * (q + n / 2); eager also one on n. A
            size with fewer than MIN_CHUNKS chunks in the run shares the next
            larger size's terms (`groups`: each size's, then eager's, group).
            Fitted by relative least squares on compute = e2e - gpu_stall.
            Then times the median, over the `k` requests nearest in
            (log(1 + prefix) / scale[0], log(suffix) / scale[1]), of their
            measured / fitted compute (`points`: line, prefix, suffix, ratio).
  load      c_ssd, f_ssd refitted on the run's loads (all from SSD); the rest
            of coeffs_q30_t1.json (DRAM load, first layer, overlap, thresh)
            carried over, the run having no DRAM load to fit them on.
"""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "Eval-EXP1-Final/raw/swe/q30/60/lru"
K, SCALE = 8, (0.3, 0.15)
MIN_CHUNKS = 100

NOT_NEXT = r"(?:(?!KVPilot).)*?"
PRE_RE = re.compile(rf"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+) "
                    rf"e2e=([\d.]+)ms{NOT_NEXT} gpu_stall=([\d.]+)ms")
RET_RE = re.compile(rf"KVPilot prelookup retrieve req=(\S+) {NOT_NEXT}ssd_tokens=(\d+)")
LOAD_RE = re.compile(rf"KVPilot load req=(\S+) tokens=(\d+) {NOT_NEXT}load=([\d.]+)ms")


def sizes(p, s, chunk, capture):
    """Each chunk's context q, tokens n, and size index (cudagraph sizes,
    then eager)."""
    q, left = p, s
    while left > 0:
        n = min(left, chunk)
        yield q, n, next((i for i, c in enumerate(capture) if n <= c), len(capture))
        q, left = q + n, left - n


def features(p, s, chunk, capture, groups):
    """Per chunk: [constant by group] + [q by group] + [n (q + n / 2) by
    group] + [n if eager]."""
    ng = max(groups) + 1
    f = np.zeros(3 * ng + 1)
    for q, n, b in sizes(p, s, chunk, capture):
        g = groups[b]
        f[g] += 1
        f[ng + g] += q
        f[2 * ng + g] += n * (q + n / 2)
        if b == len(capture):
            f[3 * ng] += n
    return f


def main():
    base = json.load(open(HERE / "raw/coeffs_q30_t1.json"))
    chunk, capture = base["chunk"], sorted(base["capture"])
    reqs, rid_line, ssd, ld = {}, {}, defaultdict(int), defaultdict(float)
    for line in gzip.open(RUN / "prefill-0.log.gz", "rt", errors="replace"):
        for m in RET_RE.finditer(line):
            ssd[m[1]] = max(ssd[m[1]], int(m[2]))
        for m in LOAD_RE.finditer(line):
            ld[m[1]] = max(ld[m[1]], float(m[3]))
        for m in PRE_RE.finditer(line):
            rid_line[m[1]] = int(m[2])
            reqs[int(m[2])] = dict(p=int(m[3]) - int(m[4]), s=int(m[4]), c=float(m[7]) - float(m[8]),
                                   loaded=int(m[6]))
    for rid, k in rid_line.items():
        reqs[k]["ssd"], reqs[k]["load"] = min(ssd.get(rid, 0), reqs[k]["loaded"]), ld.get(rid, 0.0)
    lines = sorted(reqs)

    used = defaultdict(int)
    for k in lines:
        for _, _, b in sizes(reqs[k]["p"], reqs[k]["s"], chunk, capture):
            used[b] += 1
    # Eager and the largest cudagraph size are groups of their own; a smaller
    # size short of chunks joins the next larger size's group.
    nb = len(capture) + 1
    lead = [None] * nb
    lead[-1] = nb - 1
    for b in range(nb - 2, -1, -1):
        lead[b] = b if b == nb - 2 or used[b] >= MIN_CHUNKS else lead[b + 1]
    ids = {g: i for i, g in enumerate(dict.fromkeys(lead))}
    groups = [ids[g] for g in lead]
    print("chunks per size:", {(capture + ["eager"])[b]: used[b] for b in range(nb)}, "groups:", groups)
    X = np.array([features(reqs[k]["p"], reqs[k]["s"], chunk, capture, groups) for k in lines])
    y = np.array([reqs[k]["c"] for k in lines])
    coef = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)[0]
    fitted = (X * coef).sum(axis=1)
    ratio = y / fitted
    pos = np.array([[np.log1p(reqs[k]["p"]) / SCALE[0], np.log(reqs[k]["s"]) / SCALE[1]] for k in lines])
    loo = np.array([fitted[i] * np.median(ratio[[j for j in np.argsort(np.linalg.norm(pos - pos[i], axis=1))
                                                 if j != i][:K]]) for i in range(len(lines))])

    loads = [k for k in lines if reqs[k]["loaded"]]
    if any(reqs[k]["ssd"] < reqs[k]["loaded"] for k in loads):
        raise SystemExit("a load read from DRAM: the run is expected to load from SSD only")
    LX = np.array([[reqs[k]["ssd"], 1.0] for k in loads])
    ly = np.array([reqs[k]["load"] for k in loads])
    c_ssd, f_ssd = np.linalg.lstsq(LX / ly[:, None], np.ones(len(ly)), rcond=None)[0]

    def report(name, pred, meas):
        e = pred / meas - 1
        print(f"  {name:44s} |err| p50 {np.median(abs(e)) * 100:4.1f}%  p90 {np.percentile(abs(e), 90) * 100:4.1f}%"
              f"  WAPE {abs(pred - meas).sum() / meas.sum() * 100:4.1f}%")
    print(f"{len(lines)} requests, {len(loads)} loads (LRU RPM 60)")
    report("compute, formula alone", fitted, y)
    report("compute, formula x neighbours (leave-one-out)", loo, y)
    report("load, refitted SSD", (LX * np.array([c_ssd, f_ssd])).sum(axis=1), ly)

    ng = max(groups) + 1
    out = {k: v for k, v in base.items() if k not in ("c_ssd", "f_ssd", "n")}
    out.update(
        fit="Qwen3-30B, EXP1 SWE LRU RPM 60 (../Eval-EXP1-Final/raw/swe/q30/60/lru), fit_time_model.py",
        compute={"groups": groups, "const": coef[:ng].tolist(), "prefix": coef[ng:2 * ng].tolist(),
                 "attention": coef[2 * ng:3 * ng].tolist(), "eager_token": float(coef[3 * ng])},
        knn={"k": K, "scale": list(SCALE),
             "points": [[k, reqs[k]["p"], reqs[k]["s"], round(float(r), 6)] for k, r in zip(lines, ratio)]},
        c_ssd=float(c_ssd), f_ssd=float(f_ssd))
    (HERE / "raw/coeffs_q30_lru60.json").write_text(json.dumps(out) + "\n")
    print(f"c_ssd {c_ssd * 1024:.3f} ms/1K (was {base['c_ssd'] * 1024:.3f}), f_ssd {f_ssd:.2f} ms (was "
          f"{base['f_ssd']:.2f}) -> raw/coeffs_q30_lru60.json")


if __name__ == "__main__":
    main()
