"""Strata Algorithm 1 under a tier-aware criterion: how often a deferral sticks.

The criterion drops the paper's single R (tokens of load per token of compute)
for the fitted time model: a request's load time is max(c_dram*(D+X)+f_dram,
c_ssd*X+f_ssd) and its compute time is the chunk cost, so the rule reads "this
batch's load time exceeds its compute time". R=30 / R=10 are kept for
comparison; all three are cumulative over the batch, as Algorithm 1 is.

The step loop follows vLLM's: the running requests take the token budget
first (chunked prefill carries a prompt over steps), what they compute this
step is Algorithm 1's starting compute (`running_tokens`, which raises the
threshold without adding load), and only what is left of the budget and of
max_num_seqs goes to the waiting queue. A request stays running until its
prompt is done and is then held until the decode side pulls its KV, so once
admitted it is out of Algorithm 1's reach.

Requests are drawn from a real run's (prefix, compute, DRAM, SSD) tokens;
arrivals are Poisson, capped by the replay's own concurrency (a session sends
its next turn only after the previous one returns). The router throttle is
off: the queue the scheduler sees is vLLM's own.

    python3 strata_sim.py
"""
import gzip
import json
import random
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = json.load(open(HERE.parent / "Eval-EXP1-new/coeffs_q30_t1.json"))
BUDGET, MAX_SEQS = 8192, 32
IN_FLIGHT = 21          # measured in flight at RPM 500 / 800 (Little's law)
HOLD_MS = 30            # after its prefill a request waits for the decode pull

PRE = re.compile(r"KVPilot prefill req=(\S+) line=(\d+) prompt=(\d+) new=(\d+) hit=(\d+) dram=(\d+)")
RET = re.compile(r"KVPilot prelookup retrieve req=(\S+) .*?ssd_tokens=(\d+)")


def population(path, warm=202):
    """(prefix, compute, dram, ssd) tokens per request of a run."""
    ssd, out = {}, {}
    for line in gzip.open(path, "rt", errors="replace"):
        for m in RET.finditer(line):
            ssd[m[1]] = max(ssd.get(m[1], 0), int(m[2]))
        m = PRE.search(line)
        if m and int(m[2]) >= warm:
            out[m[1]] = (int(m[3]), int(m[4]), int(m[6]))
    return [(prompt - new, new, loaded - min(ssd.get(rid, 0), loaded), min(ssd.get(rid, 0), loaded))
            for rid, (prompt, new, loaded) in out.items()]


def compute_ms(prefix, n, done=0):
    """n new tokens after `prefix` context, `done` of the suffix already run."""
    q = prefix + done
    return K["b_eager"] * n + K["a"] * n * (q + n / 2) + K["e"] * q


def load_ms(dram, ssd):
    if not dram and not ssd:
        return 0.0
    if ssd:
        return max(K["c_dram"] * (dram + ssd) + K["f_dram"], K["c_ssd"] * ssd + K["f_ssd"])
    return K["c_dram"] * dram + K["f_dram"]


class Req:
    __slots__ = ("prefix", "left", "done", "dram", "ssd", "sent")

    def __init__(self, spec, sent=0.0):
        self.prefix, self.left, self.dram, self.ssd = spec
        self.done = 0
        self.sent = sent


def algorithm1(queue, budget, seqs, running_tokens, rule):
    """Strata's batch formation over the waiting queue: (admitted, deferrals,
    how many of them the refill did not undo)."""
    load = 0.0
    compute = compute_ms(0, running_tokens) if running_tokens else 0.0
    load_tok, comp_tok = 0, running_tokens
    chosen, deferred = [], []
    for i, req in enumerate(queue):
        if budget <= 0 or seqs <= 0:
            break
        n = min(req.left, budget)
        l, c = load_ms(req.dram, req.ssd), compute_ms(req.prefix, n)
        if i > 0 and rule(load + l, compute + c, load_tok + req.dram + req.ssd, comp_tok + n):
            deferred.append((req, n))
            continue
        chosen.append(req)
        load, compute, budget, seqs = load + l, compute + c, budget - n, seqs - 1
        load_tok, comp_tok = load_tok + req.dram + req.ssd, comp_tok + n
    stuck = 0
    if budget <= 0 or seqs <= 0:
        stuck = len(deferred)
    else:
        for req, n in deferred:
            if budget <= 0 or seqs <= 0:
                stuck += 1
            else:
                chosen.append(req)
                budget, seqs = budget - n, seqs - 1
    return chosen, len(deferred), stuck


def run(pop, rpm, rule, seconds=1200, seed=0):
    """`rule` None: plain FCFS admission (every arm but Strata)."""
    rng = random.Random(seed)
    rate = rpm / 60
    t, next_arrival = 0.0, rng.expovariate(rate)
    waiting, running, holding = [], [], []
    in_flight = 0
    steps = defer = stuck = with_stuck = done = 0
    sizes, spans, ttfts = [], [], []
    while t < seconds:
        while next_arrival <= t:
            if in_flight < IN_FLIGHT:
                waiting.append(Req(rng.choice(pop), next_arrival))
                in_flight += 1
            next_arrival += rng.expovariate(rate)
        holding = [(r, until) for r, until in holding if until > t]
        if not waiting and not running:
            t = next_arrival
            continue
        budget, running_tokens, step_compute = BUDGET, 0, 0.0
        for r in running:          # vLLM: the running requests take the budget first
            if budget <= 0:
                break
            n = min(r.left, budget)
            step_compute += compute_ms(r.prefix, n, r.done)
            r.left -= n
            r.done += n
            budget -= n
            running_tokens += n
        seqs = MAX_SEQS - len(running) - len(holding)
        admitted = []
        if waiting and budget > 0 and seqs > 0:
            steps += 1
            if rule is None:          # plain FCFS: take what fits, in order
                admitted, d, s = [], 0, 0
                b, q = budget, seqs
                for r in waiting:
                    if b <= 0 or q <= 0:
                        break
                    admitted.append(r)
                    b, q = b - min(r.left, b), q - 1
            else:
                admitted, d, s = algorithm1(waiting, budget, seqs, running_tokens, rule)
            defer += d
            stuck += s
            with_stuck += s > 0
            sizes.append(len(admitted))
        step_load = 0.0
        for r in admitted:
            n = min(r.left, budget)
            step_compute += compute_ms(r.prefix, n)
            step_load += load_ms(r.dram, r.ssd)
            r.left -= n
            r.done += n
            budget -= n
            waiting.remove(r)
            running.append(r)
        t += (K["d_eager"] + max(step_compute, step_load)) / 1000
        left = []
        for r in running:
            if r.left:
                left.append(r)
            else:
                spans.append(r.done)
                ttfts.append((t - r.sent) * 1000)
                holding.append((r, t + HOLD_MS / 1000))
                in_flight -= 1
                done += 1
        running = left
    ttfts.sort()
    return dict(rpm_out=60 * done / seconds, steps=steps,
                mean_batch=st.mean(sizes) if sizes else 0,
                max_batch=max(sizes) if sizes else 0,
                defer=defer, stuck=stuck, share=100 * with_stuck / max(steps, 1),
                ttft=st.mean(ttfts) if ttfts else 0,
                ttft_p90=ttfts[int(0.9 * (len(ttfts) - 1))] if ttfts else 0)


RULES = {
    "分层判据 (load 时间 > compute 时间)": lambda l, c, lt, n: l > c,
    "R=30（原文口径，单一常数）": lambda l, c, lt, n: lt > 30 * n,
    "R=10": lambda l, c, lt, n: lt > 10 * n,
}

if __name__ == "__main__":
    pop = population(HERE / "raw/swe/q30/300/strata/prefill-0.log.gz")
    d, s = sum(p[2] for p in pop), sum(p[3] for p in pop)
    print(f"{len(pop)} 条请求: 加载 DRAM {d / (d + s):.0%} / SSD {s / (d + s):.0%}; 每条平均 "
          f"compute {st.mean(compute_ms(p[0], p[1]) for p in pop):.0f} ms, "
          f"load {st.mean(load_ms(p[2], p[3]) for p in pop):.0f} ms; 回放并发上限 {IN_FLIGHT}\n")
    for name, rule in RULES.items():
        print(name)
        print(f"   {'名义RPM':>7s} {'实际RPM':>7s} {'平均批':>7s} {'最大批':>7s} "
              f"{'推迟':>6s} {'生效':>6s} {'有生效的步':>11s}")
        for rpm in (100, 200, 300, 400, 500, 600, 800, 1200):
            r = run(pop, rpm, rule)
            print(f"   {rpm:7d} {r['rpm_out']:7.0f} {r['mean_batch']:7.2f} {r['max_batch']:7d} "
                  f"{r['defer']:6d} {r['stuck']:6d} {r['share']:10.0f}%")
        print()
