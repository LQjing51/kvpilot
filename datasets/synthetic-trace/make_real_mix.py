"""make_synth.py's structure (warm / keep / hide sessions, a fixed cycle of
turns, round robin within a kind) filled with one dataset's real sessions,
picked by their growth per turn inside a prompt-length window. Only the order
is made up. A kind the dataset has too few sessions of is filled with
make_synth-style sessions (`--<kind>-src synth`).

`--dataset` picks each kind's defaults (cycle warm:keep:hide):

  swe       6:3:1
            warm  12 x SWE, prompt < 12K, >= 20 turns there, >= 70% grow <= 512
            keep  60 x SWE, prompt 28-64K, >= 10 turns there, >= 80% grow <= 512
            hide  18 x synthetic: 40K (+ up to 3K) prompt, 2560 more each turn,
                  16 turns. SWE has next to no sessions that keep growing by
                  thousands of tokens: its tool outputs are short.
  tracelab  3:4:1
            warm  12 x synthetic: 6K (+ up to 3K) prompt, 128 more each turn,
                  never ending. A Claude Code session starts at ~14K and its
                  early turns grow by ~450, too dear for this part.
            keep  48 x TraceLab, prompt 32-96K, >= 6 turns there, >= 50% grow <= 512
            hide  10 x TraceLab, prompt 32-128K, >= 6 turns there, >= 70% grow 2-5K

A fourth kind, dram, is off unless given sessions (`--dram N` and a share
in `--cycle`): sessions reused often enough that LRU still holds them in DRAM
but not in HBM, so LRU also hits DRAM. Off, the output is unchanged.

A session whose window runs out is replaced by the next one of its kind (its
first turn computes its prompt).

    python3 make_real_mix.py --dataset swe --out real_swe.jsonl
    python3 make_real_mix.py --dataset tracelab --out real_tracelab.jsonl
    python3 sim_synth.py real_swe.jsonl qwen3-30b,qwen3.6-fp8,qwen3.8 lru,belady,exclb
"""
import argparse
import itertools
import json
import random
from collections import defaultdict

SRC = {
    "swe": "/Users/liqijing/Desktop/code/kvpilot/datasets/agent-traces/swe-smith-trajectories/swe_full.jsonl",
    "tl": "/Users/liqijing/Desktop/code/kvpilot/datasets/agent-traces/tracelab/tracelab_all.jsonl",
}
TESTS = {"small": lambda g: g <= 512, "mid": lambda g: 2048 < g <= 5120}
KINDS = ("warm", "keep", "hide", "dram")
# Tokens per hash id; synthetic ids start past both datasets' (SWE < 1.9M).
BLOCK = 512
SYNTH_ID = 10_000_000
# kind: (sessions alive, source, window, growth test, share passing, min turns)
PRESETS = {
    "swe": {"cycle": "warm:6,keep:3,hide:1",
            "warm": (12, "swe", "0,12288", "small", 0.7, 20),
            "keep": (60, "swe", "28672,65536", "small", 0.8, 10),
            "hide": (18, "synth", "40960,2560,16", None, None, None),
            "dram": (0, "swe", "12288,28672", "small", 0.7, 10)},
    "tracelab": {"cycle": "warm:3,keep:4,hide:1",
                 "warm": (12, "synth", "6144,128,1000", None, None, None),
                 "keep": (48, "tl", "32768,98304", "small", 0.5, 6),
                 "hide": (10, "tl", "32768,131072", "mid", 0.7, 6),
                 "dram": (0, "tl", "12288,32768", "small", 0.5, 6)},
}


def lengths(src):
    out = defaultdict(list)
    for line in open(SRC[src]):
        r = json.loads(line)
        out[r["session_id"]].append(r["input_length"])
    return out


def rows(src, keep):
    out = defaultdict(list)
    for line in open(SRC[src]):
        r = json.loads(line)
        if r["session_id"] in keep:
            out[r["session_id"]].append((r["input_length"], r["output_length"], r["hash_ids"]))
    return out


def synth_sessions(spec, output, rng, nid):
    """Endless make_synth-style sessions: `prefix` plus up to 3K tokens, then
    `suffix` more each turn (and the previous output), `turns` turns."""
    prefix, suffix, turns = map(int, spec.split(","))
    while True:
        tokens = prefix + rng.randrange(3072)
        hashes = [next(nid) for _ in range(tokens // BLOCK + 2)]
        out = []
        for _ in range(turns):
            n = tokens + suffix
            while len(hashes) < n // BLOCK:
                hashes.append(next(nid))
            out.append((n, output, hashes[: n // BLOCK]))
            tokens = n + output
        yield out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=PRESETS)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--cycle")
    for k in KINDS:
        p.add_argument(f"--{k}", type=int, help="sessions alive at a time")
        p.add_argument(f"--{k}-src", help="swe / tl / synth")
        p.add_argument(f"--{k}-win", help="prompt-length window of the turns used; "
                                          "synth: prefix,suffix,turns")
        p.add_argument(f"--{k}-test", help="growth test the window's turns pass")
        p.add_argument(f"--{k}-share", type=float, help="... at least this share of them")
        p.add_argument(f"--{k}-min", type=int, help="turns in the window at least")
    p.add_argument("--output", type=int, default=16, help="synthetic sessions' output tokens")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    pre = PRESETS[a.dataset]
    a.cycle = a.cycle or pre["cycle"]
    for k in KINDS:
        for name, v in zip(("", "_src", "_win", "_test", "_share", "_min"), pre[k]):
            if getattr(a, k + name) is None:
                setattr(a, k + name, v)
    rng = random.Random(a.seed)
    kinds = [k for k in KINDS if getattr(a, k)]
    srcs = {getattr(a, f"{k}_src") for k in kinds} - {"synth"}
    lens = {s: lengths(s) for s in srcs}
    picked = {}
    for k in kinds:
        src = getattr(a, f"{k}_src")
        if src == "synth":
            continue
        lo, hi = map(int, getattr(a, f"{k}_win").split(","))
        test, share, mn = TESTS[getattr(a, f"{k}_test")], getattr(a, f"{k}_share"), getattr(a, f"{k}_min")
        ids = []
        for sid, L in lens[src].items():
            w = [x for x in L if lo <= x < hi]
            g = [b - x for x, b in zip(w, w[1:])]
            if len(w) >= mn and sum(map(test, g)) / len(g) >= share:
                ids.append(sid)
        picked[k] = (src, lo, hi, sorted(ids))
    # A session goes to one kind only (keep, then hide, dram, warm): else its
    # early turns could run as warm while its late ones run as keep.
    taken = set()
    for k in ("keep", "hide", "dram", "warm"):
        if k in picked:
            src, lo, hi, ids = picked[k]
            picked[k] = (src, lo, hi, [i for i in ids if (src, i) not in taken])
            taken |= {(src, i) for i in ids}
    data = {s: rows(s, {i for src, _, _, ids in picked.values() if src == s for i in ids}) for s in srcs}
    nid = itertools.count(SYNTH_ID)
    nxt = {}
    for k in kinds:
        if k in picked:
            src, lo, hi, ids = picked[k]
            pool = [[x for x in data[src][i] if lo <= x[0] < hi] for i in ids]
            rng.shuffle(pool)
            print(f"  {k}: {len(pool)} {src} sessions to pick from")
            nxt[k] = iter(pool)
        else:
            nxt[k] = synth_sessions(getattr(a, f"{k}_win"), a.output, rng, nid)
    def take(k):
        s = next(nxt[k], None)
        if s is None:
            raise SystemExit(f"{k}: ran out of sessions to pick from")
        return list(s)

    cycle = {k: int(v) for k, v in (x.split(":") for x in a.cycle.split(","))}
    slots = {k: [[f"{k}-{j}-0", take(k)] for j in range(getattr(a, k))] for k in kinds}
    plan = [k for k in kinds for _ in range(cycle.get(k, 0))]
    rng.shuffle(plan)
    turn, out, gen, rnd = defaultdict(int), [], defaultdict(int), defaultdict(int)
    while len(out) < a.n:
        for k in plan:
            if len(out) >= a.n:
                break
            q = slots[k]
            i = turn[k] % len(q)
            turn[k] += 1
            sid, left = q[i]
            L, o, h = left.pop(0)
            out.append({"timestamp": 0, "session_id": sid, "round_index": rnd[sid], "input_length": L,
                        "prefix_length": 0, "output_length": o, "hash_ids": h})
            rnd[sid] += 1
            if not left:
                gen[k] += 1
                q[i] = [f"{k}-{i}-{gen[k]}", take(k)]
    # The replay makes a prompt's tokens from its hash ids, and the engine's
    # full blocks must be the trace's (belady / LRU look them up by line).
    for i, r in enumerate(out):
        if len(r["hash_ids"]) < r["input_length"] // BLOCK:
            raise SystemExit(f"line {i}: {len(r['hash_ids'])} hash ids for {r['input_length']} tokens")
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    clen = sum(cycle.values())
    print(f"wrote {a.out}: {len(out)} requests, prompt mean "
          f"{sum(r['input_length'] for r in out) / len(out) / 1e3:.1f}K")
    for k in kinds:
        v = [r for r in out if r["session_id"].startswith(k)]
        last, g = {}, []
        for r in v:
            if r["session_id"] in last:
                g.append(r["input_length"] - last[r["session_id"]])
            last[r["session_id"]] = r["input_length"]
        g.sort()
        print(f"  {k}: {len(v)} turns, {len(set(r['session_id'] for r in v))} sessions, prompt mean "
              f"{sum(r['input_length'] for r in v) / len(v) / 1e3:.1f}K, growth median {g[len(g) // 2] if g else 0}, "
              f"reuse gap {getattr(a, k) * clen / cycle[k]:.0f}")


if __name__ == "__main__":
    main()
