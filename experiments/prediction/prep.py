"""Tool labels of the EXP1 traces (SWE, TraceLab) and the tool-response length
distributions KVPilot predicts from, out of each dataset's full trace
(datasets/agent-traces/swe-smith-trajectories/swe_full.jsonl,
datasets/agent-traces/tracelab/tracelab_all.jsonl; unpack swe_full.jsonl.gz
first as described in datasets/README.md).

    python3 prep.py

Writes, per dataset <ds> (swe, tracelab):

  raw/tool-labels-<ds>.json     trace line -> "+".join(tool_calls) of its source
                                turn (the calls this turn's output makes); the
                                synthetic sessions (SWE hide-*, TraceLab warm-*)
                                have none and are left out
  raw/tool-resp-hist-<ds>.json  label -> {tool_resp: count}, tool_resp = next
                                input - input - output (tokens), pairs with a
                                negative one dropped; for every label, and "*"
                                for all labels together. Held out: the trajectories
                                the trace's sessions come from are left out (SWE:
                                every trajectory of their task instances, whose
                                sibling trajectories share early turns)

The traces keep each real session's lengths and hash ids (make_real_mix.py),
so a trace row is found in the full trace by (input, output, hash ids); a
session's rows must all come from one source session.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "datasets/agent-traces"
DATASETS = {
    # trace, full trace, synthetic sessions' prefix, held-out unit of a source session
    "swe": ("exp1new_swe.jsonl", DATA / "swe-smith-trajectories/swe_full.jsonl", "hide",
            lambda s: s.rsplit(".", 1)[0]),
    "tracelab": ("exp1new_tracelab.jsonl", DATA / "tracelab/tracelab_all.jsonl", "warm", lambda s: s),
}


def prepare(ds, trace, full, synth, unit):
    rows = [json.loads(x) for x in open(HERE / "raw" / trace)]
    want = defaultdict(list)
    for i, r in enumerate(rows):
        if not r["session_id"].startswith(synth):
            want[(r["input_length"], r["output_length"], tuple(r["hash_ids"]))].append(i)
    found = defaultdict(list)
    by_src = defaultdict(list)
    for line in open(full):
        r = json.loads(line)
        key = (r["input_length"], r["output_length"], tuple(r["hash_ids"]))
        if key in want:
            found[key].append((r["session_id"], "+".join(r["tool_calls"])))
        by_src[r["session_id"]].append(r)

    cands = {i: found[k] for k, idx in want.items() for i in idx}
    by_sess = defaultdict(list)
    for i in cands:
        by_sess[rows[i]["session_id"]].append(i)
    labels, sources = {}, set()
    for sess, idx in by_sess.items():
        src = set.intersection(*({s for s, _ in cands[i]} for i in idx))
        if len(src) != 1:
            raise SystemExit(f"{ds} {sess}: {len(src)} source sessions")
        (src,) = src
        sources.add(src)
        for i in idx:
            labels[i] = next(lab for s, lab in cands[i] if s == src)

    held = {unit(s) for s in sources}
    hist = defaultdict(Counter)
    for s, rs in by_src.items():
        if unit(s) in held:
            continue
        rs.sort(key=lambda r: r["round_index"])
        for a, b in zip(rs, rs[1:]):
            resp = b["input_length"] - a["input_length"] - a["output_length"]
            if resp >= 0:
                label = "+".join(a["tool_calls"])
                hist[label][resp] += 1
                hist["*"][resp] += 1
    out = {k: dict(sorted(v.items())) for k, v in hist.items()}
    (HERE / f"raw/tool-labels-{ds}.json").write_text(
        json.dumps({str(i): labels[i] for i in sorted(labels)}) + "\n")
    (HERE / f"raw/tool-resp-hist-{ds}.json").write_text(json.dumps(out, sort_keys=True) + "\n")
    print(f"{ds}: {len(labels)} trace rows from {len(sources)} source sessions; held-out pairs "
          f"{sum(hist['*'].values())} ({len(held)} {'instances' if ds == 'swe' else 'sessions'} left out), "
          f"{len(out) - 1} labels kept; trace labels without held-out pairs: "
          f"{sorted(set(labels.values()) - set(out))}")


def main():
    for ds, args in DATASETS.items():
        prepare(ds, *args)


if __name__ == "__main__":
    main()
