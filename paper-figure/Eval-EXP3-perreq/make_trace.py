"""Per-request wait vs pipeline: the trace and signal tables.

    python3 make_trace.py

Each cell (prefix P, suffix S, repeat) is three requests, spaced so that one
finishes (and its writes below settle) before the next is sent:
  W  a new session's first turn: the P-token prefix alone. Its signal's next
     suffix is 2048, which the time model places in DRAM for every P here:
     the prefix is written to DRAM and leaves HBM.
  F  fillers: new sessions' first turns whose next suffix is 1 (HBM): their
     blocks stay held in HBM, the only copy of their KV. Sized so that once
     the unblocking reserve is refilled HBM has just the reserve free (16
     blocks; the first cell fills the whole pool).
  T  W's session's next turn: the prefix plus S new tokens, no next turn. Its
     prefix loads from DRAM into P / 512 blocks, its suffix needs ceil(S /
     512) more; what the 16 free blocks lack is either written down first
     (wait) or lent (pipeline).
perreq.jsonl has all three, perreq_ideal.jsonl only W and T at the same times
(HBM has room: no shortage, the reference for the exposed load). Each has
its signal table signal_<name>.json (by line, as run_ab.sh reads it) and
cells_<name>.json (T's line -> cell).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "datasets/block-priority-trace"))
import sim_placement as sp  # noqa: E402

PREFIXES = (4096, 8192, 16384, 32768, 65536)
SUFFIXES = (64, 256, 1024, 4096)
REPEATS = 3
BLOCK = 512
HBM_BLOCKS = 600
RESERVE = 16
# Blocks the fillers add past what the reserve leaves: the refill writes the
# excess down, so HBM ends with exactly the reserve free.
SLACK = 8
FILL_MAX = 128          # blocks per filler request
W_SUFFIX, F_SUFFIX = 2048, 1
OUT = 2                 # decode tokens of every request
GAP_MS = 2000           # after a request's estimated end, before the next one
COEFFS = HERE / "coeffs_q30_t1.json"
M = sp.tm.TimeModel.load(str(COEFFS), BLOCK)


def signal(n_blocks, suffix):
    tier, time = sp.bw.reqwise(M, n_blocks, [[1.0, suffix]])
    return {"own_tier": None, "next_tier": tier, "next_time": [round(t, 3) for t in time],
            "next_suffix": suffix}


NONE = {"own_tier": None, "next_tier": None, "next_time": None, "next_suffix": None}


def main():
    ids = iter(range(1, 10 ** 9))
    rows, table, cells, t = [], [], {}, 0.0

    def add(sid, rnd, hashes, n_tokens, sig, dur_ms, kind, cell=None):
        nonlocal t
        rows.append({"timestamp": round(t), "session_id": sid, "round_index": rnd, "input_length": n_tokens,
                     "output_length": OUT, "hash_ids": hashes, "kind": kind})
        table.append(sig)
        if cell is not None:
            cells[len(rows) - 1] = cell
        t += 1.15 * dur_ms + GAP_MS

    free = HBM_BLOCKS - 1          # the null block
    for rep in range(REPEATS):
        for p in PREFIXES:
            for s in SUFFIXES:
                c = len(cells)
                pb, sb = p // BLOCK, -(-s // BLOCK)
                prefix = [next(ids) for _ in range(pb)]
                if sig := signal(pb, W_SUFFIX):
                    if sig["next_tier"] != "DRAM":
                        raise SystemExit(f"prefix {p}: next suffix {W_SUFFIX} is {sig['next_tier']}, not DRAM")
                add(f"c{c}", 0, prefix, p, sig, M.compute(0, p), "W")
                # W takes pb free blocks (or, short, ends with the reserve);
                # its DRAM write gives them back.
                free = max(free - pb, RESERVE) + pb
                need = free - RESERVE + SLACK
                k = 0
                while need > 0:
                    n = min(need, FILL_MAX)
                    if signal(n, F_SUFFIX)["next_tier"] != "HBM":
                        raise SystemExit(f"filler of {n} blocks is not HBM")
                    add(f"f{c}-{k}", 0, [next(ids) for _ in range(n)], n * BLOCK, signal(n, F_SUFFIX),
                        M.compute(0, n * BLOCK), "F")
                    need -= n
                    k += 1
                free = RESERVE
                add(f"c{c}", 1, prefix + [next(ids) for _ in range(sb)], p + s, NONE,
                    M.e2e(p, s, p, 0), "T", {"prefix": p, "suffix": s, "rep": rep})
                # T took the reserve and what it lacked; the refill restores
                # the reserve, and T's own blocks come back when it ends.
                free = RESERVE + pb + sb
    write("perreq", rows, table, cells)
    keep = [i for i, r in enumerate(rows) if r["kind"] != "F"]
    write("perreq_ideal", [rows[i] for i in keep], [table[i] for i in keep],
          {keep.index(i): cells[i] for i in cells})
    print(f"{len(cells)} cells, {len(rows)} requests ({len(keep)} without fillers), "
          f"replay {t / 6e4:.1f} min")


def write(name, rows, table, cells):
    (HERE / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (HERE / f"signal_{name}.json").write_text(json.dumps({str(i): v for i, v in enumerate(table)}) + "\n")
    (HERE / f"cells_{name}.json").write_text(json.dumps({str(k): v for k, v in cells.items()}) + "\n")


if __name__ == "__main__":
    main()
