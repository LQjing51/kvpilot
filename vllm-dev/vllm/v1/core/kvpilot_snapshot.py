# SPDX-License-Identifier: Apache-2.0
"""KVPilot observability: which prompt blocks HBM and DRAM hold at a moment.

With KVPILOT_SNAPSHOT_EVERY=n, once a request whose trace line is a multiple
of n has freed its blocks, the prefill scheduler of a placement that tracks
sessions (inclusive, exclusive) logs

    KVPilot snapshot line=L hbm=N hbm_untracked=U dram=D both=B tracked=T
        hbm_need={...} dram_need={...} all_need={...} query_ms=X

over the blocks the placement ever tracked (full prompt blocks of freed
requests, block = LMCache chunk):
  hbm        cached in the HBM block pool (in use, pinned, held or free)
  dram       a complete memory replica of the chunk in Mooncake, asked of the
             master for its last layer's key of TP rank 0 (chunk groups are
             written and evicted whole; an SSD hit's load-through often
             misses the first layers)
  both       in both: an inclusive placement's replicas
  *_need     those blocks by what their sessions need (kvpilot_claims): the
             fastest tier a head claims them for, "pending" while a claimant's
             signal is still to come, "none" without a claimant; all_need
             over every tracked block
HBM blocks the placement never tracked (a prefill still running) count in
hbm_untracked only. The query stops the scheduler for query_ms.
"""

from __future__ import annotations

import os
import time
from collections import Counter

from vllm.logger import init_logger

logger = init_logger(__name__)


def every() -> int:
    """Trace lines between snapshots; 0 = off."""
    return int(os.environ.get("KVPILOT_SNAPSHOT_EVERY", "") or 0)


def _need(claims, h) -> str:
    heads = claims.claimants(h)
    if not heads:
        return "none"
    if any(g.tier == "P" for g in heads):
        return "pending"
    return claims.required(h) or "none"


def take(block_pool, claims, connector) -> dict:
    """The snapshot's counts (see the module docstring)."""
    tracked = list(claims.lmc)
    resident = connector.kvpilot_dram_resident([claims.lmc[h] for h in tracked])
    if len(resident) != len(tracked):
        raise RuntimeError(f"KVPilot snapshot: {len(resident)} answers for {len(tracked)} chunks")
    dram = {h for h, r in zip(tracked, resident) if r}
    hbm, untracked = set(), 0
    for b in block_pool.blocks:
        if b.is_null or b.block_hash is None:
            continue
        if b.block_hash in claims.lmc:
            hbm.add(b.block_hash)
        else:
            untracked += 1
    need = {h: _need(claims, h) for h in tracked}
    return {
        "hbm": len(hbm), "hbm_untracked": untracked, "dram": len(dram),
        "both": len(hbm & dram), "tracked": len(tracked),
        "hbm_need": dict(Counter(need[h] for h in hbm)),
        "dram_need": dict(Counter(need[h] for h in dram)),
        "all_need": dict(Counter(need.values())),
    }


def log(line: int, block_pool, claims, connector) -> None:
    """Log one snapshot."""
    t0 = time.perf_counter()
    s = take(block_pool, claims, connector)
    logger.info(
        "KVPilot snapshot line=%d hbm=%d hbm_untracked=%d dram=%d both=%d tracked=%d "
        "hbm_need=%s dram_need=%s all_need=%s query_ms=%.1f",
        line, s["hbm"], s["hbm_untracked"], s["dram"], s["both"], s["tracked"],
        s["hbm_need"], s["dram_need"], s["all_need"], (time.perf_counter() - t0) * 1e3,
    )
