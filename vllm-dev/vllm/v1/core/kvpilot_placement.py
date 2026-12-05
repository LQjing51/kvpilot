# SPDX-License-Identifier: Apache-2.0
"""KVPilot placement strategies (KVPILOT_PLACEMENT) and the signal they use.

    ""                          LRU baseline: upstream eviction, no signal.
    belady                      Copies and writes as LRU, no signal; HBM and
                                DRAM evict the block whose next use in the
                                replayed trace is farthest (Belady's MIN,
                                kvpilot_belady).
    cachedattention             CachedAttention's scheduler-aware fetching
                                and eviction (USENIX ATC '24), on LRU's
                                copies, no signal: HBM and DRAM keep the
                                waiting requests' blocks, the last to run
                                given up first, and a queued request's
                                SSD-only chunks are read into DRAM before it
                                runs (kvpilot_cachedattention).
    inclusive-safe-reqwise      Write-through (HBM, DRAM and SSD each hold a
                                copy). HBM and DRAM evict by the safe tier of
                                the next turn that needs a block: no next turn
                                first, then SSD, DRAM, HBM (= signal pending);
                                FIFO / LRU within a class.
    inclusive-penalty-reqwise   Write-through, but HBM and DRAM evict by the
                                request's penalty in that tier (smallest
                                first; no next turn 0, pending last).
    exclusive-penalty-reqwise   One copy per block. A prefill writes nothing
                                below HBM; a signal moves the blocks to their
                                safe tier. A tier that fills up demotes the
                                blocks whose move down adds the least exposed
                                load (kvpilot_exclusive).
    exclusive-penalty-reqwise-unblocking
                                Exclusive, without waiting for HBM: one
                                prefill chunk of HBM is kept free for the
                                computed suffix, and the prefix an admission
                                loads borrows held blocks rather than eat
                                into it, their KV written to DRAM within
                                that load.
    exclusive-penalty-blockwise-unblocking
                                Unblocking, but a turn's blocks are split
                                across tiers: the time model gives the fewest
                                HBM, then DRAM blocks that keep the next turn
                                safe (head HBM, then DRAM, tail SSD), and each
                                block's penalty is the expected TTFT its move
                                down adds (kvpilot_blockwise).
    exclusive-penalty-blockwise-unblocking-noevict
                                Blockwise, but a signal places its blocks
                                within the space the tiers have left (the
                                lowest safe layout, else the least exposed)
                                rather than evicting to make room; a turn
                                with no next turn loses its DRAM copies.

Every strategy evicts a request's blocks from its tail in HBM and DRAM, so a
hit reads HBM, then DRAM, then SSD.

The decode side sends one signal per finished turn: the safe tier of the
session's next turn (None = no next turn), that turn's prefill time with its
prefix read from HBM / DRAM / SSD in ms (None with no next turn), and its
suffix length distribution [[probability, tokens], ...].

Every strategy but the baselines (MODEL) takes only "is there a next turn" from the
signal's tier and derives the rest on the prefill side from the suffix
distribution and the time model (kvpilot_time_model, kvpilot_blockwise), the
same way at either granularity: a request's tier is the lowest one its whole
prefix is safe in at the suffix 95% of the distribution reaches, a penalty
the expected prefill time a move one tier down adds.

Shared by the prefill and decode sides, so the two never disagree.
"""

from __future__ import annotations

import os

LRU = ""
INCLUSIVE = "inclusive-safe-reqwise"
EXCLUSIVE = "exclusive-penalty-reqwise"
EXCLUSIVE_UNBLOCKING = "exclusive-penalty-reqwise-unblocking"
EXCLUSIVE_BLOCKWISE = "exclusive-penalty-blockwise-unblocking"
EXCLUSIVE_NOEVICT = "exclusive-penalty-blockwise-unblocking-noevict"
INCLUSIVE_PENALTY = "inclusive-penalty-reqwise"
BELADY = "belady"
CACHEDATTENTION = "cachedattention"
# Signalled by the decode side, tier and penalties from the time model
# (KVPILOT_TIME_COEFFS_PATH).
MODEL = (INCLUSIVE, INCLUSIVE_PENALTY, EXCLUSIVE, EXCLUSIVE_UNBLOCKING,
         EXCLUSIVE_BLOCKWISE, EXCLUSIVE_NOEVICT)
ALL = (LRU, BELADY, CACHEDATTENTION) + MODEL

TIERS = ("HBM", "DRAM", "SSD")

# Inclusive eviction class of a block by the fastest tier any live session
# still needs it in, smaller evicted first. A pending signal counts as HBM.
CLASS = {None: 1, "SSD": 2, "DRAM": 3, "HBM": 4}
PENDING_CLASS = CLASS["HBM"]
# inclusive-penalty-reqwise keys free HBM blocks by penalty (ms): a pending
# signal sorts above any.
PENDING_PENALTY = 1e8


def strategy() -> str:
    """The configured strategy; an unknown value is a configuration error."""
    name = os.environ.get("KVPILOT_PLACEMENT", "")
    if name not in ALL:
        raise ValueError(
            f"KVPILOT_PLACEMENT={name!r}: use '' (LRU) or one of {ALL[1:]}"
        )
    return name


# What exclusive-penalty-reqwise-unblocking does when an allocation is short of
# free HBM (KVPILOT_EXCL_SHORTFALL); the reserve is kept the same way in all:
#   lend  the loaded prefix borrows held blocks, their KV written to DRAM
#         within that load (pipelined swap out / in)
#   wait  the request waits while held blocks are written to DRAM
#   drop  held blocks are freed without writing their KV anywhere (their next
#         turn computes it again), as vLLM's lazy CPU offload evicts past the
#         blocks it keeps offloaded
SHORTFALLS = ("lend", "wait", "drop")


def shortfall(name: str) -> str:
    """The configured shortfall handling for strategy `name`; anything but
    the default `lend` needs exclusive-penalty-reqwise-unblocking."""
    mode = os.environ.get("KVPILOT_EXCL_SHORTFALL", "") or "lend"
    if mode not in SHORTFALLS:
        raise ValueError(f"KVPILOT_EXCL_SHORTFALL={mode!r}: use one of {SHORTFALLS}")
    if mode != "lend" and name != EXCLUSIVE_UNBLOCKING:
        raise ValueError(f"KVPILOT_EXCL_SHORTFALL={mode} needs {EXCLUSIVE_UNBLOCKING}")
    return mode


# The ablation (paper-figure/Eval-EXP-ablation) takes exclusive-penalty-
# blockwise-unblocking apart:
#   KVPILOT_BLOCKWISE_LAYOUT  minhbm (kvpilot_blockwise.place, default) or
#                             maxhbm (kvpilot_blockwise.place_maxhbm: the most
#                             HBM on the same target, no DRAM)
#   KVPILOT_EXCL_BLOCKING=1   no reserve and no lend: an admission waits for
#                             the whole prompt's room, held blocks written to
#                             DRAM meanwhile (as exclusive-penalty-reqwise)
LAYOUTS = ("minhbm", "maxhbm")


def layout(name: str) -> str:
    """The configured blockwise layout for strategy `name`."""
    mode = os.environ.get("KVPILOT_BLOCKWISE_LAYOUT", "") or "minhbm"
    if mode not in LAYOUTS:
        raise ValueError(f"KVPILOT_BLOCKWISE_LAYOUT={mode!r}: use one of {LAYOUTS}")
    if mode != "minhbm" and name != EXCLUSIVE_BLOCKWISE:
        raise ValueError(f"KVPILOT_BLOCKWISE_LAYOUT={mode} needs {EXCLUSIVE_BLOCKWISE}")
    return mode


def blocking(name: str) -> bool:
    """KVPILOT_EXCL_BLOCKING: blockwise without unblocking."""
    on = os.environ.get("KVPILOT_EXCL_BLOCKING", "") or "0"
    if on not in ("0", "1"):
        raise ValueError(f"KVPILOT_EXCL_BLOCKING={on!r}: use 0 or 1")
    if on == "1" and name != EXCLUSIVE_BLOCKWISE:
        raise ValueError(f"KVPILOT_EXCL_BLOCKING=1 needs {EXCLUSIVE_BLOCKWISE}")
    return on == "1"


def prealloc(name: str) -> int:
    """KVPILOT_EXCL_PREALLOC_BLOCKS: how many held blocks, the next to be lent
    or demoted, the workers keep DRAM replicas allocated for (PutStart ahead
    of the lend, off the forward thread); 0 = off. Unblocking with shortfall
    lend only."""
    n = int(os.environ.get("KVPILOT_EXCL_PREALLOC_BLOCKS", "") or 0)
    if n < 0:
        raise ValueError(f"KVPILOT_EXCL_PREALLOC_BLOCKS={n} is negative")
    if n and name not in (EXCLUSIVE_UNBLOCKING, EXCLUSIVE_BLOCKWISE, EXCLUSIVE_NOEVICT):
        raise ValueError(f"KVPILOT_EXCL_PREALLOC_BLOCKS needs an unblocking strategy, not {name!r}")
    return n


def pending_key(name: str) -> float:
    """Free-queue key of a freed block still waiting for its signal
    (CachedAttention has none: a block freed outside its `track`, a preempted
    request's, goes in free order like the rest)."""
    if name == CACHEDATTENTION:
        return 0.0
    return PENDING_PENALTY if name == INCLUSIVE_PENALTY else float(PENDING_CLASS)


def penalties(time: list[float]) -> tuple[float, float]:
    """Exposed load (ms) the next turn gains when its prefix moves down one
    tier: (HBM -> DRAM, DRAM -> SSD)."""
    t_hbm, t_dram, t_ssd = time
    return max(0.0, t_dram - t_hbm), max(0.0, t_ssd - t_dram)
