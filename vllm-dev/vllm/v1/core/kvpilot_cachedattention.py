# SPDX-License-Identifier: Apache-2.0
"""KVPilot CachedAttention baseline (KVPILOT_PLACEMENT=cachedattention),
scheduler side.

CachedAttention (Gao et al., USENIX ATC '24) keeps a conversation's KV in
host memory and SSD between turns and places it by the inference job queue
(its §3.3): what the queued requests will read is fetched from SSD into DRAM
before they run, and kept over everything else when a tier fills, the request
that runs last given up first. Its other parts are shared by every arm here
(layer-wise loads overlapping the prefill, asynchronous saves: LMCache) or do
not arise (truncation: no prompt here outgrows the context).

Copies as under LRU (write-through; SSD hits load through into DRAM), no
signal. A waiting request -- arrived, not yet freed -- is numbered in arrival
order, and its full prompt blocks are kept in both tiers by the smallest
number of the waiting requests whose prompt holds them:

  * HBM: free-queue key FAR - that number, 0 for a block no waiting request
    holds (free order then, as LRU's queue; kvpilot_placement.pending_key).
  * DRAM: the same as the chunk group's penalty on the Mooncake master, which
    drops the smallest first in inclusive-penalty's order (as Belady), each
    request from its tail.

The paper's eviction window spans the queued requests that fit in DRAM and
SSD together; SSD is never short here, so it is the whole queue.

Fetching: a request that arrives while a prefill runs has its prompt's chunks
sent to every prefill worker, which reads the values only SSD holds into DRAM
before the request is scheduled, oldest arrival first, within its prefetch
window (LMCache kvpilot_cachedattention). An arrival on an idle engine is
scheduled at once: there is nothing to overlap.

Arrivals are seen on the engine core's input thread (`arrive`), before the
busy loop takes them, so a request that arrives during a forward is fetched
during it. A thread of its own names the chunks (LMCache hashes), sets their
penalty on the master and sends the prefetch; it also sends the penalties
`track` changes, so the scheduler's thread makes no master call. Each send
carries the penalties as they are when it goes out, so the last one sent for
a chunk is the latest. The HBM keys change on the scheduler's thread: `wait`
(add_request) and `track` (free).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_block_hash, make_block_hash_with_group_id
from vllm.v1.core.kvpilot_inclusive import full_prompt_blocks
from vllm.v1.core.kvpilot_lru import LruPlacement

logger = init_logger(__name__)

# Above every arrival number.
FAR = 1e9
_LOG_EVERY_S = 30.0


@dataclass
class _Waiting:
    arrival: int
    hashes: list[Any]  # vLLM block hashes of its full prompt blocks
    tokens: list[int]  # its prompt, until the dispatcher names its chunks
    lmc: list[int] = field(default_factory=list)  # LMCache chunk hashes, once named


def _drop(need: dict, key, arrival: int) -> None:
    waiters = need[key]
    waiters.discard(arrival)
    if not waiters:
        del need[key]


class CachedAttentionPlacement(LruPlacement):
    """Keeps and fetches the waiting requests' blocks; LRU otherwise."""

    def __init__(self, block_pool, block_size: int, attn_gid: int,
                 trace_path: str | None = None) -> None:
        """`trace_path`: a hybrid model's end states held as LruPlacement
        holds them."""
        super().__init__(block_pool, block_size, trace_path)
        self._pool = block_pool
        self._queue = block_pool.free_block_queue
        self._gid = attn_gid
        self._busy: Callable[[], bool] = lambda: False
        # Taken by the input thread (arrive), the dispatcher and the
        # scheduler's thread (wait, track).
        self._mu = threading.Lock()
        self._arrivals = itertools.count(1)
        self._waiting: dict[str, _Waiting] = {}
        # Block hash / LMCache chunk hash -> arrival numbers of the waiting
        # requests whose prompt holds it.
        self._hbm_need: dict[Any, set[int]] = {}
        self._dram_need: dict[int, set[int]] = {}
        # Block hash -> the HBM blocks keyed for its waiters (block id ->
        # block); rekeyed when they change.
        self._keyed: dict[Any, dict[int, Any]] = {}
        # Dispatcher jobs: ("arrive", request id) or ("place", chunk hashes).
        self._todo: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._error: BaseException | None = None
        # Every key up front: both threads add to them while the log reads.
        # wait_ms / track_ms: the scheduler's thread; hash_ms / send_ms: the
        # dispatcher's; prefetch / idle: arrivals queued behind a prefill or not.
        self.stats: Counter = Counter(
            dict.fromkeys(("prefetch", "idle", "wait_ms", "track_ms", "hash_ms", "send_ms"), 0)
        )
        self._last_log = time.monotonic()

    def bind(self, connector) -> None:
        """The scheduler-side KV connector (the prefill side only): names
        chunks, sets their penalty and order, carries the prefetch."""
        super().bind(connector)
        threading.Thread(target=self._dispatch, name="kvpilot-ca", daemon=True).start()

    def set_busy(self, busy: Callable[[], bool]) -> None:
        """`busy()`: whether a prefill runs, so a request arriving now waits."""
        self._busy = busy

    # ---- events -------------------------------------------------------------

    def arrive(self, request) -> None:
        """A request arrived (the input thread; `wait` for an engine without
        one): number it and hand it to the dispatcher."""
        n = len(request.prompt_token_ids) // self._block_size
        if n == 0:
            return
        if len(request.block_hashes) < n:
            raise RuntimeError(
                f"KVPilot CachedAttention: {request.request_id} has "
                f"{len(request.block_hashes)} block hashes for {n} full blocks"
            )
        with self._mu:
            if request.request_id in self._waiting:
                return
            w = _Waiting(
                next(self._arrivals),
                list(request.block_hashes[:n]),
                list(request.prompt_token_ids),
            )
            self._waiting[request.request_id] = w
            for h in w.hashes:
                self._hbm_need.setdefault(h, set()).add(w.arrival)
        self._todo.put(("arrive", request.request_id))

    def wait(self, request) -> None:
        """The scheduler queued `request`: its prompt's blocks in HBM, the
        prefix a hit takes, get its key (a free one now, one in use when its
        request frees it)."""
        self._check()
        t0 = time.perf_counter()
        self.arrive(request)
        with self._mu:
            w = self._waiting.get(request.request_id)
            if w is not None:
                for h in w.hashes:
                    hit = self._pool.get_cached_block(h, [self._gid])
                    if hit is None:
                        break
                    self._rekey(h, hit)
        self.stats["wait_ms"] += (time.perf_counter() - t0) * 1e3

    def track(self, request_id: str, block_groups, token_ids, states=None) -> None:
        """A request freed its blocks: it stops waiting. Its blocks, and the
        ones kept for it, get the keys the requests still waiting give them
        (0: free order); its chunks their release order and penalty (sent by
        the dispatcher)."""
        self._check()
        t0 = time.perf_counter()
        blocks = full_prompt_blocks(block_groups, len(token_ids), self._block_size)
        with self._mu:
            w = self._waiting.pop(request_id, None)
            if w is not None:
                for h in w.hashes:
                    _drop(self._hbm_need, h, w.arrival)
                for c in w.lmc:
                    _drop(self._dram_need, c, w.arrival)
            freed = {get_block_hash(b.block_hash): b for b in blocks}
            for h in dict.fromkeys([*(w.hashes if w else ()), *freed]):
                self._rekey(h, [freed[h]] if h in freed else ())
            lmc: list[int] = []
            if blocks:
                self.states.track(blocks, states, hold=self._reused(request_id, len(blocks)))
                lmc = self._connector.kvpilot_chunk_hashes(request_id, token_ids, len(blocks))
                if lmc is None:
                    raise RuntimeError(f"KVPilot: no LMCache chunk hashes for {request_id}")
                self._connector.kvpilot_group_order(lmc)
            chunks = list(dict.fromkeys([*lmc, *(w.lmc if w else ())]))
        if chunks:
            self._todo.put(("place", chunks))
        self.stats["track_ms"] += (time.perf_counter() - t0) * 1e3
        self._maybe_log()

    def apply(self, request_id: str, tier, time_ms, suffix=None) -> dict:
        raise RuntimeError(f"KVPilot signal for {request_id} under CachedAttention")

    # ---- internals ----------------------------------------------------------

    def _rekey(self, h, extra=()) -> None:
        """Key the HBM blocks of block hash `h` (those keyed for it before,
        and `extra`) by its waiters: FAR - the first one's arrival, else 0.
        The queue skips one in use; its request's track keys it."""
        blocks = self._keyed.pop(h, {})
        for b in extra:
            blocks[b.block_id] = b
        want = make_block_hash_with_group_id(h, self._gid)
        live = [b for b in blocks.values() if b.block_hash == want]
        need = self._hbm_need.get(h)
        key = FAR - min(need) if need else 0.0
        self._queue.rekey(live, [key] * len(live))
        if need:
            self._keyed[h] = {b.block_id: b for b in live}

    def _penalties(self, chunks: list[int]) -> list[float]:
        """Chunk groups' penalty by their waiters (under the lock)."""
        return [FAR - min(n) if (n := self._dram_need.get(c)) else 0.0 for c in chunks]

    def _dispatch(self) -> None:
        try:
            while True:
                job, arg = self._todo.get()
                t0 = time.perf_counter()
                if job == "place":
                    with self._mu:
                        pens = self._penalties(arg)
                    self._connector.kvpilot_set_group_placement(arg, [None] * len(arg), pens)
                    self.stats["send_ms"] += (time.perf_counter() - t0) * 1e3
                    continue
                rid = arg
                with self._mu:
                    w = self._waiting.get(rid)
                if w is None:
                    continue
                # Off the lock: hashing a long prompt takes milliseconds. Not
                # under the request's id: its lookup's hashes stay for track.
                lmc = self._connector.kvpilot_chunk_hashes("", w.tokens, len(w.hashes))
                if lmc is None:
                    raise RuntimeError(f"KVPilot: no LMCache chunk hashes for {rid}")
                t1 = time.perf_counter()
                self.stats["hash_ms"] += (t1 - t0) * 1e3
                fetch = self._busy()
                with self._mu:
                    if self._waiting.get(rid) is not w:
                        continue
                    w.lmc, w.tokens = lmc, []
                    for c in lmc:
                        self._dram_need.setdefault(c, set()).add(w.arrival)
                    pens = self._penalties(lmc)
                # Kept before any of it is fetched.
                self._connector.kvpilot_set_group_placement(lmc, [None] * len(lmc), pens)
                if fetch:
                    self._connector.kvpilot_prefetch(rid, lmc)
                self.stats["prefetch" if fetch else "idle"] += 1
                self.stats["send_ms"] += (time.perf_counter() - t1) * 1e3
        except BaseException as e:
            logger.exception("KVPilot CachedAttention: dispatcher failed")
            self._error = e

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError("KVPilot CachedAttention: dispatcher failed") from self._error

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < _LOG_EVERY_S:
            return
        self._last_log = now
        logger.info(
            "KVPilot cachedattention waiting=%d hbm_keyed=%d dram_kept=%d stats=%s",
            len(self._waiting), sum(map(len, self._keyed.values())),
            len(self._dram_need), {k: round(v, 1) for k, v in self.stats.items()},
        )
