# SPDX-License-Identifier: Apache-2.0
"""KVPilot Strata baseline (KVPILOT_STRATA=1, KVPILOT_PLACEMENT unset),
scheduler side.

Strata (Xie et al., arXiv 2508.18572) on LRU placement (its HiRadixTree
evicts least recently used), with two of its parts:

  * Balanced batch formation (§4.3.2, Algorithm 1): each step, over the
    waiting queue in order, the head always joins the batch; any other request
    that would make the batch's tokens to load / tokens to compute exceed R
    (KVPILOT_STRATA_R) is deferred; deferred requests fill a batch the queue
    left short, in their order. The batch is the step's token budget and
    max_num_seqs; the running requests' chunks are in it first (compute, no
    load). Compute counts the tokens computed this step only, as Strata does.
  * Storage prefetch (§4.2.1): a request that arrives while a prefill runs
    has its SSD-only chunks read into DRAM until it is scheduled
    (CachedAttention's dispatcher and LMCache prefetcher). The prefetched
    chunks count as just used: their release order on the Mooncake master
    becomes the newest (the master evicts LRU by release order).

Not CachedAttention's: no HBM key or master penalty for the waiting requests.

Load per request: its prompt's full blocks past its HBM prefix that LMCache
holds. Under LRU every released full block is written through to DRAM and
SSD, and SSD is never short, so they are the blocks some released request
held (the `stored` set); no lookup, no pin.
"""

from __future__ import annotations

import os
import queue
import time
from collections import Counter

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_block_hash
from vllm.v1.core.kvpilot_cachedattention import CachedAttentionPlacement, _drop
from vllm.v1.core.kvpilot_inclusive import full_prompt_blocks
from vllm.v1.core.kvpilot_lru import LruPlacement

logger = init_logger(__name__)

_LOG_EVERY_S = 30.0


def enabled() -> bool:
    """Whether the Strata baseline runs (KVPILOT_STRATA=1)."""
    on = os.environ.get("KVPILOT_STRATA", "")
    if on not in ("", "0", "1"):
        raise ValueError(f"KVPILOT_STRATA={on!r}: use 0 or 1")
    return on == "1"


def tiered() -> bool:
    """Whether the criterion weighs the load by its tier (KVPILOT_STRATA_TIERED=1):
    load and compute in ms from the time model instead of tokens over R."""
    on = os.environ.get("KVPILOT_STRATA_TIERED", "")
    if on not in ("", "0", "1"):
        raise ValueError(f"KVPILOT_STRATA_TIERED={on!r}: use 0 or 1")
    return on == "1"


def keep() -> bool:
    """Whether the waiting requests' blocks are kept as CachedAttention does
    (KVPILOT_STRATA_KEEP=1), leaving Algorithm 1 as the only difference."""
    on = os.environ.get("KVPILOT_STRATA_KEEP", "")
    if on not in ("", "0", "1"):
        raise ValueError(f"KVPILOT_STRATA_KEEP={on!r}: use 0 or 1")
    return on == "1"


def ratio() -> float:
    """Algorithm 1's R (KVPILOT_STRATA_R; "inf" never defers)."""
    r = float(os.environ["KVPILOT_STRATA_R"])
    if not r > 0:
        raise ValueError(f"KVPILOT_STRATA_R={r}: must be > 0")
    return r


class StrataPlacement(CachedAttentionPlacement):
    """LRU placement, CachedAttention's prefetch, Algorithm 1's batches."""

    def __init__(self, block_pool, block_size: int, attn_gid: int,
                 trace_path: str | None, r: float, model=None, keep: bool = False) -> None:
        super().__init__(block_pool, block_size, attn_gid, trace_path)
        # `model`: weigh the load by where LMCache found it (DRAM / SSD) and
        # compare times instead of tokens, so R is 1. Strata's single R is one
        # storage tier's; ours are 5x apart (docs/kv-placement.md "strata").
        self._model = model
        # `keep`: CachedAttention's eviction (HBM keys and master penalties for
        # the waiting requests' blocks) instead of plain LRU, so Algorithm 1 is
        # the only difference from the CachedAttention arm.
        self._keep = keep
        if keep:
            self.track = self._track_keep  # type: ignore[method-assign]
            self._dispatch = super()._dispatch  # type: ignore[method-assign]
        self.r = 1.0 if model is not None else r
        # vLLM block hashes of the full prompt blocks released requests held.
        self._stored: set = set()
        # Prefetched requests' chunk hashes, their release order to renew on
        # the scheduler's thread (the connector's order list is its own).
        self._touch: queue.SimpleQueue[list[int]] = queue.SimpleQueue()
        self.stats.update(dict.fromkeys(
            ("steps", "batched", "deferred", "refilled", "reordered", "touched"), 0))
        self.batch_sizes: Counter = Counter()
        logger.info("KVPilot strata R=%s%s%s", self.r,
                    " (tiered: load / compute in ms)" if model is not None else "",
                    " (CachedAttention eviction)" if keep else "")

    # ---- events -------------------------------------------------------------

    def wait(self, request) -> None:
        """The scheduler queued `request`: number it for the dispatcher (no
        HBM keys, unless `keep`: then CachedAttention's)."""
        if self._keep:
            super().wait(request)
            return
        self._check()
        self.arrive(request)
        self.flush()

    def track(self, request_id: str, block_groups, token_ids, states=None) -> None:
        """A request freed its blocks: it stops waiting; its full prompt
        blocks are stored below; LRU's release order."""
        self._check()
        self.flush()
        with self._mu:
            w = self._waiting.pop(request_id, None)
            if w is not None:
                for h in w.hashes:
                    _drop(self._hbm_need, h, w.arrival)
        for b in full_prompt_blocks(block_groups, len(token_ids), self._block_size):
            self._stored.add(get_block_hash(b.block_hash))
        LruPlacement.track(self, request_id, block_groups, token_ids, states)
        self._maybe_log()

    def _track_keep(self, request_id: str, block_groups, token_ids, states=None) -> None:
        """`keep`: CachedAttention's track (it holds the waiting requests'
        blocks), with the ledger the load estimate needs."""
        for b in full_prompt_blocks(block_groups, len(token_ids), self._block_size):
            self._stored.add(get_block_hash(b.block_hash))
        CachedAttentionPlacement.track(self, request_id, block_groups, token_ids, states)
        self._maybe_log()

    def flush(self) -> None:
        """Renew the prefetched chunks' release order (scheduler thread)."""
        while True:
            try:
                lmc = self._touch.get_nowait()
            except queue.Empty:
                return
            self._connector.kvpilot_group_order(lmc)
            self.stats["touched"] += 1

    # ---- Algorithm 1 ----------------------------------------------------------

    def reorder(self, waiting, token_budget: int, seqs_left: int,
                running_tokens: int) -> None:
        """Order the waiting queue so the step takes Algorithm 1's batch first;
        the rest keep their order (the next step starts from its head).

        Args:
            waiting: The scheduler's FCFS waiting queue.
            token_budget: Tokens left this step after the running requests.
            seqs_left: Requests the step may still add.
            running_tokens: Tokens the running requests compute this step.
        """
        reqs = list(waiting)
        if not reqs or token_budget <= 0 or seqs_left <= 0:
            return
        self.stats["steps"] += 1
        # The criterion's load / compute (tokens, or ms when tiered) and,
        # separately, the step's token budget.
        load, compute = 0.0, self._running_cost(running_tokens)
        budget, seqs = token_budget, seqs_left
        chosen: list = []
        deferred: list = []
        full = False
        for i, req in enumerate(reqs):
            if budget <= 0 or seqs <= 0:
                full = True
                break
            l, c, tokens = self._estimate(req)
            tokens = min(tokens, budget)
            if i > 0 and load + l > self.r * (compute + c):
                deferred.append((req, tokens))
                continue
            chosen.append(req)
            load, compute = load + l, compute + c
            budget, seqs = budget - tokens, seqs - 1
        if budget <= 0 or seqs <= 0:
            full = True
        self.stats["deferred"] += len(deferred)
        if not full:
            for req, tokens in deferred:
                if budget <= 0 or seqs <= 0:
                    break
                chosen.append(req)
                budget, seqs = budget - tokens, seqs - 1
                self.stats["refilled"] += 1
        self.batch_sizes[min(len(chosen), 9)] += 1
        if len(chosen) > 1:
            self.stats["batched"] += 1
        taken = set(map(id, chosen))
        order = chosen + [r for r in reqs if id(r) not in taken]
        if any(a is not b for a, b in zip(order, reqs)):
            self.stats["reordered"] += 1
            waiting.clear()
            waiting.extend(order)

    def _running_cost(self, tokens: int) -> float:
        """What the running requests' `tokens` add to the batch's compute."""
        if self._model is None:
            return float(tokens)
        return self._model.compute(0, tokens) if tokens else 0.0

    def _estimate(self, req) -> tuple[float, float, int]:
        """(load, compute, tokens to compute) of a waiting request. Load and
        compute are tokens, or milliseconds from the time model when
        `self._model` is set (then R is 1 -- the batch's load has to fit in
        its compute)."""
        n = req.num_tokens
        if req.num_computed_tokens:
            s = n - req.num_computed_tokens
            if self._model is None:
                return 0, s, s
            return 0.0, self._model.compute(req.num_computed_tokens, s), s
        hashes = req.block_hashes[: n // self._block_size]
        hbm = 0
        for h in hashes:
            if self._pool.get_cached_block(h, [self._gid]) is None:
                break
            hbm += 1
        stored = hbm
        for h in hashes[hbm:]:
            if h not in self._stored:
                break
            stored += 1
        # vLLM computes at least the prompt's last token.
        hit = min(stored * self._block_size, n - 1)
        load = hit - min(hbm * self._block_size, hit)
        if self._model is None:
            return load, n - hit, n - hit
        dram, ssd = self._split(req, load)
        return (self._model.load_ms(dram, ssd), self._model.compute(hit, n - hit),
                n - hit)

    def _split(self, req, tokens: int) -> tuple[float, float]:
        """`tokens` to load, split DRAM / SSD by where LMCache's lookup found
        the request's hit. A chunk counts as SSD when any of its layers sits
        there, so the chunk counts scale the tokens."""
        if not tokens:
            return 0.0, 0.0
        tiers = self._connector.kvpilot_hit_tiers(req.request_id)
        if tiers is None:
            # Its lookup is gone (or it never had one): the slower tier, which
            # under LRU write-through always holds the block.
            return 0.0, float(tokens)
        dram_chunks, ssd_chunks = tiers
        total = dram_chunks + ssd_chunks
        if not total:
            return 0.0, float(tokens)
        ssd = tokens * ssd_chunks / total
        return tokens - ssd, ssd

    # ---- internals ----------------------------------------------------------

    def _dispatch(self) -> None:
        try:
            while True:
                job, rid = self._todo.get()
                if job != "arrive":
                    continue
                with self._mu:
                    w = self._waiting.get(rid)
                if w is None:
                    continue
                t0 = time.perf_counter()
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
                if fetch:
                    self._touch.put(lmc)
                    self._connector.kvpilot_prefetch(rid, lmc)
                self.stats["prefetch" if fetch else "idle"] += 1
                self.stats["send_ms"] += (time.perf_counter() - t1) * 1e3
        except BaseException as e:
            logger.exception("KVPilot strata: dispatcher failed")
            self._error = e

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < _LOG_EVERY_S:
            return
        self._last_log = now
        logger.info(
            "KVPilot strata waiting=%d stored=%d batch_sizes=%s stats=%s",
            len(self._waiting), len(self._stored), dict(sorted(self.batch_sizes.items())),
            {k: round(v, 1) for k, v in self.stats.items()},
        )
