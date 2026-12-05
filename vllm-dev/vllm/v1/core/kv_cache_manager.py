# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core import (
    kvpilot_hbm_snapshot,
    kvpilot_placement,
    kvpilot_snapshot,
    kvpilot_strata,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.kvpilot_belady import BeladyPlacement
from vllm.v1.core.kvpilot_cachedattention import CachedAttentionPlacement
from vllm.v1.core.kvpilot_strata import StrataPlacement
from vllm.v1.core.kvpilot_time_model import TimeModel
from vllm.v1.core.kvpilot_exclusive import ExclusivePlacement
from vllm.v1.core.kvpilot_inclusive import InclusivePlacement, full_prompt_blocks
from vllm.v1.core.kvpilot_lru import LruPlacement
from vllm.v1.core.kvpilot_states import boundary_states
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_kv_cache_spec_kind,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request

logger = init_logger(__name__)

_SAMPLE_POOL = kvpilot_hbm_snapshot.enabled()
_SNAPSHOT_EVERY = kvpilot_snapshot.every()


@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_num_batched_tokens: int | None = None,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ) -> None:
        self.max_model_len = max_model_len
        # When unset, fall back to `max_model_len` so the recycling-aware cap
        # collapses to the prior (uncapped) admission behavior. The scheduler
        # always supplies the real value at runtime.
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        self.enable_caching = enable_caching
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        # FIXME: make prefix cache stats conditional on log_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
        )
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_spec_kind(group.kv_cache_spec).value,
                get_kv_cache_spec_sliding_window(group.kv_cache_spec),
            )
            for group in kv_cache_config.kv_cache_groups
        )
        strategy = kvpilot_placement.strategy()
        kvpilot_placement.shortfall(strategy)
        kvpilot_placement.prealloc(strategy)
        layout = kvpilot_placement.layout(strategy)
        blocking = kvpilot_placement.blocking(strategy)
        logger.info("KVPilot placement=%s", strategy or "lru")
        if strategy == kvpilot_placement.EXCLUSIVE_BLOCKWISE:
            logger.info("KVPilot blockwise layout=%s blocking=%d", layout, blocking)
        # KVPilot places prompt chunks: the full-attention group's blocks. A
        # hybrid model's linear-attention groups hold per-request states.
        attn_gids = [
            g
            for g, group in enumerate(kv_cache_config.kv_cache_groups)
            if isinstance(group.kv_cache_spec, FullAttentionSpec)
        ]
        state_gids = [
            g
            for g, group in enumerate(kv_cache_config.kv_cache_groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        # Scratch groups (Qwen4Exp's QSA ring) are a request's own block,
        # freed with it; nothing to place.
        num_scratch = sum(
            not group.kv_cache_spec.prefix_cacheable
            for group in kv_cache_config.kv_cache_groups
        )
        if (
            len(attn_gids) != 1
            or len(attn_gids) + len(state_gids) + num_scratch != self.num_kv_cache_groups
        ):
            raise ValueError(
                f"KVPilot: needs one full-attention group and linear-attention ones, "
                f"got {[type(g.kv_cache_spec).__name__ for g in kv_cache_config.kv_cache_groups]}"
            )
        self.kvpilot_attn_gid = attn_gids[0]
        self.kvpilot_state_gids = state_gids
        exclusive = strategy in (
            kvpilot_placement.EXCLUSIVE,
            kvpilot_placement.EXCLUSIVE_UNBLOCKING,
            kvpilot_placement.EXCLUSIVE_BLOCKWISE,
            kvpilot_placement.EXCLUSIVE_NOEVICT,
        )
        strata = kvpilot_strata.enabled()
        if strata and strategy:
            raise ValueError(f"KVPilot: KVPILOT_STRATA runs on LRU, not {strategy}")
        if (
            state_gids or exclusive or strategy == kvpilot_placement.CACHEDATTENTION
            or strata
        ) and hash_block_size != scheduler_block_size:
            raise ValueError(
                f"KVPilot: hybrid and exclusive hits and CachedAttention's waiting "
                f"blocks need block hashes per block, got "
                f"hash block {hash_block_size}, block {scheduler_block_size}"
            )
        self.kvpilot_block = scheduler_block_size
        # Request id -> its end state, from finishing to freeing.
        self.kvpilot_end_states: dict[str, list[KVCacheBlock]] = {}
        if strategy:
            self.block_pool.free_block_queue.set_state_groups(state_gids)
        model = None
        if strategy in kvpilot_placement.MODEL or (strata and kvpilot_strata.tiered()):
            path = os.environ["KVPILOT_TIME_COEFFS_PATH"]
            model = TimeModel.load(path, scheduler_block_size)
            if model.chunk != max_num_batched_tokens:
                raise ValueError(
                    f"{path} was fitted with chunk {model.chunk}, the scheduler "
                    f"runs max_num_batched_tokens={max_num_batched_tokens}"
                )
            if model.align != (scheduler_block_size if state_gids else None):
                raise ValueError(
                    f"{path} was fitted with align {model.align}, the scheduler "
                    f"runs block {scheduler_block_size}, hybrid={bool(state_gids)}"
                )
        if strategy == kvpilot_placement.EXCLUSIVE:
            self.kvpilot = ExclusivePlacement(
                self.block_pool, scheduler_block_size, model=model
            )
        elif strategy in (
            kvpilot_placement.EXCLUSIVE_UNBLOCKING, kvpilot_placement.EXCLUSIVE_BLOCKWISE,
            kvpilot_placement.EXCLUSIVE_NOEVICT,
        ):
            # Free blocks a signal keeps: one prefill chunk, its KV and, on a
            # hybrid model, a new state block per state group (mamba align).
            # Blocking (the ablation's): none.
            reserve = -(-max_num_batched_tokens // scheduler_block_size) + len(state_gids)
            self.kvpilot = ExclusivePlacement(
                self.block_pool,
                scheduler_block_size,
                reserve=0 if blocking else reserve,
                model=model,
                blockwise=strategy != kvpilot_placement.EXCLUSIVE_UNBLOCKING,
                shortfall=kvpilot_placement.shortfall(strategy),
                noevict=strategy == kvpilot_placement.EXCLUSIVE_NOEVICT,
                prealloc=kvpilot_placement.prealloc(strategy),
                maxhbm=layout == "maxhbm",
            )
        elif strategy in (kvpilot_placement.INCLUSIVE, kvpilot_placement.INCLUSIVE_PENALTY):
            self.kvpilot = InclusivePlacement(
                self.block_pool,
                scheduler_block_size,
                model=model,
                by_penalty=strategy == kvpilot_placement.INCLUSIVE_PENALTY,
            )
        elif strategy == kvpilot_placement.BELADY:
            self.kvpilot = BeladyPlacement(
                self.block_pool, scheduler_block_size,
                os.environ["KVPILOT_BELADY_TRACE"],
            )
        elif strategy == kvpilot_placement.CACHEDATTENTION:
            # End states on a hybrid model as LRU holds them.
            trace = os.environ.get("KVPILOT_BELADY_TRACE") if state_gids else None
            logger.info("KVPilot CachedAttention end states held by trace: %s", trace)
            self.kvpilot = CachedAttentionPlacement(
                self.block_pool, scheduler_block_size, self.kvpilot_attn_gid, trace
            )
        elif strata:
            trace = os.environ.get("KVPILOT_BELADY_TRACE") if state_gids else None
            logger.info("KVPilot strata end states held by trace: %s", trace)
            self.kvpilot = StrataPlacement(
                self.block_pool, scheduler_block_size, self.kvpilot_attn_gid, trace,
                kvpilot_strata.ratio(), model, kvpilot_strata.keep(),
            )
        else:
            # LRU: only the release order, for the master's tail-first eviction;
            # on a hybrid model the trace, if given, decides which end states
            # it holds.
            trace = os.environ.get("KVPILOT_BELADY_TRACE") if state_gids else None
            logger.info("KVPilot LRU end states held by trace: %s", trace)
            self.kvpilot = LruPlacement(self.block_pool, scheduler_block_size, trace)
        # Blocks the last failed allocate_slots() was short of.
        self.kvpilot_shortfall = 0

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
        """
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        extra_args = (
            request.sampling_params.extra_args or {}
            if request.sampling_params is not None
            else {}
        )
        # KVPilot: a hybrid model takes its state from HBM even when
        # cache_use_control keeps the KV off it, if the KV may come from this
        # host's DRAM or SSD.
        control = extra_args.get("cache_use_control")
        state_only = (
            bool(self.kvpilot_state_gids)
            and control is not None
            and 1 not in control
            and bool({2, 4} & set(control))
        )
        request.kvpilot_pending_hit = 0
        if not self.enable_caching or (request.skip_reading_prefix_cache and not state_only):
            request.kvpilot_state_hit = 0
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        max_cache_hit_length = request.num_tokens - 1
        # KVPilot: cache_use_max_tokens pins the reused prefix (all tiers; the
        # DRAM side is capped in LMCache's lookup). As a list it gives one span
        # per cache_use_control tier, in order from the start of the prompt, so
        # HBM can serve only a leading span.
        cap = extra_args.get("cache_use_max_tokens")
        if isinstance(cap, list):
            tiers = control or []
            cap = cap[0] if tiers[:1] == [1] else 0
        if cap is not None:
            max_cache_hit_length = min(max_cache_hit_length, cap)
        if self.kvpilot_state_gids:
            if request.kvpilot_state_cap is not None:
                max_cache_hit_length = min(max_cache_hit_length, request.kvpilot_state_cap)
            computed_blocks, num_new_computed_tokens = self._kvpilot_hybrid_hit(
                request, max_cache_hit_length, hbm_kv=not state_only
            )
            if isinstance(self.kvpilot, ExclusivePlacement):
                request.kvpilot_pending_hit = self._kvpilot_pending_hit(
                    request, num_new_computed_tokens, request.kvpilot_state_hit
                )
        else:
            computed_blocks, num_new_computed_tokens = (
                self.coordinator.find_longest_cache_hit(
                    request.block_hashes, max_cache_hit_length
                )
            )
            if isinstance(self.kvpilot, ExclusivePlacement):
                request.kvpilot_pending_hit = self._kvpilot_pending_hit(
                    request, num_new_computed_tokens, max_cache_hit_length
                )

        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )

        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens

    def _kvpilot_pending_hit(self, request: Request, hit: int, max_length: int) -> int:
        """Exclusive placement: the end of the furthest prompt block past
        HBM's leading run (hit) that a job is writing below (0 if none).
        Right after a signal the middle of the previous turn already sits in
        DRAM, its HBM copy dropped, while its tail is still on its way to
        SSD. HBM may also hold blocks past a gap that are not on their way
        anywhere (held ones behind a lent or demoted block): not waited for."""
        bs = self.kvpilot_block
        hashes = request.block_hashes
        for i in range(max_length // bs - 1, hit // bs - 1, -1):
            hit_blocks = self.block_pool.get_cached_block(hashes[i], [self.kvpilot_attn_gid])
            if hit_blocks is not None and self.kvpilot.writing(hit_blocks[0].block_hash):
                return (i + 1) * bs
        return 0

    def _kvpilot_hybrid_hit(
        self, request: Request, max_length: int, hbm_kv: bool
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """Hybrid models, whose linear-attention states never leave HBM: the
        state at the furthest block boundary k (within max_length) every state
        group holds one for in HBM, and the KV of HBM's leading run of
        attention blocks up to h <= k. h == k is a plain HBM hit; below k the
        connector loads the KV of [h, k), its lookup capped at k
        (request.kvpilot_state_hit). Without a state in HBM nothing is reused.

        Returns the hit blocks per group, the state groups' padded with null
        blocks to k, and h.
        """
        bs = self.kvpilot_block
        hashes = request.block_hashes
        k, states = 0, None
        for i in range(max_length // bs - 1, -1, -1):
            states = self.block_pool.get_cached_block(hashes[i], self.kvpilot_state_gids)
            if states is not None:
                k = (i + 1) * bs
                break
        attn: list[KVCacheBlock] = []
        while hbm_kv and len(attn) * bs < k:
            hit = self.block_pool.get_cached_block(hashes[len(attn)], [self.kvpilot_attn_gid])
            if hit is None:
                break
            attn.append(hit[0])
        groups: list[list[KVCacheBlock]] = [[] for _ in range(self.num_kv_cache_groups)]
        groups[self.kvpilot_attn_gid] = attn
        if k:
            null = self.block_pool.null_block
            for g, s in zip(self.kvpilot_state_gids, states, strict=True):
                groups[g] = [null] * (k // bs - 1) + [s]
        request.kvpilot_state_hit = k
        return tuple(groups), len(attn) * bs

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.
            full_sequence_must_fit: Only allocate blocks if the KV cache has enough
                free blocks to hold the full sequence, accounting for prefix cache hits
                and sliding window. Used as an admission gate to prevent over-admitting
                requests when chunked prefill would otherwise only check the first chunk
            reserved_blocks: Number of free blocks that must be left available for
                other in-flight sequences to complete. The actual allocation is only
                made if it fits within (free blocks - reserved_blocks). Used to gate
                async KV-connector loads so their initial allocation cannot consume
                blocks an already in-flight (prefilling) sequence is relying on.

        Blocks layout:
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        Abbrivations:

        ```
        comp      = request.num_computed_tokens
        new_comp  = num_new_computed_tokens
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens, cached by the connector
        new       = num_new_tokens, including unverified draft tokens
        lookahead = num_lookahead_tokens
        ```

        NOTE: for new tokens which include both verified and unverified draft
        tokens, we only cache the verified tokens (by capping the number at
        `request.num_tokens`).

        The allocation has three stages:
        - Free unnecessary blocks in `comp` and check
           if we have sufficient free blocks (return None if not).
        - Handle prefix tokens (`comp + new_comp + ext_comp`):
            - Free unnecessary blocks (e.g. outside sliding window)
            - Allocate new blocks for `ext_comp` tokens inside
              sliding window
        - Allocate new blocks for tokens to be computed (`new + lookahead`)

        Returns:
            A list of new allocated blocks.
        """
        # When loading KV data asynchronously, we may have zero new tokens to
        # compute while still allocating slots for externally computed tokens.
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

        if full_sequence_must_fit:
            # First check and fail if the full request sequence won't fit.
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
                self.kvpilot_shortfall = (
                    num_blocks_to_allocate - self.block_pool.get_num_free_blocks()
                )
                return None

        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        self.coordinator.remove_skipped_blocks(
            request.request_id, total_computed_tokens
        )

        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        if num_blocks_to_allocate > available_blocks:
            # Cannot allocate new blocks
            self.kvpilot_shortfall = num_blocks_to_allocate - available_blocks
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)

    def kvpilot_admission_blocks(
        self,
        request: Request,
        new_computed_blocks: KVCacheBlocks,
        num_new_computed_tokens: int,
        num_external_computed_tokens: int,
        num_new_tokens: int,
        num_lookahead_tokens: int = 0,
        num_encoder_tokens: int = 0,
    ) -> int:
        """Free blocks `allocate_slots` (without full_sequence_must_fit) needs
        to admit `request` for this step: its loaded prefix and its first
        chunk. KVPilot exclusive unblocking sizes its lending by it."""
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        return self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(
                num_tokens_main_model + num_lookahead_tokens, self.max_model_len
            ),
            new_computed_blocks=new_computed_blocks.blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.
        """
        if _SAMPLE_POOL:
            # Observability: position of each block in this request, so the
            # census row (req_line, block_idx) joins to per-block metadata.
            for blocks in self.coordinator.get_blocks(request.request_id):
                for block_idx, block in enumerate(blocks):
                    block.kvpilot_last_req_block_idx = block_idx

        # coordinator.free() drops the request's block list, so capture it
        # first; track() runs after, when the blocks are queued.
        blocks = (
            self.coordinator.get_blocks(request.request_id)
            if self.kvpilot is not None
            else None
        )
        self.coordinator.free(request.request_id)
        # A preempted request is not done: it comes back and finishes later,
        # and only a finished prompt becomes its session's head.
        if blocks is not None and request.is_finished():
            self.kvpilot.track(
                request.request_id,
                (blocks[self.kvpilot_attn_gid],),
                request.prompt_token_ids,
                self.kvpilot_end_states.pop(request.request_id, None),
            )
            line = kvpilot_hbm_snapshot.req_line(request.request_id)
            if (
                _SNAPSHOT_EVERY
                and line > 0
                and line % _SNAPSHOT_EVERY == 0
                and getattr(self.kvpilot, "claims", None) is not None
            ):
                kvpilot_snapshot.log(
                    line, self.block_pool, self.kvpilot.claims, self.kvpilot.connector
                )

    def kvpilot_take_end_state(self, request: Request) -> None:
        """Hybrid models: take a finished request's state at its prompt's last
        full block (one reference) before vLLM drops it -- the decode side
        gets only the running state; free() hands it to the placement."""
        if self.kvpilot is None or not self.kvpilot_state_gids:
            return
        groups = self.coordinator.get_blocks(request.request_id)
        blocks = full_prompt_blocks(
            (groups[self.kvpilot_attn_gid],), len(request.prompt_token_ids), self.kvpilot_block
        )
        if not blocks:
            return
        states = boundary_states(
            (groups[self.kvpilot_attn_gid], *(groups[g] for g in self.kvpilot_state_gids)),
            blocks,
        )
        self.block_pool.touch(states)
        self.kvpilot_end_states[request.request_id] = states

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
        """
        self.coordinator.remove_skipped_blocks(request_id, total_computed_tokens)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """Calculate the number of common prefix blocks for each kv cache group.

        The function selects a running request and iterates through its blocks.
        A block is considered a common prefix block if ALL requests with
        allocated KV cache share it (i.e., ref_cnt equals the number of entries
        in req_to_blocks).

        NOTE(woosuk): The number of requests with allocated KV cache is **greater
        than or equal to** the number of requests scheduled in the current step.
        This is because having allocated KV cache only indicates that:
        1. The request has not yet finished, and
        2. The request holds its blocks unfreed.

        While all scheduled requests must have allocated KV cache, the inverse
        is not necessarily true. There may be requests with allocated KV cache
        that are not scheduled in the current step.

        This can result in an edge case where the number of common prefix blocks
        is 0, even though all scheduled requests share a common prefix. This
        occurs because there may be unscheduled requests that do not share the
        common prefix. Currently, this case cannot be easily detected, so the
        function returns 0 in such cases.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache
            group.
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.
        """
        events = self.block_pool.take_events()
        for event in events:
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            # Annotate here so BlockPool can keep emitting structural cache
            # events without owning semantic KV cache spec metadata.
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request."""
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request."""
        return self.get_blocks(request_id).get_block_ids()

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def take_new_block_ids(self) -> list[int]:
        """Drain and return new attention block IDs for zeroing."""
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        self.coordinator.new_step_starts()
