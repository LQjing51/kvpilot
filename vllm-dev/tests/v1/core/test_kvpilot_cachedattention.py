# SPDX-License-Identifier: Apache-2.0
"""KVPilot CachedAttention baseline: waiting requests' blocks kept in HBM and
DRAM (first arrival strongest), prefetch sent for a queued request only."""

import time
from types import SimpleNamespace

import pytest

from vllm.v1.core import kvpilot_heap
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheClassQueue,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.kvpilot_cachedattention import FAR, CachedAttentionPlacement

BS = 16


def _tokens(*ks):
    """A prompt whose block i is token ks[i] BS times."""
    return [k for k in ks for _ in range(BS)]


def _req(rid, *ks):
    return SimpleNamespace(
        request_id=rid, prompt_token_ids=_tokens(*ks), block_hashes=[b"h%d" % k for k in ks]
    )


class _Conn:
    """Chunk hash of block i: 1000 + its token."""

    def __init__(self):
        self.groups, self.orders, self.prefetches = [], [], []
        self.fail = False

    def kvpilot_chunk_hashes(self, request_id, token_ids, n):
        return [1000 + token_ids[i * BS] for i in range(n)]

    def kvpilot_group_order(self, lmc):
        self.orders.append(list(lmc))

    def kvpilot_set_group_placement(self, lmc, tiers, penalties):
        self.groups.append((list(lmc), list(penalties)))

    def kvpilot_prefetch(self, request_id, lmc):
        if self.fail:
            raise RuntimeError("lookup channel down")
        self.prefetches.append((request_id, list(lmc)))


class _Pool:
    def __init__(self, queue):
        self.free_block_queue = queue
        self.cached = {}

    def cache(self, block, k):
        block._block_hash = make_block_hash_with_group_id(b"h%d" % k, 0)
        self.cached[b"h%d" % k] = block

    def get_cached_block(self, h, gids):
        b = self.cached.get(h)
        return None if b is None else [b]

    def touch(self, blocks):
        for b in blocks:
            if b.ref_cnt == 0:
                self.free_block_queue.remove(b)
            b.ref_cnt += 1

    def free_blocks(self, blocks):
        for b in blocks:
            b.ref_cnt -= 1
        self.free_block_queue.append_n([b for b in blocks if b.ref_cnt == 0])


def _wait_for(pred):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < 5, "dispatcher did not get there"
        time.sleep(0.005)


@pytest.fixture
def setup(monkeypatch):
    """Six blocks freed by three finished requests, two each, tail first:
    r0 holds h0 h1, r1 h2 h3, r2 h4 h5."""
    monkeypatch.setenv("KVPILOT_PLACEMENT", "cachedattention")
    monkeypatch.setattr(kvpilot_heap, "_CLS", kvpilot_heap.PyIndexedHeap)
    blocks = [KVCacheBlock(i) for i in range(6)]
    q = FreeKVCacheClassQueue(blocks)
    q.popleft_n(6)
    pool = _Pool(q)
    ca = CachedAttentionPlacement(pool, BS, 0)
    conn = _Conn()
    ca.bind(conn)
    ca.set_busy(lambda: True)
    for r in range(3):
        i, j = 2 * r, 2 * r + 1
        pool.cache(blocks[i], i)
        pool.cache(blocks[j], j)
        q.append_n([blocks[j], blocks[i]])
        ca.track(f"r{r}", [[blocks[i], blocks[j]]], _tokens(i, j))
    return SimpleNamespace(q=q, pool=pool, ca=ca, conn=conn, blocks=blocks)


def test_waiting_blocks_go_last_first_arrival_strongest(setup):
    s = setup
    # x waits for r1's prompt, then y for r0's first block.
    s.ca.wait(_req("x", 2, 3))
    s.ca.wait(_req("y", 0))
    # Free order (r0's tail, then r2) for the rest; y's block before x's.
    assert [b.block_id for b in s.q.popleft_n(6)] == [1, 5, 4, 0, 3, 2]


def test_dram_kept_then_prefetched_and_released(setup):
    s = setup
    s.ca.wait(_req("x", 2, 3, 7))
    s.ca.wait(_req("y", 2))
    _wait_for(lambda: len(s.conn.prefetches) == 2)
    # Each waiting request's chunks are kept before its prefetch goes out;
    # a shared chunk by its first waiter.
    assert ([1002, 1003, 1007], [FAR - 1] * 3) in s.conn.groups
    assert ([1002], [FAR - 1]) in s.conn.groups
    assert s.conn.prefetches == [("x", [1002, 1003, 1007]), ("y", [1002])]
    # x runs on its HBM hit and frees it: y still keeps h2 / 1002.
    b2, b3 = s.blocks[2], s.blocks[3]
    s.pool.touch([b2, b3])
    s.q.append_n([b3, b2])
    s.ca.track("x", [[b2, b3]], _tokens(2, 3, 7))
    # The dispatcher sends the penalties track changes.
    _wait_for(lambda: s.conn.groups[-1] == ([1002, 1003, 1007], [FAR - 2, 0.0, 0.0]))
    assert s.conn.orders[-1] == [1002, 1003]
    # b3 goes in free order now (just freed: last of the unkept); b2 is y's.
    assert [b.block_id for b in s.q.popleft_n(6)] == [1, 0, 5, 4, 3, 2]


def test_kept_block_released_when_its_waiter_leaves(setup):
    """A block kept for a request that ran without it (or never ran) goes
    back to its place in free order."""
    s = setup
    s.ca.wait(_req("x", 0, 1))
    s.ca.track("x", [[]], _tokens(0, 1))
    assert [b.block_id for b in s.q.popleft_n(6)] == [1, 0, 3, 2, 5, 4]


def test_idle_arrival_kept_not_prefetched(setup):
    s = setup
    s.ca.set_busy(lambda: False)
    s.ca.wait(_req("x", 4))
    _wait_for(lambda: ([1004], [FAR - 1]) in s.conn.groups)
    assert s.conn.prefetches == []


def test_dispatcher_failure_surfaces(setup):
    s = setup
    s.conn.fail = True
    s.ca.wait(_req("x", 4))
    _wait_for(lambda: s.ca._error is not None)
    with pytest.raises(RuntimeError):
        s.ca.wait(_req("y", 5))


def test_input_thread_arrival_counts_once(setup):
    """The input thread's arrive and the scheduler's wait name one waiter."""
    s = setup
    x = _req("x", 2)
    s.ca.arrive(x)
    s.ca.wait(x)
    s.ca.wait(_req("y", 3))
    _wait_for(lambda: len(s.conn.prefetches) == 2)
    assert ([1002], [FAR - 1]) in s.conn.groups
    assert ([1003], [FAR - 2]) in s.conn.groups
