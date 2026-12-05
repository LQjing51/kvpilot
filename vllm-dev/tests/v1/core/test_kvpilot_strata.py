# SPDX-License-Identifier: Apache-2.0
"""KVPilot Strata baseline: Algorithm 1's order of the waiting queue, LRU
release order for prefetched chunks, no CachedAttention keys."""

import time
from collections import deque
from types import SimpleNamespace

import pytest

from vllm.v1.core import kvpilot_heap
from vllm.v1.core.kv_cache_utils import FreeKVCacheClassQueue, KVCacheBlock
from vllm.v1.core.kvpilot_strata import StrataPlacement

from .test_kvpilot_cachedattention import BS, _Conn, _Pool, _tokens


def _req(rid, ks, computed=0):
    return SimpleNamespace(
        request_id=rid, prompt_token_ids=_tokens(*ks), num_tokens=BS * len(ks),
        num_computed_tokens=computed, block_hashes=[b"h%d" % k for k in ks],
    )


def _wait_for(pred):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < 5, "dispatcher did not get there"
        time.sleep(0.005)


@pytest.fixture
def setup(monkeypatch):
    """Released before: a's 1-4 and b's 11-14 (below HBM, not in it)."""
    monkeypatch.setattr(kvpilot_heap, "_CLS", kvpilot_heap.PyIndexedHeap)
    blocks = [KVCacheBlock(i) for i in range(8)]
    q = FreeKVCacheClassQueue(blocks)
    pool = _Pool(q)
    st = StrataPlacement(pool, BS, 0, None, 2.0)
    conn = _Conn()
    st.bind(conn)
    st.set_busy(lambda: True)
    for k in (1, 2, 3, 4, 11, 12, 13, 14):
        st._stored.add(b"h%d" % k)
    return SimpleNamespace(st=st, conn=conn, pool=pool, blocks=blocks)


def _order(st, reqs, budget, seqs=8, running=0):
    waiting = deque(reqs)
    st.reorder(waiting, budget, seqs, running)
    return [r.request_id for r in waiting]


def test_loading_bound_request_deferred_when_batch_fills(setup):
    # a (head): load 64, compute 16; b: the same; c: compute 48, no load.
    a, b, c = _req("a", [1, 2, 3, 4, 5]), _req("b", [11, 12, 13, 14, 15]), _req("c", [21, 22, 23])
    # b would make 128 > 2 * 32: deferred; a and c fill the 64 tokens.
    assert _order(setup.st, [a, b, c], 64) == ["a", "c", "b"]
    assert setup.st.stats["deferred"] == 1 and setup.st.stats["refilled"] == 0


def test_deferred_refill_a_batch_the_queue_left_short(setup):
    a, b, c = _req("a", [1, 2, 3, 4, 5]), _req("b", [11, 12, 13, 14, 15]), _req("c", [21, 22, 23])
    assert _order(setup.st, [a, b, c], 1000) == ["a", "c", "b"]
    assert setup.st.stats["refilled"] == 1


def test_head_always_in_and_hbm_hits_load_nothing(setup):
    s = setup
    # b's prefix in HBM: nothing to load, so it is not deferred.
    for i, k in enumerate((11, 12, 13, 14)):
        s.pool.cache(s.blocks[i], k)
    a, b = _req("a", [1, 2, 3, 4, 5]), _req("b", [11, 12, 13, 14, 15])
    assert _order(s.st, [a, b], 32) == ["a", "b"]
    assert s.st.stats["deferred"] == 0


def test_running_compute_balances_the_load(setup):
    a, b = _req("a", [1, 2, 3, 4, 5]), _req("b", [11, 12, 13, 14, 15])
    # 100 tokens of running chunks: 128 <= 2 * (100 + 32).
    assert _order(setup.st, [a, b], 1000, running=100) == ["a", "b"]
    assert setup.st.stats["deferred"] == 0


def test_infinite_r_keeps_fcfs(setup):
    setup.st.r = float("inf")
    a, b, c = _req("a", [1, 2, 3, 4, 5]), _req("b", [11, 12, 13, 14, 15]), _req("c", [21, 22, 23])
    assert _order(setup.st, [a, b, c], 64) == ["a", "b", "c"]


def test_prefetch_renews_release_order_no_penalty(setup):
    s = setup
    s.st.wait(_req("x", [1, 2, 3]))
    _wait_for(lambda: len(s.conn.prefetches) == 1)
    assert s.conn.prefetches == [("x", [1001, 1002, 1003])]
    s.st.flush()
    assert s.conn.orders == [[1001, 1002, 1003]]
    assert s.conn.groups == []


def test_idle_arrival_neither_prefetched_nor_renewed(setup):
    s = setup
    s.st.set_busy(lambda: False)
    s.st.wait(_req("x", [1, 2]))
    _wait_for(lambda: s.st.stats["idle"] == 1)
    s.st.flush()
    assert s.conn.prefetches == [] and s.conn.orders == []


def test_track_stores_released_blocks(setup):
    s = setup
    b = s.blocks[0]
    s.pool.cache(b, 31)
    s.st.wait(_req("y", [31]))
    s.st.track("y", [[b]], _tokens(31))
    assert b"h31" in s.st._stored
    assert s.conn.orders[-1] == [1031]
    assert "y" not in s.st._waiting
