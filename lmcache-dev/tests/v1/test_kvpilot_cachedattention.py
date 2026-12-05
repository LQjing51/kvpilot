# SPDX-License-Identifier: Apache-2.0
"""KVPilot CachedAttention SsdPrefetcher: a queued request's SSD-only values
read into DRAM, oldest arrival first, until its lookup cancels it."""

# Standard
from types import SimpleNamespace
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1 import kvpilot_cachedattention as kca

LAYERS = 2


class FakeBackend:
    """dram / ssd: (chunk hash, layer) pairs each tier holds; noroom: value
    names PutStart refuses."""

    def __init__(self, dram=(), ssd=(), noroom=()) -> None:
        self.dram, self.ssd, self.noroom = set(dram), set(ssd), set(noroom)
        self.ended: list[str] = []
        self.unpinned: list[str] = []
        self.revoked: list[str] = []

    def batched_local_sources(self, keys):
        ptrs = [7 if (k.h, k.layer) in self.dram else 0 for k in keys]
        ssd = [
            (f"/f{k.h}", 10 * k.layer, 100) if (k.h, k.layer) in self.ssd else ("", 0, 0)
            for k in keys
        ]
        return ptrs, ssd, [k.to_string() for k in keys]

    def batch_unpin_memory_replicas(self, names):
        self.unpinned += names

    def kvpilot_put_start_local(self, names, sizes):
        return [0 if n in self.noroom else 1000 + i for i, n in enumerate(names)]

    def kvpilot_put_end(self, names):
        self.ended += names
        return [0] * len(names)

    def kvpilot_put_revoke(self, names):
        self.revoked += names


class FakeKey:
    def __init__(self, h, layer=None) -> None:
        self.h, self.layer = h, layer

    def split_layers(self, n):
        return [FakeKey(self.h, layer) for layer in range(n)]

    def to_string(self):
        return f"{self.h}@{self.layer}"


class FakeReader:
    """Records the reads; `gate` holds them, `entered` tells one began."""

    def __init__(self, num_threads) -> None:
        self.calls: list = []
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()

    def read(self, paths, file_idx, offsets, dsts, size):
        self.entered.set()
        self.gate.wait()
        self.calls.append([(paths[f], o) for f, o in zip(file_idx, offsets, strict=True)])


def _chunk_names(engine, hashes, chunk):
    keys = [FakeKey(h) for h in hashes]
    return keys, [[k.to_string() for k in key.split_layers(LAYERS)] for key in keys]


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setenv("KVPILOT_CA_PREFETCH_GIB", "1")
    monkeypatch.delenv("KVPILOT_SSD_READ_GIBPS", raising=False)
    monkeypatch.delenv("KVPILOT_CA_PREFETCH_YIELD", raising=False)
    monkeypatch.setattr(kca, "_chunk_names", _chunk_names)
    monkeypatch.setattr(kca, "_remote_backend", lambda engine: engine.backend)
    monkeypatch.setattr(kca, "lmc_ops", SimpleNamespace(SsdPrefetchReader=FakeReader))

    def make(backend):
        """`engine.fg_reading[0]`: whether the foreground SSD load reads."""
        engine = SimpleNamespace(
            num_layers=LAYERS,
            config=SimpleNamespace(chunk_size=16),
            fg_reading=[False],
            backend=backend,
        )
        engine.gpu_connector = SimpleNamespace(
            value_bytes=lambda n: 100, ssd_reading=lambda: engine.fg_reading[0]
        )
        engine.kvpilot_prefetcher = kca.SsdPrefetcher(engine)
        return engine, engine.kvpilot_prefetcher

    return make


def _until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, "prefetch did not get there"
        time.sleep(0.002)


def test_reads_ssd_only_values_up_to_the_miss(make):
    # Chunk 1 in DRAM, 2 on SSD only, 3 layer 0 on SSD and layer 1 in DRAM;
    # 4 misses layer 1, so the hit ends there and 5 is not read.
    b = FakeBackend(
        dram={(1, 0), (1, 1), (3, 1)},
        ssd={(1, 0), (2, 0), (2, 1), (3, 0), (4, 0), (5, 0), (5, 1)},
    )
    e, p = make(b)
    kca.enqueue(e, "a", [1, 2, 3, 4, 5])
    _until(lambda: p.stats["requests"] == 1)
    assert b.ended == ["2@0", "2@1", "3@0"]
    assert p._reader.calls == [[("/f2", 0), ("/f2", 10), ("/f3", 0)]]
    # The query's pins are dropped.
    assert len(b.unpinned) == 5 * LAYERS


def test_no_room_skipped(make):
    b = FakeBackend(ssd={(1, 0), (1, 1)}, noroom={"1@1"})
    _, p = make(b)
    p.enqueue("a", [1])
    _until(lambda: p.stats["requests"] == 1)
    assert b.ended == ["1@0"] and p.stats["no_room"] == 1


def test_cancel_queued_running_and_late(make, monkeypatch):
    monkeypatch.setattr(kca, "BATCH_CHUNKS", 2)
    b = FakeBackend(ssd={(h, layer) for h in range(10) for layer in range(LAYERS)})
    _, p = make(b)
    p._reader.gate.clear()
    p.enqueue("a", [1, 2, 3])  # reading its first batch, held
    assert p._reader.entered.wait(5)
    p.enqueue("b", [4])
    p.cancel("b")  # scheduled before its turn
    p.cancel("c")  # looked up before its prefetch arrived
    p.enqueue("c", [5])
    p.cancel("a")  # its batch in flight finishes, then it stops
    p._reader.gate.set()
    _until(lambda: p.stats["requests"] == 1)
    time.sleep(0.05)
    assert b.ended == ["1@0", "1@1", "2@0", "2@1"]
    assert (p.stats["stopped"], p.stats["late"], p.stats["cancelled_queued"]) == (1, 1, 1)


def test_window_holds_later_requests(make, monkeypatch):
    # Room for 3 chunks (2 layers x 100 B each): a reads 3, b waits until a
    # is looked up.
    monkeypatch.setenv("KVPILOT_CA_PREFETCH_GIB", str(600 / (1 << 30)))
    b = FakeBackend(ssd={(h, layer) for h in range(10) for layer in range(LAYERS)})
    _, p = make(b)
    p.enqueue("a", [1, 2, 3])
    p.enqueue("b", [4, 5])
    _until(lambda: p.stats["requests"] == 1)
    time.sleep(0.05)
    assert [n.split("@")[0] for n in b.ended[::LAYERS]] == ["1", "2", "3"]
    p.cancel("a")
    _until(lambda: p.stats["requests"] == 2)
    assert [n.split("@")[0] for n in b.ended[::LAYERS]] == ["1", "2", "3", "4", "5"]


def test_waits_while_the_foreground_reads_ssd(make):
    b = FakeBackend(ssd={(1, 0), (1, 1)})
    e, p = make(b)
    e.fg_reading[0] = True
    p.enqueue("a", [1])
    time.sleep(0.05)
    assert b.ended == []
    # Its reads done (the prefill still computing): the prefetch goes on.
    e.fg_reading[0] = False
    _until(lambda: p.stats["requests"] == 1)
    assert b.ended == ["1@0", "1@1"]


def test_no_yield_reads_alongside_the_foreground(make, monkeypatch):
    monkeypatch.setenv("KVPILOT_CA_PREFETCH_YIELD", "0")
    b = FakeBackend(ssd={(1, 0), (1, 1)})
    e, p = make(b)
    e.fg_reading[0] = True
    p.enqueue("a", [1])
    _until(lambda: p.stats["requests"] == 1)
    assert b.ended == ["1@0", "1@1"]


def test_yield_switch_checked(make, monkeypatch):
    monkeypatch.setenv("KVPILOT_CA_PREFETCH_YIELD", "yes")
    with pytest.raises(ValueError):
        make(FakeBackend())


def test_failure_revokes_and_surfaces(make):
    b = FakeBackend(ssd={(1, 0), (1, 1)})
    _, p = make(b)

    def fail(*args):
        raise RuntimeError("read failed")

    p._reader.read = fail
    p.enqueue("a", [1])
    _until(lambda: p.error is not None)
    assert b.revoked == ["1@0", "1@1"]
    with pytest.raises(RuntimeError):
        p.check()


def test_read_cap_refused(make, monkeypatch):
    monkeypatch.setenv("KVPILOT_SSD_READ_GIBPS", "1.6")
    with pytest.raises(ValueError):
        make(FakeBackend())
