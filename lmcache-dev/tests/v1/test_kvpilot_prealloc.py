# SPDX-License-Identifier: Apache-2.0
"""KVPilot exclusive Prealloc: DRAM replicas allocated ahead of a lend."""

# Standard
from types import SimpleNamespace
import time

# Third Party
import pytest

# First Party
from lmcache.v1 import kvpilot_exclusive as kx

LAYERS = 3


class FakeBackend:
    """PutStart hands out addresses; a key stays open until PutEnd / revoke."""

    def __init__(self) -> None:
        self.open: dict[str, int] = {}
        self.next = 1000
        self.calls: list[tuple[str, list[str]]] = []
        self.full: set[str] = set()

    def kvpilot_put_start_local(self, keys, sizes):
        self.calls.append(("start", list(keys)))
        out = []
        for k in keys:
            if k in self.open or k in self.full:
                out.append(0)
                continue
            self.next += 1
            self.open[k] = self.next
            out.append(self.next)
        return out

    def kvpilot_put_revoke(self, keys):
        self.calls.append(("revoke", list(keys)))
        for k in keys:
            self.open.pop(k)


def _chunk_names(engine, hashes, chunk):
    keys = [SimpleNamespace(chunk_hash=h) for h in hashes]
    return keys, [[f"{h}@{layer}" for layer in range(LAYERS)] for h in hashes]


@pytest.fixture
def pool(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(kx, "_remote_backend", lambda engine: backend)
    monkeypatch.setattr(kx, "_chunk_names", _chunk_names)
    engine = SimpleNamespace(
        num_layers=LAYERS,
        config=SimpleNamespace(chunk_size=16),
        gpu_connector=SimpleNamespace(value_bytes=lambda n: n * 8),
    )
    return kx.Prealloc(engine), backend


def _settle(p, cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with p._cv:
            if not p._busy and p._want is None and cond():
                return
        time.sleep(0.01)
    raise AssertionError("prealloc did not settle")


def test_allocates_the_list_and_hands_replicas_over(pool):
    p, backend = pool
    p.want([1, 2])
    _settle(p, lambda: len(p._have) == 2)
    assert set(backend.open) == {f"{h}@{layer}" for h in (1, 2) for layer in range(LAYERS)}
    got = p.take([2, 3])
    names = [f"2@{layer}" for layer in range(LAYERS)]
    assert list(got) == [2] and got[2] == (names, [backend.open[k] for k in names])
    # Taken replicas are the caller's to PutEnd: never revoked by the pool.
    p.want([1])
    _settle(p, lambda: len(p._have) == 1)
    assert not any(kind == "revoke" for kind, _ in backend.calls)
    assert p.stats["taken"] == 1 and p.stats["missed"] == 1


def test_allocates_in_batches(pool):
    p, backend = pool
    p.want(list(range(40)))
    _settle(p, lambda: len(p._have) == 40)
    starts = [keys for kind, keys in backend.calls if kind == "start"]
    assert [len(k) // LAYERS for k in starts] == [16, 16, 8]


def test_a_taken_block_is_not_allocated_again(pool, monkeypatch):
    p, backend = pool
    # Passes every 0.1 s without a new list, renewing what is older than 0.2 s.
    monkeypatch.setattr(kx, "PREALLOC_TTL_S", 0.2)
    p.want([0, 1])
    _settle(p, lambda: len(p._have) == 2)
    assert list(p.take([0])) == [0]
    time.sleep(0.6)
    _settle(p, lambda: list(p._have) == [1])
    # Its key is open in the taker's hands: a second PutStart would find it.
    assert sum("0@0" in keys for kind, keys in backend.calls if kind == "start") == 1
    assert p.stats["revoked"] >= 1


def test_revokes_what_left_the_list(pool):
    p, backend = pool
    p.want([1, 2])
    _settle(p, lambda: len(p._have) == 2)
    p.want([2, 4])
    _settle(p, lambda: set(p._have) == {2, 4})
    assert ("revoke", [f"1@{layer}" for layer in range(LAYERS)]) in backend.calls
    assert "1@0" not in backend.open and "4@0" in backend.open


def test_a_block_not_allocated_in_full_gives_its_replicas_back(pool):
    p, backend = pool
    backend.full.add("5@1")
    p.want([5, 6])
    _settle(p, lambda: set(p._have) == {6})
    assert not any(k.startswith("5@") for k in backend.open)
    assert p.stats["incomplete"] == 1


def test_old_replicas_are_renewed(pool, monkeypatch):
    p, backend = pool
    monkeypatch.setattr(kx, "PREALLOC_TTL_S", 0.2)
    p.want([7])
    _settle(p, lambda: 7 in p._have)
    first = backend.open["7@0"]
    time.sleep(0.5)
    p.want([7])
    _settle(p, lambda: 7 in p._have and backend.open.get("7@0", first) != first)
    assert p.stats["revoked"] >= 1
