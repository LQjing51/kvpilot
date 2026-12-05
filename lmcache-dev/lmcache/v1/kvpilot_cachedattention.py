# SPDX-License-Identifier: Apache-2.0
"""KVPilot CachedAttention baseline, worker side: scheduler-aware fetching.

CachedAttention (USENIX ATC '24, §3.3.1) watches the inference job queue and
reads what a queued request will load from disk into host memory before the
request runs, so its load comes from DRAM. The scheduler
(vllm/v1/core/kvpilot_cachedattention.py) sends every rank's lookup server the
full prompt chunks of each request that arrives while a prefill runs
(kvpilot_placement.PREFETCH_MARKER); the request's own lookup, when it is
scheduled, cancels whatever is left.

Per TP rank, one thread takes the requests in arrival order. For one:
    1. One master query (the lookup's) tells, per value (one layer of one
       chunk), whether DRAM holds it and where on this host's SSD it is. The
       values only SSD holds, up to the first chunk neither holds (the hit
       ends there), are to read.
    2. BATCH_CHUNKS chunks at a time: PutStart gives each value a memory
       replica in this rank's segment beside its disk replica (Mooncake adds
       a memory replica to a disk-only object; 0 = in memory already or no
       room, skipped), the C++ SsdPrefetchReader reads the values into them
       with O_DIRECT (READ_THREADS, as the foreground loader), and PutEnd
       completes them on a thread of its own while the next batch reads. The
       scheduler set the chunks' penalty before sending, so the master does
       not evict them until the request runs.
    3. Before each batch: while the forward's SSD load still has reads to
       issue or in flight, wait (the foreground read goes first; not for the
       rest of its prefill, when the disks are free:
       `SsdLayerwiseLoader.reading`; off with KVPILOT_CA_PREFETCH_YIELD=0,
       the two then share the disks); stop if
       the request was cancelled; wait while the requests not yet scheduled
       hold more than the window (KVPILOT_CA_PREFETCH_GIB per rank, the
       paper's host memory for prefetching) in what was read for them.

The DRAM <-> SSD eviction is the master's: the waiting requests' chunks go
last (their penalty), the request to run last first.
"""

# Standard
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional
import os
import threading
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1 import kvpilot_placement
from lmcache.v1.kvpilot_exclusive import _chunk_names, _remote_backend
import lmcache.c_ops as lmc_ops

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.cache_engine import LMCacheEngine

logger = init_logger(__name__)

# Chunks per PutStart / read / PutEnd: a foreground SSD load waits for one
# batch at most (4 x 48 values of 512 KiB per rank for Qwen3-30B-A3B at TP 2,
# ~16 ms with the other rank reading too). 2 chunks and 16 threads read
# ~3 GiB/s per rank, about half the disks' rate (2026-12-03, SWE Qwen3-30B RPM
# 300): the prefetch fell behind and read 43% of what it aimed at.
BATCH_CHUNKS = 4
# I/O threads of a rank's reader, as the foreground SsdLayerwiseLoader.
READ_THREADS = 64
# How often a batch looks again whether the foreground SSD reads are done.
# The first version waited while the flag a load raised was up, until the
# forward took its last layer: in 2026-12-03's SWE Qwen3-30B RPM 300 run the
# flag was up 128 s, the loads read SSD 84 s of it.
FG_POLL_S = 0.001


def enabled() -> bool:
    """Whether queued requests are prefetched: CachedAttention, or the Strata
    baseline (KVPILOT_STRATA=1, storage prefetch on LRU placement)."""
    return (kvpilot_placement.strategy() == kvpilot_placement.CACHEDATTENTION
            or strata())


def strata() -> bool:
    """Whether the Strata baseline runs (vllm kvpilot_strata)."""
    return os.environ.get("KVPILOT_STRATA", "") == "1"


def enqueue(engine: "LMCacheEngine", req_id: str, chunk_hashes: list) -> None:
    """The lookup server's side of a prefetch: queue it on this rank.

    Args:
        engine: This rank's engine.
        req_id: The queued request.
        chunk_hashes: LMCache chunk hashes of its full prompt chunks.

    Raises:
        RuntimeError: The strategy is not CachedAttention.
    """
    if engine.kvpilot_prefetcher is None:
        raise RuntimeError(
            f"KVPilot prefetch {req_id}: the strategy is not CachedAttention"
        )
    engine.kvpilot_prefetcher.enqueue(req_id, [int(h) for h in chunk_hashes])


class SsdPrefetcher:
    """One TP rank's SSD -> DRAM prefetch for the queued requests."""

    def __init__(self, engine: "LMCacheEngine") -> None:
        """Reads KVPILOT_CA_PREFETCH_GIB and KVPILOT_CA_PREFETCH_YIELD.

        Raises:
            ValueError: KVPILOT_SSD_READ_GIBPS is set (the foreground loader's
                cap; these reads would not keep to it), or
                KVPILOT_CA_PREFETCH_YIELD is not 0 / 1.
        """
        if os.environ.get("KVPILOT_SSD_READ_GIBPS"):
            raise ValueError(
                "KVPilot CachedAttention: prefetch reads ignore KVPILOT_SSD_READ_GIBPS"
            )
        yield_to_fg = os.environ.get("KVPILOT_CA_PREFETCH_YIELD", "") or "1"
        if yield_to_fg not in ("0", "1"):
            raise ValueError(f"KVPILOT_CA_PREFETCH_YIELD={yield_to_fg!r}: use 0 or 1")
        self._yield = yield_to_fg == "1"
        self._engine = engine
        gib = float(os.environ["KVPILOT_CA_PREFETCH_GIB"])
        self._window_bytes = int(gib * (1 << 30))
        self._reader = lmc_ops.SsdPrefetchReader(READ_THREADS)
        # PutEnd of a read batch, in order, while the next one reads.
        self._finisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvpilot-ca-end")
        self._cv = threading.Condition()
        # Requests to prefetch, in arrival order, and their chunks.
        self._queue: deque[str] = deque()
        self._hashes: dict[str, list[int]] = {}
        # Requests queued or being prefetched -> chunks read for them so far.
        self._live: dict[str, int] = {}
        # Looked up before their prefetch arrived: dropped when it does.
        self._cancelled: set[str] = set()
        self.error: Optional[BaseException] = None
        self.stats: Counter = Counter()
        self._thread = threading.Thread(
            target=self._run, name="kvpilot-ca-prefetch", daemon=True
        )
        self._thread.start()

    def enqueue(self, req_id: str, hashes: list[int]) -> None:
        """Queue a request's chunks (lookup-server thread).

        Args:
            req_id: The queued request.
            hashes: LMCache chunk hashes of its full prompt chunks.
        """
        with self._cv:
            if req_id in self._cancelled:
                self._cancelled.discard(req_id)
                self.stats["late"] += 1
                return
            self._queue.append(req_id)
            self._hashes[req_id] = hashes
            self._live[req_id] = 0
            self._cv.notify_all()

    def cancel(self, req_id: str) -> None:
        """The request is being scheduled (its lookup, lookup-server thread):
        nothing more is read for it, and what was read leaves the window.

        Args:
            req_id: The request.
        """
        with self._cv:
            if self._live.pop(req_id, None) is None:
                self._cancelled.add(req_id)
                return
            if self._hashes.pop(req_id, None) is not None:
                self._queue.remove(req_id)
                self.stats["cancelled_queued"] += 1
            self._cv.notify_all()

    def check(self) -> None:
        """Raise the prefetch thread's failure (forward thread).

        Raises:
            RuntimeError: The prefetch thread failed.
        """
        if self.error is not None:
            raise RuntimeError("KVPilot CachedAttention: prefetch failed") from self.error

    def _run(self) -> None:
        try:
            while True:
                with self._cv:
                    while not self._queue:
                        self._cv.wait()
                    req_id = self._queue.popleft()
                    hashes = self._hashes.pop(req_id)
                self._prefetch(req_id, hashes)
        except BaseException as e:
            logger.exception("KVPilot CachedAttention: prefetch thread failed")
            self.error = e

    def _prefetch(self, req_id: str, hashes: list[int]) -> None:
        engine = self._engine
        layers, chunk = engine.num_layers, engine.config.chunk_size
        nbytes = engine.gpu_connector.value_bytes(chunk)
        window = self._window_bytes // (nbytes * layers)
        backend = _remote_backend(engine)
        t0 = time.perf_counter()
        keys, _ = _chunk_names(engine, hashes, chunk)
        sources = backend.batched_local_sources(
            [k for key in keys for k in key.split_layers(layers)]
        )
        if sources is None:
            raise RuntimeError("KVPilot CachedAttention: no batched_local_sources")
        ptrs, ssd, names = sources
        # The query pins the memory replicas it finds; nothing reads them here.
        backend.batch_unpin_memory_replicas(names)
        query_s = time.perf_counter() - t0

        # Per chunk, the (name, file, offset) of its values only SSD holds.
        todo: list[list[tuple[str, str, int]]] = []
        in_dram = 0
        for c in range(len(keys)):
            vals = []
            for i in range(c * layers, (c + 1) * layers):
                if ptrs[i]:
                    continue
                path, offset, size = ssd[i]
                if not path or size < nbytes:
                    break
                vals.append((names[i], path, offset))
            else:
                if vals:
                    todo.append(vals)
                else:
                    in_dram += 1
                continue
            break

        read = no_room = 0
        fg_s = put_s = read_s = 0.0
        stopped = False
        ends: list[Future] = []
        for start in range(0, len(todo), BATCH_CHUNKS):
            part = todo[start : start + BATCH_CHUNKS]
            t_fg = time.perf_counter()
            while self._yield and engine.gpu_connector.ssd_reading():
                time.sleep(FG_POLL_S)
            fg_s += time.perf_counter() - t_fg
            with self._cv:
                while (
                    req_id in self._live
                    and sum(self._live.values()) + len(part) > window
                ):
                    self._cv.wait()
                if req_id not in self._live:
                    stopped = True
                    break
            vals = [v for row in part for v in row]
            t_put = time.perf_counter()
            addrs = backend.kvpilot_put_start_local(
                [n for n, _, _ in vals], [nbytes] * len(vals)
            )
            if len(addrs) != len(vals):
                raise RuntimeError(f"KVPilot prefetch {req_id}: PutStart failed")
            t_read = time.perf_counter()
            put_s += t_read - t_put
            got = [(v, a) for v, a in zip(vals, addrs, strict=True) if a]
            no_room += len(vals) - len(got)
            if got:
                paths = sorted({p for (_, p, _), _ in got})
                at = {p: j for j, p in enumerate(paths)}
                started = [n for (n, _, _), _ in got]
                try:
                    self._reader.read(
                        paths,
                        [at[p] for (_, p, _), _ in got],
                        [o for (_, _, o), _ in got],
                        [a for _, a in got],
                        nbytes,
                    )
                except BaseException:
                    backend.kvpilot_put_revoke(started)
                    raise
                read_s += time.perf_counter() - t_read
                ends.append(self._finisher.submit(backend.kvpilot_put_end, started))
                read += len(got)
            with self._cv:
                if req_id in self._live:
                    self._live[req_id] += len(part)
        for f in ends:
            self.stats["put_end_failed"] += sum(1 for x in (f.result() or []) if x != 0)
        self.stats["requests"] += 1
        self.stats["values_read"] += read
        self.stats["no_room"] += no_room
        self.stats["stopped"] += stopped
        logger.info(
            "KVPilot CA prefetch req=%s chunks=%d in_dram=%d ssd_chunks=%d read=%d "
            "no_room=%d stopped=%d fg_wait_ms=%.1f query_ms=%.1f put_start_ms=%.1f "
            "read_ms=%.1f ms=%.1f stats=%s",
            req_id, len(keys), in_dram, len(todo), read, no_room, stopped,
            fg_s * 1e3, query_s * 1e3, put_s * 1e3, read_s * 1e3,
            (time.perf_counter() - t0) * 1e3, dict(self.stats),
        )
