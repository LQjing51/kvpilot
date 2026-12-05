# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Optional, Union
import json
import threading

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1 import kvpilot_cache_use, kvpilot_cachedattention, kvpilot_placement
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.rpc.transport import (
    RpcClientTransport,
    RpcServerTransport,
)

logger = init_logger(__name__)


class LMCacheLookupClient(LookupClientInterface):
    """
    Lookup client that communicates with a lookup server
    via an injected RpcClientTransport.

    The client is decoupled from the underlying communication
    mechanism. The transport layer handles connection management,
    retries, and error recovery.

    Related extra_config:
    - lookup_server_worker_ids:
        is a config to control create lookup server on some
        workers.
        if mla is not enabled, default is [];
        if mla is enabled, default is [0];
        - if lookup_server_worker_ids is [], start lookup
          server on all workers
        - if lookup_server_worker_ids is [0], start lookup
          server on worker0
        - if lookup_server_worker_ids is [0, 3, 6], start
          lookup server on worker0, worker3 and worker6
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheMetadata,
        transport: RpcClientTransport,
    ):
        self.config = config
        self.transport = transport
        # KVPilot CachedAttention sends groups and prefetches from a thread of
        # its own (vllm kvpilot_cachedattention); the sockets are not
        # thread-safe.
        self._send_lock = threading.Lock()

        # NOTE: map from lookup_id (i.e., req_id) to
        # req's status.
        # int indicates number of hit tokens.
        # The assumption here is that once a request is
        # looked up, the following lookups of the same
        # request must have the same result.
        self.reqs_status: dict[str, int] = {}
        # KVPilot: lookup_id -> (DRAM chunks, SSD chunks) of the hit, for
        # kvpilot_strata's load estimate (chunks with some value on SSD cost
        # SSD bandwidth; the rest come from DRAM).
        self.kvp_tiers: dict[str, tuple[int, int]] = {}
        # KVPilot: chunk hashes/lengths of each looked-up request, kept until
        # the scheduler names its freed blocks by them (every strategy: the
        # release order the Mooncake master evicts by needs them too).
        self._kvp_chunks: dict[str, tuple[list, list]] = {}

        # First Party
        from lmcache.v1.token_database import (
            ChunkedTokenDatabase,
            SegmentTokenDatabase,
            TokenDatabase,
        )

        self.enable_blending = config.enable_blending
        self.token_database: TokenDatabase
        if self.enable_blending:
            self.token_database = SegmentTokenDatabase(config, metadata)
        else:
            self.token_database = ChunkedTokenDatabase(config, metadata)

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        """
        "-1 means not found;
        None means ongoing; (not supported in sync client)
        int >= 0 means number of hit tokens
        """
        return self.reqs_status.get(lookup_id, -1)

    def lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
    ) -> Optional[int]:
        request_configs_str = ""
        if request_configs is not None and len(request_configs) != 0:
            request_configs_str = json.dumps(request_configs)

        # NOTE(Jiayi): We cannot only send hashes when
        # blending enabled because the blender need the
        # input embedding.
        if not self.enable_blending:
            hashes = []
            offsets = []

            for (
                start,
                end,
                key,
            ) in self.token_database.process_tokens(token_ids, make_key=False):
                hashes.append(key)
                offsets.append(end - start)

            # if the token database returns no hashes,
            # return 0
            if not hashes:
                return 0

            self._kvp_chunks[lookup_id] = (hashes, offsets)

            msg_buf = [
                hashes,
                offsets,
                lookup_id,
                request_configs_str,
            ]
        else:
            # Convert token_ids to a plain list for msgpack serialization
            # (vLLM 0.18+ may pass ConstantList which msgspec can't encode)
            if isinstance(token_ids, torch.Tensor):
                serializable_ids = token_ids.tolist()
            elif not isinstance(token_ids, list):
                serializable_ids = list(token_ids)
            else:
                serializable_ids = token_ids
            msg_buf = [
                serializable_ids,
                lookup_id,
                request_configs_str,
            ]

        with self._send_lock:
            responses = self.transport.send_and_recv_all(msg_buf)

        # Transport returns empty list on failure
        if not responses:
            return 0

        # KVPilot: 12 bytes, the hit and the prelookup plan's DRAM / SSD chunks
        # (kvpilot_strata weighs a waiting request's load by where it sits).
        results = [int.from_bytes(resp[:4], "big") for resp in responses]
        tiers = [(int.from_bytes(r[4:8], "big"), int.from_bytes(r[8:12], "big"))
                 for r in responses if len(r) >= 12]

        assert len(results) == self.transport.world_size
        if len(set(results)) > 1:
            logger.warning(
                "Lookup results (number of hit tokens) "
                "differ across (TP and PP) ranks: %s.",
                results,
            )
        # NOTE: it is possible that the number of hit
        # tokens is different across (TP and PP) ranks,
        # so we can use the minimum value.
        num_hit_toks = min(results)
        self.reqs_status[lookup_id] = num_hit_toks
        if tiers:
            # The slowest rank decides the load: most SSD chunks.
            self.kvp_tiers[lookup_id] = max(tiers, key=lambda t: t[1])

        return num_hit_toks

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.reqs_status.pop(lookup_id, None)
        self.kvp_tiers.pop(lookup_id, None)

    def kvpilot_set_group_placement(
        self, chunk_hashes: list[int], tiers: list[Optional[str]], penalties: list[float]
    ) -> int:
        """Set chunk groups' tier and penalty on the Mooncake master, through
        rank 0's lookup server (see kvpilot_placement).

        Args:
            chunk_hashes: One per chunk.
            tiers: Tier per chunk (None = no session needs it).
            penalties: Penalty (ms) per chunk.

        Returns:
            Number of chunk groups the master updated.
        """
        with self._send_lock:
            responses = self.transport.send_and_recv_all(
                [chunk_hashes, tiers, penalties, "", kvpilot_placement.HINT_MARKER]
            )
        return max(int.from_bytes(r, "big") for r in responses)

    def kvpilot_prefetch(self, lookup_id: str, chunk_hashes: list[int]) -> None:
        """KVPilot CachedAttention: every rank's lookup server queues an SSD
        -> DRAM prefetch of these chunks for the queued request `lookup_id`
        (kvpilot_cachedattention); its lookup cancels what is left.

        Args:
            lookup_id: The queued request's id.
            chunk_hashes: LMCache chunk hashes of its full prompt chunks.

        Raises:
            RuntimeError: A rank did not answer.
        """
        with self._send_lock:
            responses = self.transport.send_and_recv_all(
                [chunk_hashes, lookup_id, kvpilot_placement.PREFETCH_MARKER]
            )
        if len(responses) != self.transport.world_size:
            raise RuntimeError(
                f"KVPilot prefetch {lookup_id}: {len(responses)} ranks answered"
            )

    def kvpilot_dram_resident(self, chunk_hashes: list[int]) -> list[bool]:
        """Which chunks have a memory replica in Mooncake, asked of rank 0's
        lookup server (kvpilot_placement.dram_resident).

        Args:
            chunk_hashes: LMCache chunk hashes.

        Returns:
            One flag per chunk.
        """
        if not chunk_hashes:
            return []
        with self._send_lock:
            responses = self.transport.send_and_recv_all(
                [chunk_hashes, "", kvpilot_placement.SNAPSHOT_MARKER]
            )
        (flags,) = [r for r in responses if len(r) == len(chunk_hashes)]
        return [bool(f) for f in flags]

    def kvpilot_chunk_hashes(
        self, lookup_id: str, token_ids: list[int], n: int
    ) -> Optional[list[int]]:
        """Chunk hashes of the first `n` full chunks of a looked-up request.

        Takes the hashes this request's lookup computed (and forgets them);
        recomputes them from `token_ids` if that lookup is gone.

        Args:
            lookup_id: The request id the lookup ran under.
            token_ids: The tokens that lookup was given.
            n: Number of full chunks wanted.

        Returns:
            The hashes, or None if there are fewer than `n` full chunks.
        """
        entry = self._kvp_chunks.pop(lookup_id, None)
        if entry is None:
            hashes, offsets = [], []
            for start, end, h in self.token_database.process_tokens(
                token_ids, make_key=False
            ):
                hashes.append(h)
                offsets.append(end - start)
        else:
            hashes, offsets = entry
        chunk = self.config.chunk_size
        full = []
        for h, length in zip(hashes, offsets, strict=False):
            if length != chunk:
                break
            full.append(int(h))
        return full[:n] if len(full) >= n else None

    def supports_producer_reuse(self) -> bool:
        """Return True as LMCacheLookupClient supports
        producer kvcache reuse"""
        return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        self.transport.close()


class LMCacheLookupServer:
    """Lookup server that handles lookup requests using
    LMCacheEngine, with an injected RpcServerTransport."""

    def __init__(
        self,
        lmcache_engine: LMCacheEngine,
        metadata: LMCacheMetadata,
        transport: RpcServerTransport,
    ):
        self.transport = transport
        self.lmcache_engine = lmcache_engine
        self.running = True
        self.enable_blending = lmcache_engine.config.enable_blending

        def process_request():
            while self.running:
                try:
                    result = self.transport.recv_request()
                    if result is None:
                        continue

                    identity, data_frames = result

                    # Validate frame structure
                    if len(data_frames) < 3:
                        logger.warning("Malformed request received: not enough frames.")
                        continue

                    # Validate and decode lookup_id
                    lookup_id_bytes = data_frames[-2]
                    request_configs_bytes = data_frames[-1]

                    if not isinstance(lookup_id_bytes, (bytes, str)):
                        logger.warning(
                            "Malformed request received: lookup_id is not bytes or str."
                        )
                        continue

                    if not isinstance(request_configs_bytes, (bytes, str)):
                        logger.warning(
                            "Malformed request received: "
                            "request_configs is not bytes or str."
                        )
                        continue

                    # Decode to strings
                    if isinstance(lookup_id_bytes, bytes):
                        lookup_id = lookup_id_bytes.decode("utf-8")
                    else:
                        lookup_id = lookup_id_bytes

                    if isinstance(request_configs_bytes, bytes):
                        request_configs_str = request_configs_bytes.decode("utf-8")
                    else:
                        request_configs_str = request_configs_bytes

                    if request_configs_str == kvpilot_placement.HINT_MARKER:
                        updated = kvpilot_placement.apply_hint(
                            self.lmcache_engine,
                            data_frames[0],
                            data_frames[1],
                            data_frames[2],
                        )
                        self.transport.send_response(
                            identity, int(updated).to_bytes(4, "big")
                        )
                        continue
                    if request_configs_str == kvpilot_placement.PREFETCH_MARKER:
                        kvpilot_cachedattention.enqueue(
                            self.lmcache_engine, lookup_id, data_frames[0]
                        )
                        self.transport.send_response(identity, (1).to_bytes(4, "big"))
                        continue
                    if request_configs_str == kvpilot_placement.SNAPSHOT_MARKER:
                        self.transport.send_response(
                            identity,
                            kvpilot_placement.dram_resident(
                                self.lmcache_engine, data_frames[0]
                            ),
                        )
                        continue

                    request_configs = (
                        json.loads(request_configs_str) if request_configs_str else None
                    )

                    if not self.enable_blending:
                        hashes = data_frames[0]
                        offsets = data_frames[1]
                        lookup_result = self.lmcache_engine.lookup(
                            hashes=hashes,
                            offsets=offsets,
                            lookup_id=lookup_id,
                            pin=True,
                            request_configs=request_configs,
                        )
                        lookup_result = kvpilot_cache_use.limit_hit(
                            self.lmcache_engine,
                            hashes,
                            offsets,
                            lookup_result,
                            request_configs,
                            lookup_id,
                        )
                    else:
                        tokens = data_frames[0]
                        lookup_result = self.lmcache_engine.lookup(
                            tokens=tokens,
                            lookup_id=lookup_id,
                            pin=True,
                            request_configs=request_configs,
                        )
                    # KVPilot: the hit, then where the prelookup plan found it.
                    plan = self.lmcache_engine.lookup_views.get(lookup_id)
                    dram = plan.num_dram_chunks if plan is not None else 0
                    ssd = plan.num_ssd_chunks if plan is not None else 0
                    response = (lookup_result.to_bytes(4, "big")
                                + dram.to_bytes(4, "big") + ssd.to_bytes(4, "big"))
                    self.transport.send_response(identity, response)
                except json.JSONDecodeError as e:
                    logger.error(f"Error decoding JSON in lookup request: {e}")
                except UnicodeDecodeError as e:
                    logger.error(f"Error decoding UTF-8 in lookup request: {e}")
                except Exception as e:
                    logger.error(f"Error processing lookup request: {e}")

        logger.info("lmcache lookup server started")
        self.thread = threading.Thread(
            target=process_request,
            daemon=True,
            name="lookup-server-thread",
        )
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        # Stop the processing thread first
        self.running = False

        # Wait for thread to finish with timeout
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                logger.warning("Lookup server thread did not terminate gracefully")

        # Close transport after thread is stopped
        self.transport.close()
