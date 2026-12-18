# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What the prehashed-save tests share.

The M3 offload scheduler and worker as their own constructors build them,
around the lookup client and the engine a test supplies, and a
``BlockGPUConnector`` whose two device steps run on the host.
"""

import array
import random
import sys
import types
from types import SimpleNamespace

import torch

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.hybrid.m3.connector import (
    M3OffloadConnector,
    M3OffloadScheduler,
)

CHUNK = 8  # tokens of an LMCache chunk
BLOCK = 4  # tokens of a KV block
BLOCK_BYTES = 32  # stored bytes of a KV block
WORLD = 4  # ranks that answer a lookup


def offload_config():
    return SimpleNamespace(
        kv_transfer_config={"kv_role": "offload"},
        kv_cache_block_size=BLOCK,
        decode_context_parallel_size=1,
        tensor_parallel_size=WORLD,
        offload_min_load_tokens=8192,
        kv_progress_doorbell_addr=None,
    )


def m3_scheduler(
    monkeypatch, lmcache_config, make_client, *, metadata=None, hash_seed="0"
):
    """``M3OffloadScheduler`` as its constructor builds it.

    LMCache's ``LookupClientFactory.create_lookup_client`` answers
    ``make_client(config, metadata)``. ``hash_seed`` is the process's
    ``PYTHONHASHSEED``, unset for None.
    """
    if hash_seed is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", hash_seed)
    if metadata is None:
        metadata = SimpleNamespace(engine_id="prehashed-save-test")
    monkeypatch.setattr(
        offcfg, "build_lmcache_config", lambda _kvc=None: lmcache_config
    )
    monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_args: metadata)
    monkeypatch.setattr(offcfg, "lmcache_replica_world_size", lambda _config: WORLD)
    try:
        from lmcache.v1.lookup_client.factory import LookupClientFactory
    except ImportError:
        # No LMCache here: the scheduler imports the factory by this name.
        factory = types.ModuleType("lmcache.v1.lookup_client.factory")
        factory.LookupClientFactory = SimpleNamespace(create_lookup_client=make_client)
        monkeypatch.setitem(sys.modules, factory.__name__, factory)
    else:
        monkeypatch.setattr(
            LookupClientFactory, "create_lookup_client", staticmethod(make_client)
        )
    return M3OffloadScheduler(offload_config())


def m3_worker(engine_around):
    """``M3OffloadConnector`` as its constructor builds it, holding the engine
    and chunk size as ``register_kv_caches`` leaves them.

    ``engine_around(gpu_connector)`` makes the engine around the GPU connector
    that method would hand LMCache: here a :class:`HostBlockConnector` reporting
    its source-safe groups to the worker. The caller closes the worker.
    """
    worker = M3OffloadConnector(offload_config())
    worker.chunk_size = CHUNK
    worker._engine = engine_around(HostBlockConnector(worker._source_group_safe))
    return worker


class Prompt:
    """The fields of a ``Sequence`` the offload scheduler reads.

    Two prompts of one length and ``seed`` hold the same tokens.
    """

    def __init__(self, n_tokens, *, req_id=7, cache_seed=-1, seed=0):
        rng = random.Random(seed)
        self.id = req_id
        self.token_ids = array.array(
            "i", [rng.randrange(200000) for _ in range(n_tokens)]
        )
        self.num_prompt_tokens = n_tokens
        self.num_cached_tokens = 0
        self.block_table = [100 + index for index in range(-(-n_tokens // BLOCK))]
        self.cache_seed = cache_seed


class Fence:
    """Stands in for the ``torch.cuda.Event`` a step's saves wait on."""

    def __init__(self) -> None:
        self.recorded_on = None
        self.host_waits = 0

    def record(self, stream) -> None:
        self.recorded_on = stream

    def synchronize(self) -> None:
        self.host_waits += 1


def block_bytes(block_id: int) -> torch.Tensor:
    """What block ``block_id`` holds until a load writes it."""
    return torch.full((BLOCK_BYTES,), block_id % 251, dtype=torch.uint8)


class HostBlockConnector(BlockGPUConnector):
    """``BlockGPUConnector`` whose two device steps run on the host.

    The wait on the producer is recorded where the production class enqueues it
    on a pack stream, and the staged pipeline copies each chunk straight
    between its MemoryObj and ``blocks`` (block id -> that block's bytes).
    Ranges, the block table, chunk records and source-safe reports are the
    production class's.
    """

    def __init__(self, source_safe_callback=None) -> None:
        self.blocks: dict[int, torch.Tensor] = {}
        # (start, end, block ids) of each chunk a save read / a load wrote.
        self.packed: list[tuple] = []
        self.unpacked: list[tuple] = []
        self.producer_waits: list = []
        codec = SimpleNamespace(device=torch.device("cpu"), bytes_per_block=BLOCK_BYTES)
        super().__init__(
            codec,
            BLOCK,
            chunk_size=CHUNK,
            source_safe_callback=source_safe_callback,
        )

    def block(self, block_id: int) -> torch.Tensor:
        return self.blocks.get(block_id, block_bytes(block_id))

    def _wait_for_save_source(self, state, producer_event) -> None:
        self.producer_waits.append(producer_event)

    def _run_staged_pipeline(
        self,
        state,
        groups,
        stage_a,
        stage_b,
        stage_b_enqueued=None,
        block_id_owner=None,
    ) -> None:
        saving = stage_b_enqueued is not None
        for group in groups:
            for chunk in group.chunks:
                span = (chunk.start, chunk.end, list(chunk.block_ids))
                if saving:
                    chunk.tensor.copy_(
                        torch.cat([self.block(bid) for bid in chunk.block_ids])
                    )
                    self.packed.append(span)
                    continue
                for index, block_id in enumerate(chunk.block_ids):
                    self.blocks[block_id] = chunk.tensor[
                        index * BLOCK_BYTES : (index + 1) * BLOCK_BYTES
                    ].clone()
                self.unpacked.append(span)
            if saving:
                stage_b_enqueued(group, None)
