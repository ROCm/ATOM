# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""PAGE-only multi-region LMCache offload for MiniMax-M3 (NSA sparse attention).

MiniMax-M3 is a pure-attention model: dense full attention on layers 0-2 and
NSA "lightning-indexer" sparse attention on layers 3-59. It has no recurrent /
SSM / linear-attention layers, hence no per-request state and no SLOT sidecar
(``transfer_tensors.slot_regions`` is always empty).

Why a dedicated variant instead of ``dense``:

* The dense connector builds its byte codec from the per-layer ``KVCacheTensor``
  objects in ``kv_caches`` (K / V / scales). For M3 the NSA per-sparse-layer
  ``index_cache`` is delivered ONLY through ``transfer_tensors.block_regions``;
  it is not an attribute of any ``KVCacheTensor``. Routing M3 through ``dense``
  would silently offload K / V but drop the index cache, corrupting restored
  prefixes on load.

Why not ``hybrid`` (dsv4):

* The dsv4 connector requires ``kv_caches`` to be empty and drives a compressed
  PAGE + stateful SLOT geometry via ``build_dsv4_profile``. M3 delivers a
  non-empty ``kv_caches`` and has no SLOT state, so dsv4 rejects it.

This variant reuses the model-agnostic dense scheduler / worker lifecycle and
differs from it in two things.

* The byte codec: it builds a ``DSV4PageSlotCodec`` from
  ``transfer_tensors.block_regions`` (the complete, ordered K / V / scale /
  index region list) with ``slot_regions=()`` / ``num_slots=0`` -- i.e. pure
  PAGE. The DSV4 codec's PAGE path is byte-exact and exposes the same
  ``BlockByteCodec`` contract (``bytes_per_block``,
  ``has_fused_chunk_major_staging``, ``gpu_to_chunk_major_device_buffer``,
  ``chunk_major_device_buffer_to_gpu``) that :class:`BlockGPUConnector`
  requires. The model NEVER changes -- the model runner already emits complete
  transfer_tensors; this is a serving-layer wiring only.
* What a lookup and a save ship (``offload/prehashed.py``): the scheduler
  hashes each prompt's LMCache chunks once, sends the tier lookup as those
  hashes and each save as the hashes of the chunks it adds, and the worker
  stores them through LMCache's hash-keyed ``store``. Keys, chunk bounds, the
  media salt, the producer fence, completion reports and loads are the dense
  layout's. Where that module finds prehashing unavailable (its
  ``_prehash_token_database``), lookups and saves are the dense layout's too.
"""

from __future__ import annotations

import logging

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload._offload_common import (
    build_offload_engine,
    pp_aware_rank_and_world,
)
from atom.kv_transfer.offload.dense.connector import (
    DenseOffloadConnector,
    DenseOffloadScheduler,
)
from atom.kv_transfer.offload.page_codec import pure_page_codec
from atom.kv_transfer.offload.prehashed import (
    PrehashedSaveSchedulerMixin,
    PrehashedSaveWorkerMixin,
)

logger = logging.getLogger("atom")


class M3OffloadConnector(PrehashedSaveWorkerMixin, DenseOffloadConnector):
    """PAGE-only, multi-region offload worker for MiniMax-M3.

    Identical lifecycle to :class:`DenseOffloadConnector`; only
    ``register_kv_caches`` differs -- it sources the byte codec from
    ``transfer_tensors.block_regions`` (which include the NSA index cache)
    instead of the per-layer ``KVCacheTensor`` K / V. A save the scheduler
    shipped as chunk hashes goes to LMCache's hash-keyed ``store``
    (:class:`PrehashedSaveWorkerMixin`); every other save takes the token path.
    """

    def register_kv_caches(
        self, kv_caches: dict, transfer_tensors=None, num_blocks: int | None = None
    ) -> None:
        from aiter.dist.parallel_state import get_tp_group

        tp = get_tp_group()
        rank, world = pp_aware_rank_and_world(self._config, tp)
        self._rank = rank

        # Ordered PAGE regions, not kv_caches: the NSA index cache is only there.
        self._codec = pure_page_codec(transfer_tensors, num_blocks)

        self._engine, cfg, meta = build_offload_engine(
            self._config,
            engine_id=f"{offcfg.lmcache_engine_id(self._config)}-{rank}",
            block_size=self.virtual_block_size,
            bytes_per_block=self._codec.bytes_per_block,
            gpu_connector_factory=lambda cfg, meta: BlockGPUConnector(
                self._codec,
                self.block_size,
                chunk_size=int(cfg.chunk_size),
                virtual_block_size=self.virtual_block_size,
                source_safe_callback=(
                    self._source_group_safe
                    if getattr(self, "_early_release", False)
                    else None
                ),
            ),
            world=world,
            rank=rank,
        )
        self.chunk_size = int(cfg.chunk_size)

        try:
            from lmcache.v1.lookup_client.factory import LookupClientFactory

            self._lookup_server = LookupClientFactory.create_lookup_server(
                self._engine, meta
            )
        except Exception as e:  # noqa: BLE001  # optional save-only dependency
            logger.warning("LMCache offload: lookup server not started: %s", e)

        gpu_connector = self._engine.gpu_connector
        logger.info(
            "LMCache M3 PAGE offload worker rank=%d: page_regions=%d "
            "bytes_per_block=%d chunk=%d gpu_staging_chunk_bytes=%d "
            "gpu_staging_buffer_chunks=%d gpu_staging_buffer_bytes=%d "
            "release_gpu_staging=%s save=%s load=%s",
            rank,
            len(self._codec.page_regions),
            self._codec.bytes_per_block,
            self.chunk_size,
            gpu_connector.gpu_staging_chunk_bytes,
            gpu_connector.gpu_staging_buffer_chunks,
            gpu_connector.gpu_staging_buffer_bytes,
            gpu_connector.release_gpu_staging_after_transfer,
            self._do_save,
            self._do_load,
        )


class M3OffloadScheduler(PrehashedSaveSchedulerMixin, DenseOffloadScheduler):
    """M3 reuses the model-agnostic dense offload scheduler.

    The scheduler operates purely on token counts, block tables, and LMCache
    hit lookups -- no model-specific geometry -- so PAGE-only M3 needs no
    scheduler policy of its own. :class:`PrehashedSaveSchedulerMixin` changes
    what its lookups and saves ship: each prompt's chunk hashes, computed once,
    instead of its tokens.
    """
