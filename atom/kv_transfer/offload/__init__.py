# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM KV-offload connectors.

Defines four backends registered by the shared KV connector factory:

* ``lmcache_offload`` -- the legacy in-process LMCache engine. Enable via
  ``ATOM_KV_OFFLOAD=lmcache`` (or the equivalent
  ``--kv-transfer-config '{"kv_connector":"lmcache_offload","kv_role":"offload"}'``)
  plus LMCache env (``LMCACHE_LOCAL_CPU=True``, ``LMCACHE_MAX_LOCAL_CPU_SIZE``,
  ``LMCACHE_CHUNK_SIZE=256``, optional ``LMCACHE_LOCAL_DISK`` for the NVMe L3
  tier).
* ``lmcache_mp`` -- a standalone ``lmcache server``: start it and set
  ``ATOM_KV_OFFLOAD=lmcache_mp`` (or select
  ``{"kv_connector":"lmcache_mp","kv_role":"offload"}``); the active attention
  backend publishes its PAGE layout directly to the model-neutral connector.
* ``mooncake_store`` -- a Mooncake Store reached directly, no LMCache involved:
  start its master and owners and set ``ATOM_KV_OFFLOAD=mooncake_store`` with
  ``ATOM_KV_OFFLOAD_EXTRA_CONFIG`` naming them (``mooncake_store.master`` and
  ``mooncake_store.metadata``, or ``mooncake_store.pools``). Moves the dense
  KV layout, MiniMax-M3/M3.1 PAGE layout, and V4.1's PAGE regions (state is
  rebuilt by replay). Other stateful layouts and DCP greater than 1 stay
  refused.
* ``umbp_store`` -- put and get KV chunks to a Mori UMBP standalone server
  that runs outside ATOM: start ``umbp_standalone_server`` and select
  ``{"kv_connector":"umbp_store","kv_role":"offload",
  "kv_connector_extra_config":{"umbp_store.address":"unix:///..."}}``. Built,
  like ``mooncake_store``, on the store-agnostic ``kv_store`` layer; dense
  and MiniMax-M3/M3.1 PAGE layouts, and Kimi-K3's MLA rows beside a KDA
  state tier of its own (one image object per boundary and PP stage); other
  stateful layouts and DCP greater than 1 refused; an aggregated instance, or
  a P/D prefill instance beside its P/D producer (``multi``), and
  shared-prefix DP routing on one node only. A pipeline across nodes runs one
  server per node, the PP head asking each for its own stages' chunks
  (``umbp_store.lookup_addresses``) and each stage putting its chunks and
  state images to its own node's server; the other tiers refuse such a
  pipeline.
"""


def offload_layout_reads_block_regions(config) -> bool:
    """Whether this model's offload codec reads the PAGE region map.

    The dense codec builds from ``KVCacheTensor``s and ignores the map. Every
    other layout packs PAGE bytes from it, and which layout applies is a
    property of the model. ``offload.config`` imports torch, and this package
    is imported while backends are registered, so the selector is loaded when
    the question is asked.
    """
    from atom.kv_transfer.offload.config import select_offload_layout

    return select_offload_layout(config) != "dense"


def register_backends(factory) -> None:
    """Register offload transports after the connector factory is initialized."""
    factory.register(
        "lmcache_offload",
        worker_module="atom.kv_transfer.offload.connector",
        worker_class="LMCacheOffloadConnector",
        scheduler_module="atom.kv_transfer.offload.connector",
        scheduler_class="LMCacheOffloadConnectorScheduler",
        aliases=("LMCacheOffloadConnector", "LMCacheConnectorV1"),
        requires_pd_staging=False,
        offload=True,
        reads_page_images=True,
        # The dense codec ignores the region map; every other layout reads it.
        # Which one applies comes from the model, so the registration says so.
        reads_block_regions=offload_layout_reads_block_regions,
        # NVFP4 pages are self-contained (data and e4m3 scales inline, the global K/V
        # scale 1.0), so they move as opaque per-block bytes.
        moves_nvfp4_pages=True,
        # The PAGE namespace hashes the draft KV dtype: another dtype never reads back.
        moves_own_dtype_draft=True,
    )

    factory.register(
        "lmcache_mp",
        worker_module="atom.kv_transfer.offload.mp.connector",
        worker_class="LMCacheMPConnector",
        scheduler_module="atom.kv_transfer.offload.mp.connector",
        scheduler_class="LMCacheMPConnectorScheduler",
        aliases=("LMCacheMPConnector",),
        requires_pd_staging=False,
        offload=True,
        reads_page_images=True,
        # One LMCache server for every DP rank.
        shared_tier=True,
        chunk_tokens="atom.kv_transfer.offload.config:lmcache_chunk_tokens",
        # Groups regions by per-block shape and copies whole blocks, so a layer may
        # publish extra planes (the FP4 indexer's e8m0 scale) as more regions.
        copies_whole_block_regions=True,
    )

    factory.register(
        "mooncake_store",
        worker_module="atom.kv_transfer.offload.mooncake_store.worker",
        worker_class="MooncakeStoreOffloadConnector",
        scheduler_module="atom.kv_transfer.offload.mooncake_store.scheduler",
        scheduler_class="MooncakeStoreOffloadScheduler",
        requires_pd_staging=False,
        offload=True,
        min_load_tokens=512,
        # One Mooncake Store for every DP rank.
        shared_tier=True,
        chunk_tokens="atom.kv_transfer.offload.mooncake_store.config:store_chunk_tokens",
        lowers_hbm_hit_to_chunk=True,
        # Same predicate as lmcache_offload: dense ignores the region map, and
        # M3 and V4.1 PAGE layouts read it. Other layouts are refused at
        # startup; see `check_engine_compatibility`.
        reads_block_regions=offload_layout_reads_block_regions,
        # Dense and PAGE codecs preserve all planes, including FP4 index scales.
        copies_whole_block_regions=True,
        # PAGE units move whole, under a namespace that hashes both cache dtypes.
        moves_nvfp4_pages=True,
        # Its namespace builds on the PAGE namespace, which hashes the draft KV dtype.
        moves_own_dtype_draft=True,
    )

    # umbp_store (ROCm/ATOM#3194) over the kv_store layer, as ported to the
    # MiniMax-M3.1 PD stack (zejun/m31-pd-umbp-store 7b1520118).
    factory.register(
        "umbp_store",
        worker_module="atom.kv_transfer.offload.umbp_store.worker",
        worker_class="UMBPStoreOffloadConnector",
        scheduler_module="atom.kv_transfer.offload.umbp_store.scheduler",
        # The eager or the lazy scheduler, by umbp_store.save_policy.
        scheduler_class="make_umbp_store_scheduler",
        requires_pd_staging=False,
        offload=True,
        # The same 256-token chunks as mooncake_store, so the same floor.
        min_load_tokens=512,
        # One UMBP standalone server per node, shared by every DP rank there
        # (single-node DP only; `KVConnectorFactory.offload_tier`).
        shared_tier=True,
        chunk_tokens="atom.kv_transfer.offload.umbp_store.config:store_chunk_tokens",
        # Dense ignores the region map, the M3 PAGE layout reads it (its NSA
        # index cache included). Other layouts are refused at startup; see
        # `check_engine_compatibility`.
        reads_block_regions=offload_layout_reads_block_regions,
        # Dense and PAGE codecs preserve all planes.
        copies_whole_block_regions=True,
        # No moves_nvfp4_pages yet (as #3194): M3's NVFP4 caches stay refused
        # beside umbp_store here, and the refusal's list of transports is
        # k3-455-dev's own. The M3.1 branch declares it for its NVFP4 stack.
        # A pipeline across nodes, one server per node, given where the PP
        # head reaches each (`umbp_store.lookup_addresses`).
        multinode_pp_check="atom.kv_transfer.offload.umbp_store.config:"
        "check_multinode_pp",
    )
