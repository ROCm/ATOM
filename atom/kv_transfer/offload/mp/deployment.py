# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""How this engine meets its ``lmcache_mp`` backend.

Configuration validation, TP/DP topology and replication factors, the model
namespace, and the contexts both connector halves hand the backend
(`mp.api`). Nothing here imports LMCache: the backend (`mp.loading`) does.
"""

from __future__ import annotations

import hashlib
import json
import logging
from types import MappingProxyType, SimpleNamespace
from typing import Any

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.mp import api, loading
from atom.model_engine.dp_routing.topology import shared_prefix_routing_enabled

logger = logging.getLogger("atom")

_MP_LAYOUT_VERSION = 3


def _extra_config(config: Any) -> dict[str, Any]:
    return dict(offcfg.connector_extras(getattr(config, "kv_transfer_config", None)))


def require_chunk_matches_server(server_chunk: int, config: Any) -> None:
    """Under `prefix_spread` or `share_cache`, the chunk the router predicts loads with
    (`offcfg.lmcache_chunk_tokens`) must be the one the MP server runs on.

    The router reads the configured chunk before any server is asked; a
    different server chunk would skew its load estimates. Nothing else reads
    the configured value -- the connector itself runs on the server's chunk --
    so other strategies and runs with only one routable engine are not
    checked. Called by both worker registrations (PAGE-only and native-state).
    """
    if not shared_prefix_routing_enabled(config):
        return
    configured = offcfg.lmcache_chunk_tokens(
        getattr(config, "kv_transfer_config", None)
    )
    server = int(server_chunk)
    if configured != server:
        raise ValueError(
            f"--dp-load-balance {config.dp_load_balance} with LMCache MP needs the "
            f"configured chunk to match the server: configured {configured} "
            f"(lmcache.chunk_size or LMCACHE_CHUNK_SIZE), server {server}"
        )


def _mp_session_id(config: Any, request_id: Any) -> str:
    """Scope one LMCache MP request session to its global DP replica."""

    return f"{offcfg.lmcache_engine_id(config)}:{request_id}"


def _validate_mp_config(config: Any) -> tuple[int, int]:
    """Validate topology constraints shared by generic PAGE layouts."""
    from atom.spec_decode.draft_kv import draft_owns_paged_kv_pool

    tp_size = offcfg._strict_integer(
        "tensor_parallel_size",
        getattr(config, "tensor_parallel_size", 1) or 1,
        minimum=1,
    )
    pp_size = offcfg._strict_integer(
        "pipeline_parallel_size",
        getattr(config, "pipeline_parallel_size", 1) or 1,
        minimum=1,
    )
    dcp_size = offcfg._strict_integer(
        "decode_context_parallel_size",
        config.decode_context_parallel_size,
        minimum=1,
    )
    pcp_size = offcfg._strict_integer(
        "prefill_context_parallel_size",
        getattr(config, "prefill_context_parallel_size", 1) or 1,
        minimum=1,
    )
    parallel_config = getattr(config, "parallel_config", None)
    dp_size = offcfg._strict_integer(
        "data_parallel_size",
        getattr(
            parallel_config,
            "data_parallel_size",
            getattr(config, "data_parallel_size", 1),
        )
        or 1,
        minimum=1,
    )
    dp_size_local = offcfg._strict_integer(
        "data_parallel_size_local",
        getattr(parallel_config, "data_parallel_size_local", dp_size) or dp_size,
        minimum=1,
    )
    if pp_size != 1:
        raise NotImplementedError("lmcache_mp does not support PP yet")
    if dcp_size != 1:
        hf = getattr(config, "hf_config", None)
        hf = getattr(hf, "text_config", hf)
        if (
            (tp_size, dcp_size) != (8, 8)
            or getattr(hf, "model_type", None) not in ("glm_moe_dsa", "kimi_linear")
            or getattr(config, "enable_dp_attention", False)
            or dp_size != 1
            or draft_owns_paged_kv_pool(config)
        ):
            raise NotImplementedError(
                "lmcache_mp does not support DCP outside GLM DSA / K3 "
                "TP8+DCP8 with DP=1, no DP attention or separate draft pool"
            )
        block_size = offcfg._strict_integer(
            "LMCache MP block size", config.kv_cache_block_size, minimum=1
        )
        interleave = _dcp_interleave(config)
        if block_size % interleave:
            raise ValueError(
                "LMCache MP physical block size must be divisible by DCP interleave"
            )
    if pcp_size != 1:
        raise NotImplementedError("lmcache_mp does not support PCP yet")
    # Single-host DP replicas deliberately share one (model_name, worker_id,
    # world_size) identity: it is the content-addressed storage namespace, so
    # replicas deduplicate identical prefixes. It is not a registration key.
    # The server registers GPU memory per unique instance_id, refcounts layout
    # descriptors per (model_name, world_size) (all replicas publish the same
    # one), and _mp_session_id scopes request sessions and their locks per
    # replica.
    if dp_size_local != dp_size:
        raise NotImplementedError(
            "lmcache_mp supports DP and DP-attention only within one host; "
            "multi-node DP requires one LMCache server per host and local "
            "server routing "
            f"(data_parallel_size={dp_size}, local={dp_size_local})"
        )

    # The backend rejects what it cannot serve (e.g. a transfer mode).
    backend_static_caps(config)
    return tp_size, pp_size


def _dcp_interleave(config: Any) -> int:
    return offcfg._strict_integer(
        "DCP interleave size",
        config.dcp_config.interleave_size,
        minimum=1,
    )


def _logical_block_size(config: Any) -> int:
    """Global tokens covered by one block-table entry on each DCP rank.

    The physical PAGE and its in-block permutation remain unchanged. MP keys
    use global token IDs, but each worker copies only its local shard.
    """
    return offcfg._strict_integer(
        "LMCache MP block size", config.kv_cache_block_size, minimum=1
    ) * offcfg._strict_integer(
        "decode_context_parallel_size",
        config.decode_context_parallel_size,
        minimum=1,
    )


def _config_has_fully_replicated_tp_pages(config: Any) -> bool:
    """Conservatively identify configs whose complete PAGE cache is TP-replicated.

    MLA caches the shared latent before the TP-sharded KV-B projection. ATOM's
    sparse MLA index-key projection is replicated too, so its auxiliary PAGE
    plane has the same property.

    The worker validates this config-time prediction against the attention
    backend's ``KVTransferTensors.tp_replication_factor`` declaration before
    registering any cache memory.
    """

    from atom.spec_decode.draft_kv import draft_owns_paged_kv_pool

    if int(config.decode_context_parallel_size) > 1:
        return False
    if draft_owns_paged_kv_pool(config):
        # A draft with its own KV pool (an MHA DSpark/EAGLE3 draft,
        # `draft_owns_kv_pool`) appends per-rank-sharded PAGE regions
        # (`draft_kv.py` declares factor 1), so the complete PAGE object is not
        # replicated even when the target's is.
        return False
    hf_config = getattr(config, "hf_config", None)
    # MiniMax-M3 is GQA. Some TP ranks can happen to own the same KV head when
    # TP exceeds the global KV-head count, but the complete PAGE object is not
    # replicated across the whole TP group and must remain one shard per rank.
    if offcfg._is_minimax_m3(hf_config):
        return False
    hf_config = getattr(hf_config, "text_config", hf_config)
    # Kimi-K3's MLA KV is replicated, but its KDA checkpoint images -- stored
    # in those same PAGE units -- hold TP-sharded heads, so every rank keeps
    # its own copy.
    if getattr(hf_config, "model_type", None) == "kimi_linear":
        return False
    return getattr(hf_config, "kv_lora_rank", None) is not None


def _tp_replication_factor(config: Any) -> int:
    """Return the PAGE rank-collapse factor selected before workers start.

    ``auto`` uses only structural cache information available in the shared
    engine config. An explicit boolean is useful for a new attention backend:
    ``True`` requests full TP collapse, but worker registration still fails
    closed unless that backend declares every PAGE region byte-identical.
    """

    tp_size, _ = _validate_mp_config(config)
    configured = _extra_config(config).get("lmcache.mp.tp_rank_collapse", "auto")
    if isinstance(configured, str) and configured.strip().lower() == "auto":
        collapse = _config_has_fully_replicated_tp_pages(config)
    elif type(configured) is bool:
        collapse = configured
    else:
        raise TypeError("lmcache.mp.tp_rank_collapse must be true, false, or 'auto'")
    if collapse and int(config.decode_context_parallel_size) > 1:
        raise ValueError("LMCache MP TP rank collapse cannot discard DCP shards")
    return tp_size if collapse else 1


def _published_tp_replication_factor(
    transfer_tensors: Any,
    *,
    tp_size: int,
    native_state: bool = False,
) -> int:
    """Validate a backend's whole-object TP replication declaration."""

    attribute = (
        "native_state_tp_replication_factor"
        if native_state
        else "tp_replication_factor"
    )
    label = "native STATE" if native_state else "KV PAGE"
    factor = offcfg._strict_integer(
        f"{label} TP replication factor",
        getattr(transfer_tensors, attribute, 1),
        minimum=1,
    )
    if tp_size % factor:
        raise ValueError(
            f"{label} TP replication factor {factor} must divide TP size {tp_size}"
        )
    if factor not in (1, tp_size):
        raise NotImplementedError(
            "lmcache_mp currently supports only sharded or fully TP-replicated "
            f"{label} layouts, got replication factor {factor} for TP size {tp_size}"
        )
    return factor


def _model_namespace(
    config: Any,
    *,
    chunk_tokens: int,
    checkpoint_spec: Any = None,
    images: bool = True,
) -> str:
    """Build a model/layout namespace shared by scheduler and workers.

    ``chunk_tokens`` is the chunk the backend keys objects under; the backend
    supplies it (`api.SchedulerContext.namespace`). A native-state layout
    without images (`images=False`: PAGE KV alone, no image group) gets a
    namespace of its own, so a scheduler and workers that disagree about
    images find nothing rather than each other's objects.
    """

    world_size = offcfg.lmcache_replica_world_size(config)
    page_namespace = offcfg.build_page_namespace(
        config,
        SimpleNamespace(chunk_size=chunk_tokens),
        world_size,
    )
    namespace = f"{page_namespace}::lmcache-mp-v{_MP_LAYOUT_VERSION}"
    if int(config.decode_context_parallel_size) > 1:
        # PAGE namespaces already include DCP size. Interleave also changes
        # which global tokens each rank's otherwise equal-shaped bytes hold.
        namespace += f"::dcp-interleave-{_dcp_interleave(config)}"
    if checkpoint_spec is not None:
        hf = getattr(config, "hf_config", None)
        hf = getattr(hf, "text_config", hf)
        document = {
            "checkpoint": checkpoint_spec.to_wire(),
            "hf_commit": getattr(hf, "_commit_hash", None),
            "revision": getattr(config, "revision", None),
            "model_revision": _extra_config(config).get("lmcache.mp.model_revision"),
        }
        fingerprint = hashlib.sha256(
            json.dumps(document, sort_keys=True).encode()
        ).hexdigest()[:32]
        kind = "native-state" if images else "native-page"
        namespace += f"::{kind}-v1-{fingerprint}"
    return namespace


def backend(config: Any) -> loading.LoadedBackend:
    """The backend `kv_connector_extra_config` selects (`mp.loading`)."""
    return loading.load_backend(_extra_config(config))


def config_view(config: Any) -> api.ConfigView:
    """The frozen configuration a backend may read."""
    kvc = getattr(config, "kv_transfer_config", None) or {}
    return api.ConfigView(
        kv_role=str(kvc.get("kv_role", "")),
        block_size=_logical_block_size(config),
        model_name=str(
            getattr(config, "model_tag", None) or getattr(config, "model", "")
        ),
        kv_transfer_config=MappingProxyType(dict(kvc)),
        state_replay_tokens=int(getattr(config, "state_replay_tokens", 0) or 0),
    )


def backend_static_caps(config: Any) -> api.StaticCaps:
    """The selected backend's configuration-only capabilities; raises for
    configuration it cannot serve."""
    return backend(config).spec.static_caps(config_view(config))


def parallel_view(config: Any, worker_id: int) -> api.ParallelView:
    """This rank's uncollapsed place in the KV world."""
    tp_size, pp_size = _validate_mp_config(config)
    if worker_id < 0 or worker_id >= tp_size:
        raise ValueError(
            f"LMCache MP worker rank {worker_id} is outside [0, {tp_size})"
        )
    return api.ParallelView(
        world_size=tp_size * pp_size,
        worker_id=worker_id,
        tp_size=tp_size,
        dcp_size=int(config.decode_context_parallel_size),
        pp_size=pp_size,
    )


def native_state_spec(checkpoint_spec: Any, *, images: bool) -> api.NativeStateSpec:
    """The protocol's view of a PAGE checkpoint spec."""
    return api.NativeStateSpec(
        layout_id=str(checkpoint_spec.layout_id),
        page_unit_bytes=int(checkpoint_spec.page_unit_bytes),
        image_bytes=int(checkpoint_spec.image_bytes),
        slot_bytes=int(checkpoint_spec.slot_bytes),
        units_per_checkpoint=int(checkpoint_spec.units_per_checkpoint),
        images=images,
    )


def _namespace(config: Any, checkpoint_spec: Any, images: bool):
    def namespace(chunk_tokens: int) -> str:
        return _model_namespace(
            config,
            chunk_tokens=chunk_tokens,
            checkpoint_spec=checkpoint_spec,
            images=images,
        )

    return namespace


def _native_state(checkpoint_spec: Any, images: bool) -> api.NativeStateSpec | None:
    if checkpoint_spec is None:
        return None
    return native_state_spec(checkpoint_spec, images=images)


def scheduler_context(
    config: Any, *, checkpoint_spec: Any = None, images: bool = True
) -> api.SchedulerContext:
    """What the scheduler side hands `BackendSpec.make_lookup`."""
    return api.SchedulerContext(
        config=config_view(config),
        parallel=parallel_view(config, 0),
        namespace=_namespace(config, checkpoint_spec, images),
        tp_replicas=_tp_replication_factor(config),
        native_state=_native_state(checkpoint_spec, images),
    )


def worker_context(
    config: Any,
    rank: int,
    *,
    tp_replicas: int,
    checkpoint_spec: Any = None,
    images: bool = True,
) -> api.WorkerContext:
    """What one worker rank hands `BackendSpec.make_transfer`. ``tp_replicas``
    is the factor every group of the layout it registers next carries."""
    return api.WorkerContext(
        config=config_view(config),
        parallel=parallel_view(config, rank),
        namespace=_namespace(config, checkpoint_spec, images),
        tp_replicas=tp_replicas,
        native_state=_native_state(checkpoint_spec, images),
    )


def make_lookup_backend(
    config: Any, *, checkpoint_spec: Any = None, images: bool = True
) -> api.LookupBackend:
    """Connect the scheduler side of the selected backend."""
    ctx = scheduler_context(config, checkpoint_spec=checkpoint_spec, images=images)
    return backend(config).spec.make_lookup(ctx)


def make_transfer_backend(
    config: Any,
    rank: int,
    *,
    tp_replicas: int,
    checkpoint_spec: Any = None,
    images: bool = True,
) -> api.TransferBackend:
    """Connect one worker rank of the selected backend."""
    ctx = worker_context(
        config,
        rank,
        tp_replicas=tp_replicas,
        checkpoint_spec=checkpoint_spec,
        images=images,
    )
    return backend(config).spec.make_transfer(ctx)
