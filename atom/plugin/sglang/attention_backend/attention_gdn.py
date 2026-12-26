# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import copy
import logging
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch

from atom.config import KVCacheTensor, get_current_atom_config
from atom.model_ops.attention_gdn import GatedDeltaNet, fused_gdn_gating
from atom.model_ops.attentions.gdn_attn import (
    GDNAttentionMetadata,
    compute_causal_conv1d_metadata,
)
from atom.model_ops.fla_ops import fused_recurrent_gated_delta_rule
from atom.model_ops.fla_ops.chunk import pop_last_intermediate_states
from atom.model_ops.fla_ops.gdn_fused_decode import (
    can_replay,
    in_proj_rows,
    try_fused_decode,
    try_fused_verify,
    warn_unused,
)
from atom.model_ops.fla_ops.gdn_prefill_front import FrontSchedule, try_prefill_front
from atom.model_ops.fla_ops.replayssm import replayssm_gated_delta_rule
from atom.model_ops.mamba_ops.causal_conv1d import GDNGating, causal_conv1d_update
from atom.plugin.sglang.attention_backend.backend_resolver import (
    reconstruct_linear_metadata,
    resolve_attn_backend,
    resolve_mamba_req_pool,
)
from atom.plugin.sglang.attention_backend.gdn_replayssm import (
    note_full_state_write,
    prepare_layer,
    record_capacity,
    replay_runtime,
    replayssm_enabled,
    server_draft_tokens,
)
from atom.plugin.sglang.patches.qwen4_exp_gdn_pad import (
    apply_gdn_pad_sentinels,
)
from atom.utils import envs
from atom.utils.forward_context import (
    AttentionMetaData,
    Context,
    DPMetadata,
    _forward_kv_cache_context,
    get_forward_context,
    reset_forward_context,
    set_forward_context,
    set_kv_cache_data,
)

logger = logging.getLogger(__name__)


def _align_flydsl_decode_slots(index: torch.Tensor, batch: int) -> torch.Tensor:
    """Contiguous int32 prefix of length ``batch`` for FlyDSL decode.

    Must stay a view into Hybrid's static cuda-graph buffer. A ``.clone()`` /
    fresh ``.contiguous()`` allocation here bakes a throwaway address into the
    decode graph (see ``_linear_static_ple_slots``).
    """
    if index.shape[0] != batch:
        index = index[:batch]
    if index.dtype != torch.int32:
        raise RuntimeError(
            f"GDN decode slot index must be int32 static buffer, got {index.dtype}"
        )
    if not index.is_contiguous():
        raise RuntimeError(
            "GDN decode slot index must be a contiguous view of the Hybrid "
            "cuda-graph mamba_cache_indices buffer"
        )
    return index


def _flydsl_linear_impls() -> list[Any]:
    """Qwen4 GDN layers that opted into AITER FlyDSL (`allow_aiter_flydsl`)."""
    try:
        ctx = get_current_atom_config().compilation_config.static_forward_context
    except Exception:  # noqa: BLE001
        return []
    cached = getattr(_flydsl_linear_impls, "_cache", None)
    if cached is not None and cached[0] is ctx:
        return cached[1]
    impls: list[Any] = []
    for module in ctx.values():
        impl = getattr(module, "impl", None)
        if impl is not None and getattr(impl, "allow_aiter_flydsl", False):
            impls.append(impl)
    _flydsl_linear_impls._cache = (ctx, impls)
    return impls


def _ensure_flydsl_policy(state: torch.Tensor, conv: torch.Tensor):
    """Bind Native `select_policy` once, same as `_build_gdn_cache_tensor`.

    `state` and `conv` are one layer's SSM and conv state pools."""
    impls = _flydsl_linear_impls()
    if not impls:
        return None
    policy = impls[0].gdn_flydsl_policy
    if policy is not None:
        return policy
    from atom.model_ops.fla_ops.gdn_flydsl import (
        GDNFlyDSLPolicy,
        _validated_on_gfx942,
        select_policy,
    )

    # The Triton ReplaySSM verify addresses the raw checkpoint as KV, so
    # `select_policy` keeps decode (and its VK view) off; prefill runs only on gfx942.
    # aiter's fused verify replays a VK checkpoint, the layout of the FlyDSL decode.
    impl = impls[0]
    kv_checkpoint = replayssm_enabled() and not (
        impl.fused_verify is not None and impl._can_replay_fused(state, conv)
    )
    policy = select_policy(
        allowed=True,
        replayssm=kv_checkpoint,
        lossy_decode=bool(envs.ATOM_ENABLE_GDN_DECODE_LOSSY_FAST),
        state=state,
        activation_dtype=impl.dt_bias.dtype,
    )
    # FlyDSL prefill is validated only on gfx942, with or without ReplaySSM.
    if policy.prefill and not _validated_on_gfx942():
        policy = GDNFlyDSLPolicy(prefill=False, decode=policy.decode)
    for impl in impls:
        impl.gdn_flydsl_policy = policy
    return policy


# (lengths, cu_seqlens data_ptr, tensor version) -> schedule, oldest first.
# AITER binds the schedule to that exact offset tensor. Reuse only when the
# same buffer is unchanged (CUDA-graph replay). A new eager batch rebuilds
# from the host length list and does not read query_start_loc back to the host.
# Every schedule pins its offset tensor and a fresh eager batch never hits, so
# keep only the most recent few, like FLA's `tensor_cache`.
_PREFILL_SCHEDULES: OrderedDict[tuple, object] = OrderedDict()
_PREFILL_SCHEDULES_MAX = 8


def _host_prefill_lengths(forward_batch: Any, num_seqs: int) -> tuple[int, ...] | None:
    """Scheduler-side query lengths. Avoids a GPU ``tolist`` of ``query_start_loc``."""
    cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if cpu is None:
        seqs = getattr(forward_batch, "extend_seq_lens", None)
        if isinstance(seqs, (list, tuple)):
            cpu = seqs
        elif isinstance(seqs, torch.Tensor) and seqs.device.type == "cpu":
            cpu = seqs.tolist()
    if cpu is None:
        return None
    vals = [int(x) for x in cpu]
    if len(vals) < num_seqs:
        return None
    return tuple(vals[:num_seqs])


def _flydsl_prefill_metadata(
    query_start_loc: torch.Tensor, forward_batch: Any
) -> object | None:
    """One FlyDSL K1-K5 schedule, shared by every GDN layer and reused by shape.

    Native builds this from the host length list in ``prepare_prefill``, outside
    the decode graph. The same length tuple keeps the schedule tensors so a
    captured prefill does not rebuild them or sync ``query_start_loc`` to host.
    """
    impls = _flydsl_linear_impls()
    if not impls:
        return None
    policy = impls[0].gdn_flydsl_policy
    # `build` binds the policy first (`_build_kv_cache_tensors` ->
    # `_ensure_flydsl_policy`); None means no bind ran (e.g. a direct
    # `_build_gdn_metadata` call). Native gates on `_flydsl_prefill_enabled`;
    # with no policy, still try — the helper returns None when the backend is
    # Triton or without HIP (ROCm).
    if policy is not None and not policy.prefill:
        return None
    num_seqs = int(query_start_loc.shape[0]) - 1
    if num_seqs <= 0:
        return None
    lengths = _host_prefill_lengths(forward_batch, num_seqs)
    capturing = query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing()
    if lengths is None:
        if capturing:
            return None
        lengths = tuple(
            int(n) for n in (query_start_loc[1:] - query_start_loc[:-1]).tolist()
        )
    # Identity, not just the length tuple: FlyDSL rejects a schedule whose
    # cu_seqlens object is a different tensor or was written after it was built.
    key = (lengths, int(query_start_loc.data_ptr()), int(query_start_loc._version))
    cached = _PREFILL_SCHEDULES.get(key)
    if cached is not None:
        _PREFILL_SCHEDULES.move_to_end(key)
        return cached
    if capturing:
        # AITER refuses to build a schedule on the capturing stream. The eager
        # warmup of this buffer fills the cache before capture.
        return None
    from atom.model_ops.fla_ops.gdn_flydsl import build_prefill_metadata

    metadata = build_prefill_metadata(lengths, query_start_loc)
    if metadata is not None:
        _PREFILL_SCHEDULES[key] = metadata
        while len(_PREFILL_SCHEDULES) > _PREFILL_SCHEDULES_MAX:
            _PREFILL_SCHEDULES.popitem(last=False)
    return metadata


def _track_mamba_radix_slots(forward_batch: Any, layer_id: int) -> None:
    """Decode-side mamba track after Native GDN compute.

    Community bakes ``_track_mamba_state_decode`` inside the decode CUDA graph.
    Native GDN + FlyDSL has repeatedly faulted with that binding under
    radix/extra_buffer, so decode-graph capture **skips** track here and
    ``track_mamba_radix_after_decode_graph`` (post-replay epilogue) performs
    the same snapshot with live Hybrid metadata. Eager decode tracks inline.
    Never host-sync on ``mask.any()``.

    Decode only: a decode step's live state IS the state at its track point.
    Extend is tracked by ``SGLangGatedDeltaNet._track_mamba_states``, which
    reads the chunk-boundary state an unaligned track point needs; a row copy
    of the finished state here would overwrite that snapshot.

    ``check_freed_slots=True`` skips ``src/dst == -1`` (graph pad / tombstones);
    the track kernel otherwise faults on ``ptr + (-1)*stride``.
    """
    if getattr(forward_batch, "mamba_track_mask", None) is None:
        return
    if not forward_batch.forward_mode.is_decode_or_idle():
        return
    # Do not bake track into the full decode graph; epilogue owns decode track.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    attn_backend = SGLangGDNForwardContext._resolve_attn_backend(forward_batch)
    if attn_backend is None:
        return
    linear = SGLangGDNForwardContext._linear_attn_backend(attn_backend)
    if linear is None or getattr(linear, "forward_metadata", None) is None:
        return
    fm = linear.forward_metadata
    pool = getattr(linear, "req_to_token_pool", None)
    if pool is None:
        return
    try:
        layer_cache = pool.mamba2_layer_cache(layer_id)
    except Exception:  # noqa: BLE001
        return
    cache_indices = getattr(fm, "mamba_cache_indices", None)
    track_indices = getattr(fm, "mamba_track_indices", None)
    if cache_indices is None or track_indices is None:
        return

    bs = int(forward_batch.batch_size)
    # Match PR #32555 / Hybrid replay: only the refreshed [:bs] prefix is live.
    if cache_indices.shape[0] != bs:
        cache_indices = cache_indices[:bs]
    if track_indices.shape[0] != bs:
        track_indices = track_indices[:bs]
    track_mask = forward_batch.mamba_track_mask
    if track_mask is not None and track_mask.shape[0] != bs:
        track_mask = track_mask[:bs]

    # Prefer community coalesced all-layers track at the last mamba layer
    # (same as ``GDNAttnBackend.forward_decode(..., layer.layer_id)``). Always
    # pass check_freed_slots=True: Flash full-graph pads use PAD_SLOT_ID=-1 and
    # the track kernel faults on ``ptr + (-1)*stride`` when that flag is off.
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        track_mamba_states_if_needed,
    )

    track_pools = getattr(linear, "_track_pools", None)
    pools = track_pools() if callable(track_pools) else None
    if pools is not None:
        conv_pool, ssm_pool, last_pool_idx = pools
        if pool.mamba_map.get(layer_id) == last_pool_idx:
            from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
                track_mamba_states_all_layers,
            )

            track_mamba_states_all_layers(
                conv_pool,
                ssm_pool,
                cache_indices,
                track_mask,
                track_indices,
                bs,
                check_freed_slots=True,
            )
            _track_ple_radix_slots(pool, cache_indices, track_mask, track_indices, bs)
        return

    track_mamba_states_if_needed(
        layer_cache.conv[0],
        layer_cache.temporal,
        cache_indices,
        track_mask,
        track_indices,
        bs,
        check_freed_slots=True,
    )
    mamba_map = getattr(pool, "mamba_map", None)
    if not mamba_map or layer_id == int(max(mamba_map.keys())):
        _track_ple_radix_slots(pool, cache_indices, track_mask, track_indices, bs)


def _track_ple_radix_slots(
    pool: Any,
    cache_indices: torch.Tensor,
    track_mask: torch.Tensor | None,
    track_indices: torch.Tensor,
    bs: int,
) -> None:
    """Copy committed PLE windows into decode radix track slots beside GDN."""
    ple = getattr(pool, "_atom_pd_ple", None)
    if ple is None:
        return
    from atom.model_ops.qwen4_exp.ops.ple import copy_ple_state_slots

    copy_ple_state_slots(
        ple.ngram,
        ple.conv,
        cache_indices,
        track_indices,
        track_mask,
        bs,
    )


def track_mamba_radix_after_decode_graph(
    forward_batch: Any, attn_backend: Any = None
) -> None:
    """Post-replay mamba track (Native epilogue).

    Community bakes track inside the graph; ``_track_mamba_radix_slots`` skips
    capture, so for a replayed decode graph this epilogue is the only snapshot:
    it runs the coalesced track with the *live* Hybrid metadata after replay.
    Cheap relative to the graphed decode body.

    ``attn_backend`` must be passed from ``DecodeCudaGraphRunner`` — after
    ``execute`` returns, SGLang's forward context is gone so
    ``resolve_attn_backend(forward_batch)`` is usually ``None``.
    """
    if forward_batch is None:
        return
    if getattr(forward_batch, "mamba_track_mask", None) is None:
        return
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or not callable(getattr(mode, "is_decode_or_idle", None)):
        return
    if not mode.is_decode_or_idle():
        return
    if attn_backend is None:
        attn_backend = SGLangGDNForwardContext._resolve_attn_backend(forward_batch)
    if attn_backend is None:
        return
    # Ensure resolve paths inside ``_track_mamba_radix_slots`` see the backend.
    try:
        if getattr(forward_batch, "attn_backend", None) is None:
            forward_batch.attn_backend = attn_backend
    except Exception:  # noqa: BLE001, S110
        pass
    SGLangGDNForwardContext._patch_forward_batch_pools(forward_batch, attn_backend)
    linear = SGLangGDNForwardContext._linear_attn_backend(attn_backend)
    pool = getattr(linear, "req_to_token_pool", None) if linear is not None else None
    mamba_map = getattr(pool, "mamba_map", None) if pool is not None else None
    if not mamba_map:
        return
    track_pools = getattr(linear, "_track_pools", None)
    pools = track_pools() if callable(track_pools) else None
    if pools is not None:
        # Coalesced all-layers track fires only at the last mamba layer.
        _track_mamba_radix_slots(forward_batch, int(max(mamba_map.keys())))
        return
    for layer_id in mamba_map:
        _track_mamba_radix_slots(forward_batch, int(layer_id))


class _MambaLayerViews:
    """Each mamba layer's conv and SSM state view of SGLang's mamba pool, by
    pool index.

    `MambaPool.State.at_layer_idx` builds a new view of every state field on
    each call. The pool's state tensors are allocated once at startup, so the
    two views the GDN wrapper reads are taken from them once per state object.
    """

    __slots__ = ("conv", "pool", "state", "temporal")

    def __init__(self, pool: Any) -> None:
        state = pool.mamba_pool.mamba_cache
        indices = range(len(pool.mamba_map))
        self.pool = pool
        self.state = state
        self.conv = tuple(state.conv[0][i] for i in indices)
        self.temporal = tuple(state.temporal[i] for i in indices)


_LAYER_VIEWS: _MambaLayerViews | None = None


def _layer_states(pool: Any, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`conv[0]` and `temporal` of `pool.mamba2_layer_cache(layer_id)`."""
    global _LAYER_VIEWS
    # `mamba2_layer_index` also holds the layer's HiCache transfer wait.
    index = pool.mamba2_layer_index(layer_id)
    views = _LAYER_VIEWS
    if (
        views is None
        or views.pool is not pool
        or views.state is not pool.mamba_pool.mamba_cache
    ):
        views = _LAYER_VIEWS = _MambaLayerViews(pool)
    return views.conv[index], views.temporal[index]


class _GDNStep:
    """What every GDN layer of one forward reads: the verify route and, after
    its compute, the radix-track inputs.

    `SGLangGDNForwardContext.build` makes one per forward and `bind` publishes
    it for the forward batch it was built from (`current`). For an extend with
    radix tracking it holds SGLang's linear backend, its track metadata and
    the conv destination slots; for an extend the prefill front runs on, the
    batch's `FrontSchedule`.
    """

    __slots__ = (
        "conv_idx",
        "conv_slots",
        "decode_track",
        "forward_batch",
        "front_schedule",
        "linear_backend",
        "metadata",
        "verify",
    )

    def __init__(self, forward_batch: Any) -> None:
        mode = forward_batch.forward_mode
        self.forward_batch = forward_batch
        self.verify = bool(mode.is_target_verify())
        self.decode_track = False
        self.linear_backend = self.metadata = self.conv_idx = self.conv_slots = None
        self.front_schedule = _NOT_TAKEN
        if self.verify or forward_batch.mamba_track_mask is None:
            return
        if mode.is_decode_or_idle():
            self.decode_track = True
            return
        if not mode.is_extend():
            return
        attn_backend = SGLangGDNForwardContext._resolve_attn_backend(forward_batch)
        if attn_backend is None:
            return
        linear_backend = SGLangGDNForwardContext._linear_attn_backend(attn_backend)
        metadata = linear_backend.forward_metadata
        if metadata is None:
            return
        self.linear_backend, self.metadata = linear_backend, metadata
        conv_idx = metadata.track_conv_indices
        if conv_idx is not None and conv_idx.numel() > 0:
            # Only SGLang's GDN backend caches the destination slots; indexing
            # the pool with a None would broadcast over every slot.
            dst = metadata.conv_states_mask_indices
            if dst is None:
                rows = forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                dst = metadata.mamba_track_indices[rows]
            self.conv_idx, self.conv_slots = conv_idx, dst

    @classmethod
    def current(cls, forward_batch: Any) -> _GDNStep:
        """The bound step of `forward_batch`, or one built for it here."""
        step = _GDN_STEP.get()
        if step is not None and step.forward_batch is forward_batch:
            return step
        return cls(forward_batch)

    def prefill_front_schedule(
        self, query_start_loc: torch.Tensor
    ) -> FrontSchedule | None:
        """The prefill front's schedule for this extend, taken once from the
        scheduler's host lengths; None without them (no device-to-host read)
        and under graph capture."""
        if self.front_schedule is _NOT_TAKEN:
            lengths = _host_prefill_lengths(
                self.forward_batch, query_start_loc.shape[0] - 1
            )
            capturing = (
                query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing()
            )
            self.front_schedule = (
                None
                if lengths is None or capturing
                else FrontSchedule(query_start_loc, lengths)
            )
        return self.front_schedule


_NOT_TAKEN = object()

_GDN_STEP: ContextVar[_GDNStep | None] = ContextVar(
    "atom_sglang_gdn_step", default=None
)


class SGLangGatedDeltaNet(GatedDeltaNet):
    """ATOM GDN under SGLang. TARGET_VERIFY runs ReplaySSM, or with
    ``ATOM_ENABLE_REPLAYSSM=0`` the batched path; aiter's fused verify serves both."""

    # ReplaySSM verify computes the gates in the conv launch
    # (ATOM_SGLANG_REPLAYSSM_FUSED_FRONT, read when the layer is built).
    replayssm_fused_front = False
    # aiter's fused decode and verify, bound when the layer is built if it runs them.
    # Each returns False for a batch it leaves to the unfused path.
    fused_decode = None
    fused_verify = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.replayssm_fused_front = envs.ATOM_SGLANG_REPLAYSSM_FUSED_FRONT
        # Eager extends run aiter's FlyDSL prefill front
        # (ATOM_ENABLE_GDN_PREFILL_FRONT, read when the layer is built).
        if envs.ATOM_ENABLE_GDN_PREFILL_FRONT and self._has_aiter_conv():
            self.prefill_front = self._run_prefill_front
        # Decode and the target verify run aiter's fused kernels
        # (ATOM_ENABLE_GDN_FUSED_DECODE, read when the layer is built), which read
        # the model's [q|k|v|z] and [b|a] projection rows.
        if (
            envs.ATOM_ENABLE_GDN_FUSED_DECODE
            and self._has_aiter_conv()
            and kwargs.get("flat_in_proj_rows", False)
        ):
            self.fused_decode = self._run_fused_decode
            self.fused_verify = self._run_fused_verify
            # The kernels read fp32; the checkpoint's A_log is BF16. Retyping the
            # parameter before the weights load lets every (re)load cast into it.
            self.A_log.data = self.A_log.data.float()

    def _has_aiter_conv(self) -> bool:
        """aiter's fused kernels have no conv bias and apply SiLU."""
        return self.conv1d.bias is None and (
            self.activation is True or self.activation in ("silu", "swish")
        )

    def _run_prefill_front(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        gdn_metadata: GDNAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        from atom.plugin.sglang.runtime import get_current_forward_batch

        forward_batch = get_current_forward_batch()
        if forward_batch is None:
            return None
        query_start_loc = gdn_metadata.non_spec_query_start_loc
        schedule = _GDNStep.current(forward_batch).prefill_front_schedule(
            query_start_loc
        )
        if schedule is None:
            return None
        return try_prefill_front(
            mixed_qkv,
            conv_weights,
            conv_state,
            gdn_metadata.non_spec_state_indices_tensor,
            gdn_metadata.non_spec_state_indices_in_tensor,
            gdn_metadata.has_initial_state,
            query_start_loc,
            self.num_k_heads // self.tp_size,
            self.num_v_heads // self.tp_size,
            schedule,
        )

    def _fused_inputs(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states_vk: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        weight = self.conv1d.weight
        return (
            *in_proj_rows(mixed_qkv, b, self.value_dim // self.tp_size),
            conv_states,
            weight.view(weight.size(0), weight.size(-1)),
            self.A_log,
            self.dt_bias,
            ssm_states_vk,
        )

    def _can_replay_fused(self, state: torch.Tensor, conv: torch.Tensor) -> bool:
        """Whether aiter's fused verify serves this server's ReplaySSM records. An
        explicit ATOM_REPLAYSSM_ROUTE keeps the Triton verify it names."""
        draft_token_num = server_draft_tokens()
        if draft_token_num is None or envs.ATOM_REPLAYSSM_ROUTE != "auto":
            return False
        no_rows = (conv.new_empty(0, n) for n in (conv.shape[1], state.shape[1]))
        return can_replay(
            self._fused_inputs(*no_rows, conv[:1], state[:1]),
            self.num_k_heads // self.tp_size,
            record_capacity(draft_token_num),
            draft_token_num,
        )

    def _has_vk_pool(self) -> bool:
        """Whether the state is stored as VK, which the fused kernels address: the
        FlyDSL decode policy lays the pool out so."""
        policy = self.gdn_flydsl_policy
        if policy is None:
            return False
        if not policy.decode:
            warn_unused(replayssm=replayssm_enabled())
        return policy.decode

    def _run_fused_decode(
        self, mixed_qkv: torch.Tensor, b: torch.Tensor, core_attn_out: torch.Tensor
    ) -> bool:
        """Run a decode batch through aiter's fused kernel, or return False."""
        if not self._has_vk_pool():
            return False
        ctx = get_forward_context()
        metadata = getattr(ctx.attn_metadata, "gdn_metadata", None)
        if metadata is None or metadata.num_decodes == 0:
            return False
        cache = ctx.kv_cache_data[f"layer_{self.layer_num}"]
        return try_fused_decode(
            # The policy's cache tensor is a logical KV view of the VK pool.
            self._fused_inputs(
                mixed_qkv, b, cache.k_cache, cache.v_cache.transpose(-1, -2)
            ),
            core_attn_out,
            # SGLang updates each request's slot in place, so this one table is
            # both the read and the write slots.
            metadata.non_spec_state_indices_tensor,
            self.num_k_heads // self.tp_size,
        )

    def _run_fused_verify(
        self,
        *,
        req_to_token_pool: Any,
        layer_cache: Any,
        cache_indices: torch.Tensor,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        core_attn_out: torch.Tensor,
        bs: int,
        draft_token_num: int,
    ) -> bool:
        """Run the verify through aiter's fused kernel, or return False.

        It fills the same buffers as `_verify_batched_ssm`, or under ReplaySSM
        appends the records `_verify_replayssm` would, but also shifts the live
        conv state past the whole draft. The commit rewrites that state for every
        live request (at least the bonus token is accepted), and takes the radix
        track slot from the per-step windows, never from the live state.
        """
        if not self._has_vk_pool():
            return False
        records, step_states = None, layer_cache.intermediate_ssm
        if replayssm_enabled():
            buf_k, buf_u, buf_g, _, write_pos, _ = prepare_layer(
                self.layer_num,
                req_to_token_pool,
                num_v_heads=self.num_v_heads // self.tp_size,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                max_query_len=draft_token_num,
                activation=mixed_qkv,
                vk_checkpoint=True,
            )
            records, step_states = (buf_k, buf_u, buf_g, write_pos), None
        return try_fused_verify(
            self._fused_inputs(mixed_qkv, b, layer_cache.conv[0], layer_cache.temporal),
            core_attn_out,
            cache_indices,
            step_states,
            self._spec_conv_slot_table(bs, mixed_qkv.device).view(-1),
            layer_cache.intermediate_conv_window[0],
            self.num_k_heads // self.tp_size,
            draft_token_num,
            records,
        )

    def forward(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        layer_name: str,
    ) -> torch.Tensor:
        from atom.plugin.sglang.runtime import get_current_forward_batch

        forward_batch = get_current_forward_batch()
        step = None if forward_batch is None else _GDNStep.current(forward_batch)
        if step is None or not step.verify:
            fused = self.fused_decode
            if fused is not None and fused(mixed_qkv, b, core_attn_out):
                if step is not None:
                    self._track_mamba_states(step, mixed_qkv)
                return core_attn_out
            if mixed_qkv.stride(-1) != 1:
                mixed_qkv = mixed_qkv.contiguous()
            dtype = mixed_qkv.dtype
            if a.dtype != dtype:
                a = a.to(dtype=dtype)
            if b.dtype != dtype:
                b = b.to(dtype=dtype)
            if self.dt_bias.dtype != dtype:
                self.dt_bias = torch.nn.Parameter(
                    self.dt_bias.detach().to(dtype=dtype), requires_grad=False
                )
            out = super().forward(mixed_qkv, b, a, core_attn_out, layer_name)
            if step is not None:
                self._track_mamba_states(step, mixed_qkv)
            return out

        attn_backend = SGLangGDNForwardContext._resolve_attn_backend(forward_batch)
        if attn_backend is None:
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY requires an active SGLang attention backend."
            )
        linear_backend = SGLangGDNForwardContext._linear_attn_backend(attn_backend)
        if getattr(linear_backend, "forward_metadata", None) is None:
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY requires initialized SGLang GDN metadata."
            )
        req_to_token_pool = getattr(linear_backend, "req_to_token_pool", None)
        if req_to_token_pool is None:
            raise RuntimeError("ATOM GDN TARGET_VERIFY requires the SGLang mamba pool.")
        layer_cache = req_to_token_pool.mamba2_layer_cache(self.layer_num)
        if not hasattr(layer_cache, "intermediate_ssm") or not hasattr(
            layer_cache, "intermediate_conv_window"
        ):
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY requires speculative GDN "
                "intermediate-state buffers."
            )

        draft_token_num = int(forward_batch.spec_info.draft_token_num)
        bs = int(forward_batch.batch_size)
        # Validate the token count before the views below. `mixed_qkv`, `a` and
        # `b` are reshaped with a trailing -1, which silently produces a wrong
        # trailing dimension (rather than raising) whenever the row count is a
        # different multiple of bs * draft_token_num.
        expected_tokens = bs * draft_token_num
        for name, tensor in (
            ("mixed_qkv", mixed_qkv),
            ("a", a),
            ("b", b),
            ("core_attn_out", core_attn_out),
        ):
            if tensor.shape[0] != expected_tokens:
                raise RuntimeError(
                    "ATOM GDN TARGET_VERIFY expected "
                    f"{expected_tokens} tokens (batch_size {bs} x "
                    f"draft_token_num {draft_token_num}) but {name} has "
                    f"{tensor.shape[0]}."
                )
        cache_indices = linear_backend.forward_metadata.mamba_cache_indices[:bs]
        conv_states = layer_cache.conv[0]
        # Same view Native passes to GatedDeltaNet: FlyDSL decode keeps a
        # logical KV view over physical VK storage. The batched path reads
        # that view; ReplaySSM addresses the raw pool.
        ssm_states = layer_cache.temporal
        policy = getattr(self, "gdn_flydsl_policy", None)
        if policy is not None and policy.decode:
            ssm_states = ssm_states.transpose(-1, -2)
        mixed_blocks = mixed_qkv.view(bs, draft_token_num, -1)
        a_blocks = a.view(bs, draft_token_num, -1)
        b_blocks = b.view(bs, draft_token_num, -1)
        output_blocks = core_attn_out.view(
            bs, draft_token_num, *core_attn_out.shape[1:]
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(-1)
        )

        fused = self.fused_verify
        if fused is not None and fused(
            req_to_token_pool=req_to_token_pool,
            layer_cache=layer_cache,
            cache_indices=cache_indices,
            mixed_qkv=mixed_qkv,
            b=b,
            core_attn_out=core_attn_out,
            bs=bs,
            draft_token_num=draft_token_num,
        ):
            return core_attn_out
        if replayssm_enabled():
            self._verify_replayssm(
                req_to_token_pool=req_to_token_pool,
                layer_cache=layer_cache,
                conv_states=conv_states,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                mixed_blocks=mixed_blocks,
                a_blocks=a_blocks,
                b_blocks=b_blocks,
                output_blocks=output_blocks,
                conv_weights=conv_weights,
                bs=bs,
                draft_token_num=draft_token_num,
            )
        else:
            self._verify_batched_ssm(
                layer_cache=layer_cache,
                conv_states=conv_states,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                mixed_blocks=mixed_blocks,
                a_blocks=a_blocks,
                b_blocks=b_blocks,
                output_blocks=output_blocks,
                conv_weights=conv_weights,
                bs=bs,
                draft_token_num=draft_token_num,
            )

        return core_attn_out

    def _track_mamba_states(self, step: _GDNStep, mixed_qkv: torch.Tensor) -> None:
        """Fill SGLang's mamba radix cache (extra_buffer) track slots.

        SGLang's HybridLinearAttnBackend owns the prefix cache and computes the
        track metadata, but the snapshot calls live inside its own GDN kernels,
        which the plugin replaces. They are made here, after the ATOM forward,
        through SGLang's helpers so the snapshot semantics stay defined there.
        Every source is final by now: the conv window is read from the pre-conv
        input, the SSM state from the prefill kernel's chunk states `h` (Triton
        or FlyDSL) or the runtime slot. What is the same for every layer of the
        forward (backend, metadata, destination slots) comes from `step`.

        Decode goes through `_track_mamba_radix_slots`, which also covers the
        replayed decode graph via the post-replay epilogue.
        """
        if step.decode_track:
            _track_mamba_radix_slots(step.forward_batch, int(self.layer_num))
            return
        metadata = step.metadata
        if metadata is None:
            return
        conv_states, ssm_states = _layer_states(
            step.linear_backend.req_to_token_pool, self.layer_num
        )
        # `h` is in the logical [K, V] layout; FlyDSL decode stores VK.
        policy = getattr(self, "gdn_flydsl_policy", None)
        if policy is not None and policy.decode:
            ssm_states = ssm_states.transpose(-1, -2)

        h = pop_last_intermediate_states()
        if not metadata.has_mamba_track_mask:
            return
        if step.conv_idx is not None:
            # [rows, state_len, dim] -> the pool's [slot, dim, state_len].
            conv_states[step.conv_slots] = mixed_qkv[step.conv_idx].transpose(1, 2)
        if metadata.track_ssm_h_src.numel() > 0 and h is None:
            raise RuntimeError(
                "SGLang mamba radix cache needs the GDN chunk kernel's "
                "intermediate states, but this prefill kept none."
            )
        step.linear_backend._track_mamba_state_extend(
            step.forward_batch, h, ssm_states, metadata
        )

    def _verify_replayssm(
        self,
        *,
        req_to_token_pool: Any,
        layer_cache: Any,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        mixed_blocks: torch.Tensor,
        a_blocks: torch.Tensor,
        b_blocks: torch.Tensor,
        output_blocks: torch.Tensor,
        conv_weights: torch.Tensor,
        bs: int,
        draft_token_num: int,
    ) -> None:
        """Verify the draft window through Native ReplaySSM.

        The live checkpoint is the contiguous pool the prefill writes.
        The kernel appends records and does not publish a per-step SSM
        snapshot; ``update_mamba_state_after_mtp_verify`` advances the cursor
        once the accept length is known, scatters the conv window, and
        rebuilds the SSM state of any radix-tracked step into its track slot.
        """
        del ssm_states  # logical view; the ring addresses the raw pool
        # FlyDSL's transpose view is not the ReplaySSM layout. The policy
        # above leaves the pool untransposed; refuse a strided checkpoint
        # rather than silently replaying the wrong axes.
        ckpt = layer_cache.temporal
        if not ckpt.is_contiguous() or ckpt.stride(-1) != 1:
            raise RuntimeError(
                "ReplaySSM verify requires a contiguous GDN checkpoint "
                f"(stride={tuple(ckpt.stride())})."
            )
        query, key, value, g, beta = self._spec_conv_qkv(
            layer_cache=layer_cache,
            conv_states=conv_states,
            cache_indices=cache_indices,
            mixed_blocks=mixed_blocks,
            a_blocks=a_blocks,
            b_blocks=b_blocks,
            conv_weights=conv_weights,
            bs=bs,
            draft_token_num=draft_token_num,
            fuse_gating=self.replayssm_fused_front,
        )
        buf_k, buf_u, buf_g, flush_arrivals, write_pos, flush_wait = prepare_layer(
            self.layer_num,
            req_to_token_pool,
            num_v_heads=self.num_v_heads // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            max_query_len=draft_token_num,
            activation=query,
        )
        slot_idx = cache_indices
        if slot_idx.dtype != torch.int32 or not slot_idx.is_contiguous():
            if ckpt.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ReplaySSM slot indices must be a stable contiguous "
                    "int32 view during CUDA graph capture."
                )
            slot_idx = slot_idx.to(dtype=torch.int32).contiguous()
        # Every verify row is a spec row, so the kernel writes the layer's
        # output in place, as Native does for a pure spec-decode batch.
        replayssm_gated_delta_rule(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            ckpt=ckpt,
            buf_k=buf_k,
            buf_u=buf_u,
            buf_g=buf_g,
            flush_arrivals=flush_arrivals,
            flush_wait=flush_wait,
            write_pos=write_pos,
            slot_idx=slot_idx,
            cu_seqlens=self._spec_cu_seqlens(bs, draft_token_num, mixed_blocks.device),
            max_query_len=draft_token_num,
            use_qk_l2norm_in_kernel=True,
            is_kda=False,
            route=replay_runtime().route,
            o=output_blocks.view(bs * draft_token_num, *output_blocks.shape[2:]),
        )

    def _spec_ssm_slot_table(
        self, bs: int, draft_token_num: int, device: torch.device
    ) -> torch.Tensor:
        """`[bs, draft]` table into the flat `intermediate_ssm` slot pool.

        Built once per shape and never mutated. `_verify_batched_ssm` hands the
        kernel a pad-masked copy, not this table.
        """
        cache = getattr(self, "_spec_slot_table_cache", None)
        if cache is None:
            cache = {}
            self._spec_slot_table_cache = cache
        key = (bs, draft_token_num, device)
        table = cache.get(key)
        if table is None:
            table = torch.arange(bs, device=device, dtype=torch.int32).unsqueeze(
                1
            ) * draft_token_num + torch.arange(
                draft_token_num, device=device, dtype=torch.int32
            ).unsqueeze(
                0
            )
            cache[key] = table
        return table

    def _verify_batched_ssm(
        self,
        *,
        layer_cache: Any,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        mixed_blocks: torch.Tensor,
        a_blocks: torch.Tensor,
        b_blocks: torch.Tensor,
        output_blocks: torch.Tensor,
        conv_weights: torch.Tensor,
        bs: int,
        draft_token_num: int,
    ) -> None:
        """Target verify with the SSM recurrent folded into one kernel launch.

        The projected q/k/v of the whole draft block are handed to a single
        `fused_recurrent_gated_delta_rule` call that addresses
        `intermediate_ssm` as a flat `[slot * step]` pool via a 2D index table,
        so every per-step state lands where SGLang's
        `fused_mamba_state_scatter_with_mask` expects it. The live SSM state is
        only read.

        The conv update is folded into one wide-window call over SGLang's
        deduplicated sliding-window `intermediate_conv_window`.

        tests/plugin/test_gdn_target_verify_batched_equiv.py checks this call
        pattern bit-for-bit against a per-step loop, using its own stand-in
        call rather than this method.
        tests/plugin/test_sglang_gdn_verify_batched_ssm.py drives this method
        through forward() and checks the plugin contract: both buffers have
        nonzero contents for each live request at steps 1..draft-1 (SSM
        step 0 is host-seeded), the live state is untouched, one conv and
        one SSM kernel call, and pad rows give zero output.
        """
        query_all, key_all, value_all, g, beta = self._spec_conv_qkv(
            layer_cache=layer_cache,
            conv_states=conv_states,
            cache_indices=cache_indices,
            mixed_blocks=mixed_blocks,
            a_blocks=a_blocks,
            b_blocks=b_blocks,
            conv_weights=conv_weights,
            bs=bs,
            draft_token_num=draft_token_num,
        )

        # intermediate_ssm[:, step] is indexed by batch position (see SGLang's
        # fused_mamba_state_scatter_with_mask: src[:, i, step_indices[i]]), so
        # slot = i * draft_token_num + step over the flattened per-layer view.
        pool = layer_cache.intermediate_ssm
        if not pool.is_contiguous():
            raise RuntimeError(
                "ATOM GDN batched TARGET_VERIFY requires a contiguous "
                "intermediate_ssm buffer."
            )
        slot_table = self._spec_ssm_slot_table(bs, draft_token_num, mixed_blocks.device)
        # A pad row (cache index < 0) gets no conv output, so its q/k/v are
        # uninitialised. Slot -1 makes the kernel zero its output and skip its
        # state.
        ssm_state_indices = torch.where(cache_indices.view(bs, 1) < 0, -1, slot_table)
        flat_phys = pool.view(pool.shape[0] * pool.shape[1], *pool.shape[2:])
        # FlyDSL keeps live state as a logical KV view over physical VK.
        # ``intermediate_ssm`` is that same physical layout. A transpose view
        # lets Triton write logical KV straight into the bytes SGLang scatters.
        logical_kv = ssm_states.stride(-2) == 1 and ssm_states.stride(-1) != 1
        if logical_kv:
            src = ssm_states[cache_indices]
            pool[:bs, 0].copy_(src.transpose(-1, -2))
            recurrent_state = flat_phys.transpose(-1, -2)
        else:
            # The kernel loads h0 once, before its internal step loop, so seeding
            # step 0's slot with the live state and letting step 0 overwrite that
            # same slot is safe.
            pool[:bs, 0] = ssm_states[cache_indices]
            recurrent_state = flat_phys

        cu_seqlens = self._spec_cu_seqlens(bs, draft_token_num, mixed_blocks.device)
        block_output, _ = fused_recurrent_gated_delta_rule(
            q=query_all,
            k=key_all,
            v=value_all,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            inplace_final_state=True,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            use_qk_l2norm_in_kernel=True,
        )
        output_blocks.copy_(
            block_output.view(bs, draft_token_num, *output_blocks.shape[2:])
        )

    def _spec_conv_qkv(
        self,
        *,
        layer_cache: Any,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        mixed_blocks: torch.Tensor,
        a_blocks: torch.Tensor,
        b_blocks: torch.Tensor,
        conv_weights: torch.Tensor,
        bs: int,
        draft_token_num: int,
        fuse_gating: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conv + gate for one verify window. q/k/v are `[1, tokens, heads, dim]`.

        With `fuse_gating` the conv launch also computes the gates.
        """
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        num_tokens = bs * draft_token_num
        conv_phys = self._spec_conv_window_phys(
            layer_cache.intermediate_conv_window[0], draft_token_num
        )
        a = a_blocks.reshape(num_tokens, -1)
        b = b_blocks.reshape(num_tokens, -1)
        # One wide-window spec call. It reads the history from the live conv
        # state and writes [history2..historyM, draft1..draftN] -- exactly the
        # physical row behind SGLang's dedup view, so every per-step window
        # materialises for free and the live conv state is only read, never
        # written.
        outputs = causal_conv1d_update(
            mixed_blocks.reshape(num_tokens, -1),
            conv_phys,
            conv_weights,
            num_k_heads * self.head_k_dim,
            num_v_heads * self.head_v_dim,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=self._spec_conv_slot_table(bs, mixed_blocks.device),
            conv_state_indices_in=cache_indices.view(bs, 1),
            conv_state_in=conv_states,
            num_accepted_tokens=self._spec_conv_accepted(bs, mixed_blocks.device),
            query_start_loc=self._spec_cu_seqlens(
                bs, draft_token_num, mixed_blocks.device
            ),
            max_query_len=draft_token_num,
            validate_data=False,
            gating=GDNGating(self.A_log, a, b, self.dt_bias) if fuse_gating else None,
        )
        if fuse_gating:
            query_all, key_all, value_all, g, beta = outputs
        else:
            query_all, key_all, value_all = outputs
            g, beta = fused_gdn_gating(self.A_log, a, b, self.dt_bias)
        return (
            query_all.view(1, num_tokens, num_k_heads, self.head_k_dim),
            key_all.view(1, num_tokens, num_k_heads, self.head_k_dim),
            value_all.view(1, num_tokens, num_v_heads, self.head_v_dim),
            g,
            beta,
        )

    @staticmethod
    def _spec_conv_window_phys(
        window_view: torch.Tensor, draft_token_num: int
    ) -> torch.Tensor:
        """Recover the physical wide-window buffer behind SGLang's dedup view.

        SGLang stores the conv intermediates for a linear draft chain as one
        shared `[slot, dim, D + K - 2]` row per (layer, slot) and exposes an
        overlapping `as_strided` view of logical shape `[slot, D, dim, K - 1]`
        with `view[s, t, d, w] = phys[s, d, t + w]` (see `MambaPool.__init__`
        and `conv_window_dedup_enabled` in SGLang's memory_pool.py). That
        physical row is exactly what ATOM's spec `causal_conv1d_update` writes,
        so recovering it lets one call write every step's window.

        Raises when the view is not that dedup layout, which GDN target
        verify on ROCm requires.
        """
        if window_view.ndim != 4:
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY requires a rank-4 intermediate_conv_window."
            )
        num_slots, draft, dim, win = window_view.shape
        if draft != draft_token_num:
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY received an incompatible "
                f"draft dimension: expected {draft_token_num}, got {draft}."
            )
        shared_win = draft + win - 1
        stride_slot, stride_step, stride_dim, stride_win = window_view.stride()
        # Dedup layout aliases the step and window axes onto the shared-window
        # axis (both stride 1) and gives the dim axis the shared-window pitch.
        if (
            stride_step != 1
            or stride_win != 1
            or stride_dim != shared_win
            or stride_slot != dim * shared_win
        ):
            raise RuntimeError(
                "ATOM GDN TARGET_VERIFY requires SGLang's "
                "deduplicated sliding-window intermediate_conv_window "
                f"(shape={tuple(window_view.shape)} "
                f"stride={tuple(window_view.stride())})."
            )
        return window_view.as_strided(
            (num_slots, dim, shared_win),
            (dim * shared_win, shared_win, 1),
            window_view.storage_offset(),
        )

    def _spec_conv_slot_table(self, bs: int, device: torch.device) -> torch.Tensor:
        """`[bs, 1]` conv slot table; row i is batch position i, matching
        SGLang's `fused_conv_window_scatter_with_mask` source indexing."""
        cache = getattr(self, "_spec_conv_slot_cache", None)
        if cache is None:
            cache = {}
            self._spec_conv_slot_cache = cache
        key = (bs, device)
        table = cache.get(key)
        if table is None:
            table = torch.arange(bs, device=device, dtype=torch.int32).reshape(bs, 1)
            cache[key] = table
        return table

    def _spec_conv_accepted(self, bs: int, device: torch.device) -> torch.Tensor:
        """`num_accepted_tokens` of all ones: the conv kernel reads its initial
        history from column `num_accepted_tokens - 1`, and verify always starts
        from the committed live state at column 0."""
        cache = getattr(self, "_spec_conv_accepted_cache", None)
        if cache is None:
            cache = {}
            self._spec_conv_accepted_cache = cache
        key = (bs, device)
        accepted = cache.get(key)
        if accepted is None:
            accepted = torch.ones(bs, device=device, dtype=torch.int32)
            cache[key] = accepted
        return accepted

    def _spec_cu_seqlens(
        self, bs: int, draft_token_num: int, device: torch.device
    ) -> torch.Tensor:
        """`[bs + 1]` block boundaries, cached for CUDA graph address stability."""
        cache = getattr(self, "_spec_cu_seqlens_cache", None)
        if cache is None:
            cache = {}
            self._spec_cu_seqlens_cache = cache
        key = (bs, draft_token_num, device)
        cu_seqlens = cache.get(key)
        if cu_seqlens is None:
            cu_seqlens = torch.arange(
                0,
                (bs + 1) * draft_token_num,
                draft_token_num,
                device=device,
                dtype=torch.int32,
            )
            cache[key] = cu_seqlens
        return cu_seqlens


class GDNAttentionBackend:
    @staticmethod
    def get_name() -> str:
        return "ROCM_GDN_ATTENTION"

    @staticmethod
    def get_impl_cls() -> type[GatedDeltaNet]:
        return SGLangGatedDeltaNet


@dataclass(frozen=True)
class SGLangGDNForwardContext:
    """Precomputed ATOM forward-context state derived from SGLang metadata."""

    forward_batch: Any
    gdn_metadata: GDNAttentionMetadata | None
    kv_cache_data: dict[str, KVCacheTensor]
    context: Context
    num_tokens: int
    step: _GDNStep

    @staticmethod
    def _linear_attn_backend(attn_backend: Any) -> Any:
        return getattr(attn_backend, "linear_attn_backend", attn_backend)

    @staticmethod
    def _resolve_attn_backend(forward_batch: Any) -> Any:
        return resolve_attn_backend(forward_batch)

    @staticmethod
    def _patch_forward_batch_pools(forward_batch: Any, attn_backend: Any) -> None:
        for attr in ("token_to_kv_pool", "req_to_token_pool"):
            if getattr(forward_batch, attr, None) is None:
                pool = getattr(attn_backend, attr, None)
                if pool is not None:
                    try:
                        setattr(forward_batch, attr, pool)
                    except Exception:  # noqa: BLE001, S110
                        pass

    @staticmethod
    def _build_kv_cache_tensors(
        forward_batch: Any, attn_backend: Any
    ) -> dict[str, KVCacheTensor]:
        pool = resolve_mamba_req_pool(forward_batch, attn_backend)
        if pool is None or getattr(pool, "mamba_map", None) is None:
            try:
                from sglang.srt.model_executor.forward_context import (
                    get_req_to_token_pool,
                    has_forward_context,
                )

                if has_forward_context():
                    pool = get_req_to_token_pool()
            except Exception:  # noqa: BLE001 - forward context is optional
                pool = None
        if pool is None:
            return {}

        mamba_map = getattr(pool, "mamba_map", None)
        if not mamba_map:
            return {}

        states = [(layer_id, *_layer_states(pool, layer_id)) for layer_id in mamba_map]
        policy = _ensure_flydsl_policy(states[0][2], states[0][1])
        use_kv_view = bool(policy is not None and policy.decode)
        out: dict[str, KVCacheTensor] = {}
        for layer_id, conv, temporal in states:
            out[f"layer_{layer_id}"] = KVCacheTensor(
                layer_num=layer_id,
                k_cache=conv,
                v_cache=temporal.transpose(-1, -2) if use_kv_view else temporal,
                k_scale=None,
                v_scale=None,
                # Slot-addressed recurrent state, not paged KV -- see
                # `KVCacheTensor.per_request_state`.
                per_request_state=True,
            )
        return out

    @staticmethod
    def _build_context(forward_batch: Any) -> tuple[Context, int]:
        mode = forward_batch.forward_mode
        # TARGET_VERIFY is is_extend() by default, so it must be checked
        # first. DRAFT_EXTEND_V2 is not is_extend() unless
        # include_draft_extend_v2=True. Both are packed rectangles
        # (bs * draft tokens), not a seq_lens_sum prefill.
        is_draft_ext = bool(
            callable(getattr(mode, "is_draft_extend_v2", None))
            and mode.is_draft_extend_v2()
        )
        if mode.is_target_verify() or is_draft_ext:
            is_prefill = False
            num_tokens = int(forward_batch.positions.numel())
        elif mode.is_extend():
            is_prefill = True
            num_tokens = int(forward_batch.seq_lens_sum)
        else:
            is_prefill = bool(mode.is_prefill())
            num_tokens = int(forward_batch.batch_size)
        atom_config = get_current_atom_config()
        enable_dp_attention = bool(getattr(atom_config, "enable_dp_attention", False))
        global_forward_mode = getattr(forward_batch, "global_forward_mode", None)
        effective_forward_mode = (
            global_forward_mode if global_forward_mode is not None else mode
        )
        running_tokens_are_unified = not enable_dp_attention or bool(
            effective_forward_mode.is_decode_or_idle()
        )
        return (
            Context(
                positions=forward_batch.positions,
                is_prefill=is_prefill,
                is_dummy_run=mode.is_idle(),
                scheduled_bs=forward_batch.batch_size,
                running_bs=forward_batch.batch_size,
                # `num_tokens` is already this step's flat row count, so no
                # per-request multiplier is needed (nor available here).
                scheduled_tokens=num_tokens,
                running_tokens=num_tokens,
                running_tokens_are_unified=running_tokens_are_unified,
            ),
            num_tokens,
        )

    @staticmethod
    def _build_gdn_metadata(
        forward_batch: Any, linear_backend: Any
    ) -> GDNAttentionMetadata | None:
        mode = forward_batch.forward_mode
        if mode.is_target_verify():
            # TARGET_VERIFY runs SGLangGatedDeltaNet's own conv + SSM verify
            # (ReplaySSM, or with ATOM_ENABLE_REPLAYSSM=0 the batched path;
            # aiter's fused verify serves both) and needs no native GDN metadata.
            # Keep the outer ATOM context active for MoE, norms and collectives.
            return None

        bs = forward_batch.batch_size
        fm = getattr(linear_backend, "forward_metadata", None)
        query_start_loc = getattr(fm, "query_start_loc", None)
        idx = getattr(fm, "mamba_cache_indices", None)
        if query_start_loc is None or idx is None:
            reconstructed = reconstruct_linear_metadata(forward_batch, linear_backend)
            if reconstructed is None:
                return None
            query_start_loc, idx = reconstructed
            num_query_tokens = None
        else:
            # Extend only: SGLang's host sum of extend_seq_lens, i.e. the value
            # of query_start_loc[-1].
            num_query_tokens = fm.logical_num_tokens
        live_slots = idx
        device = query_start_loc.device
        # Decode cuda-graph: keep Hybrid's static buffers (already pad=-1 on
        # dead rows in ``_replay_metadata``). Cloning here bakes a throwaway
        # address into the full decode graph and Native GDN keeps writing the
        # capture-time slots → GPU fault under radix/extra_buffer recycle.
        # Prefill/extend is eager; pad-sentinel clone is fine there.
        if mode.is_decode_or_idle():
            # Never ``.to()`` / clone here — that bakes a throwaway address into
            # the full decode graph. Hybrid ``state_indices_list`` is already
            # int32 on device; ``_align_flydsl_decode_slots`` enforces the view.
            if query_start_loc.device != device:
                raise RuntimeError(
                    "GDN decode query_start_loc must already live on the Hybrid "
                    f"cuda-graph device ({device}), got {query_start_loc.device}"
                )
            idx = _align_flydsl_decode_slots(idx, bs)
        else:
            idx = idx.to(dtype=torch.int32, device=device)
            idx, query_start_loc = apply_gdn_pad_sentinels(
                forward_batch, idx, query_start_loc, mode, bs
            )
        common_kwargs = {
            "num_spec_decodes": 0,
            "num_spec_decode_tokens": 0,
            "spec_query_start_loc": None,
            "non_spec_query_start_loc": query_start_loc,
            "spec_state_indices_tensor": None,
            "non_spec_state_indices_tensor": idx,
            # SGLang owns the mamba slots on this path and never forks a
            # request's state, so the slots the state is read from are the ones
            # it is written to. GatedDeltaNet.forward indexes this
            # unconditionally, so leaving it at its `None` default makes the
            # non-verify path raise as soon as a GDN layer runs.
            "non_spec_state_indices_in_tensor": idx,
            "spec_sequence_masks": None,
            "spec_token_indx": None,
            "non_spec_token_indx": None,
            "num_accepted_tokens": None,
        }

        if mode.is_decode_or_idle():
            return GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=bs,
                num_decode_tokens=bs,
                num_actual_tokens=bs,
                has_initial_state=None,
                nums_dict=None,
                batch_ptr=None,
                token_chunk_offset_ptr=None,
                **common_kwargs,
            )

        if mode.is_extend():
            if replayssm_enabled():
                # Chunked prefill rewrites the checkpoint in place. The ring
                # cursor, shared by every GDN layer, has to drop the previous
                # tenant's records once per forward or the next verify folds
                # them on top of that new state.
                note_full_state_write(live_slots[:bs])
            # SGLang's seq_lens_sum includes cached prefix tokens for some
            # hybrid batches; GDN only receives the active query tokens.
            if num_query_tokens is None:
                # Reconstructed metadata has no host count.
                num_query_tokens = query_start_loc[-1].item()
            seq_sum = int(num_query_tokens)
            epl = forward_batch.extend_prefix_lens
            has_initial_state = None if epl is None else epl > 0
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(query_start_loc, seq_sum)
            )
            # GatedDeltaNet's prefill reads these once-per-step fields (#2534)
            # instead of casting per layer. The native builder fills them; a
            # None here makes the Triton prefill and the state write-back
            # fail. Read and write slots are the same.
            idx_i64 = idx.long()
            no_initial_state = None if has_initial_state is None else ~has_initial_state
            return GDNAttentionMetadata(
                num_prefills=bs,
                num_prefill_tokens=seq_sum,
                num_decodes=0,
                num_decode_tokens=0,
                num_actual_tokens=seq_sum,
                has_initial_state=has_initial_state,
                nums_dict=nums_dict,
                batch_ptr=batch_ptr,
                token_chunk_offset_ptr=token_chunk_offset_ptr,
                no_initial_state=no_initial_state,
                non_spec_state_indices_i64=idx_i64,
                non_spec_state_indices_in_i64=idx_i64,
                flydsl_prefill_metadata=_flydsl_prefill_metadata(
                    query_start_loc, forward_batch
                ),
                # SGLangGatedDeltaNet snapshots radix-cache states out of `h`.
                keep_intermediate_states=bool(
                    getattr(fm, "has_mamba_track_mask", False)
                ),
                **common_kwargs,
            )

        logger.warning(
            "SGLang GDN forward context: unsupported forward_mode=%s; GDN metadata skipped.",
            mode,
        )
        return None

    @classmethod
    def build(cls, forward_batch_or_metadata: Any) -> SGLangGDNForwardContext | None:
        from atom.plugin.sglang.runtime import (
            SGLangForwardBatchMetadata,
        )

        metadata = SGLangForwardBatchMetadata.build(forward_batch_or_metadata)
        if metadata is None or metadata.forward_batch is None:
            return None

        forward_batch = metadata.forward_batch
        attn_backend = cls._resolve_attn_backend(forward_batch)
        if attn_backend is None:
            logger.warning(
                "SGLang GDN forward context: no active SGLang attention backend; "
                "GDN metadata skipped."
            )
            return None

        cls._patch_forward_batch_pools(forward_batch, attn_backend)
        linear_backend = cls._linear_attn_backend(attn_backend)
        kv_cache_data = cls._build_kv_cache_tensors(forward_batch, linear_backend)
        if not kv_cache_data:
            return None

        gdn_metadata = cls._build_gdn_metadata(forward_batch, linear_backend)
        if gdn_metadata is None and not forward_batch.forward_mode.is_target_verify():
            return None

        context, num_tokens = cls._build_context(forward_batch)
        return cls(
            forward_batch=forward_batch,
            gdn_metadata=gdn_metadata,
            kv_cache_data=kv_cache_data,
            context=context,
            num_tokens=num_tokens,
            step=_GDNStep(forward_batch),
        )

    @classmethod
    @contextmanager
    def bind(cls, forward_batch_or_metadata: Any) -> Iterator[None]:
        forward_context = cls.build(forward_batch_or_metadata)
        if forward_context is None:
            yield
            return

        prev_kv = _forward_kv_cache_context.kv_cache_data
        current_context = get_forward_context()
        reuse_current_context = current_context.context is not None
        prev_attn_metadata = current_context.attn_metadata
        prev_context_kv = current_context.kv_cache_data
        active_kv = forward_context.kv_cache_data
        if reuse_current_context:
            active_kv = dict(prev_context_kv or {})
            active_kv.update(forward_context.kv_cache_data)
        step_token = _GDN_STEP.set(forward_context.step)
        try:
            set_kv_cache_data(active_kv)
            attn_md = (
                copy.copy(prev_attn_metadata)
                if reuse_current_context and prev_attn_metadata is not None
                else AttentionMetaData()
            )
            attn_md.gdn_metadata = forward_context.gdn_metadata
            if reuse_current_context:
                # SGLangPluginRuntime already created the cross-rank-consistent
                # Context and DPMetadata. Rebuilding it here would issue a second
                # CPU all-reduce only on ranks where GDN metadata exists; idle
                # ranks skip this binder and would never join that collective.
                # Preserve all outer attention fields while injecting GDN data.
                current_context.attn_metadata = attn_md
                current_context.kv_cache_data = active_kv
            else:
                set_forward_context(
                    attn_metadata=attn_md,
                    atom_config=get_current_atom_config(),
                    context=forward_context.context,
                    running_tokens_per_dp_rank=DPMetadata.gather_running_tokens(
                        get_current_atom_config().parallel_config,
                        forward_context.num_tokens,
                    ),
                )
            yield
        finally:
            _GDN_STEP.reset(step_token)
            if reuse_current_context:
                current_context.attn_metadata = prev_attn_metadata
                current_context.kv_cache_data = prev_context_kv
            else:
                reset_forward_context()
            set_kv_cache_data(prev_kv if prev_kv is not None else {})
