# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang TARGET_VERIFY using Native ReplaySSM.

Native MTP verify does not snapshot a full SSM state per draft token. It
appends (k, u, g) records and advances ``write_pos`` by the accepted count
after the step. SGLang's later ``fused_mamba_state_scatter_with_mask`` would
overwrite that checkpoint with a per-step snapshot, so once this path is
engaged the commit hook scatters only the conv window for the live slot.

The mamba radix cache (extra_buffer) needs a full state in the track slot at
each tracking boundary. The commit hook rebuilds that one from the checkpoint
and the records up to the tracked step (``replayssm_materialize``), so the
ring and the radix cache run together.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from atom.model_ops.fla_ops.replayssm import (
    flush_threshold_ok,
    replayssm_commit,
    replayssm_flush_wait,
    replayssm_materialize,
    resolve_replayssm_route,
)
from atom.utils import envs

logger = logging.getLogger(__name__)

_LOGGED = False


class ReplaySSMRuntime:
    """One layer-major record ring, with a cursor shared by every layer."""

    def __init__(self) -> None:
        self.write_pos: torch.Tensor | None = None
        self.bufs: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.flush_wait: str | None = None
        # `resolve_replayssm_route`, fixed with the ring like the window, for
        # the checkpoint dtype it was resolved with ("mm" only when
        # ATOM_REPLAYSSM_ROUTE asks for it).
        self.route: str | None = None
        self.ckpt_dtype: torch.dtype | None = None
        self.cache_len = 0
        self.max_query_len = 0
        self.vk_checkpoint = False
        self.engaged = False
        self.layer_major_bufs: tuple[torch.Tensor, ...] | None = None
        self.checked_temporal: torch.Tensor | None = None
        self.checked_layout: tuple[int, int, int, torch.dtype] | None = None

    def reset(self) -> None:
        self.write_pos = None
        self.bufs.clear()
        self.flush_wait = None
        self.route = None
        self.ckpt_dtype = None
        self.cache_len = 0
        self.max_query_len = 0
        self.vk_checkpoint = False
        self.engaged = False
        self.layer_major_bufs = None
        self.checked_temporal = None
        self.checked_layout = None


_RUNTIME = ReplaySSMRuntime()


def replay_runtime() -> ReplaySSMRuntime:
    return _RUNTIME


def reset_replay_runtime_for_tests() -> None:
    global _LOGGED
    _RUNTIME.reset()
    _LOGGED = False


def replayssm_enabled() -> bool:
    """Match Native: on for speculative serving unless the env forces it off.

    ``ATOM_ENABLE_REPLAYSSM=0`` runs the batched verify path or aiter's fused
    verify writing every step's state into ``intermediate_ssm``.
    ``ATOM_ENABLE_REPLAYSSM=1`` forces the ring even without server args
    (tests). Unset follows the server's speculative steps or algorithm
    (MTP, DFLASH, ...).

    The SGLang radix cache does not change the choice: the commit hook
    materializes the tracked step's state into the track slot itself.
    """
    override = envs.ATOM_ENABLE_REPLAYSSM
    if override is not None:
        return bool(override)
    return _server_is_speculative()


def _server_args() -> Any:
    try:
        from sglang.srt.runtime_context import get_server_args

        return get_server_args()
    except Exception:  # noqa: BLE001 - unit tests have no server
        return None


def _server_is_speculative() -> bool:
    args = _server_args()
    if args is None:
        return False
    if int(getattr(args, "speculative_num_steps", 0) or 0) > 0:
        return True
    algo = getattr(args, "speculative_algorithm", None)
    return algo is not None and str(algo).upper() not in ("", "NONE")


def server_draft_tokens() -> int | None:
    """The verify window SGLang resolved, which the launch command may leave out;
    None without speculation."""
    from sglang.srt.runtime_context import max_speculative_num_draft_tokens

    return max_speculative_num_draft_tokens()


def record_capacity(max_query_len: int) -> int:
    requested = int(envs.ATOM_REPLAYSSM_CACHE_LEN)
    needed = 2 * max_query_len
    cache_len = max(requested, needed)
    if not flush_threshold_ok(cache_len, max_query_len):
        raise RuntimeError(
            f"ReplaySSM cache_len={cache_len} is below 2*verify_window=" f"{needed}."
        )
    return cache_len


def prepare_layer(
    layer_num: int,
    pool: Any,
    *,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    max_query_len: int,
    activation: torch.Tensor,
    vk_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Allocate every layer once, then return this pool index's stable views.

    ``vk_checkpoint``: the pool stores ``[HV, V, K]`` and aiter's fused verify runs.
    """
    global _LOGGED
    install_sglang_replayssm_commit()
    # TARGET_VERIFY already called mamba2_layer_cache, which gets this index
    # through mamba2_layer_index and performs the layer's HiCache wait.
    layer_index = pool.mamba_map[layer_num]
    temporal = pool.mamba_pool.mamba_cache.temporal
    cache_len = record_capacity(max_query_len)
    if _RUNTIME.write_pos is not None and (
        _RUNTIME.max_query_len != max_query_len
        or _RUNTIME.cache_len != cache_len
        or _RUNTIME.vk_checkpoint != vk_checkpoint
    ):
        raise RuntimeError(
            "ReplaySSM verify window or ring layout changed after allocation."
        )
    layout = (num_v_heads, head_k_dim, head_v_dim, activation.dtype)
    if temporal is not _RUNTIME.checked_temporal or layout != _RUNTIME.checked_layout:
        # The pool fixes tensor metadata at construction; requests only change
        # its contents. Revalidate replacements without rebuilding ring shapes
        # at every layer. Keep a strong reference so object IDs cannot be reused.
        layers, slots = temporal.shape[:2]
        if tuple(temporal.shape[2:]) != layout[:3]:
            raise RuntimeError("ReplaySSM ring and checkpoint layouts must match.")
        shape = (layers, slots, num_v_heads, cache_len)
        if _RUNTIME.write_pos is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ReplaySSM record buffers must be allocated on the eager "
                    "TARGET_VERIFY warmup, before CUDA graph capture."
                )
            device, dtype = temporal.device, activation.dtype
            # Resolved before allocating, so a refused route leaves no ring.
            route = (
                "aiter fused"  # not a Triton route: the Triton verify does not run
                if vk_checkpoint
                else resolve_replayssm_route(
                    envs.ATOM_REPLAYSSM_ROUTE,
                    max_query_len=max_query_len,
                    num_v_heads=num_v_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                    ckpt_dtype=temporal.dtype,
                    record_dtype=dtype,
                    cache_len=cache_len,
                    # No SGLang serving run has been measured on "mm" yet: `auto`
                    # keeps the per-step choice; ATOM_REPLAYSSM_ROUTE=mm opts in.
                    auto_mm=False,
                )
            )
            _RUNTIME.write_pos = torch.zeros(slots, dtype=torch.int32, device=device)
            _RUNTIME.layer_major_bufs = (
                torch.zeros(*shape, head_k_dim, dtype=dtype, device=device),
                torch.zeros(*shape, head_v_dim, dtype=dtype, device=device),
                torch.zeros(*shape, dtype=torch.float32, device=device),
                torch.zeros(
                    layers, slots, num_v_heads, dtype=torch.int32, device=device
                ),
            )
            _RUNTIME.flush_wait = replayssm_flush_wait()
            _RUNTIME.route = route
            _RUNTIME.ckpt_dtype = temporal.dtype
            _RUNTIME.cache_len = cache_len
            _RUNTIME.max_query_len = max_query_len
            _RUNTIME.vk_checkpoint = vk_checkpoint
            _RUNTIME.engaged = True
            if not _LOGGED:
                _LOGGED = True
                logger.info(
                    "ReplaySSM enabled for SGLang GDN verify: cache_len=%d, "
                    "route=%s (ATOM_REPLAYSSM_ROUTE=%s), verify window=%d "
                    "(1 state slot per request, no per-draft SSM snapshot).",
                    cache_len,
                    _RUNTIME.route,
                    envs.ATOM_REPLAYSSM_ROUTE,
                    max_query_len,
                )
        elif (
            _RUNTIME.layer_major_bufs[0].shape != (*shape, head_k_dim)
            or _RUNTIME.layer_major_bufs[1].shape != (*shape, head_v_dim)
            or _RUNTIME.layer_major_bufs[0].dtype != activation.dtype
            or _RUNTIME.layer_major_bufs[0].device != temporal.device
            # The route was resolved for this checkpoint dtype.
            or temporal.dtype != _RUNTIME.ckpt_dtype
        ):
            raise RuntimeError(
                "ReplaySSM verify window or ring layout changed after allocation."
            )
        _RUNTIME.checked_temporal = temporal
        _RUNTIME.checked_layout = layout
    bufs = _RUNTIME.bufs.get(layer_index)
    if bufs is None:
        bufs = tuple(tensor[layer_index] for tensor in _RUNTIME.layer_major_bufs)
        _RUNTIME.bufs[layer_index] = bufs
    return (*bufs, _RUNTIME.write_pos, _RUNTIME.flush_wait)


def note_full_state_write(slot_idx: torch.Tensor) -> None:
    """A prefill just rewrote the checkpoint. Drop uncommitted records.

    Commit runs after verify, not before the next kernel, so the Native
    prefill sentinel (-1) would discard the first verify's accepts. Parking
    the cursor at 0 is the equivalent: the next verify folds nothing.

    Pad rows (< 0) are routed to a spare trailing entry rather than dropped
    with a boolean mask, whose size the host would have to read back.
    """
    write_pos = _RUNTIME.write_pos
    if write_pos is None or slot_idx.numel() == 0:
        return
    slots = int(write_pos.shape[0])
    rows = slot_idx.to(torch.int64).masked_fill(slot_idx < 0, slots)
    parked = torch.zeros(slots + 1, dtype=torch.bool, device=write_pos.device)
    parked.index_fill_(0, rows, True)
    write_pos.masked_fill_(parked[:slots], 0)


def install_sglang_replayssm_commit() -> None:
    """Advance the ring by the accepted count and skip the SSM snapshot scatter."""
    try:
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )
    except Exception:
        logger.exception("ReplaySSM commit patch was not installed")
        return
    if getattr(HybridLinearAttnBackend, "_atom_replayssm_commit", False):
        return
    original = HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    original_ple = HybridLinearAttnBackend._update_ple_state_after_mtp_verify

    def update_ple_state_after_mtp_verify(
        self,
        slot_idx,
        last_correct_step_indices,
        track_idx,
        steps_to_track,
        src_indices_raw=None,
    ):
        if src_indices_raw is None:
            original_ple(
                self, slot_idx, last_correct_step_indices, track_idx, steps_to_track
            )
        else:
            original_ple(
                self,
                slot_idx,
                last_correct_step_indices,
                track_idx,
                steps_to_track,
                src_indices_raw,
            )
        # Native's fallback already resolved physical live/track slots. Reuse
        # its post-scatter hook rather than translating the caller's IDs again.
        _commit_ple_after_verify(
            self._atom_ple_commit_model,
            slot_idx,
            last_correct_step_indices,
            track_idx,
            steps_to_track,
            spec_src_idx=src_indices_raw,
        )

    def update_mamba_state_after_mtp_verify(
        self,
        last_correct_step_indices: torch.Tensor,
        mamba_track_indices: torch.Tensor | None,
        mamba_steps_to_track: torch.Tensor | None,
        model: Any,
        req_pool_indices: torch.Tensor | None = None,
    ) -> None:
        if not _RUNTIME.engaged or _RUNTIME.write_pos is None:
            self._atom_ple_commit_model = model
            try:
                original(
                    self,
                    last_correct_step_indices,
                    mamba_track_indices,
                    mamba_steps_to_track,
                    model,
                    req_pool_indices,
                )
            finally:
                self._atom_ple_commit_model = None
            return
        _commit_accepted(
            self,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            model=model,
            req_pool_indices=req_pool_indices,
        )

    HybridLinearAttnBackend.update_mamba_state_after_mtp_verify = (
        update_mamba_state_after_mtp_verify
    )
    HybridLinearAttnBackend._update_ple_state_after_mtp_verify = (
        update_ple_state_after_mtp_verify
    )
    HybridLinearAttnBackend._atom_replayssm_commit = True


def _translate_mamba_indices(
    linear: Any, indices: torch.Tensor | None
) -> torch.Tensor | None:
    if indices is None:
        return None
    translate = getattr(linear, "_translate_mamba_indices", None)
    return translate(indices) if callable(translate) else indices


def _pp_spec_stable_rows_enabled() -> bool:
    try:
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            pp_spec_stable_rows_enabled,
        )
    except ImportError:
        return False
    return bool(pp_spec_stable_rows_enabled())


def _resolve_live_slot_indices(
    linear: Any,
    request_number: int,
    req_pool_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    if req_pool_indices is not None and _pp_spec_stable_rows_enabled():
        slots = linear.req_to_token_pool.get_mamba_indices(
            req_pool_indices[:request_number]
        )
        translated = _translate_mamba_indices(linear, slots)
        assert translated is not None
        return translated
    return linear.forward_metadata.mamba_cache_indices[:request_number]


def _commit_ple_after_verify(
    model: Any,
    slot_idx: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    track_idx: torch.Tensor | None,
    steps_to_track: torch.Tensor | None,
    *,
    spec_src_idx: torch.Tensor | None = None,
) -> None:
    target = getattr(model, "_atom_lm", model)
    if (
        getattr(target, "_atom_ple_conv_state", None) is None
        or getattr(target, "_atom_ple_ngram_state", None) is None
    ):
        return
    from atom.plugin.sglang.qwen4_exp_bridge import commit_ple_state_after_mtp_verify

    extra_kwargs = {"spec_src_idx": spec_src_idx} if spec_src_idx is not None else {}
    commit_ple_state_after_mtp_verify(
        model,
        slot_idx,
        last_correct_step_indices,
        track_idx=track_idx,
        steps_to_track=steps_to_track,
        **extra_kwargs,
    )


def _commit_accepted(
    backend: Any,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: torch.Tensor | None,
    mamba_steps_to_track: torch.Tensor | None,
    *,
    model: Any = None,
    req_pool_indices: torch.Tensor | None = None,
) -> None:
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    request_number = int(last_correct_step_indices.shape[0])
    if request_number == 0:
        return
    linear = backend.linear_attn_backend
    slot_idx = _resolve_live_slot_indices(linear, request_number, req_pool_indices)
    if slot_idx.dtype != torch.int32:
        slot_idx = slot_idx.to(torch.int32)
    track = mamba_track_indices is not None and mamba_steps_to_track is not None
    phys_track_indices = _translate_mamba_indices(linear, mamba_track_indices)
    if track:
        # Before the commit: the rebuild re-derives this step's record offset
        # from the cursor the commit is about to advance.
        _materialize_track_states(
            linear,
            slot_idx,
            phys_track_indices[:request_number],
            mamba_steps_to_track[:request_number],
        )
    # Chain verify: step index of the last accepted token, plus one, is the
    # accept count including the bonus. A full reject is -1 and commits 0.
    num_accepted = (last_correct_step_indices + 1).to(torch.int32)
    replayssm_commit(
        _RUNTIME.write_pos,
        slot_idx,
        num_accepted,
        _RUNTIME.max_query_len,
        _RUNTIME.cache_len,
    )
    mamba_caches = linear.req_to_token_pool.get_speculative_mamba2_params_all_layers()
    for conv_states, window in zip(
        mamba_caches.conv, mamba_caches.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            window,
            slot_idx,
            last_correct_step_indices,
        )
    if track:
        for conv_states, window in zip(
            mamba_caches.conv, mamba_caches.intermediate_conv_window
        ):
            fused_conv_window_scatter_with_mask(
                conv_states,
                window,
                phys_track_indices,
                mamba_steps_to_track,
            )
    target = getattr(model, "_atom_lm", model)
    if (
        getattr(target, "_atom_ple_conv_state", None) is not None
        and getattr(target, "_atom_ple_ngram_state", None) is not None
    ):
        spec_src_idx = (
            req_pool_indices[:request_number]
            if req_pool_indices is not None and _pp_spec_stable_rows_enabled()
            else None
        )
        _commit_ple_after_verify(
            model,
            slot_idx,
            last_correct_step_indices,
            phys_track_indices,
            mamba_steps_to_track,
            spec_src_idx=spec_src_idx,
        )


def _materialize_track_states(
    linear: Any,
    slot_idx: torch.Tensor,
    track_idx: torch.Tensor,
    steps: torch.Tensor,
) -> None:
    """Fold every layer into its radix track slot with the existing Native API."""
    ring = _RUNTIME.layer_major_bufs
    if ring is None or slot_idx.numel() == 0:
        return
    pool = linear.req_to_token_pool
    # Keep each live accessor's HiCache wait before reading the shared storage.
    for layer_num in pool.mamba_map:
        pool.mamba2_layer_index(layer_num)
    temporal = pool.mamba_pool.mamba_cache.temporal
    layers, slots = temporal.shape[:2]
    if temporal.shape[:2] != ring[0].shape[:2]:
        raise RuntimeError("ReplaySSM checkpoint and ring slot counts changed.")
    base = torch.arange(layers, device=slot_idx.device)[:, None] * slots
    # Unlike Native's live-only callers, the plugin can carry negative pad IDs.
    # Preserve them: adding a later layer's base must not turn -1 into a slot.
    src = torch.where(slot_idx >= 0, base + slot_idx, -1).flatten()
    dst = torch.where(track_idx >= 0, base + track_idx, -1).flatten()
    buf_k, buf_u, buf_g = ring[:3]
    if _RUNTIME.vk_checkpoint:
        # The state is a sum of k u^T, so its transpose is the same sum with the
        # two record buffers swapped.
        buf_k, buf_u = buf_u, buf_k
    replayssm_materialize(
        *(
            tensor.view(layers * slots, *tensor.shape[2:])
            for tensor in (temporal, buf_k, buf_u, buf_g)
        ),
        _RUNTIME.write_pos.repeat(layers),
        src,
        dst,
        steps.repeat(layers),
        _RUNTIME.max_query_len,
        # aiter's verify, the one that runs on a VK checkpoint, weights them so.
        suffix_weights=_RUNTIME.vk_checkpoint,
    )
