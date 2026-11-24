# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 as a TP1 P/D prefill producer: the decoder layer on fused
kernels, with the bits of the generic layer. The P/D router asks a producer for
one token, so its steps are prefills; a client asking it for more decodes here too.

A layer runs:

* its input norm as one kernel: the previous MoE layer's fold
  ``routed * 2 + shared``, the residual add, Gemma RMSNorm and the MXFP8 quant
  of the qkv input (``norm_mxfp8``);
* its MXFP8 GEMMs, from 1024 rows on the gfx950 8-wave kernel with preshuffled
  activation and weight scales where aiter's tuned row is that kernel
  (``psc_layout``: the scale producer and the GEMM agree on it by shape), run
  on M padded to 32 rows (``psc_rows``);
* o_proj's activation quant as one kernel (``linear_bf16``);
* a MoE layer's post-attention norm as one kernel: bf16 for the router, MXFP8
  for the shared expert and, from aiter's 4096-row MoE bucket, MXFP4 for the
  routed experts (``norm_moe_input``);
* the shared expert with SwiGLU-OAI fused into its MXFP8 quant, and the routed
  experts (``moe_ffn``). The pair (routed rows, shared output) goes to the next
  layer, whose input norm folds it; the stage's last layer and DSpark taps fold
  it themselves (``materialize``). Where aiter runs its reduce GEMM2 (from the
  4096-row bucket, ``route_bucket``) the routed rows are its four per-route rows,
  which the fold sums in moe_reduction's order; elsewhere, their sum.

Every op is an opaque custom op: the model runs under torch.compile even with
--enforce-eager. Kernels (``norm_mx``, ``mx8_quant``): ATOM's Triton build
(``tp1_triton``) or aiter's ``m3_tp1_prefill`` (`_load_ops`).
"""

import functools
import importlib
import logging

import torch
from torch import nn
from torch.library import Library

from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op


def _load_ops():
    """The fused norm / MXFP8 quant ops: ATOM's Triton port (`tp1_triton`, the
    default) or aiter's HIP build (`ATOM_M3_TP1_NORM_BACKEND=aiter`, needs
    ROCm/aiter#9049). Both take the same arguments and the same NORM_* sets."""
    try:
        if envs.ATOM_M3_TP1_NORM_BACKEND == "aiter":
            from aiter.ops import m3_tp1_prefill as ops
        else:
            from atom.model_ops.minimax_m3 import tp1_triton as ops
    except ImportError:  # no Triton, or an aiter without the m3_tp1 ops
        return None
    return ops


_K = _load_ops()


@functools.cache
def _aiter_moe_ops():
    """aiter's MiniMax-M3.1 TP1 MoE kernels (``aiter.ops.m3_tp1_moe``: moe_g2_p6,
    ...), or None. Apart from `_K`, which may be ATOM's Triton norms."""
    try:
        return importlib.import_module("aiter.ops.m3_tp1_moe")
    except ImportError:
        return None


logger = logging.getLogger("atom")

_LIB = Library("atom_m3tp1", "FRAGMENT")
_FP8 = torch.float8_e4m3fn
_E8M0 = torch.float8_e8m0fnu
_BF16 = torch.bfloat16
# The hidden size the fused norms are built and verified for (MiniMax-M3.1).
_HIDDEN = 6144
# Preshuffled scales from this M: below it the tuned rows are bmm / mxpsh kernels.
_PSC_MIN_M = 1024
# aiter's MoE tuning bucket (get_padded_M) from which its MiniMax-M3.1 rows run
# the reduce GEMM2, whose per-route rows the next norm sums.
_ROUTE_MIN_PADDED_M = 4096
_TOPK = 4


def kernels_available() -> bool:
    return _K is not None and bool(_K.is_supported())


def _deployment(atom_config) -> bool:
    """The switch is on for a TP1 P/D prefill producer."""
    from atom.kv_transfer.disaggregation.pd_producer import pd_producer_configured

    return (
        bool(envs.ATOM_M3_TP1_PREFILL)
        and atom_config.tensor_parallel_size == 1
        and pd_producer_configured(atom_config)
    )


def path_enabled(atom_config) -> bool:
    """`_deployment` with aiter's ops (a compile cache key factor)."""
    return _deployment(atom_config) and kernels_available()


def model_enabled(atom_config, hidden_size: int) -> bool:
    """Whether a MiniMax-M3 model runs its stage's layers here: `path_enabled`,
    hidden 6144, and no DP, DP attention, PCP, Ulysses SP, indexer CP or plugin
    mode (whose attention forward is patched). Logs when only the ops miss."""
    from atom.distributed.indexer_cp import indexer_cp_enabled
    from atom.plugin.prepare import is_plugin_mode

    if not _deployment(atom_config):
        return False
    if not kernels_available():
        backend = envs.ATOM_M3_TP1_NORM_BACKEND
        ops = "aiter's m3_tp1_prefill ops" if backend == "aiter" else "Triton"
        need = ops if _K is None else "a gfx950 GPU"
        logger.info(f"MiniMax-M3 TP1 prefill path off: it needs {need}")
        return False
    return (
        hidden_size == _HIDDEN
        and atom_config.parallel_config.data_parallel_size == 1
        and not atom_config.enable_dp_attention
        and atom_config.prefill_context_parallel_size == 1
        and atom_config.sequence_parallel_size == 1
        and not indexer_cp_enabled()
        and not is_plugin_mode()
    )


def moe_g2_ragged(pp_size: int) -> bool:
    """Whether MoE layers keep the second w2 copy aiter's ragged-tile GEMM2s
    read (+1.28 GB a layer): ATOM_M3_TP1_MOE_G2_P6 under PP (at PP1 the copies
    do not fit beside the weights) with aiter's moe_g2_p6 (and moe_g2_w8)."""
    if not envs.ATOM_M3_TP1_MOE_G2_P6 or pp_size == 1:
        return False
    ops = _aiter_moe_ops()
    if not hasattr(ops, "moe_g2_p6"):
        _log_once("MiniMax-M3 TP1 prefill: aiter has no moe_g2_p6, the v2 GEMM2 runs")
        return False
    if not hasattr(ops, "moe_g2_w8"):
        _log_once("MiniMax-M3 TP1 prefill: aiter has no moe_g2_w8, moe_g2_p6 runs")
    elif not hasattr(ops, "moe_sort"):
        _log_once(
            "MiniMax-M3 TP1 prefill: aiter has no moe_sort, the MoE sort runs apart"
        )
    return True


def moe_presort(layer, topk_ids: torch.Tensor, topk_weights: torch.Tensor, local):
    """aiter's one-launch MoE sort with moe_g2_w8's tile list, registered for the next
    fused_moe call, where the ragged GEMM2 runs (w2 copy, 128 experts, top-4, rows
    within moe_sort's and moe_g2_w8's reach); else None. aiter takes it only for its
    own block size and ``local``, and writes reverse rows past ``local`` as -1."""
    m, topk = topk_ids.shape
    ops = _aiter_moe_ops()
    if not (
        hasattr(layer, "w2_g2_weight")
        and hasattr(ops, "moe_sort")
        and layer.global_num_experts == 128
        and topk == _TOPK
        and m <= ops.MOE_SORT_MAX_TOKENS
        and ops.moe_g2_w8_serves(m, topk)
    ):
        return None
    from aiter.fused_moe import register_presorted_moe

    presort = ops.moe_sort(topk_ids, topk_weights, local)
    register_presorted_moe(presort)
    return presort


@functools.cache
def _log_once(msg: str) -> None:
    logger.info(msg)


def linear_supported(linear) -> bool:
    """A native MXFP8 1x32 linear without bias, its weight stored preshuffled
    for aiter's group32 GEMM (gfx950: ATOM_GROUP32_WEIGHT_PRESHUFFLE)."""
    return (
        getattr(linear, "native_a8_group_rows", None) == 1
        and not getattr(linear, "runs_bf16", False)
        and getattr(linear, "params_dtype", None) == _FP8
        and getattr(linear, "bias", None) is None
        and bool(envs.ATOM_GROUP32_WEIGHT_PRESHUFFLE)
    )


def mlp_supported(mlp) -> bool:
    """An MLP whose intermediate size tp1_swiglu's SwiGLU+MXFP8 tiles (I % 512)."""
    return (mlp.gate_up_proj.weight.shape[0] // 2) % 512 == 0


def _module(name: str) -> nn.Module:
    from atom.config import get_current_atom_config

    return get_current_atom_config().compilation_config.static_forward_context[name]


# ---------------------------------------------------------------------------
# MXFP8 linears
# ---------------------------------------------------------------------------


def scale_rows(m: int) -> int:
    """Rows of an activation's e8m0 scales: padded to 256, as the w4 layout is."""
    return (m + 255) // 256 * 256


def want_w4_scales(*linears) -> None:
    """Have these linears keep a copy of their weight scales in aiter's
    ``shuffle_scale`` layout from load on (``weight_scale_w4``, N x K/32 bytes
    each), which the 8-wave GEMM loads straight into VGPRs."""
    for linear in linears:
        linear.mxfp8_w4_scales = True


@functools.lru_cache(maxsize=8192)
def _psc_row(m: int, n: int, k: int) -> tuple[int, int] | None:
    """(waves_per_eu, xcd_swizzle) of aiter's tuned row for this GEMM when it is
    an unsplit 8-wave MXFP8 tile, else None."""
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import parse_mxfp8_8wave_kernel_name

    row = op.get_mxscale_bpreshuffle_config(m, n, k, "1x32")
    cfg = None if row is None else parse_mxfp8_8wave_kernel_name(str(row["kernelName"]))
    if cfg is None or cfg["n_split"] != 1:
        return None
    return cfg["waves_per_eu"], cfg["xcd_swizzle"]


def psc_layout(m: int, n: int, k: int) -> bool:
    """Whether an [m, k] activation for an n-row MXFP8 weight carries its scales
    in aiter's ``shuffle_scale`` layout rather than row-major."""
    return (
        m >= _PSC_MIN_M
        and n % 32 == 0
        and k % 256 == 0
        and _psc_row(m, n, k) is not None
    )


def psc_rows(m: int) -> int:
    """Rows the 8-wave GEMM runs for an m-row activation: m padded to 32, so it
    never sees a partial 32-row scale group (aiter without ROCm/aiter#9040
    drops that group's scales). The rows past m are garbage the caller drops."""
    return (m + 31) // 32 * 32


def _empty_rows(m: int, k: int, dtype, device) -> torch.Tensor:
    """[m, k] whose storage holds psc_rows(m) rows, for the 8-wave GEMM."""
    return torch.empty((psc_rows(m), k), dtype=dtype, device=device)[:m]


def _psc_rows_view(t: torch.Tensor) -> torch.Tensor:
    """An [m, k] activation as psc_rows(m) rows: a view when its storage holds
    them (`_empty_rows`), else a padded copy."""
    m, k = t.shape
    rows = psc_rows(m)
    if rows == m:
        return t
    end = (t.storage_offset() + rows * k) * t.element_size()
    if t.is_contiguous() and t.untyped_storage().nbytes() >= end:
        return t.as_strided((rows, k), (k, 1))
    padded = t.new_empty((rows, k))
    padded[:m] = t
    return padded


def _empty_mxfp8(m: int, k: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """e4m3 [m, k] (storage for psc_rows(m) rows) and its e8m0 scale bytes
    [scale_rows(m), k/32]."""
    return (
        _empty_rows(m, k, _FP8, device),
        torch.empty((scale_rows(m), k // 32), dtype=torch.uint8, device=device),
    )


def gemm_mxfp8(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_w4: torch.Tensor,
) -> torch.Tensor:
    """[m, k] e4m3 x the preshuffled MXFP8 weight -> bf16 [m, n]; ``xs`` holds
    the scales in the layout ``psc_layout`` names for the shape. The 8-wave
    GEMM runs psc_rows(m) rows; the first m are returned."""
    m, k = xq.shape
    n = weight.shape[0]
    if psc_layout(m, n, k):
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import flydsl_mxfp8_8wave_gemm

        waves_per_eu, xcd_swizzle = _psc_row(m, n, k)
        return flydsl_mxfp8_8wave_gemm(
            _psc_rows_view(xq),
            weight,
            xs.view(-1).view(_E8M0),
            weight_scale_w4,
            torch.empty((psc_rows(m), n), dtype=_BF16, device=xq.device),
            waves_per_eu=waves_per_eu,
            xcd_swizzle=xcd_swizzle,
        )[:m]
    from aiter import gemm_a8w8_blockscale

    return gemm_a8w8_blockscale(
        xq, weight, xs[:m].view(_E8M0), weight_scale, dtype=_BF16, isBpreshuffled=True
    )


def quant_mxfp8(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`quantize_fp8` of a contiguous [m, k] bf16 activation for an n-row weight,
    in one kernel."""
    m, k = x.shape
    xq, xs = _empty_mxfp8(m, k, x.device)
    if m:
        _K.mx8_quant(x, xq, xs, psc_layout(m, n, k))
    return xq, xs


def _linear_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_w4: torch.Tensor,
) -> torch.Tensor:
    xq, xs = quant_mxfp8(x.contiguous(), weight.shape[0])
    return gemm_mxfp8(xq, xs, weight, weight_scale, weight_scale_w4)


def _linear_bf16_fake(x, weight, weight_scale, weight_scale_w4):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=_BF16)


def _linear_q(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_w4: torch.Tensor,
) -> torch.Tensor:
    return gemm_mxfp8(xq, xs, weight, weight_scale, weight_scale_w4)


def _linear_q_fake(xq, xs, weight, weight_scale, weight_scale_w4):
    return xq.new_empty((xq.shape[0], weight.shape[0]), dtype=_BF16)


linear_bf16 = direct_register_custom_op(
    "linear_bf16", _linear_bf16, [], _linear_bf16_fake, target_lib=_LIB
)
linear_q = direct_register_custom_op(
    "linear_q", _linear_q, [], _linear_q_fake, target_lib=_LIB
)


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------


def route_bucket(m: int) -> bool:
    """Whether a MoE call of m rows may hand on per-route rows; the MoE op
    records whether it did (`_ROUTE_MODE`)."""
    from aiter.fused_moe import get_padded_M

    return get_padded_M(m) >= _ROUTE_MIN_PADDED_M


# get_padded_M(m) -> whether moe_ffn handed on route rows. A reader runs after the
# moe_ffn whose output it takes; Inductor may move the rest, all storing the same value.
_ROUTE_MODE: dict[int, bool] = {}


def _routed_input(routed: torch.Tensor, m: int, h: int):
    """``routed`` [m, 4, h] as norm_mx reads it: (whether the route rows are
    summed first, the rows or their sum in the first m * h elements)."""
    from aiter.fused_moe import get_padded_M

    if _ROUTE_MODE.get(get_padded_M(m), False):
        return True, routed
    return False, routed.view(-1)[: m * h].view(m, h)


def _norm_mxfp8(
    x: torch.Tensor,
    shared: torch.Tensor | None,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    n_out: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Residual add + Gemma RMSNorm + MXFP8 quant for an n_out-row weight ->
    (residual out, e4m3, e8m0). With ``shared``, ``x`` is a MoE layer's routed
    rows (`moe_ffn`) and the added hidden state is ``routed * 2 + shared``."""
    m, h = residual.shape
    res_out = torch.empty_like(residual)
    xq, xs = _empty_mxfp8(m, h, residual.device)
    if m:
        flags = _K.NORM_INPUT_MX8
        if shared is not None:
            routes, x = _routed_input(x, m, h)
            flags = _K.NORM_RED4_FOLD_MX8 if routes else _K.NORM_FOLD_MX8
        _K.norm_mx(
            flags,
            x.contiguous(),
            shared,
            residual.contiguous(),
            weight,
            res_out,
            None,
            xq,
            xs,
            None,
            None,
            eps,
            m,
            h,
            psc_layout(m, n_out, h),
        )
    return res_out, xq, xs


def _norm_mxfp8_fake(x, shared, residual, weight, eps, n_out):
    m, h = residual.shape
    return (
        torch.empty_like(residual),
        residual.new_empty((m, h), dtype=_FP8),
        residual.new_empty((scale_rows(m), h // 32), dtype=torch.uint8),
    )


norm_mxfp8 = direct_register_custom_op(
    "norm_mxfp8", _norm_mxfp8, [], _norm_mxfp8_fake, target_lib=_LIB
)


def _norm_moe_input(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    n_out: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Residual add + Gemma RMSNorm -> (bf16 for the router and the routed
    experts, residual out, MXFP8 e4m3 and e8m0 for the shared expert's n_out-row
    gate_up, and in a `route_bucket` the routed experts' MXFP4 input: aiter's
    per-1x32 codes and row-major e8m0 scales)."""
    m, h = residual.shape
    dev = residual.device
    normed = torch.empty_like(residual)
    res_out = torch.empty_like(residual)
    q8, s8 = _empty_mxfp8(m, h, dev)
    q4 = torch.empty((m, h // 2), dtype=torch.uint8, device=dev)
    s4 = torch.empty((m, h // 32), dtype=torch.uint8, device=dev)
    if m:
        fp4 = route_bucket(m)
        _K.norm_mx(
            _K.NORM_POST_BF16_MX8_MX4 if fp4 else _K.NORM_POST_BF16_MX8,
            x.contiguous(),
            None,
            residual.contiguous(),
            weight,
            res_out,
            normed,
            q8,
            s8,
            q4 if fp4 else None,
            s4 if fp4 else None,
            eps,
            m,
            h,
            psc_layout(m, n_out, h),
        )
    return normed, res_out, q8, s8, q4, s4


def _norm_moe_input_fake(x, residual, weight, eps, n_out):
    m, h = residual.shape
    return (
        torch.empty_like(residual),
        torch.empty_like(residual),
        residual.new_empty((m, h), dtype=_FP8),
        residual.new_empty((scale_rows(m), h // 32), dtype=torch.uint8),
        residual.new_empty((m, h // 2), dtype=torch.uint8),
        residual.new_empty((m, h // 32), dtype=torch.uint8),
    )


norm_moe_input = direct_register_custom_op(
    "norm_moe_input", _norm_moe_input, [], _norm_moe_input_fake, target_lib=_LIB
)


def _materialize(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """A MoE layer's hidden output ``bf16(routed * 2 + shared)`` from its routed
    rows (`moe_ffn`) and shared output (the stage's last layer, DSpark taps)."""
    m, h = shared.shape
    out = torch.empty_like(shared)
    if m:
        routes, routed = _routed_input(routed, m, h)
        _K.norm_mx(
            _K.NORM_RED4_FOLD_H if routes else _K.NORM_FOLD_H,
            routed,
            shared,
            None,
            None,
            None,
            out,
            None,
            None,
            None,
            None,
            0.0,
            m,
            h,
            False,
        )
    return out


def _materialize_fake(routed, shared):
    return torch.empty_like(shared)


materialize = direct_register_custom_op(
    "materialize", _materialize, [], _materialize_fake, target_lib=_LIB
)


# ---------------------------------------------------------------------------
# FFN
# ---------------------------------------------------------------------------


def mlp_forward(mlp, q8: torch.Tensor, s8: torch.Tensor) -> torch.Tensor:
    """MiniMaxM3MLP on an MXFP8 input: gate_up -> SwiGLU+MXFP8 -> down."""
    from atom.model_ops.minimax_m3.tp1_swiglu import (
        swiglu_oai_mxfp8,
        swiglu_oai_mxfp8_w4,
    )

    gu, dn = mlp.gate_up_proj, mlp.down_proj
    gate_up = gemm_mxfp8(q8, s8, gu.weight, gu.weight_scale, gu.weight_scale_w4)
    m, inter = gate_up.shape[0], gate_up.shape[1] // 2
    swiglu = (
        swiglu_oai_mxfp8_w4
        if psc_layout(m, dn.weight.shape[0], inter)
        else swiglu_oai_mxfp8
    )
    y, s = swiglu(gate_up, mlp.swiglu_alpha, mlp.swiglu_beta, mlp.swiglu_limit)
    return gemm_mxfp8(y, s, dn.weight, dn.weight_scale, dn.weight_scale_w4)


def _mlp(q8: torch.Tensor, s8: torch.Tensor, layer_name: str) -> torch.Tensor:
    return mlp_forward(_module(layer_name), q8, s8)


def _mlp_fake(q8, s8, layer_name):
    return q8.new_empty(q8.shape, dtype=_BF16)


mlp = direct_register_custom_op("mlp", _mlp, [], _mlp_fake, target_lib=_LIB)


def _moe_ffn(
    x: torch.Tensor,
    q8: torch.Tensor,
    s8: torch.Tensor,
    q4: torch.Tensor,
    s4: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One MoE layer's (routed rows [M, 4, H], shared expert's output [M, H]):
    the four per-route rows where the MoE records route mode for the bucket,
    else their top-k sum in the first M * H elements. The routed scale (2) and
    the sum are the consumer's."""
    from aiter.fused_moe import get_padded_M

    moe = _module(layer_name)
    m, h = x.shape
    routes = torch.empty((m, _TOPK, h), dtype=_BF16, device=x.device)
    shared = mlp_forward(moe.shared_experts, q8, s8)
    fp4 = route_bucket(m)
    _ROUTE_MODE[get_padded_M(m)] = moe.experts.forward_tp1_routes(
        x,
        router_logits,
        q4.view(torch.float4_e2m1fn_x2) if fp4 else None,
        s4.view(_E8M0) if fp4 else None,
        routes,
        allow_routes=fp4,
    )
    return routes, shared


def _moe_ffn_fake(x, q8, s8, q4, s4, router_logits, layer_name):
    return x.new_empty((x.shape[0], _TOPK, x.shape[1])), torch.empty_like(x)


moe_ffn = direct_register_custom_op(
    "moe_ffn", _moe_ffn, [], _moe_ffn_fake, target_lib=_LIB
)
