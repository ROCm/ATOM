# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/gpt_oss_triton_kernels_moe.py
# Copyright 2023 The vLLM team.
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from math import prod

import torch
import triton
import triton.language as tl
from aiter import ActivationType
from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
from aiter.ops.triton.utils._triton.arch_info import get_arch

from atom.utils import envs

if envs.ATOM_USE_TRITON_GEMM or envs.ATOM_USE_TRITON_MOE:
    from aiter.ops.triton.moe.moe_op_gemm_a4w4 import (
        moe_gemm_a4w4,
        mxfp4_quant,
    )
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import (
        get_kernel_config_gluon,
        moe_gemm_a8w4,
    )
    from aiter.ops.triton.moe.moe_op_gemm_a16w4 import (
        moe_gemm_a16w4,
    )
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp, downcast_to_static_fp8
    from aiter.ops.triton.utils.shuffle import shuffle_scale_moe

from atom.model_ops.moe import MoEActivationQuant


def _mx_scale_kwidth(act_quant) -> int:
    """K-groups per scale tile, which the CONSUMING KERNEL fixes -- not the arch.

    ``SWIZZLE_MX_SCALE`` names the tile but not its width, and the gfx1250
    kernels disagree on the width for the same "GFX1250_SCALE" label:

        moe_gemm_a8w4  (act FP8)  SCALE_KWIDTH = 4
        moe_gemm_a4w4  (act FP4)  SCALE_KWIDTH = 4
        moe_gemm_a16w4 (act BF16) SCALE_KWIDTH = 8

    and the triton kernel hardcodes ``GFX1250_SCALE_KWIDTH = 4`` for the two
    quantized-activation paths. CDNA4_SCALE (gfx950) is always 8 -- its
    unswizzle takes no width argument at all.

    Getting this wrong is SILENT: _shuffle_scale_tile_gfx1250 returns
    ``cols * preshuffle_factor`` either way, so a mismatched width is a
    different permutation at an identical shape, with nothing to assert on.

    Must stay in step with ``SCALE_KWIDTH`` in the gfx1250 gluon MoE kernels
    and ``GFX1250_SCALE_KWIDTH`` in the triton one. Branch A of
    ``_process_weight_layout_after_loading`` states the same rule inline; it
    only ever feeds a8w4/a4w4, so it can hardcode 4 on gfx1250.
    """
    if get_arch() != "gfx1250":
        return 8
    return 8 if act_quant == MoEActivationQuant.BF16 else 4


def _swizzle_mxfp4(
    w1,
    w1_scale,
    w2,
    w2_scale,
    w_dtype,
    N_1,
    K_1,
    N_2,
    K_2,
    TP=1,
    *,
    act_quant,
):
    """Weight swizzle for mxfp4 moe, used for aiter triton mxfp4 moe kernels.

    The arch -> SWIZZLE_MX_SCALE label decision lives in aiter
    (``shuffle_scale_moe(..., return_layout=True)``), but the scale WIDTH does
    not -- it belongs to whichever kernel ``act_quant`` selects, so it is
    passed explicitly. ``act_quant`` is keyword-only and has no default on
    purpose: a default would silently pick a width for a caller that forgot.
    """
    assert envs.ATOM_USE_TRITON_GEMM or envs.ATOM_USE_TRITON_MOE

    # Transposing for expected layout of aiter triton kernels
    w1_triton_layout = w1.transpose(-2, -1)
    w1_scale_triton_layout = w1_scale.transpose(-2, -1)
    w2_triton_layout = w2.transpose(-2, -1)
    w2_scale_triton_layout = w2_scale.transpose(-2, -1)

    # The divisibility bound is the chosen width, not a fixed 8: at kwidth 4
    # gfx1250 only needs K // 32 divisible by 4, so hardcoding 8 also dropped
    # shapes that could have been swizzled.
    scale_kwidth = _mx_scale_kwidth(act_quant)

    if N_1 % 32 == 0 and K_1 % (32 * scale_kwidth) == 0:
        w1_scale_triton_layout, w1_swizzle_layout = shuffle_scale_moe(
            w1_scale_triton_layout, return_layout=True, scale_kwidth=scale_kwidth
        )
    else:
        w1_swizzle_layout = None

    if N_2 % 32 == 0 and K_2 % (32 * scale_kwidth) == 0:
        w2_scale_triton_layout, w2_swizzle_layout = shuffle_scale_moe(
            w2_scale_triton_layout, return_layout=True, scale_kwidth=scale_kwidth
        )
    else:
        w2_swizzle_layout = None

    return (
        w1_triton_layout,
        w1_scale_triton_layout,
        w1_swizzle_layout,
        w2_triton_layout,
        w2_scale_triton_layout,
        w2_swizzle_layout,
    )


def routing_from_dispatched(
    dispatch_weights: torch.Tensor,
    dispatch_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    num_local_tokens: torch.Tensor | None,
    ep_scatter_geometry=None,
):
    """Build triton RoutingData / gather / scatter from mori-dispatched rows.
    Thin wrapper over aiter's ``ep_sort_routing``, which owns the sort itself
    (gating, histogram, scatter) because the EP path cannot use ``routing()``:
    that starts from router logits, but after the all-to-all the top-k choice is
    already made and the rows have been permuted across ranks. What stays here is
    the tile geometry, the ExptData allocation and the packaging -- shaped by
    three facts about the post-dispatch buffer:
    1. Rows are per-token: mori sends one copy per (token, destination rank), so
       a row carries the full top-k tuple with only *some* entries owned here.
       Non-local entries go to a sentinel bin that is sliced off the histogram,
       so the matmul schedules no block for them.
    2. The flat gate index must stay ``row * topk + slot``, because the matmul
       recovers the activation row as ``gather_idx // N_EXPTS_ACT``. Non-local
       entries are therefore **masked, never compacted** -- compacting would
       break that arithmetic and silently read the wrong rows.
    3. ``num_local_tokens`` is a device tensor and rows past it hold garbage from
       the over-allocated receive buffer. Masking them the same way keeps this
       function sync-free and its shapes static (so it stays cudagraph-safe).
       It is REQUIRED for a mori receive buffer: that always has M > R, so
       skipping the row mask would fold garbage rows into the histogram as live
       gates -- silently wrong rather than an error. Rows routed on this rank
       pass their real row count the same way: the sort clamps an id of -1
       into the map, so the id alone does not keep a pad row out. None only
       where every row is live.
    Returns ``(routing_data, gather_indx, scatter_indx, gate_valid, dst_row)`` --
    the first three match ``routing()``; ``gate_valid`` is the extra piece EP
    needs, since ``routing()`` never produces dead gates. ``dst_row`` is None
    unless ``ep_scatter_geometry`` asked for the combine-scatter map.
    """
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
        ep_sort_routing,
    )

    # The sort reads both flat, at row * topk + k: a column slice of a wider
    # buffer (routed columns ahead of a fused shared one) must be compacted.
    dispatch_ids = dispatch_ids.contiguous()
    dispatch_weights = dispatch_weights.contiguous()
    M, topk = dispatch_ids.shape
    device = dispatch_ids.device
    n_gates = M * topk

    # gate_valid is in flat gate order (row * topk + slot) -- the same layout
    # scatter_indx uses, so reduce_grouped's .view(-1, n_expts_act) lines up
    # slot-for-slot. A dead slot's sorted position is never written by the GEMM
    # (the sentinel keeps the matmul off it), so the reduce must be told to skip
    # it rather than sum uninitialized memory.

    # Same derivation as routing_torch. Note n_gates counts every gate slot while
    # only ~1/topk are live under EP, so this overstates real per-expert
    # occupancy and picks larger tiles than the work needs. That is a
    # perf/tiling concern, not correctness: the matmul wraps its gather with
    # `offs_x_m % hist[e]` and masks stores with `offs_m < hist[e]`, so a
    # mostly-empty tile recomputes a live row rather than reading garbage.
    #
    # Allocation-only (no kernel), and hoisted above the sort because
    # ep_sort_routing fills these buffers in the same launches as the histogram
    # and the scatter.
    global_num_experts = max(1, expert_map.numel() - 1)
    tokens_per_expt = max(1, n_gates // global_num_experts)
    block_m = max(16, min(triton.next_power_of_2(tokens_per_expt), 128))
    expt_data_bufs = _compute_expt_data_internal(
        num_local_experts, n_gates, block_m, device
    )
    token_offs_raw, token_offs_pad, block_pid_map, _blocks1, _BLOCK, _block_m_log2 = (
        expt_data_bufs
    )

    hist_full, topk_indx, gate_indx, gate_scal, gate_valid, dst_row = ep_sort_routing(
        dispatch_weights,
        dispatch_ids,
        expert_map,
        num_local_experts,
        num_local_tokens,
        M,
        topk,
        n_gates,
        expt_data_bufs,
        ep_scatter_geometry=ep_scatter_geometry,
    )
    # The tail bin holds the sentinel (non-local) count, which the matmul must
    # schedule no tile for.
    hist = hist_full[:num_local_experts]
    expt_data = ExptData(hist, token_offs_raw, token_offs_pad, block_pid_map)

    routing_data = RoutingData(
        block_m, gate_scal, hist, num_local_experts, topk, expt_data
    )
    return routing_data, topk_indx, gate_indx, gate_valid, dst_row


def _resize_cache(x: torch.Tensor, v: tuple[int, ...]) -> torch.Tensor:
    """
    Shrink the given tensor and apply the given view to it.  This is
    used to resize the intermediate fused_moe caches.
    """
    assert (
        prod(v) <= x.numel()
    ), f"{v} ({prod(v)}) <= {x.shape} ({x.numel()})"  # CUDAGRAPH unfriendly?
    return x.flatten()[: prod(v)].view(*v)


def _swiglu_limit_or_none(limit) -> float | None:
    """Translate ATOM's ``<= 0`` "off" sentinel into what aiter's _swiglu tests.

    ``fused_clamp_act_mul`` documents ``swiglu_limit: clamp threshold, to skip
    set <= 0``, and ``apply()`` leans on that sentinel: models that never set
    ``layer.swiglu_limit`` -- ``deepseek_v2`` (R1 / V3) and the Qwen family
    never mention it -- reach the kernels through
    ``getattr(layer, "swiglu_limit", 0.0)``.

    aiter's ``_swiglu`` tests ``if limit is not None``, so a 0.0 arrives as a
    REAL bound rather than "off": ``gelu = min(g, 0)`` and
    ``linear = clamp(l, -0, 0) == 0``, so ``s * linear`` is identically zero and
    the whole MoE layer outputs zeros -- silently, with no assert anywhere.

    ``None`` is the only value that skips both clips (and lets them compile
    away). See ROCm/ATOM#2046 review.
    """
    return limit if limit is not None and limit > 0 else None


def _gluon_fused_quant_supported(m, n, k, routing_data) -> bool:
    """Does the kernel ``moe_gemm_a8w4`` will pick support ``out_mx_quant``?

    Currently: always. Every launch site in ``moe_gemm_a8w4`` passes
    ``HAS_MX_OUT=out_mx_quant`` -- ``_moe_gemm_a8w4_decode_persistent_gluon``,
    ``_moe_gemm_a8w4_decode_gluon``, ``_moe_gemm_a8w4_prefill_gluon`` and the
    ``_moe_gemm_a8w4_triton`` fallback alike -- so the fused MXFP8 requant
    epilogue is available whichever one the selector lands on, and this guard
    no longer protects against anything. Kept as a conservative gate only; it
    can be dropped (see the ROCm/ATOM#2046 review).

    It used to matter: only the plain decode kernel implemented the epilogue,
    and an unsupported pick returned an allocated-but-never-written ``y_scale``
    with no assert on the aiter side -- silently wrong rather than an error.

    What aiter does still restrict, all of it through asserts (loud, not
    silent): ``split_k == 1``, GEMM1-style only (no ``scatter_indx``),
    ``N_out % 32 == 0``, and mutual exclusion with ``ep_scatter``.

    Two caveats about what this function actually tests:

    * ``persistent_iters <= 1`` is aiter's gate for folding the EP SCATTER into
      the epilogue -- only the two non-persistent gluon kernels have one, the
      persistent kernel writes back inside its N-tile loop -- and NOT its gate
      for ``HAS_MX_OUT``. Reusing it here only disables the requant fusion on
      the persistent decode kernel, which does in fact support it.
    * it calls ``get_kernel_config_gluon`` WITHOUT ``out_mx_quant``, while the
      real GEMM passes it, and that argument changes the config selected
      (``block_n`` is floored at 64 so ``OUT_BLOCK_N = BLOCK_N // 2 >= 32``).
      So the config predicted here is not necessarily the one the GEMM runs.

    ``block_m`` comes from ``routing_data`` (tokens-per-expert), NOT from a
    prefill/decode flag: a decode step at high enough concurrency raises
    ``block_m`` above 16 and lands on the prefill kernel. So anything derived
    from it must be recomputed per call, not cached per layer.
    """
    if routing_data is None or getattr(routing_data, "block_m", None) is None:
        return False
    return get_kernel_config_gluon(m, n, k, routing_data)["persistent_iters"] <= 1


# Pre-quantized activations. The caller already holds the (payload, e8m0) pair
# -- straight out of a quantizing dispatch or a routed-rows gather -- passed as
# `hidden_states` plus `x_scale`, so there is nothing to quantize and nothing to
# allocate: both go into the GEMM as views. The payload says which experts:
# packed e2m1 (uint8 / fp4x2) is MXFP4 for a4w4, fp8 is MXFP8 for a8w4.
MXFP4_DTYPES = (torch.uint8, torch.float4_e2m1fn_x2)


def _check_activations(hidden_states, x_scale) -> None:
    if x_scale is None:
        assert (
            hidden_states.dtype == torch.bfloat16
        ), f"activations without x_scale must be bf16, got {hidden_states.dtype}"
    else:
        assert hidden_states.dtype in (*MXFP4_DTYPES, torch.float8_e4m3fn), (
            "x_scale names the e8m0 rows of an MXFP4 (packed e2m1) or MXFP8 "
            f"payload, got {hidden_states.dtype}"
        )


def _fused_experts_silu_gugu(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    routing_data,
    gather_indx,
    scatter_indx,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_swizzle_layout,
    w2_swizzle_layout,
    a13_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    apply_router_weight_on_input: bool = False,
    gate_valid: torch.Tensor | None = None,
    preshuffled: bool | None = None,
    act_quant: MoEActivationQuant = MoEActivationQuant.BF16,
    y_out: torch.Tensor | None = None,
    ep_scatter=None,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused-SiLU MoE experts over GUGU (interleaved ``[gate, up]``) weights.

    Interleaved is the w4 kernels' native layout: ``_swiglu`` splits
    ``reshape(M, N // 2, 2)`` on the trailing axis, i.e. adjacent gate/up pairs,
    so a BLOCK_N tile carries both halves and the activation fuses into GEMM1's
    write-back. On a8w4 ``out_mx_quant=True`` folds the MXFP8 requant in with it,
    so the whole layer is two launches:

        MXFP8 quant -> GEMM1(a8w4, fused SiLU + MX requant) -> GEMM2(a8w4)

    against four on the GGUU path (GEMM1 -> fused_clamp_act_mul ->
    downcast_to_mxfp -> GEMM2), which needs the separate steps precisely because
    a tile there spans only gate *or* only up.

    ``alpha=1.0`` with ``swiglu_add_residual=False`` is plain SiLU
    (``s * linear``); GPT-OSS's ``s * (linear + 1)`` variant is NOT served here.

    a8w4 is the default. a4w4 -- selected by ``ATOM_USE_TRITON_MOE_A4W4`` or an
    MXFP4-activation checkpoint -- takes the SAME weights (both are w4), so it
    needs no extra weight prep or memory; it just costs one launch more, since
    ``moe_gemm_a4w4`` has no ``out_mx_quant`` and must re-quantise the
    intermediate separately. Measured on gfx950 that was 1.22-1.28x overall (see
    _test/ep_moe_bench_report.md): the a4w4 GEMMs are genuinely faster (halved
    weight traffic) but the doubled quant costs more than the GEMM saving.

    ``y_out``, when given, is where GEMM2's grouped reduction writes -- typically
    the leading rows of a taller caller-owned buffer, so the EP path can hand
    mori's combine a full-M tensor without copying this result into it. It is
    GEMM2's output only; GEMM1's intermediate is always kernel-allocated.

    ``ep_scatter`` replaces that reduction entirely: GEMM2 delivers its un-reduced
    rows into a peer combine-staging window and the sum happens in the EP combine,
    once every rank has delivered. Mutually exclusive with ``y_out`` -- one names a
    reduced output, the other says there is no local reduction to produce one.
    """
    assert hidden_states.ndim == 2
    _check_activations(hidden_states, x_scale)
    assert y_out is None or ep_scatter is None, (
        "y_out and ep_scatter are alternatives: the first names GEMM2's reduced "
        "output, the second says the rows leave unreduced"
    )

    gammas = routing_data.gate_scal if routing_data else None

    # Only gfx1250's gluon kernel consumes the WMMA-preshuffled weight; the
    # CDNA triton kernel takes a plain (E, K, N) weight.
    _preshuffled = (
        (get_arch() == "gfx1250") if preshuffled is None else bool(preshuffled)
    )

    _prequant = x_scale is not None
    if (
        envs.ATOM_USE_TRITON_MOE_A4W4
        or act_quant == MoEActivationQuant.FP4
        or hidden_states.dtype in MXFP4_DTYPES
    ):
        # a4w4 takes the preshuffled gfx1250 weight through `preshuffle_weights`
        # -- a different parameter name from a8w4's `preshuffled`, which is why
        # this branch used to assert it did not exist. It does, it asserts the
        # gluon backend, and it applies the same N*16 the decode view needs.
        #
        # `ep_scatter` likewise now exists on moe_gemm_a4w4, and both a4w4 gluon
        # kernels carry the DstRow/EP_SCATTER epilogue, so it fuses into GEMM2's
        # write-back rather than taking a standalone scatter_grouped pass.
        #
        # What a4w4 genuinely does NOT have is a static activation scale: its
        # signature is (x, w, x_scales, w_scales, bias, routing_data, ...) with
        # no x_static_scale/quant_static_scale. Passing a13_scale positionally
        # into `bias` is exactly the bug this branch had.
        assert a2_scale is None, (
            "moe_gemm_a4w4 has no static activation scale for GEMM2 (no "
            "x_static_scale / quant_static_scale in its signature), so a2_scale "
            "would be silently dropped."
        )
        assert a13_scale is None, (
            "moe_gemm_a4w4 has no static activation scale, so a13_scale would be "
            "silently dropped."
        )
        if _prequant:
            assert (
                hidden_states.dtype in MXFP4_DTYPES
            ), "the a4w4 experts take MXFP4 activations, got an MXFP8 payload"
            # Zero-copy: these are views of whatever produced them (for the mori
            # fp4 wire, the dispatch arena itself). moe_gemm_a4w4 takes the scale
            # strides explicitly, so x_scale may keep the transport's padded
            # arrival pitch -- it does NOT have to be contiguous.
            #
            # It also wants the e8m0 rows UNSWIZZLED, which is what they already
            # are: SWIZZLE_MX_SCALE applies to w_scales only.
            x_fp4 = hidden_states
        else:
            x_fp4, x_scale = mxfp4_quant(hidden_states)
        # Keyword-addressed from `bias` on: a4w4 has SIX parameters before
        # gather_indx where a8w4 has eight, so the a8w4 positional layout landed
        # routing_data on gather_indx and raised "got multiple values for
        # argument 'gather_indx'".
        _gemm1_kwargs = {
            "bias": w1_bias,
            "routing_data": routing_data,
            "preshuffle_weights": _preshuffled,
            "gather_indx": gather_indx,
            "gammas": gammas if apply_router_weight_on_input else None,
            "swizzle_mx_scale": w13_swizzle_layout,
            "apply_swiglu": True,
            "alpha": 1.0,
            "limit": _swiglu_limit_or_none(swiglu_limit),
            "swiglu_add_residual": False,
        }
        # out_mx_quant folds the intermediate's MXFP4 requant into GEMM1's
        # epilogue -- the launch a8w4 has always avoided -- returning exactly the
        # (packed e2m1, e8m0 scales) pair mxfp4_quant would have produced, bit
        # for bit.
        #
        # Gluon-only: moe_gemm_a4w4 asserts the gluon backend when out_mx_quant
        # is set, because the triton fallback has no such epilogue and would
        # silently write bf16. Hence the arch test rather than a plain True --
        # on anything but gfx1250 this path must keep the separate launch.
        #
        # NOTE it does not currently pay for itself. GEMM1 grows by more than
        # the launch it removes, measured twice and agreeing:
        #
        #   bench (layer03, ep4_conc2048_fake_eplb, --fuse-reduce-mori)
        #     M=2048  GEMM1 144.8 -> 164.8us to drop a 15.5us launch
        #             total 273.4 -> 279.7us
        #   serve (6-layer, mega fp4, decode), per layer invocation
        #     GEMM1 163.4 -> 188.4us (+25.0), quant 17.4 -> 0 (-17.4)
        #             net +7.6us
        #
        # Most likely the epilogue's extra live registers cost the whole GEMM
        # occupancy, and the packed tile leaves via per-thread stores where the
        # bf16 tile went out through TDM. Worth revisiting with a TDM store for
        # the packed tile and a config retune for the mx epilogue -- which is
        # why it stays wired up rather than being removed.
        _fuse_requant = get_arch() == "gfx1250"
        if _fuse_requant:
            interm_fp4, interm_scale = moe_gemm_a4w4(
                x_fp4, w1, x_scale, w13_scale, out_mx_quant=True, **_gemm1_kwargs
            )
        else:
            interm = moe_gemm_a4w4(x_fp4, w1, x_scale, w13_scale, **_gemm1_kwargs)
            interm_fp4, interm_scale = mxfp4_quant(interm)
        return moe_gemm_a4w4(
            interm_fp4,
            w2,
            interm_scale,
            w2_scale,
            bias=w2_bias,
            routing_data=routing_data,
            preshuffle_weights=_preshuffled,
            scatter_indx=scatter_indx,
            gammas=None if apply_router_weight_on_input else gammas,
            swizzle_mx_scale=w2_swizzle_layout,
            # Only GEMM2 feeds reduce_grouped, so the mask belongs here. GEMM1's
            # dead slots are already skipped by the sentinel histogram.
            gate_valid=gate_valid,
            y_out=y_out,
            ep_scatter=ep_scatter,
        )

    if _prequant:
        x_fp8 = hidden_states  # MXFP8 as it arrived, with its e8m0 x_scale
    else:
        x_fp8, x_scale = downcast_to_mxfp(hidden_states, torch.float8_e4m3fn, axis=-1)

    # GEMM1: SiLU(gate)*up fused into write-back.
    #
    # out_mx_quant folds the MXFP8 requant into GEMM1's epilogue, saving a whole
    # downcast_to_mxfp launch over the (M, intermediate) intermediate. The CDNA
    # triton kernel has always supported it. On gfx1250 only ONE of the three
    # gluon kernels does, so we must predict which one moe_gemm_a8w4 will pick
    # -- see _gluon_fused_quant_supported for why guessing is unsafe.
    #
    # Derive the shapes exactly as moe_gemm_a8w4 does: M from the gather index,
    # K from the (already fp8) activation, N from the weight -- x16 under the
    # preshuffled layout, whose last dim is N // 16. We pass no unpadded_N /
    # unpadded_K, so it applies no further adjustment.
    if get_arch() != "gfx1250":
        _fuse_requant = True
    else:
        _m = (
            gather_indx.shape[0] if gather_indx is not None else hidden_states.shape[-2]
        )
        _k = x_fp8.shape[-1]
        _n = w1.shape[-1] * 16 if _preshuffled else w1.shape[-1]
        _fuse_requant = _gluon_fused_quant_supported(_m, _n, _k, routing_data)
    interm = moe_gemm_a8w4(
        x_fp8,
        w1,
        x_scale,
        w13_scale,
        a13_scale,
        None,
        w1_bias,
        routing_data,
        gather_indx=gather_indx,
        gammas=gammas if apply_router_weight_on_input else None,
        swizzle_mx_scale=w13_swizzle_layout,
        apply_swiglu=True,
        alpha=1.0,
        limit=_swiglu_limit_or_none(swiglu_limit),
        swiglu_add_residual=False,
        out_mx_quant=_fuse_requant,
        out_dtype=torch.float8_e4m3fn if _fuse_requant else torch.bfloat16,
        preshuffled=_preshuffled,
    )
    if _fuse_requant:
        interm_fp8, interm_scale = interm
    else:
        interm_fp8, interm_scale = downcast_to_mxfp(
            interm, torch.float8_e4m3fn, axis=-1
        )

    return moe_gemm_a8w4(
        interm_fp8,
        w2,
        interm_scale,
        w2_scale,
        a2_scale,
        None,
        w2_bias,
        routing_data,
        scatter_indx=scatter_indx,
        gammas=None if apply_router_weight_on_input else gammas,
        swizzle_mx_scale=w2_swizzle_layout,
        preshuffled=_preshuffled,
        # Only GEMM2 feeds reduce_grouped, so the mask belongs here. GEMM1's
        # dead slots are already skipped by the sentinel histogram.
        gate_valid=gate_valid,
        y_out=y_out,
        ep_scatter=ep_scatter,
    )


@dataclass(frozen=True)
class RouteNorm:
    """An RMSNorm on each route before the router-weighted sum.

    GEMM2 then leaves one row per (token, route) instead of reducing them, and
    ``route_rmsnorm_weighted_sum`` combines them:
    ``out[t] = sum_k w[t, k] * bf16(rmsnorm_fp32(row(t, k)) * scale[e(t, k)])``.
    Amazon Ergo's experts, whose learned norm per expert sits between the
    expert and the sum, use it.
    """

    scale: torch.Tensor  # [E_local, K] fp32: each local expert's norm weight
    eps: float
    topk_ids: torch.Tensor  # [M, topk] global expert ids, as routed
    topk_weights: torch.Tensor  # [M, topk] the router's weights


# Adapted from vLLM's Ergo MoE finalize (vllm-project/vllm#71117,
# vllm/models/ergo/nvidia/ops/moe.py): it reads its rows through the scatter
# index of the triton routing instead of vLLM's permute map, and skips the
# routes another expert-parallel rank owns through the routing's gate-valid mask.
@triton.jit
def _route_rmsnorm_weighted_sum_kernel(
    rows_ptr,
    rows_stride,
    row_index_ptr,
    valid_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_VALID: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        gate = token * TOP_K + slot
        live = True
        if HAS_VALID:
            live = tl.load(valid_ptr + gate) != 0
        if live:
            row = tl.load(row_index_ptr + gate).to(tl.int64)
            expert = tl.load(topk_ids_ptr + gate)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            x = tl.load(rows_ptr + row * rows_stride + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(
                scales_ptr + expert * scales_stride + cols, mask=mask, other=0.0
            )
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + gate).to(tl.float32)
            acc += normed * weight
    tl.store(out_ptr + token * out_stride + cols, acc, mask=mask)


def route_rmsnorm_weighted_sum(
    rows: torch.Tensor,
    row_index: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    scales: torch.Tensor,
    eps: float,
    *,
    gate_valid: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[t] = sum_k w[t,k] * bf16(rmsnorm(rows[row_index[t,k]]) * scales[e])``
    in fp32 [T, H], where ``e`` is ``expert_map[topk_ids[t,k]]`` (the id itself
    without a map) and a route whose ``gate_valid`` is 0 is skipped.

    ``rows`` [R, H] bf16; ``row_index`` / ``gate_valid`` / ``topk_ids`` /
    ``topk_weights`` flat in gate order (``t * k + slot``); ``scales`` [E_local,
    H] fp32."""
    T, top_k = topk_ids.shape
    H = rows.shape[-1]
    if out is None:
        out = torch.empty(T, H, dtype=torch.float32, device=rows.device)
    if T == 0:
        return out
    assert rows.stride(-1) == 1 and scales.stride(-1) == 1 and out.stride(-1) == 1
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.float().contiguous()
    block = triton.next_power_of_2(H)
    # num_warps: about 8 elements a lane of a 64-lane wave. A sweep on MI355X
    # (num_warps 1-16; H 512-16384; 1-16384 tokens; 1/8 to all routes live) put
    # it within 17% of the best at every point, 1.4% on the geometric mean;
    # vLLM's fixed 8 was up to 2.3x off at small H.
    _route_rmsnorm_weighted_sum_kernel[(T,)](
        rows,
        rows.stride(0),
        row_index,
        gate_valid if gate_valid is not None else row_index,
        topk_ids,
        expert_map if expert_map is not None else topk_ids,
        topk_weights,
        scales,
        scales.stride(0),
        out,
        out.stride(0),
        H,
        eps,
        TOP_K=top_k,
        HAS_VALID=gate_valid is not None,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK=block,
        num_warps=max(1, min(16, block // 512)),
    )
    return out


def _fused_experts_relu2(
    hidden_states: torch.Tensor,
    w1,
    w2,
    routing_data,
    gather_indx,
    scatter_indx,
    *,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    act_quant: MoEActivationQuant,
    gate_valid: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    route_norm: RouteNorm | None,
) -> torch.Tensor:
    """Non-gated experts, ``down(relu(x @ up)^2)``: ``w1`` is the up projection
    alone, [E, K, N] as the a8w4 GEMM reads it, and both GEMMs take MXFP8
    activations. Without ``route_norm`` GEMM2 reduces the routes, weighted, into
    [M, K]. With it GEMM2 keeps one row per route and
    ``route_rmsnorm_weighted_sum`` combines them (fp32 [M, K])."""
    if act_quant != MoEActivationQuant.FP8:
        raise NotImplementedError(
            "ActivationType.Relu2 experts run on MXFP8 activations "
            f"(act_quant FP8) only, not {act_quant}"
        )
    # Imported here rather than under the module's ATOM_USE_TRITON_* gate: a
    # model whose experts only this path runs must not depend on that flag.
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

    if hidden_states.shape[0] == 0:
        return hidden_states.new_zeros(
            0,
            hidden_states.shape[-1],
            dtype=torch.float32 if route_norm is not None else hidden_states.dtype,
        )
    x_fp8, x_scale = downcast_to_mxfp(
        hidden_states.contiguous(), torch.float8_e4m3fn, axis=-1
    )
    # GEMM1: one bf16 row per route, in expert-sorted order.
    interm = moe_gemm_a8w4(
        x_fp8,
        w1,
        x_scale,
        w13_scale,
        routing_data=routing_data,
        gather_indx=gather_indx,
        out_dtype=torch.bfloat16,
    )
    # relu(x)^2 in fp32, rounded to bf16, then MXFP8 for GEMM2.
    interm = torch.relu(interm.float()).square_().to(torch.bfloat16)
    interm_fp8, interm_scale = downcast_to_mxfp(interm, torch.float8_e4m3fn, axis=-1)
    if route_norm is None:
        return moe_gemm_a8w4(
            interm_fp8,
            w2,
            interm_scale,
            w2_scale,
            routing_data=routing_data,
            scatter_indx=scatter_indx,
            gammas=routing_data.gate_scal,
            gate_valid=gate_valid,
            out_dtype=torch.bfloat16,
        )
    # GEMM2 without its scatter reduction: the route rows stay sorted.
    rows = moe_gemm_a8w4(
        interm_fp8,
        w2,
        interm_scale,
        w2_scale,
        routing_data=routing_data,
        out_dtype=torch.bfloat16,
    )
    return route_rmsnorm_weighted_sum(
        rows,
        scatter_indx,
        route_norm.topk_ids,
        route_norm.topk_weights,
        route_norm.scale,
        route_norm.eps,
        gate_valid=gate_valid,
        expert_map=expert_map,
    )


# This is a triton implementation of the fused_experts function
def triton_kernel_fused_experts(
    output_tensor: torch.Tensor,
    hidden_states: torch.Tensor,
    w1,  # Tensor or triton_kernels.Tensor
    w2,  # Tensor or triton_kernels.Tensor
    routing_data,  # RoutingData
    gather_indx,  # GatherIndx -> tensor
    scatter_indx,  # ScatterIndx -> tensor
    topk: int,
    activation: ActivationType = ActivationType.Silu,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w13_swizzle_layout: torch.Tensor | None = None,
    w2_swizzle_layout: torch.Tensor | None = None,
    a13_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    intermediate_cache: torch.Tensor | None = None,
    act_quant: MoEActivationQuant = MoEActivationQuant.BF16,
    # Select the fused-SiLU a8w4/a4w4 experts over GUGU (interleaved
    # [g0,u0,g1,u1,...]) w13, instead of the general path's GGUU ([gate|up]).
    # The caller is the authority: the layout was decided by
    # process_weights_after_loading, and nothing in the tensors themselves
    # distinguishes the two. Named for the TP condition that gates it in
    # Mxfp4MoEMethod, which is the only caller that passes it conditionally --
    # the EP callers pass True unconditionally and do run on CDNA, where
    # `preshuffled` resolves to False.
    use_triton_gfx1250_silu: bool = False,
    # Dead-gate mask from `routing_from_dispatched`: rows the all-to-all did
    # not route here, or rows past the real row count.
    gate_valid: torch.Tensor | None = None,
    # GUGU only. None = pick by arch (pre-shuffled only on gfx1250, where the
    # gluon kernel supports it). Overridable so the two weight layouts can be
    # A/B'd from one process: pre-shuffle is a pure layout change, so the same
    # source weights through either path must agree numerically, which validates
    # process_weights_after_loading's is_gfx1250 branch without needing a
    # reference implementation.
    preshuffled: bool | None = None,
    # GUGU only. Buffer GEMM2's grouped reduction writes into, in place of a
    # kernel-allocated one; may be a row-slice of a taller tensor. Distinct from
    # `output_tensor`, which the GGUU path resizes to (M, K) and which the GUGU
    # path ignores. The kernel asserts shape/dtype/device/last-dim-contiguity.
    y_out: torch.Tensor | None = None,
    # GUGU only. Deliver GEMM2's un-reduced rows to an EP combine-staging window
    # instead of reducing them locally (aiter's EpCombineScatter). Alternative to
    # y_out, not a companion.
    ep_scatter=None,
    # GUGU only. The e8m0 rows of `hidden_states` when it arrived already
    # MXFP4 (a4w4) or MXFP8 (a8w4); None: bf16, quantized here.
    x_scale: torch.Tensor | None = None,
    # ActivationType.Relu2 only. Normalize each route before the weighted sum
    # (see RouteNorm); GEMM2 then skips its reduction.
    route_norm: RouteNorm | None = None,
) -> torch.Tensor:
    _check_activations(hidden_states, x_scale)
    if activation == ActivationType.Relu2:
        # Non-gated experts: `w1` has no gate half, the activations are quantized
        # here per MX block, and the weights and their scales are read as stored.
        # `output_tensor` is not written, as on the GUGU path. The gated paths'
        # arguments that would change the result are refused, not dropped.
        assert not use_triton_gfx1250_silu and x_scale is None
        assert a13_scale is None and a2_scale is None, (
            "the Relu2 experts quantize their activations to MXFP8 per block; "
            "a static activation scale would be silently dropped"
        )
        assert w13_swizzle_layout is None and w2_swizzle_layout is None, (
            "the Relu2 experts read the MXFP4 weight scales unswizzled; a "
            "swizzle layout would be silently dropped"
        )
        assert not preshuffled, "the Relu2 experts read plain [E, K, N] weights"
        assert y_out is None and ep_scatter is None
        assert w1_bias is None and w2_bias is None
        assert not apply_router_weight_on_input
        return _fused_experts_relu2(
            hidden_states,
            w1,
            w2,
            routing_data,
            gather_indx,
            scatter_indx,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            act_quant=act_quant,
            gate_valid=gate_valid,
            expert_map=expert_map,
            route_norm=route_norm,
        )
    assert route_norm is None, "route_norm is wired through ActivationType.Relu2 only"
    assert w1_bias is None or w1_bias.dtype == torch.float32
    assert w2_bias is None or w2_bias.dtype == torch.float32

    # Shape check
    # Changes to weight handling before this function, therefore shape check change
    assert hidden_states.ndim == 2

    if use_triton_gfx1250_silu:
        # Sits ABOVE the shared preamble rather than inside the SiLU branch
        # below, because that preamble reads N out of `w1.shape[-1]` and sizes an
        # intermediate cache from it. Under GUGU the weight is the pre-shuffled
        # (E, K*16, N//16) view, so N would come out 16x too small -- and the
        # fused path allocates no intermediate cache and writes no caller-owned
        # output buffer anyway, so none of that setup applies.
        assert activation != ActivationType.Swiglu, (
            "GUGU fused experts implement plain SiLU (alpha=1, no residual). "
            "GPT-OSS-style SwiGLU needs alpha=1.702 / swiglu_add_residual=True "
            "and static per-tensor FP8 activations -- use the GGUU path."
        )
        return _fused_experts_silu_gugu(
            hidden_states,
            w1,
            w2,
            routing_data,
            gather_indx,
            scatter_indx,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            w13_swizzle_layout=w13_swizzle_layout,
            w2_swizzle_layout=w2_swizzle_layout,
            a13_scale=a13_scale,
            a2_scale=a2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            swiglu_limit=swiglu_limit,
            apply_router_weight_on_input=apply_router_weight_on_input,
            gate_valid=gate_valid,
            preshuffled=preshuffled,
            act_quant=act_quant,
            y_out=y_out,
            ep_scatter=ep_scatter,
            x_scale=x_scale,
        )

    assert y_out is None and ep_scatter is None and x_scale is None, (
        "y_out / ep_scatter / x_scale are only wired through the GUGU fused-SiLU "
        "path; the GGUU path writes its result into `output_tensor`."
    )

    # aiter kernels expect 2d inputs/outputs
    M, K = hidden_states.shape[-2:]
    E, _, N = w1.shape

    if global_num_experts == -1:
        global_num_experts = E

    half_N = N // 2

    if intermediate_cache is None:
        intermediate_cache = torch.empty(
            (M * topk, half_N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    # Add batch_dim to output buffer because matmul_ogs expects 3D output
    intermediate_cache = _resize_cache(intermediate_cache, (M * topk, half_N))

    output_tensor = _resize_cache(output_tensor, (M, K))

    gammas = routing_data.gate_scal if routing_data else None

    if activation == ActivationType.Swiglu:
        # SwiGLU (GPT OSS): fused activation with interleaved [gate, up] layout
        if act_quant == MoEActivationQuant.FP8:
            assert a13_scale is not None
            assert a2_scale is not None

            quant_dtype = torch.float8_e4m3fn
            if get_arch() == "gfx942":
                quant_dtype = torch.float8_e4m3fnuz

            hidden_states = downcast_to_static_fp8(hidden_states, a13_scale)
            interm_cache = moe_gemm_a8w4(
                hidden_states,
                w1,
                None,
                w13_scale,
                a13_scale,
                a2_scale,
                w1_bias,
                routing_data,
                gather_indx=gather_indx,
                gammas=gammas if apply_router_weight_on_input else None,
                swizzle_mx_scale=w13_swizzle_layout,
                out_dtype=quant_dtype,
                apply_swiglu=True,
                alpha=swiglu_alpha,
                limit=_swiglu_limit_or_none(swiglu_limit),
                swiglu_add_residual=True,
            )
            output_tensor = moe_gemm_a8w4(
                interm_cache,
                w2,
                None,
                w2_scale,
                a2_scale,
                None,
                w2_bias,
                routing_data,
                scatter_indx=scatter_indx,
                gammas=None if apply_router_weight_on_input else gammas,
                swizzle_mx_scale=w2_swizzle_layout,
            )
        else:
            interm_cache = moe_gemm_a16w4(
                hidden_states,
                w1,
                None,
                w13_scale,
                None,
                None,
                w1_bias,
                routing_data,
                gather_indx=gather_indx,
                gammas=gammas if apply_router_weight_on_input else None,
                swizzle_mx_scale=w13_swizzle_layout,
                apply_swiglu=True,
                alpha=swiglu_alpha,
                limit=_swiglu_limit_or_none(swiglu_limit),
                swiglu_add_residual=True,  # gpt-oss `(up + 1)`
            )
            output_tensor = moe_gemm_a16w4(
                interm_cache,
                w2,
                None,
                w2_scale,
                None,
                None,
                w2_bias,
                routing_data,
                scatter_indx=scatter_indx,
                gammas=None if apply_router_weight_on_input else gammas,
                swizzle_mx_scale=w2_swizzle_layout,
            )
    else:
        # SiLU (DeepSeek): concatenated [gate | up] layout, manual activation.
        # The activation precision selects the routed GEMM: MXFP4 activations
        # (a4w4) when act_quant is FP4, otherwise bf16 activations (a16w4).
        if act_quant == MoEActivationQuant.FP8:
            raise NotImplementedError(
                "SiLU activation with FP8 act_quant is not implemented in the "
                "triton MoE kernel. Only the SwiGLU branch supports FP8 "
                "activations (moe_gemm_a8w4)."
            )
        if act_quant == MoEActivationQuant.FP4:
            hidden_states_fp4, hidden_states_mx_scale = mxfp4_quant(hidden_states)
            raw_intermediate = moe_gemm_a4w4(
                hidden_states_fp4,
                w1,
                hidden_states_mx_scale,
                w13_scale,
                None,
                None,
                w1_bias,
                routing_data,
                gather_indx=gather_indx,
                gammas=gammas if apply_router_weight_on_input else None,
                swizzle_mx_scale=w13_swizzle_layout,
                apply_swiglu=False,
            )
        else:
            raw_intermediate = moe_gemm_a16w4(
                hidden_states,
                w1,
                None,
                w13_scale,
                None,
                None,
                w1_bias,
                routing_data,
                gather_indx=gather_indx,
                gammas=gammas if apply_router_weight_on_input else None,
                swizzle_mx_scale=w13_swizzle_layout,
                apply_swiglu=False,
            )

        raw_2d = raw_intermediate.view(M * topk, N)
        intermediate_cache = intermediate_cache.view(M * topk, half_N)
        fused_clamp_act_mul(
            raw_2d,
            out=intermediate_cache,
            swiglu_limit=swiglu_limit,
            activation="silu",
            dtype_quant=None,
        )

        if act_quant == MoEActivationQuant.FP4:
            intermediate_fp4, intermediate_mx_scale = mxfp4_quant(intermediate_cache)
            output_tensor = moe_gemm_a4w4(
                intermediate_fp4,
                w2,
                intermediate_mx_scale,
                w2_scale,
                None,
                None,
                w2_bias,
                routing_data,
                scatter_indx=scatter_indx,
                gammas=None if apply_router_weight_on_input else gammas,
                swizzle_mx_scale=w2_swizzle_layout,
            )
        else:
            output_tensor = moe_gemm_a16w4(
                intermediate_cache,
                w2,
                None,
                w2_scale,
                None,
                None,
                w2_bias,
                routing_data,
                scatter_indx=scatter_indx,
                gammas=None if apply_router_weight_on_input else gammas,
                swizzle_mx_scale=w2_swizzle_layout,
            )

        return output_tensor

    output_tensor = output_tensor.view(M, K)
    return output_tensor


# ---------------------------------------------------------------------------
# MegaMoE as transport only
# ---------------------------------------------------------------------------
def _mega_per_rank_size(mega) -> int:
    """Bytes of the symmetric window each peer owns.

    A pure read, deliberately: whoever builds the transport stamps this on at
    construction, where every rank is aligned and a barrier follows. There is no
    lazy fallback because the value comes from create_dev_comm(), which may be
    COLLECTIVE, and this path is entered per rank -- under
    ATOM_USE_TRITON_MOE_DECODE the Triton experts are picked from `is_prefill`,
    so a first-use read could have a subset of ranks enter it, and hang.
    """
    size = getattr(mega, "_atom_per_rank_size", None)
    if size is None:
        raise RuntimeError(
            "MegaMoE has no _atom_per_rank_size: whoever built this transport "
            "must stamp it on at construction, where all ranks are aligned "
            "(int(comm.create_dev_comm().per_rank_size)). Reading it lazily here "
            "would enter a possibly-collective call from a per-rank branch. See "
            "init_mega_transport in mori_v2_prepare_finalize.py."
        )
    return size


def _mega_combine_window(mega):
    """The combine staging window as one row-indexed [rows, hidden] bf16 view.

    Every peer's slot region sits at the same stride in the flat symmetric VA and
    the slot pitch is a power of two dividing that stride, so ONE row index
    ``pe*peer_rows + origin_lid*topk + k`` addresses any (peer, slot) pair -- the
    same collapse the fused GEMM2 epilogue performs in-kernel, handed out as a
    strided view so an ordinary kernel can store through it. The rows a peer does
    not own are never addressed, so the view needs no masking.

    Constant for the model -- arena offsets, peer stride, slot pitch all fixed at
    construction -- so it is built once per transport rather than per layer.

    Returns (view, peer_rows, max_tokens_per_rank, topk).
    """
    cached = getattr(mega, "_atom_combine_window", None)
    if cached is not None:
        return cached

    import torch
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import _from_gpu_ptr

    cfg = mega._config
    per_rank = _mega_per_rank_size(mega)
    slot_stride = cfg.combine_slot_stride_bytes
    if per_rank % slot_stride:
        raise RuntimeError(
            f"per_rank_size={per_rank} is not a multiple of the combine slot "
            f"stride {slot_stride}; a single row index cannot address both peer "
            "and slot"
        )
    peer_rows = per_rank // slot_stride
    slots = cfg.max_tokens_per_rank * cfg.topk
    # local_ptr is this rank's alias of comb_inp; step back to peer 0's.
    base = mega._arena.local_ptr("comb_inp") - cfg.rank * per_rank
    # Sized to end at the LAST peer's last slot, not at a round
    # world_size*peer_rows: the tail of that would run past the flat space.
    rows = (cfg.world_size - 1) * peer_rows + slots
    stride_elems = slot_stride // 2  # bf16 wire
    view = _from_gpu_ptr(base, (rows * stride_elems,), torch.bfloat16).as_strided(
        (rows, cfg.hidden_dim), (stride_elems, 1)
    )
    cached = (view, peer_rows, cfg.max_tokens_per_rank, cfg.topk)
    mega._atom_combine_window = cached
    return cached


def triton_mega_moe(
    mega,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_map: torch.Tensor,
    n_local_experts: int,
    w13_swizzle_layout=None,
    w2_swizzle_layout=None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    act_quant: MoEActivationQuant = MoEActivationQuant.BF16,
    recv_token_bound: int | None = None,
    m_eff: int | None = None,
) -> torch.Tensor:
    """One MoE layer over MegaMoE's transport, with the Triton/gluon experts.

    Functionally ``MegaMoEGfx1250.forward`` with its own grouped flydsl GEMM
    swapped for ours: dispatch, experts, fused combine. The transport half is
    MegaMoE's -- the same ``_dispatch`` and ``_combine``, so the same mori
    all-to-all and the same barrier-free reduce -- and only the expert GEMM in
    the middle differs.

    Written against MegaMoE's INTERNALS on purpose. The alternative is a public
    transport-only API on MegaMoE (dispatch / combine_scatter_target / combine),
    which is a change to aiter for ATOM's benefit; keeping the orchestration here
    means aiter stays untouched and this file owns the whole triton path, so the
    dispatch and combine underneath can later be replaced with our own without
    moving anything else. The cost is a binding to four private names --
    ``_dispatch``, ``_combine``, ``_arena``, ``_config`` -- checked below so an
    aiter refactor fails loudly here rather than silently misbehaving.

    ``recv_token_bound`` caps how many recv slots the experts are shown (the
    dispatch always fills a world*max_tokens_per_rank arena); ``m_eff`` narrows
    it further, and is the Triton-only second stage -- see MoriV2ModularKernel.

    GEMM2 delivers its un-reduced rows straight into the combine staging window,
    so there is no local reduction and no ``y_out``: the summing happens inside
    the combine once every rank has delivered.
    """
    from aiter.ops.triton.moe.moe_routing.routing import EpScatterGeometry
    from aiter.ops.triton.moe.reduce import EpCombineScatter

    for _name in ("_dispatch", "_combine", "_arena", "_config"):
        if not hasattr(mega, _name):
            raise RuntimeError(
                f"MegaMoE has no {_name!r}: this path drives the transport "
                "through its internals, which have moved. See triton_mega_moe."
            )

    recv_x, recv_w, recv_idx, total_recv, routing = mega._dispatch(
        hidden_states.contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        topk_ids.to(torch.int32).contiguous(),
    )

    # On a quantizing wire the payload arrives already MXFP4/MXFP8 and its e8m0
    # rows sit in the arena. Take them as a view: the experts consume the
    # transport's own buffers, with nothing quantized or allocated on arrival.
    x_scale = (
        mega._recv_dispatch_scales() if mega._config.is_quant_dispatch_wire else None
    )

    if recv_token_bound is not None:
        bound = min(int(recv_token_bound), recv_x.shape[0])
        recv_x, recv_w, recv_idx = recv_x[:bound], recv_w[:bound], recv_idx[:bound]
        if x_scale is not None:
            x_scale = x_scale[:bound]
    if m_eff is not None:
        m = min(int(m_eff), recv_x.shape[0])
        recv_x, recv_w, recv_idx = recv_x[:m], recv_w[:m], recv_idx[:m]
        if x_scale is not None:
            # Same rows, or the scales desynchronize from the payload.
            x_scale = x_scale[:m]

    view, peer_rows, max_tokens_per_rank, _topk = _mega_combine_window(mega)
    routing_data, gather_indx, scatter_indx, gate_valid, dst_row = (
        routing_from_dispatched(
            recv_w,
            recv_idx,
            expert_map,
            n_local_experts,
            total_recv,
            ep_scatter_geometry=EpScatterGeometry(
                src_token_map=routing.reverse_source_view,
                max_tokens_per_rank=max_tokens_per_rank,
                peer_rows=peer_rows,
            ),
        )
    )

    triton_kernel_fused_experts(
        None,
        recv_x,
        w1,
        w2,
        routing_data,
        gather_indx,
        scatter_indx,
        topk=routing_data.n_expts_act,
        use_triton_gfx1250_silu=True,
        w13_scale=w1_scale,
        w2_scale=w2_scale,
        w13_swizzle_layout=w13_swizzle_layout,
        w2_swizzle_layout=w2_swizzle_layout,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        swiglu_limit=swiglu_limit,
        gate_valid=gate_valid,
        act_quant=act_quant,
        x_scale=x_scale,
        ep_scatter=EpCombineScatter(out=view, dst_row=dst_row),
    )
    return mega._combine(routing)
