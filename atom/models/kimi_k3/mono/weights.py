# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The loaded K3 layer tensors the mono kernels read.

Almost nothing is copied: a kernel reads a parameter where the original model
keeps it, so a layout the kernels were not written for is refused here rather
than read wrong. Every tensor is checked against the shape and dtype the kernels
assume for the rank's shard.

Two groups are the exception, and each says why:

* four small vectors the kernels read as fp32 that the model holds in bf16 (the
  causal-conv weights, ``A_log``, ``dt_bias``, the router's correction bias) --
  together under 100 KB a layer;
* the latent MoE's down- and up-projections. An MXFP4 checkpoint quantizes both
  at load while the kernels' latent GEMVs are bf16, so they are dequantized once
  here (``layouts`` undoes AITER's two shuffles first). This is the port's whole
  weight budget: ~58 MB a mono layer, ~4 GB a rank over K3's KDA layers. A
  deployment that cannot spare it has to turn mono off, not run it degraded. A
  bf16 checkpoint has no scale: its down-projection is bound as is, and only the
  up-projection's rank band is copied (that is the whole cost there).

The dense projections (the fused KDA in-projection, ``f_b``, ``o_proj`` and the
shared experts) are read in place either way: plain bf16, or their ``ptpc_fp8``
planes (``preshuffle``) when ATOM's online quant made them FP8, which
``_dense`` checks. Dequantizing them would cost ~150 MB a layer, and
excluding them from the quant keeps their GEMMs bf16 on every step production
serves, prefill included.

What is *not* copied is everything large: the expert planes (1.2 GB and 616 MB a
layer) and their E8M0 scales are read exactly where ``FusedMoE`` left them.
``moe_shuffle_scale`` on gfx950 is ``aiter.ops.shuffle.shuffle_scale``, whose
permutation is the one ``atom.mono.device.mx.scale_index`` indexes a byte of --
the same layout the MoE kernel's scale readers were written for. That holds only
for the non-interleaved gate/up layout, so ``is_guinterleave`` is checked.
"""

import logging
from dataclasses import dataclass

import torch

from atom.models.kimi_k3.mono.config import (
    ATTN_RES_BLOCK,
    EXPERTS,
    HEAD_DIM,
    HIDDEN,
    LATENT,
    TOPK,
    Dims,
    layer_block,
)
from atom.models.kimi_k3.mono.kernels.stages import mla_post_plan as mla
from atom.models.kimi_k3.mono.layouts import (
    SCALE_GROUP_ALIGN,
    SCALE_ROW_ALIGN,
    unshuffle_scale,
    unshuffle_weight,
)
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.weights.layer import linear_ptpc_fp8

logger = logging.getLogger("atom")

BF16 = torch.bfloat16
F32 = torch.float32
FP8 = torch.float8_e4m3fn
# an E8M0 scale covers this many weight elements along K
MX_GROUP = 32


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise MonoUnsupported(what)


def _eps(norm, name: str) -> float:
    """An RMSNorm's epsilon. ATOM's ``RMSNorm`` calls it ``eps`` while K3's own
    ``KimiRMSNormGated`` calls it ``variance_epsilon``, and the kernels bake it
    into a build key -- so read it one way everywhere rather than per site."""
    for attr in ("variance_epsilon", "eps"):
        value = getattr(norm, attr, None)
        if value is not None:
            return float(value)
    raise MonoUnsupported(f"{name}: no RMSNorm epsilon")


def _param(module, name: str):
    """A module's weight Parameter -- not ``.data``: ``is_shuffled`` is a Python
    attribute on the Parameter, and ``.data`` hands back a fresh tensor object
    without it, so a preshuffled weight reads as plain and the GEMM it feeds
    produces noise that correlates with nothing."""
    weight = getattr(module, "weight", None)
    _need(weight is not None, f"{name}: no weight")
    return weight


def _plain_bf16(module, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    """A linear's weight as the kernels read it: bf16, unshuffled, exactly
    ``shape``."""
    w = _param(module, name)
    _need(not getattr(w, "is_shuffled", False), f"{name} is preshuffled")
    _need(not getattr(module, "is_output_padded", False), f"{name} output padded")
    _need(tuple(w.shape) == shape, f"{name} is {tuple(w.shape)}, expected {shape}")
    _need(w.is_contiguous(), f"{name} not contiguous")
    return w.data


def _dense(module, name: str, shape: tuple[int, ...]):
    """A dense linear's weight and row scale as the kernels read them: bf16
    (``_plain_bf16``, scale ``None``) or the ``ptpc_fp8`` plane (``preshuffle``)
    in place. No bias; for FP8 (with ``linear_ptpc_fp8``): per-token E4M3fn,
    preshuffled, ``shape`` (rows padded to a multiple of 16), K a multiple of
    128, an fp32 scale a row, weight and scale contiguous. ``is_shuffled`` does
    not record the layout, so this relies on ATOM shuffling every linear at
    (16, 16), ``shuffle_weights``' default."""
    w = _param(module, name)
    # the kernels add no bias, in either layout
    _need(module.bias is None, f"{name} has a bias")
    if w.dtype == BF16:
        return _plain_bf16(module, name, shape), None
    n, k = shape
    _need(
        w.dtype == FP8,
        f"{name} is {w.dtype}: the kernels read bf16 or preshuffled {FP8}",
    )
    sc = module.weight_scale
    _need(sc is None or sc.is_contiguous(), f"{name}: weight_scale not contiguous")
    w, sc = linear_ptpc_fp8(module, name=name, logical_rows=n, logical_cols=k)
    _need(w.shape[0] % 16 == 0, f"{name} is {tuple(w.shape)}: rows not padded to 16")
    # the binders' constant K: the GEMVs walk it in 128-wide chunks
    _need(k % 128 == 0, f"{name}: K {k} not a multiple of 128")
    _need(w.is_contiguous(), f"{name} not contiguous")
    return w, sc


def _vec(param, n: int, name: str, dtype: torch.dtype = BF16) -> torch.Tensor:
    t = getattr(param, "data", param)
    _need(t.numel() == n, f"{name} has {t.numel()} elements, expected {n}")
    _need(t.is_contiguous(), f"{name} not contiguous")
    _need(t.dtype == dtype, f"{name} is {t.dtype}, expected {dtype}")
    return t


def _as_f32(param, n: int, name: str) -> torch.Tensor:
    """A small vector the kernels read as fp32, converted once (a few KB)."""
    t = getattr(param, "data", param)
    _need(t.numel() == n, f"{name} has {t.numel()} elements, expected {n}")
    return t.reshape(-1).float().contiguous()


def _mxfp4_to_bf16(module, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    """A preshuffled MXFP4 linear as bf16 ``shape``: both AITER shuffles undone
    (``layouts``), then the E2M1 values scaled by their E8M0 group scale. A bf16
    checkpoint has no scale and is already what the kernels read."""
    from atom.model_ops.quant_v4 import dequant_fp4_e2m1

    w = _param(module, name)
    scale = getattr(module, "weight_scale", None)
    if scale is None and w.dtype == BF16:
        return _plain_bf16(module, name, shape)
    rows, cols = shape
    _need(scale is not None, f"{name}: no weight_scale")
    _need(w.element_size() == 1, f"{name} is {w.dtype}, expected packed FP4")
    _need(
        tuple(w.shape) == (rows, cols // 2),
        f"{name} is {tuple(w.shape)}, expected {(rows, cols // 2)} packed",
    )
    groups = cols // MX_GROUP
    packed = w.data.view(torch.uint8)
    # Both AITER layouts are applied under one condition and must be undone
    # under the same one. `LinearBase.process_weights_after_loading` shuffles
    # the weight when `weight_is_stored_preshuffled` holds -- for per_1x32
    # fp4x2 that is `not use_fp4_non_shuffle_triton_gemm()` -- and e8m0-shuffles
    # the scale on that same predicate (`linear.py`). So the weight's
    # `is_shuffled` is an exact proxy for the scale's state, and under
    # ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM=1 neither is permuted: inverse-
    # permuting the row-major scale plane there is silent, because the routed
    # expert planes are tile-aligned and no shape check fires.
    if getattr(w, "is_shuffled", False):
        packed = unshuffle_weight(packed)
        plane = unshuffle_scale(scale.data, rows, groups)
    else:
        _need(
            scale.data.numel() == rows * groups,
            f"{name}: unshuffled scale has {scale.data.numel()} elements, "
            f"expected {rows * groups}",
        )
        plane = scale.data.reshape(rows, groups)
    return dequant_fp4_e2m1(
        packed.view(torch.int8), plane.view(torch.float8_e8m0fnu), MX_GROUP, BF16
    )


@dataclass(frozen=True)
class AttnRes:
    """One attention-residual mixing site, as K1 and K2 fold it: the mix's norm,
    its per-channel projection, and the out_norm the mix is normed by."""

    nw: torch.Tensor
    qk: torch.Tensor
    out_nw: torch.Tensor
    eps: float
    out_eps: float


@dataclass(frozen=True)
class KdaLayer:
    """What K1 reads for one KDA layer."""

    layer_id: int
    blocks: int  # AttnRes block sources before this layer
    write_idx: int  # the block this layer writes, or -1
    seam: AttnRes
    w_in: torch.Tensor
    w_fb: torch.Tensor
    # FP8 row scales (``_dense``): both set, or both None for plain bf16
    w_in_s: torch.Tensor | None
    w_fb_s: torch.Tensor | None
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    on_w: torch.Tensor
    onorm_eps: float
    lower_bound: float


@dataclass(frozen=True)
class MoeLayer:
    """What K2 reads for one layer: o_proj, then the latent MoE."""

    layer_id: int
    blocks: int
    write_idx: int
    seam: AttnRes
    w_o: torch.Tensor
    w_gate: torch.Tensor
    bias: torch.Tensor
    w_ld: torch.Tensor
    ln_w: torch.Tensor
    w_up: torch.Tensor
    w_sgu: torch.Tensor
    w_sd: torch.Tensor
    # FP8 row scales (``_dense``): all set, or all None for plain bf16
    w_o_s: torch.Tensor | None
    w_sgu_s: torch.Tensor | None
    w_sd_s: torch.Tensor | None
    w13: torch.Tensor
    w13s: torch.Tensor
    w2: torch.Tensor
    w2s: torch.Tensor
    ln_eps: float


def _seam(site, name: str) -> AttnRes:
    """An ``AttnRes`` module's three tensors. The kernels multiply the norm and
    the projection per element in fp32 rather than reading the module's folded
    ``score_weight``, so the two are read apart."""
    _need(site.proj is not None and site.norm is not None, f"{name}: residuals off")
    out_norm = site.out_norm
    return AttnRes(
        nw=_vec(site.norm.weight, HIDDEN, f"{name}.norm"),
        qk=_vec(site.proj.weight, HIDDEN, f"{name}.proj").reshape(HIDDEN),
        out_nw=_vec(out_norm.weight, HIDDEN, f"{name}.out_norm"),
        eps=_eps(site.norm, f"{name}.norm"),
        out_eps=_eps(out_norm, f"{name}.out_norm"),
    )


def bind_kda(layer, layer_id: int, dims: Dims) -> KdaLayer:
    """One KDA layer's K1 tensors."""
    attn = layer.self_attn
    name = f"layer {layer_id}"
    _need(layer.is_linear_attn, f"{name}: not a KDA layer")
    _need(
        getattr(attn, "_in_proj_fused", False),
        f"{name}: in_proj is not fused yet (process_weights_after_loading)",
    )
    _need(
        (attn.num_local_heads, attn.head_dim) == (dims.heads, HEAD_DIM),
        f"{name}: {attn.num_local_heads} heads of {attn.head_dim}",
    )
    _need(attn.conv_kernel_size == 4, f"{name}: conv width {attn.conv_kernel_size}")
    lower = attn._kda_gate_lower_bound
    _need(lower is not None, f"{name}: no KDA gate lower bound")
    blocks, write_idx = layer_block(layer_id)
    # [q | k | v | g | beta | f_a]; the kernels' offsets follow this order
    w_in, w_in_s = _dense(attn.in_proj, f"{name} in_proj", (dims.fused, HIDDEN))
    w_fb, w_fb_s = _dense(attn.f_b_proj, f"{name} f_b_proj", (dims.proj, HEAD_DIM))
    # one K1 build reads both in one format
    _need(
        (w_in_s is None) == (w_fb_s is None),
        f"{name}: in_proj and f_b_proj are not both bf16 or both FP8",
    )
    return KdaLayer(
        layer_id=layer_id,
        blocks=blocks,
        write_idx=write_idx,
        seam=_seam(layer.self_attention_attn_res, f"{name} attn seam"),
        w_in=w_in,
        w_fb=w_fb,
        w_in_s=w_in_s,
        w_fb_s=w_fb_s,
        conv_w=_as_f32(attn.conv_weight, dims.qkv * 4, f"{name} conv_weight").view(
            dims.qkv, 4
        ),
        a_log=_as_f32(attn.A_log, dims.heads, f"{name} A_log"),
        dt_bias=_as_f32(attn.dt_bias, dims.proj, f"{name} dt_bias"),
        # the model holds o_norm in fp32 (`control_dtype`); bound as is, no copy
        on_w=_vec(attn.o_norm.weight, HEAD_DIM, f"{name} o_norm", F32),
        onorm_eps=_eps(attn.o_norm, f"{name} o_norm"),
        lower_bound=float(lower),
    )


def _experts(moe, layer_id: int, dims: Dims):
    """``FusedMoE``'s four MXFP4 planes, read where it left them."""
    experts = moe.experts
    method = experts.quant_method
    name = f"layer {layer_id} experts"
    _need(experts.top_k == TOPK, f"{name}: top-{experts.top_k}")
    _need(
        not getattr(method, "is_guinterleave", True),
        f"{name}: gate/up interleaved (ATOM_MOE_GU_ITLV); the scale readers "
        "follow shuffle_scale's plain layout",
    )
    _need(
        not getattr(method, "fp8_activations", False),
        f"{name}: FP8 activations; the kernels feed the experts bf16",
    )
    w13, w2 = experts.w13_weight, experts.w2_weight
    _need(
        getattr(w13, "is_shuffled", False) and getattr(w2, "is_shuffled", False),
        f"{name}: expert planes are not preshuffled",
    )
    # Which weight prep ran, by the discriminator ATOM itself uses (moe.py's
    # `w13_swizzle_layout is not None` test): `create_weights` sets the
    # attribute to None on every layer, so its mere presence says nothing --
    # only the Triton branch gives it a value, and only MegaMoE builds
    # `_mega_w1` (and then releases the raw planes this reads).
    _need(
        getattr(experts, "w13_swizzle_layout", None) is None,
        f"{name}: the Triton MXFP4 weight prep ran, not the lane-shuffled one",
    )
    _need(
        getattr(experts, "_mega_w1", None) is None,
        f"{name}: MegaMoE owns the experts and has released the raw planes",
    )
    inter = dims.inter
    want = {
        "w13": (EXPERTS * 2 * inter * LATENT // 2, w13),
        "w2": (EXPERTS * LATENT * inter // 2, w2),
    }
    for plane, (nbytes, t) in want.items():
        got = t.numel() * t.element_size()
        _need(got == nbytes, f"{name}: {plane} is {got} B, expected {nbytes}")
    s13, s2 = experts.w13_weight_scale, experts.w2_weight_scale
    for plane, t, rows, groups in (
        ("w13_scale", s13, EXPERTS * 2 * inter, LATENT // MX_GROUP),
        ("w2_scale", s2, EXPERTS * LATENT, inter // MX_GROUP),
    ):
        pad_rows = -(-rows // SCALE_ROW_ALIGN) * SCALE_ROW_ALIGN
        pad_groups = -(-groups // SCALE_GROUP_ALIGN) * SCALE_GROUP_ALIGN
        got = t.numel() * t.element_size()
        _need(
            got == pad_rows * pad_groups,
            f"{name}: {plane} is {got} B, expected {pad_rows} x {pad_groups}",
        )
    return w13.data, s13.data, w2.data, s2.data


def bind_moe(layer, layer_id: int, dims: Dims, rank: int) -> MoeLayer:
    """One layer's K2 tensors: o_proj and the latent MoE."""
    name = f"layer {layer_id}"
    moe = getattr(layer, "block_sparse_moe", None)
    _need(moe is not None, f"{name}: not a MoE layer")
    _need(moe.use_latent_moe, f"{name}: not a latent MoE")
    _need(moe.shared_experts is not None, f"{name}: no shared experts")
    _need(moe.routed_expert_norm is not None, f"{name}: no routed norm")
    # No dual-stream refusal. `_use_dual_stream` is a static config flag that
    # only selects a branch inside `KimiSparseMoeBlock.forward`, and a mono
    # layer never calls that module at all -- K2 computes the latent MoE from
    # the tensors bound here. The alt stream cannot contend with the kernel
    # either: `dual_stream_moe_forward` joins before it returns
    # (`current_stream.wait_stream(alt_stream)`, deepseek_v2.py), so a
    # production layer's shared-expert work is complete before the next layer
    # launches anything. Refusing on it disarmed mono in the DEFAULT
    # environment -- K3 has shared experts and an alt stream, and
    # ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD defaults to 1024 -- which cost three
    # GSM8K runs that scored the production path while reporting "mono".
    gate = _param(moe.gate, f"{name} gate")
    _need(
        gate.dtype == BF16 and tuple(gate.shape) == (EXPERTS, HIDDEN),
        f"{name}: gate is {gate.dtype} {tuple(gate.shape)}",
    )
    w13, s13, w2, s2 = _experts(moe, layer_id, dims)
    # the up-projection is replicated in the model; the kernel's stage computes
    # this rank's row band of it and the ranks' bands are summed into the
    # layer's output, so only the band is bound.
    #
    # `.clone()`, not `.contiguous()`: a row `narrow` of a row-major tensor is
    # already contiguous, so `contiguous()` hands back the SAME view and the
    # whole dequantized 7168x3584 plane stays referenced by it -- 49 MiB held
    # per layer per rank to keep the 6.1 MiB band, which is memory the lazy
    # bind does not have and so turns mono off. `_mxfp4_to_bf16` returns a
    # fresh contiguous tensor, so cloning the band copies once and frees it.
    w_up = _mxfp4_to_bf16(
        moe.routed_expert_up_proj, f"{name} routed_expert_up_proj", (HIDDEN, LATENT)
    )
    w_o, w_o_s = _dense(layer.self_attn.o_proj, f"{name} o_proj", (HIDDEN, dims.proj))
    w_sgu, w_sgu_s = _dense(
        moe.shared_experts.gate_up_proj,
        f"{name} shared gate_up_proj",
        (2 * dims.sh_inter, HIDDEN),
    )
    w_sd, w_sd_s = _dense(
        moe.shared_experts.down_proj,
        f"{name} shared down_proj",
        (HIDDEN, dims.sh_inter),
    )
    # one K2 build reads all three in one format
    _need(
        len({w_o_s is None, w_sgu_s is None, w_sd_s is None}) == 1,
        f"{name}: o_proj and the shared experts are not all bf16 or all FP8",
    )
    return MoeLayer(
        layer_id=layer_id,
        blocks=layer_block(layer_id)[0],
        write_idx=layer_block(layer_id)[1],
        seam=_seam(layer.mlp_attn_res, f"{name} mlp seam"),
        w_o=w_o,
        w_gate=gate.data,
        bias=_as_f32(moe.gate.e_score_correction_bias, EXPERTS, f"{name} gate bias"),
        w_ld=_mxfp4_to_bf16(
            moe.routed_expert_down_proj,
            f"{name} routed_expert_down_proj",
            (LATENT, HIDDEN),
        ),
        ln_w=_vec(moe.routed_expert_norm.weight, LATENT, f"{name} routed_expert_norm"),
        w_up=w_up.narrow(0, rank * dims.up_n, dims.up_n).clone(),
        w_sgu=w_sgu,
        w_sd=w_sd,
        w_o_s=w_o_s,
        w_sgu_s=w_sgu_s,
        w_sd_s=w_sd_s,
        w13=w13,
        w13s=s13,
        w2=w2,
        w2s=s2,
        ln_eps=_eps(moe.routed_expert_norm, f"{name} routed_expert_norm"),
    )


@dataclass(frozen=True)
class LayerPlan:
    """What a decoder layer contributes to a mono step: its K1 and K2, or
    neither (the layer falls back to the original modules)."""

    layer_id: int
    kda: KdaLayer | None
    moe: MoeLayer | None

    @property
    def mono(self) -> bool:
        """K1 and K2 both."""
        return self.kda is not None and self.moe is not None

    @property
    def ffn_only(self) -> bool:
        """K2 alone: a full-attention layer whose attention stays on the
        production path (``bind_model``)."""
        return self.kda is None and self.moe is not None


def bind_model(model, dims: Dims, rank: int) -> list[LayerPlan]:
    """Every decoder layer, in order.

    A layer takes K1 and K2 only when it is a KDA layer with a MoE FFN and at
    least one AttnRes block behind it: layer 0 has a dense MLP and no block, and
    the full-attention layers keep the original MLA attention (and their paged KV
    cache) because the kernels have no attention of their own.

    Those full-attention layers get K2 alone -- ``o_proj`` and the latent MoE
    are not KDA's, only the core they read is. K2 restarts the prefix only on a
    layer that closes a block, which this path does not bank (a block closes at
    ``layer_id % ATTN_RES_BLOCK == 0``; K3's full-attention layers are 3 mod 4),
    so a layer that would is refused rather than read wrong.
    """
    layers = model.layers
    plans = []
    for layer_id, layer in enumerate(layers):
        blocks, _ = layer_block(layer_id)
        has_ffn = hasattr(layer, "block_sparse_moe") and blocks >= 1
        takes = bool(getattr(layer, "is_linear_attn", False)) and has_ffn
        if not takes and has_ffn:
            # One layer's refusal leaves that layer on the production path; it
            # must not take the KDA layers' mono down with it.
            try:
                _need(
                    layer_block(layer_id)[1] < 0,
                    "a full-attention layer that closes a block",
                )
                moe = bind_moe(layer, layer_id, dims, rank)
                plans.append(LayerPlan(layer_id, None, moe))
            except MonoUnsupported as e:
                logger.warning(
                    "Kimi-K3 mono: layer %d keeps its production K2 (%s)", layer_id, e
                )
                plans.append(LayerPlan(layer_id, None, None))
            continue
        if not takes:
            plans.append(LayerPlan(layer_id, None, None))
            continue
        plans.append(
            LayerPlan(
                layer_id,
                bind_kda(layer, layer_id, dims),
                bind_moe(layer, layer_id, dims, rank),
            )
        )
    _need(
        any(p.mono for p in plans),
        f"no layer takes the kernels ({len(layers)} layers, block size "
        f"{ATTN_RES_BLOCK})",
    )
    return plans


# ---------------------------------------------- MLA post stage (ATOM_MONO_MLA_POST)


@dataclass(frozen=True)
class MlaPost:
    """What an MLA layer's K2 post stage reads (``kernels.stages.mla_post``):
    the MLA module's own FP8 W_V and its per-tensor scale, and g_proj's per-token
    FP8 plane in place."""

    layer_id: int
    w_v: torch.Tensor  # [12, 128, 512] E4M3, K (the latent) contiguous
    w_v_s: torch.Tensor  # fp32, one element
    w_g: torch.Tensor  # [1536, 7168] E4M3, AITER (16, 16) preshuffle
    w_g_s: torch.Tensor  # fp32 a row


def _ptpc_fp8(module, name: str, rows: int, cols: int):
    """``_dense``'s FP8 plane and row scales: the stages read no bf16 plane."""
    w, sc = _dense(module, name, (rows, cols))
    _need(sc is not None, f"{name} is {w.dtype}, the stages read {FP8}")
    return w, sc


def _mla_impl_checks(sa, name: str):
    """The plain DCP-1 FP8 decode path the post and prep stages reproduce
    (``MLAAttention.decode_q_out`` / ``decode_latent``), returning the MLA
    impl."""
    impl = sa.attn.impl
    _need(impl.dcp_world_size == 1, f"{name}: decode context parallel")
    for flag in (
        "use_seg_mla",
        "kv_shuffled",
        "is_sparse_mla",
        "qrep_enabled",
        "pbm_enabled",
        "use_triton_mla",
        "_decode_q_writer",
        "kv_format",
    ):
        _need(not getattr(impl, flag), f"{name}: MLA {flag}")
    _need(
        impl.num_heads == mla.HEADS,
        f"{name}: {impl.num_heads} MLA heads a rank, the stages place {mla.HEADS}",
    )
    _need(
        (impl.kv_lora_rank, impl.qk_nope_head_dim, impl.qk_rope_head_dim)
        == (mla.LORA, mla.QK_NOPE, mla.ROPE),
        f"{name}: kv_lora_rank / nope / rope {impl.kv_lora_rank} / "
        f"{impl.qk_nope_head_dim} / {impl.qk_rope_head_dim}",
    )
    return impl


def bind_mla_post(layer, layer_id: int, dims: Dims) -> MlaPost:
    """``layer``'s post-stage weights, or ``MonoUnsupported`` naming why the
    stage cannot reproduce its production tail: the plain DCP-1 FP8 decode path
    (``MLAAttention.decode`` -> ``_v_up_proj`` with the triton FP8
    BMM), g_proj per-token FP8 fed by the input RMSNorm's fused per-token quant."""
    name = f"layer {layer_id}"
    sa = layer.self_attn
    impl = _mla_impl_checks(sa, name)
    _need(
        dims.proj == mla.HEADS * mla.VH,
        f"{name}: core width {dims.proj}, the stage places {mla.HEADS} heads",
    )
    _need(impl.v_head_dim == mla.VH, f"{name}: v_head_dim {impl.v_head_dim}")
    w_v, w_v_s = impl.W_V, impl.W_V_scale
    _need(
        w_v.dtype == FP8
        and tuple(w_v.shape) == (mla.HEADS, mla.VH, mla.LORA)
        and w_v.is_contiguous(),
        f"{name}: W_V {w_v.dtype} {tuple(w_v.shape)}, expected contiguous "
        f"{FP8} {(mla.HEADS, mla.VH, mla.LORA)} (the FP8 BMM path)",
    )
    _need(w_v_s.dtype == F32 and w_v_s.numel() == 1, f"{name}: W_V_scale {w_v_s.dtype}")
    _need(
        sa.fuse_input_norm_quant,
        f"{name}: the input RMSNorm does not emit the FP8 activation g_proj reads",
    )
    w_g, w_g_s = _ptpc_fp8(sa.g_proj, f"{name} g_proj", dims.proj, HIDDEN)
    _need(w_g.shape[0] == dims.proj, f"{name}: g_proj rows padded to {w_g.shape[0]}")
    return MlaPost(layer_id, w_v, w_v_s.reshape(-1), w_g, w_g_s)


# ---------------------------------------------- MLA prep stages (ATOM_MONO_MLA_PREP)
@dataclass(frozen=True)
class MlaPrep:
    """What layer M's prep stages, run at the tail of K2(M-1), read
    (``kernels.stages.mla_prep``): the attention seam (P0), the fused q_a /
    kv_a projection and its two RMSNorms (P1 / P2), q_b, W_K, the rope tables
    and the KV-cache scales (P3 .. P5)."""

    layer_id: int
    blocks: int
    seam: AttnRes
    w_qa: torch.Tensor  # [2112, 7168] E4M3, AITER (16, 16) preshuffle
    w_qa_s: torch.Tensor  # fp32 a row
    qa_nw: torch.Tensor
    kva_nw: torch.Tensor
    qa_eps: float
    kva_eps: float
    w_qb: torch.Tensor  # [2304, 1536] E4M3 preshuffled
    w_qb_s: torch.Tensor
    w_k: torch.Tensor  # [12, 512, 128] E4M3, K (q_nope) contiguous
    w_k_s: torch.Tensor  # fp32, one element
    cos: torch.Tensor  # bf16 [max_pos, 32] (as the rope kernel reads it)
    sin: torch.Tensor
    rope_neox: bool
    k_scale: torch.Tensor  # fp32 [1]: the KV cache's
    q_scale: torch.Tensor  # fp32 [1]: q_out's
    q_heads: int  # q_out's head stride (16 under the decode's head pad)


def bind_mla_prep(layer, layer_id: int, dims: Dims) -> MlaPrep:
    """``layer``'s (an MLA layer's) prep-stage tensors, or ``MonoUnsupported``
    naming why the stages cannot reproduce its production prep: the triton
    AttnRes seam with the per-token FP8 input quant fused, FP8 per-token
    fused_qkv_a_proj and the aiter per-token rmsnorm quant, FP8 q_b, the triton
    FP8 absorb BMM and the aiter per-head rope / FP8 KV-cache kernel."""
    name = f"layer {layer_id}"
    sa = layer.self_attn
    site = layer.self_attention_attn_res
    blocks, write_idx = layer_block(layer_id)
    _need(blocks >= 1 and write_idx < 0, f"{name}: a block-write or block-less seam")
    _need(site.enabled, f"{name}: attention residuals off")
    # (import aiter: after the checks a CPU runner can make)
    from aiter import QuantType

    _need(
        site.out_quant_dtype == FP8,
        f"{name}: the attention seam does not fold the per-token FP8 input quant",
    )
    _need(sa.fuse_input_norm_quant, f"{name}: no fused input quant")
    seam = _seam(site, f"{name} attn seam")
    impl = _mla_impl_checks(sa, name)
    _need(sa.q_lora_rank == mla.QL, f"{name}: q_lora_rank {sa.q_lora_rank}")
    # q_c | kv_c | k_rope only: a DSA layer's plane carries its indexer's too
    split = tuple(sa.projection_split_sizes)
    _need(
        split == (mla.QL, mla.LORA, mla.ROPE),
        f"{name}: fused_qkv_a_proj splits {split}",
    )
    w_qa, w_qa_s = _ptpc_fp8(
        sa.fused_qkv_a_proj, f"{name} fused_qkv_a_proj", mla.QKV_A, HIDDEN
    )
    _need(
        sa.qknorm_dtype == FP8
        and sa.qknorm_quant_type_value == QuantType.per_Token.value,
        f"{name}: q_b's activation quant {sa.qknorm_dtype} / {sa.qknorm_quant_type_value}, "
        "the stages emit per-token FP8",
    )
    w_qb, w_qb_s = _ptpc_fp8(
        impl.q_proj, f"{name} q_b_proj", mla.HEADS * mla.QH, mla.QL
    )
    w_k, w_k_s = impl.W_K, impl.W_K_scale
    _need(
        w_k.dtype == FP8
        and tuple(w_k.shape) == (mla.HEADS, mla.LORA, mla.QK_NOPE)
        and w_k.is_contiguous(),
        f"{name}: W_K {w_k.dtype} {tuple(w_k.shape)}, expected contiguous {FP8} "
        f"{(mla.HEADS, mla.LORA, mla.QK_NOPE)} (the FP8 BMM path)",
    )
    _need(
        w_k_s.dtype == F32 and w_k_s.numel() == 1,
        f"{name}: W_K_scale {w_k_s.dtype}",
    )
    rot = impl.rotary_emb
    cos, sin = rot.cos_cache, rot.sin_cache
    # the rope kernel reads the tables as the activations' dtype at pos * 32
    _need(
        cos.dtype == BF16
        and sin.dtype == BF16
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.numel() == sin.numel()
        and cos.numel() % 32 == 0,
        f"{name}: rope tables {cos.dtype} {tuple(cos.shape)}, expected contiguous bf16 [pos, 32]",
    )
    kv_dt = impl.kv_cache_dtype
    _need(
        kv_dt.startswith("fp8"),
        f"{name}: kv_cache_dtype {kv_dt}, the stages write FP8",
    )
    scales = {}
    for sc in ("_k_scale", "_q_scale"):
        t = getattr(impl, sc)
        _need(
            isinstance(t, torch.Tensor) and t.dtype == F32 and t.numel() == 1,
            f"{name}: {sc} is not an fp32 scalar tensor",
        )
        # the rope kernel takes them as host scalars; the stages read a
        # device copy, taken here (they are load-time constants)
        scales[sc] = t.detach().reshape(1).to(w_k.device).clone()
    heads = impl.padded_num_heads if impl._fused_q_head_pad else mla.HEADS
    return MlaPrep(
        layer_id=layer_id,
        blocks=blocks,
        seam=seam,
        w_qa=w_qa,
        w_qa_s=w_qa_s,
        qa_nw=_vec(sa.q_a_layernorm.weight, mla.QL, f"{name} q_a_layernorm"),
        kva_nw=_vec(sa.kv_a_layernorm.weight, mla.LORA, f"{name} kv_a_layernorm"),
        qa_eps=_eps(sa.q_a_layernorm, f"{name} q_a_layernorm"),
        kva_eps=_eps(sa.kv_a_layernorm, f"{name} kv_a_layernorm"),
        w_qb=w_qb,
        w_qb_s=w_qb_s,
        w_k=w_k,
        w_k_s=w_k_s.reshape(-1),
        cos=cos,
        sin=sin,
        rope_neox=bool(rot.is_neox_style),
        k_scale=scales["_k_scale"],
        q_scale=scales["_q_scale"],
        q_heads=int(heads),
    )
