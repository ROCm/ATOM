# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Reading the Qwen3.8-Flash-Next checkpoints (Quark MXFP4, block FP8) for Mono's layer programs.

``load_layer`` reads one decoder layer (index ``geo.layers``: the MTP drafter's) into a ``QuantizedLayer``, each
linear by its stored dtype (``as_linear``): FP8 rows with an fp32 row scale -> ``FP8RowWeight``, MXFP4 -> ``MXLinear``,
BF16 -> the tensor. ATOM quantizes the target's attention and GDN projections online (PTPC FP8,
``aiter.get_hip_quant``; the indexer projection and ``mtp.*`` stay BF16): ``load_layer`` does the same (``_ptpc_fp8``),
bit for bit. GDN ``in_proj_b`` / ``in_proj_a`` are retained as GDNCore's bf16 b / a (``gdn_ba``): ``bf16(E4M3 x
scale)`` where ATOM runs them FP8, as stored where it keeps them BF16 (the block-FP8 checkpoint).
The PLE layer is loaded as a delta layer: its PLE block runs Native. Target experts: for the Quark checkpoint
``native_experts`` binds ATOM's own MXFP4 tensors in place (intermediate unpadded, gate-then-up halves);
``own_experts`` builds Mono's padded, interleaved A8W4 copy only with ``ATOM_QWEN38_MONO_NATIVE_EXPERTS=0`` or when
layer 0's tensors are out of that layout (a later layer out of it turns Mono off: ``MonoUnsupported``). For the
block-FP8 one ``fp8_experts_in_place`` binds ATOM's own tensors, plus the shared expert as one more block-FP8 slot.
"""

from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from atom.model_loader.block_fp8 import dequant_block_fp8
from atom.model_loader.weight_utils import local_model_dir, safetensors_weight_map
from atom.models.qwen38.mono.kernels.weights import aiter_moe
from atom.models.qwen38.mono.kernels.weights.aiter_moe import FP4X2
from atom.models.qwen38.mono.kernels.weights.fp8row import FP8RowWeight
from atom.models.qwen38.mono.kernels.weights.layer import MXLinear, QuantizedLayer
from atom.mono.runtime.consensus import MonoUnsupported

PREFIX = "model.language_model."
MTP_PREFIX = "mtp."
HC_RETAINED = tuple(
    f"{hc}.{part}"
    for hc in ("attn_hyper_connection", "mlp_hyper_connection")
    for part in (
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
    )
)
GDN_LINEARS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
)
GDN_BA = ("linear_attn.in_proj_b", "linear_attn.in_proj_a")
GDN_RETAINED = GDN_BA + (
    "linear_attn.conv1d",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm",
)
QSA_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.indexer.index_qk_proj",
)
QSA_RETAINED = (
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.indexer.q_layernorm",
    "self_attn.indexer.k_layernorm",
)
MOE_LINEARS = (
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)
MOE_RETAINED = ("mlp.gate", "mlp.shared_expert_gate")
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
# ATOM's online PTPC FP8 targets (``--online_quant_config``: ``*indexer*`` and ``mtp.*`` excluded)
ONLINE_PTPC = GDN_LINEARS + QSA_LINEARS[:4]
_BARE = ("A_log", "dt_bias")


def layer_prefix(index: int, geo) -> str:
    """Checkpoint prefix of decoder layer ``index``; ``geo.layers`` is the MTP layer."""
    return (
        f"{MTP_PREFIX}layers.0." if index == geo.layers else f"{PREFIX}layers.{index}."
    )


def _key(prefix: str, name: str) -> str:
    return f"{prefix}{name}" if name.endswith(_BARE) else f"{prefix}{name}.weight"


@lru_cache(maxsize=4)
def _weight_map(checkpoint: str) -> dict[str, str]:
    """Tensor -> shard of ``checkpoint`` (a directory or a hub id): its shard index, else its shard headers."""
    return safetensors_weight_map(checkpoint)


def read_tensors(keys: list[str], checkpoint, device) -> dict[str, torch.Tensor]:
    weight_map = _weight_map(str(checkpoint))
    directory = Path(local_model_dir(str(checkpoint)))
    by_file: dict[str, list[str]] = {}
    for key in keys:
        by_file.setdefault(weight_map[key], []).append(key)
    out = {}
    for file, file_keys in by_file.items():
        with safe_open(str(directory / file), framework="pt", device=str(device)) as f:
            for key in file_keys:
                out[key] = f.get_tensor(key)
    return out


def _ptpc_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ATOM's online PTPC weight quantization (``aiter.get_hip_quant(per_Token)``): (E4M3 [N, K], fp32 [N])."""
    from aiter import QuantType, dtypes, get_hip_quant

    q, s = get_hip_quant(QuantType.per_Token)(
        weight.contiguous(), quant_dtype=dtypes.fp8
    )
    return q.view(torch.float8_e4m3fn), s.reshape(-1).to(torch.float32)


def as_linear(name: str, weight: torch.Tensor, scale: torch.Tensor | None):
    """One stored linear by dtype: FP8 rows, MXFP4 or BF16."""
    if weight.dtype == torch.float8_e4m3fn:
        if (
            scale is None
            or scale.dtype != torch.float32
            or scale.numel() != weight.shape[0]
        ):
            raise ValueError(f"{name}: FP8 weights need an fp32 per-row scale, got "
                             f"{None if scale is None else (scale.dtype, tuple(scale.shape))}")  # fmt: skip
        return FP8RowWeight.from_checkpoint(weight, scale)
    if weight.dtype == torch.uint8:
        if scale is None or scale.dtype != torch.uint8:
            raise ValueError(f"{name}: packed E2M1 weights need E8M0 codes")
        return MXLinear(weight, scale)
    if weight.dtype == torch.bfloat16 and scale is None:
        return weight
    got = None if scale is None else scale.dtype
    raise ValueError(f"{name}: unsupported stored linear {weight.dtype} (scale {got})")


def dequant_ba(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """GDN b / a: an FP8 per-channel weight -> ``bf16(E4M3 x scale)`` [N, K] (GDNCore's ``ba_w``)."""
    return FP8RowWeight.from_checkpoint(weight, scale).dequantize().to(torch.bfloat16)


def gdn_ba(
    weight: torch.Tensor, scale: torch.Tensor | None, ptpc: bool
) -> torch.Tensor:
    """GDN b / a as Native multiplies by it (GDNCore's ``ba_w``, bf16 [N, K]): stored FP8 per-channel, dequantized;
    stored BF16, PTPC-quantized first when ATOM quantizes it online (``ptpc``; the Quark checkpoint), else as stored
    (the block-FP8 checkpoint: ATOM keeps b / a at source precision under online PTPC).
    """
    if scale is None and weight.dtype == torch.bfloat16:
        if not ptpc:
            return weight
        weight, scale = _ptpc_fp8(weight)
    return dequant_ba(weight, scale)


def block_fp8_experts(experts) -> bool:
    """ATOM's MoE holds the block-FP8 checkpoint's experts: E4M3 with fp32 128 x 128 block scales."""
    w13, s13 = experts.w13_weight, getattr(experts, "w13_weight_scale", None)
    return (
        w13.dtype == experts.w2_weight.dtype == torch.float8_e4m3fn
        and s13 is not None
        and s13.dtype == torch.float32
        and s13.dim() == 3
        and s13.shape[1] * 128 == w13.shape[1]
    )


def quant_block_fp8(
    weight: torch.Tensor, block: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """A BF16 weight [N, K] (N, K multiples of ``block``) -> (E4M3 [N, K], fp32 scales [N / block, K / block]), the
    block-FP8 checkpoint's convention: ``scale = amax(block) / 448``, ``q = RNE(w / scale)`` (a zero block: scale
    1)."""
    n, k = weight.shape
    if n % block or k % block:
        raise ValueError(f"[{n}, {k}] is not a whole number of {block} blocks")
    w = weight.to(torch.float32).reshape(n // block, block, k // block, block)
    amax = w.abs().amax(dim=(1, 3))
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    q = (w / scale[:, None, :, None]).clamp(-448.0, 448.0)
    return q.reshape(n, k).to(torch.float8_e4m3fn), scale.contiguous()


def stored_experts(raw: dict[str, torch.Tensor], parts: list[str]):
    """One projection of a layer's routed experts (``parts``: each expert's tensor name without ``.weight``) as
    ``load_layer`` keeps it, [E x N, K]: BF16 as stored (the BF16 drafter's), block FP8 dequantized to BF16 (the
    block-FP8 checkpoint's drafter, on the drafter's BF16 expert path; ``raw``'s copies are released as it goes), or
    MXFP4 (``MXLinear``)."""
    first = raw[parts[0] + ".weight"]
    if first.dtype == torch.bfloat16:
        return torch.cat([raw[k + ".weight"] for k in parts])
    if first.dtype == torch.float8_e4m3fn and parts[0] + ".weight_scale_inv" in raw:
        return torch.cat(
            [
                dequant_block_fp8(
                    raw.pop(k + ".weight"), raw.pop(k + ".weight_scale_inv")
                )
                for k in parts
            ]
        )
    return MXLinear(
        torch.cat([raw[k + ".weight"] for k in parts]),
        torch.cat([raw[k + ".weight_scale"] for k in parts]),
    )


def load_layer(
    index: int,
    checkpoint,
    geo,
    kind: str,
    experts: bool,
    device="cuda",
    ba_ptpc: bool = True,
    shared_expert: bool = True,
) -> QuantizedLayer:
    """Layer ``index`` as stored, as a ``kind`` layer ("delta" | "qsa" | "mtp"); ``experts=False`` leaves the routed
    experts out (the target binds ATOM's MXFP4 tensors in place, ``native_experts``, or Mono's own copies,
    ``own_experts``, or ATOM's block-FP8 tensors in place, ``fp8_experts_in_place``). Block-FP8 experts (the drafter's, in the block-FP8 checkpoint) are dequantized to BF16
    (``dequant_block_fp8``), the drafter's BF16 expert path. ``ba_ptpc`` False keeps BF16 GDN b / a as stored (the
    block-FP8 checkpoint: ATOM keeps them at source precision under online PTPC). ``shared_expert=False`` leaves the
    shared expert's linears out (the block-FP8 target: ``fp8_experts_in_place`` makes it a slot of the experts).
    """
    prefix = layer_prefix(index, geo)
    retained_names = HC_RETAINED + MOE_RETAINED
    moe_linears = MOE_LINEARS if shared_expert else ()
    if kind == "delta":
        linear_names, retained_names = (
            GDN_LINEARS + moe_linears,
            GDN_RETAINED + retained_names,
        )
    else:
        linear_names, retained_names = (
            QSA_LINEARS + moe_linears,
            QSA_RETAINED + retained_names,
        )
    weight_map = _weight_map(str(checkpoint))
    keys = [_key(prefix, n) for n in retained_names]
    keys += [f"{prefix}{n}.weight_scale" for n in retained_names if n in GDN_BA]
    for n in linear_names:
        keys.append(f"{prefix}{n}.weight")
        if f"{prefix}{n}.weight_scale" in weight_map:
            keys.append(f"{prefix}{n}.weight_scale")
    for e in range(geo.experts if experts else 0):
        for p in EXPERT_PROJS:
            keys += [
                f"{prefix}mlp.experts.{e}.{p}.weight",
                f"{prefix}mlp.experts.{e}.{p}.weight_scale",
                f"{prefix}mlp.experts.{e}.{p}.weight_scale_inv",
            ]
    keys = [
        k
        for k in keys
        if k in weight_map or not k.endswith((".weight_scale", ".weight_scale_inv"))
    ]
    raw = read_tensors(keys, checkpoint, device)
    linears = {}
    for n in linear_names:
        w, s = raw[f"{prefix}{n}.weight"], raw.get(f"{prefix}{n}.weight_scale")
        if (
            n in ONLINE_PTPC
            and w.dtype == torch.bfloat16
            and s is None
            and index != geo.layers
        ):
            w, s = _ptpc_fp8(w)
        linears[n] = as_linear(n, w, s)
    for p in EXPERT_PROJS if experts else ():
        parts = [f"{prefix}mlp.experts.{e}.{p}" for e in range(geo.experts)]
        linears[f"mlp.experts.{p}"] = stored_experts(raw, parts)
    retained = {n: raw[_key(prefix, n)] for n in retained_names}
    for n in GDN_BA:
        if n in retained:
            scale = raw.get(f"{prefix}{n}.weight_scale")
            retained[n] = gdn_ba(retained[n], scale, ba_ptpc)
    if "linear_attn.conv1d" in retained:
        conv = retained["linear_attn.conv1d"]
        # [C, 1, K] -> [C, K]
        retained["linear_attn.conv1d"] = conv.reshape(conv.shape[0], -1)
    return QuantizedLayer(index, kind, linears, retained)


def _with_slot(param: torch.nn.Parameter, extra: torch.Tensor) -> torch.Tensor:
    """[E + 1, ...]: ``param``'s E slots then ``extra``; ``param`` becomes the view of the first E (same values,
    same Parameter object and attributes, so ATOM's Native MoE reads what it read). Returns the whole tensor.
    """
    e = param.shape[0]
    out = torch.empty((e + 1, *param.shape[1:]), dtype=param.dtype, device=param.device)
    out[:e].copy_(param.data)
    out[e].copy_(extra.to(param.dtype))
    param.data = out[:e]
    # the layout flag the MoE blocks' source check reads
    if hasattr(param, "is_shuffled"):
        out.is_shuffled = param.is_shuffled
    # Give the old storage back now, whole: left cached, the next layers' (slightly larger) tensors would be split
    # into it and strand the remainders (~0.6 GB a layer, outside both ATOM's peak and the free memory it sizes
    # the KV pool from, so later graph captures run out of memory).
    torch.cuda.empty_cache()
    return out


def fp8_experts_in_place(
    index: int, checkpoint, geo, moe, args, shuffle=None
) -> dict[str, torch.Tensor]:
    """The block-FP8 family's expert tensors of target layer ``index`` under the MoE blocks' arg names ``args``
    (``MoEArgs``): ATOM's own ``Fp8MoEMethod`` tensors (``moe``: the layer's ``FusedMoE``; per_1x128, shuffled by
    aiter's ``shuffle_weight(layout=(16, 16))``, gate rows then up rows), each extended by one slot, the shared
    expert: the checkpoint keeps it BF16, here it is quantized to 128 x 128 block FP8 as the routed experts are
    (``quant_block_fp8``) and shuffled like them. ATOM's parameters become views of the first E slots of the
    extended tensors (no copy of the experts stays behind: ~5 MB a layer more). ``shuffle``: aiter's
    ``shuffle_weight`` unless given."""
    if shuffle is None:
        from aiter.ops.shuffle import shuffle_weight as shuffle

    w13, s13 = moe.w13_weight, moe.w13_weight_scale
    w2, s2 = moe.w2_weight, moe.w2_weight_scale
    e, h, inter = geo.experts, geo.hidden, geo.moe_inter
    want = {
        "w13": (w13, (e, 2 * inter, h), torch.float8_e4m3fn),
        "w2": (w2, (e, h, inter), torch.float8_e4m3fn),
        "s13": (s13, (e, 2 * inter // 128, h // 128), torch.float32),
        "s2": (s2, (e, h // 128, inter // 128), torch.float32),
    }
    for name, (t, shape, dtype) in want.items():
        if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
            raise MonoUnsupported(
                f"layer {index} experts {name}: {tuple(t.shape)} {t.dtype}, not the block-FP8 {shape} {dtype}"
            )
    if not (getattr(w13, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        raise MonoUnsupported(f"layer {index} block-FP8 experts are not shuffled")
    prefix = layer_prefix(index, geo)
    keys = [f"{prefix}mlp.shared_expert.{p}.weight" for p in EXPERT_PROJS]
    raw = read_tensors(keys, checkpoint, w13.device)
    gate, up, down = (raw[k] for k in keys)
    if not gate.dtype == up.dtype == down.dtype == torch.bfloat16:
        raise MonoUnsupported(f"layer {index} shared expert is not BF16")
    q13, sc13 = quant_block_fp8(torch.cat([gate, up]))
    q2, sc2 = quant_block_fp8(down)
    q13 = shuffle(q13, layout=(16, 16))
    q2 = shuffle(q2, layout=(16, 16))
    return {
        args.w13: _with_slot(w13, q13),
        args.s13: _with_slot(s13, sc13),
        args.w2: _with_slot(w2, q2),
        args.s2: _with_slot(s2, sc2),
    }


def own_experts(
    index: int, checkpoint, geo, args, device="cuda"
) -> dict[str, torch.Tensor]:
    """Mono's A8W4 expert tensors of target layer ``index`` under the MoE blocks' arg names ``args`` (``MoEArgs``):
    the intermediate padded to 256, gate / up interleaved, the fused shared expert last. A copy, ~1.6 GB a layer.
    """
    prefix = layer_prefix(index, geo)
    keys = []
    for e in range(geo.experts):
        for p in EXPERT_PROJS:
            keys += [
                f"{prefix}mlp.experts.{e}.{p}.weight",
                f"{prefix}mlp.experts.{e}.{p}.weight_scale",
            ]
    for p in EXPERT_PROJS:
        keys += [
            f"{prefix}mlp.shared_expert.{p}.weight",
            f"{prefix}mlp.shared_expert.{p}.weight_scale",
        ]
    raw = read_tensors(keys, checkpoint, device)
    routed = []
    for p in EXPERT_PROJS:
        parts = [f"{prefix}mlp.experts.{e}.{p}" for e in range(geo.experts)]
        routed.append(MXLinear(torch.cat([raw[k + ".weight"] for k in parts]),
                               torch.cat([raw[k + ".weight_scale"] for k in parts])))  # fmt: skip
    shared = tuple(
        MXLinear(
            raw[f"{prefix}mlp.shared_expert.{p}.weight"],
            raw[f"{prefix}mlp.shared_expert.{p}.weight_scale"],
        )
        for p in EXPERT_PROJS
    )
    del raw
    t = aiter_moe.atom_experts(*routed, geo.experts, shared)
    for name in ("w13_scale", "w2_scale"):
        t[name].swizzle = "none"
    return {
        args.w13: t["w13"],
        args.s13: t["w13_scale"],
        args.w2: t["w2"],
        args.s2: t["w2_scale"],
    }


def native_experts(
    layer, index: int, geo, args
) -> tuple[dict[str, torch.Tensor] | None, str]:
    """ATOM's own expert tensors of target layer ``index`` (``layer.mlp.experts``), for Mono to read in place
    (``ATOM_QWEN38_MONO_NATIVE_EXPERTS``, default on; the programs then plan ``moe.MXFP4_ATOM``) instead of keeping
    its own ~1.6 GB/layer copy, which the KV pool gets back.

    Read only from ATOM's ``Mxfp4MoEMethod`` itself (not a subclass: ``MegaMxfp4MoEMethod`` releases these tensors)
    on its FlyDSL fused_moe path: not gfx1250, gate / up not interleaved (``is_guinterleave``), not the Triton layout
    (``use_triton``), both weights shuffled (``w13_weight`` / ``w2_weight.is_shuffled``). It then holds E + 1 slots
    (the shared expert fused last), the intermediate unpadded, gate-then-up rows, aiter
    ``shuffle_weight(layout=(16, 16))`` weights (each 16-row block the same bytes as in the interleaved layout) and
    ``shuffle_scale`` codes (K / 32 padded to 8): ``aiter_moe.expert_address``. -> (tensors under ``args`` names, "")
    or (None, why Mono keeps its own copy).
    """
    from atom.model_ops.moe import Mxfp4MoEMethod
    from atom.utils import envs

    if not envs.ATOM_QWEN38_MONO_NATIVE_EXPERTS:
        return None, "ATOM_QWEN38_MONO_NATIVE_EXPERTS=0"
    moe = layer.mlp.experts
    method = moe.quant_method
    if type(method) is not Mxfp4MoEMethod:
        return None, f"layer {index}: the experts run {type(method).__name__}"
    if method.is_gfx1250:
        return None, f"layer {index}: gfx1250's MXFP4 expert layout (is_gfx1250)"
    if method.is_guinterleave:
        return None, f"layer {index}: ATOM interleaves gate / up (is_guinterleave)"
    if method.use_triton:
        return None, f"layer {index}: ATOM's Triton MoE layout (use_triton)"
    w13, s13, w2, s2 = (
        moe.w13_weight,
        moe.w13_weight_scale,
        moe.w2_weight,
        moe.w2_weight_scale,
    )
    if not (getattr(w13, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        return None, f"layer {index}: ATOM's expert weights are not shuffled"
    slots, inter, hidden = geo.experts + 1, geo.moe_inter, geo.hidden
    want = {
        "w13": (slots, 2 * inter, hidden // 2),
        "w2": (slots, hidden, inter // 2),
        "s13": (slots * 2 * inter, hidden // 32),
        "s2": (slots * hidden, aiter_moe.scale_k_stored(inter) // 32),
    }
    got = {
        n: tuple(t.shape)
        for n, t in (("w13", w13), ("w2", w2), ("s13", s13), ("s2", s2))
    }
    if got != want:
        return None, f"layer {index}: ATOM's experts are {got}, Mono reads {want}"
    for n, t in (("w13", w13), ("s13", s13), ("w2", w2), ("s2", s2)):
        if t.element_size() != 1:
            return None, f"layer {index}: ATOM's {n} is {t.dtype}, not bytes"
        if not t.is_contiguous():
            return None, f"layer {index}: ATOM's {n} is not contiguous"
    w13v, w2v = w13.data.view(FP4X2), w2.data.view(FP4X2)
    w13v.is_shuffled = w13.is_shuffled
    w2v.is_shuffled = w2.is_shuffled
    return {args.w13: w13v, args.s13: s13.data, args.w2: w2v, args.s2: s2.data}, ""
