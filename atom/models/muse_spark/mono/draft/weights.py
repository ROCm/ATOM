# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Packing and binding of the Muse-Spark-Open DFlash2 draft weights for
``k_muse_draft``: ``DraftPack``, per-layer GEMV shards, frozen bindings, pools."""

from __future__ import annotations

import torch

from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.mono.runtime.consensus import MonoUnsupported


def pack_rows(w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``w`` [R, K] bf16 as the kernel reads it: [R / 16][K / 32][64 lanes][8], lane l of chunk (tile i, chunk c) holding row 16 i + l % 16, k 32 c + (l / 16) * 8 .. + 7. Into ``out`` (same shape, in place) when given."""
    if w.dim() != 2 or w.dtype != torch.bfloat16:
        raise ValueError(
            f"pack_rows takes a 2-D bf16 tensor, not {w.dtype} {tuple(w.shape)}"
        )
    r, k = w.shape
    if r % 16 or k % 32:
        raise ValueError(f"pack_rows: [{r}, {k}] is not a multiple of [16, 32]")
    v = w.reshape(r // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4)
    if out is None:
        return v.reshape(r // 16, k // 32, 64, 8).contiguous()
    if tuple(out.shape) != (r // 16, k // 32, 64, 8) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"pack_rows: out {out.dtype} {tuple(out.shape)} for [{r}, {k}]"
        )
    out.view(r // 16, k // 32, 4, 16, 8).copy_(v)
    return out


def _rows(w: torch.Tensor, first: int, n: int, k: int, what: str) -> torch.Tensor:
    """Rows ``first`` .. ``first + n`` of a [>= first + n, k] bf16 weight (a
    linear's output rows may be zero-padded past its size)."""
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[1] != k
        or w.shape[0] < first + n
    ):
        raise MonoUnsupported(
            f"{what}: {w.dtype} {tuple(w.shape)}, the kernel reads bf16 rows {first}..{first + n} of K {k}"
        )
    return w[first : first + n]


def draft_shards(draft, rank: int) -> dict:
    """This rank's GEMV weights of ``draft`` as [rows, K] bf16 views (no copy):
    ``fc`` and per layer ``kpa`` / ``qkv`` / ``o`` / ``kpm`` / ``gu`` / ``dn``;
    qkv / o / gate_up / down are the rank's TP shards already."""
    out = {
        "fc": _rows(
            draft.fc.weight, draft_abi.OWN * rank, draft_abi.OWN, draft_abi.FCK, "fc"
        ),
        "layers": [],
    }
    for i, layer in enumerate(draft.layers):
        at, mlp = layer.self_attn, layer.mlp
        out["layers"].append(
            {
                "kpa": _rows(
                    layer.attention_conv.kernel_projection.weight,
                    draft_abi.COEF_R * rank,
                    draft_abi.COEF_R,
                    draft_abi.HID,
                    f"layers.{i}.attention_conv",
                ),
                "qkv": _rows(
                    at.qkv_proj.weight,
                    0,
                    draft_abi.QKV,
                    draft_abi.HID,
                    f"layers.{i}.qkv_proj",
                ),
                "o": _rows(
                    at.o_proj.weight,
                    0,
                    draft_abi.HID,
                    draft_abi.QROWS,
                    f"layers.{i}.o_proj",
                ),
                "kpm": _rows(
                    layer.mlp_conv.kernel_projection.weight,
                    draft_abi.COEF_R * rank,
                    draft_abi.COEF_R,
                    draft_abi.HID,
                    f"layers.{i}.mlp_conv",
                ),
                "gu": _rows(
                    mlp.gate_up_proj.weight,
                    0,
                    draft_abi.GU,
                    draft_abi.HID,
                    f"layers.{i}.gate_up_proj",
                ),
                "dn": _rows(
                    mlp.down_proj.weight,
                    0,
                    draft_abi.HID,
                    draft_abi.INTER,
                    f"layers.{i}.down_proj",
                ),
            }
        )
    return out


class DraftPack:
    """This rank's packed GEMV weights (``pack_rows``). Private copies: the stock modules keep theirs for every step the kernel does not take."""

    def __init__(self, draft, rank: int) -> None:
        if len(draft.layers) != draft_abi.NLAYER:
            raise MonoUnsupported(
                f"{len(draft.layers)} draft layers, the kernel runs {draft_abi.NLAYER}"
            )
        self.rank = rank
        shards = draft_shards(draft, rank)
        self.fc = pack_rows(shards["fc"])
        self.layers = [
            {name: pack_rows(w) for name, w in layer.items()}
            for layer in shards["layers"]
        ]
        self.nbytes = self.fc.numel() * 2 + sum(
            t.numel() * 2 for layer in self.layers for t in layer.values()
        )

    def refresh(self, draft) -> None:
        """Repack in place from ``draft``'s current weights (an update wrote
        them): the addresses a launch or a graph holds stay valid."""
        shards = draft_shards(draft, self.rank)
        pack_rows(shards["fc"], out=self.fc)
        for mine, theirs in zip(self.layers, shards["layers"]):
            for name, w in theirs.items():
                pack_rows(w, out=mine[name])


def _norm_eps(norm, what: str) -> float:
    return float(norm.eps)


def _bf16_vector(t: torch.Tensor, n: int, what: str) -> torch.Tensor:
    if t.dtype != torch.bfloat16 or t.numel() != n or not t.is_contiguous():
        raise MonoUnsupported(
            f"{what}: {t.dtype} {tuple(t.shape)}, the kernel reads bf16 [{n}]"
        )
    return t


def bind_draft(draft) -> dict:
    """What the kernel reads of the loaded ``draft`` besides the GEMVs, each checked against what the kernel computes: the norms (one eps), the conv base kernels, the rope table, the window, and every layer's KV pool (bf16 [entries, E, 1, 128] contiguous). Raises ``MonoUnsupported``."""
    attn0 = draft.layers[0].self_attn
    read = attn0.block_attn
    if read is None:
        raise MonoUnsupported("the draft layers have no block read")
    window = int(draft.config.sliding_window)
    if not 0 < window <= draft_abi.MAXWIN or read.window_left != window - 1:
        raise MonoUnsupported(
            f"window {window} (read window_left {read.window_left}); the kernel covers <= {draft_abi.MAXWIN}"
        )
    if abs(float(read.softmax_scale) - draft_abi.HD**-0.5) > 1e-12:
        raise MonoUnsupported(
            f"softmax scale {read.softmax_scale}; the kernel's exp2 scale is 128^-0.5 log2(e)"
        )
    if read.casts_q:
        raise MonoUnsupported(
            "the block read casts q to fp8; this build runs the bf16 draft KV path"
        )
    if (attn0.num_heads, attn0.num_kv_heads, attn0.head_dim) != (
        draft_abi.NQ,
        1,
        draft_abi.HD,
    ):
        raise MonoUnsupported(
            f"heads {attn0.num_heads}/{attn0.num_kv_heads} x {attn0.head_dim} a rank"
        )
    rope = attn0.rotary_emb
    cos, sin = rope.cos_cache, rope.sin_cache
    rows = cos.shape[0]
    for name, t in (("cos", cos), ("sin", sin)):
        if (
            t.dtype != torch.bfloat16
            or t.numel() != rows * (draft_abi.HD // 2)
            or not t.is_contiguous()
        ):
            raise MonoUnsupported(f"rope {name} table {t.dtype} {tuple(t.shape)}")
    if not rope.is_neox_style:
        raise MonoUnsupported("a GPT-J style rope; the kernel rotates neox halves")
    eps = {
        _norm_eps(draft.hidden_norm, "hidden_norm"),
        _norm_eps(draft.final_norm, "final_norm"),
    }
    layers = []
    for i, layer in enumerate(draft.layers):
        at = layer.self_attn
        if (
            at.rotary_emb.cos_cache.data_ptr() != cos.data_ptr()
            or at.rotary_emb.sin_cache.data_ptr() != sin.data_ptr()
        ):
            raise MonoUnsupported(f"layers.{i}: another rope table")
        if at.block_attn is not read:
            raise MonoUnsupported(f"layers.{i}: another block read")
        for conv in (layer.attention_conv, layer.mlp_conv):
            if (conv.kernel_size, conv.group_size, conv.block_width) != (
                2,
                draft_abi.GROUP,
                draft_abi.T,
            ):
                raise MonoUnsupported(
                    f"layers.{i}: conv {conv.kernel_size} taps, group {conv.group_size}, width {conv.block_width}"
                )
        for norm, what in (
            (layer.input_layernorm, "input_layernorm"),
            (layer.post_attention_layernorm, "post_attention_layernorm"),
            (at.q_norm, "q_norm"),
            (at.k_norm, "k_norm"),
        ):
            eps.add(_norm_eps(norm, f"layers.{i}.{what}"))
        layers.append(
            {
                "n_in": _bf16_vector(
                    layer.input_layernorm.weight,
                    draft_abi.HID,
                    f"layers.{i}.input_layernorm",
                ),
                "n_post": _bf16_vector(
                    layer.post_attention_layernorm.weight,
                    draft_abi.HID,
                    f"layers.{i}.post_attention_layernorm",
                ),
                "n_q": _bf16_vector(
                    at.q_norm.weight, draft_abi.HD, f"layers.{i}.q_norm"
                ),
                "n_k": _bf16_vector(
                    at.k_norm.weight, draft_abi.HD, f"layers.{i}.k_norm"
                ),
                "cb_attn": _bf16_vector(
                    layer.attention_conv.base_kernel,
                    4 * draft_abi.HID,
                    f"layers.{i}.attention_conv.base_kernel",
                ),
                "cb_mlp": _bf16_vector(
                    layer.mlp_conv.base_kernel,
                    4 * draft_abi.HID,
                    f"layers.{i}.mlp_conv.base_kernel",
                ),
            }
        )
    if len(eps) != 1:
        raise MonoUnsupported(f"rms eps {sorted(eps)}; the kernel takes one")
    return {
        "window": window,
        "rope_cos": cos,
        "rope_sin": sin,
        "rope_max": rows - 1,
        "eps": eps.pop(),
        "n_hidden": _bf16_vector(
            draft.hidden_norm.weight, draft_abi.HID, "hidden_norm"
        ),
        "n_final": _bf16_vector(draft.final_norm.weight, draft_abi.HID, "final_norm"),
        "layers": layers,
    }


def pool_of(draft) -> tuple[list, int]:
    """Every layer's (k_cache, v_cache) and the pool's entry span E, checked:
    bf16, [entries, E, 1, 128] contiguous."""
    pools, page = [], None
    for i, layer in enumerate(draft.layers):
        kv = layer.self_attn.kv
        if not kv.bound:
            raise MonoUnsupported(f"layers.{i}: no KV pool bound")
        k, v = kv.k_cache, kv.v_cache
        for name, c in (("K", k), ("V", v)):
            if (
                c.dtype != torch.bfloat16
                or c.dim() != 4
                or tuple(c.shape[2:]) != (1, draft_abi.HD)
                or not c.is_contiguous()
            ):
                raise MonoUnsupported(
                    f"layers.{i} {name} pool {c.dtype} {tuple(c.shape)}; the kernel writes bf16 [entries, E, 1, {draft_abi.HD}]"
                )
            # the kernel addresses KV slots with a 32-bit byte offset sl << 8
            if int(c.shape[0]) * int(c.shape[1]) > 0xFFFFFF:
                raise MonoUnsupported(
                    f"layers.{i} {name} pool {int(c.shape[0]) * int(c.shape[1])} slots exceeds the kernel's "
                    "32-bit voffset (<= 0xFFFFFF)"
                )
        for name, s in (("k_scale", kv.k_scale), ("v_scale", kv.v_scale)):
            if s is not None and not bool((s.float() == 1.0).all()):
                raise MonoUnsupported(f"layers.{i}: {name} is not 1.0")
        if page is None:
            page = int(k.shape[1])
        if int(k.shape[1]) != page or int(v.shape[1]) != page:
            raise MonoUnsupported(
                f"layers.{i}: entry span {k.shape[1]} / {v.shape[1]} != {page}"
            )
        pools.append((k, v))
    read = draft.layers[0].self_attn.block_attn
    if read.block_size != page:
        raise MonoUnsupported(
            f"the block read's entries span {read.block_size}, the pool's {page}"
        )
    return pools, page


def bind_embed(draft):
    """This rank's vocab-shard embedding, or None when the draft exposes no vocab-parallel ``embed_tokens`` (the old ``a.emb`` fallback)."""
    embed = draft.embed_tokens
    if embed is None:
        return None
    if not hasattr(embed, "vocab_start_idx") or not hasattr(embed, "vocab_end_idx"):
        return None  # replicated / unsharded embedding: keep the stock embed_block path
    vs = embed.vocab_start_idx
    ve = embed.vocab_end_idx
    weight = embed.weight
    noise = draft.noise_token_id
    if weight is None or vs is None or ve is None or noise is None:
        raise MonoUnsupported(
            "embed_tokens: missing weight / vocab shard / noise_token_id"
        )
    vs, ve, noise = int(vs), int(ve), int(noise)
    shard = ve - vs
    if (
        weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or int(weight.shape[0]) != shard
        or int(weight.shape[1]) != draft_abi.HID
        or shard <= 0
        or shard * draft_abi.NRANK > 0x7FFFFFFF
        or not weight.is_contiguous()
        or vs % shard != 0
        or not (-0x80000000 <= noise <= 0x7FFFFFFF)
    ):
        raise MonoUnsupported(
            f"embed_tokens: {weight.dtype} {tuple(weight.shape)} shard [{vs}, {ve}) noise {noise}"
        )
    return {
        "weight": weight,
        "vocab_start": vs,
        "vocab_end": ve,
        "noise_id": noise,
    }
