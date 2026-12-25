# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Output projection for the frozen, uncompressed DSv4.1 layer 0 only."""

# import order kept as in the measured runs (I001)
import json  # noqa: I001
from pathlib import Path
import torch
from safetensors import safe_open
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant
from aiter.ops.batched_gemm_op_a8w8 import (
    batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
)
from atom.model_ops.blockscale import native_quant_linear, dequantize_fp8_weight
from atomrl.kl_window import rotate_vjp


def read_shards(attn, root):
    root = Path(root)
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert attn.spec.original_layer == 0 and not attn.ratio

    def read(layer, field):
        key = f"layers.0.attn.{layer}.{field}"
        with safe_open(root / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(attn.wo_a.weight.device)

    def split(name, dim):
        mod = getattr(attn, name)
        if mod.weight.requires_grad or hasattr(mod, "lora"):
            raise ValueError("Frozen block-0 output weights required")
        w = read(name, "weight")
        s = read(name, "scale")
        if not torch.equal(dequantize_fp8_weight(w, s), mod.weight):
            raise ValueError("Mismatch with training checkpoint: " + name)
        return tuple(
            (shuffle_weight(ws.contiguous(), layout=(16, 16)), ss.contiguous())
            for ws, ss in zip(w.chunk(4, dim), s.chunk(4, dim))
        )

    return tuple(zip(split("wo_a", 0), split("wo_b", 1)))


def output_part(o, rope, pos, pair):
    (w, sw), (v, sv) = pair
    x, s = inverse_rope_group_quant(
        o.contiguous(),
        pos,
        rope.cos_cache,
        rope.sin_cache,
        num_groups=2,
        quant_group_size=32,
    )
    from kl_canonical import fused

    q, qs = fused(
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
        x,
        w.view(2, 1024, 4096),
        s,
        sw.view(2, 32, 128),
    )
    return native_quant_linear(
        q.reshape(len(o), 2048),
        v,
        sv,
        x_scale=qs.reshape(len(o), 64),
        weight_group_rows=32,
        weight_preshuffled=True,
        dtype=torch.bfloat16,
    )


def reduce_parts(parts, order):
    if order == "fp32":
        return torch.stack(parts).float().sum(0).to(parts[0].dtype)
    a, b, c, d = parts
    if order == "tree":
        return (a + b) + (c + d)
    if order == "linear":
        return ((a + b) + c) + d
    raise ValueError("Unverified reduction order")


class FrozenOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, attn, rope, shards, order):
        b, t, h, d = o.shape
        assert (h, d) == (64, 512)
        pos = torch.arange(t, device=o.device, dtype=torch.int64).repeat(b)
        parts = [
            output_part(q.reshape(-1, 16, d), rope, pos, w)
            for q, w in zip(o.chunk(4, 2), shards)
        ]
        ctx.attn = attn
        ctx.rope = rope
        ctx.in_shape = o.shape
        return reduce_parts(parts, order).reshape(b, t, -1)

    @staticmethod
    def backward(ctx, dy):
        # Derivative of the two frozen projections with STE on both activation quantizers.
        a = ctx.attn
        b, t, h, d = ctx.in_shape
        z = (dy @ a.wo_b.weight).view(b, t, 8, 1024)
        grad = torch.einsum("bsgr,grd->bsgd", z, a.wo_a.weight.view(8, 1024, 4096))
        return (
            rotate_vjp(
                grad.reshape(b, t, h, d), ctx.rope.cos_cache, -ctx.rope.sin_cache
            ),
            None,
            None,
            None,
            None,
        )


def project_out(attn, x, root, order):
    if not hasattr(attn, "_kl_output"):
        attn._kl_output = read_shards(attn, root)
    return FrozenOutput.apply(x, attn, attn._kl_rope, attn._kl_output, order)
