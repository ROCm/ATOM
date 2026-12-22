# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KL=0 path (opt-in, run_kl0.sh): frozen DSv4.1 layer-0 pre-RoPE projection.

Both forwards read their own checkpoint weights. Training computes its own
MXFP8 values and preserves the input derivative for a frozen LoRA base.
No sampler outputs, token LPs, or inference caches are consumed here.
"""

# import order kept as in the measured runs (I001)
import json  # noqa: I001
from pathlib import Path
import torch
from safetensors import safe_open
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
from atom.model_ops.blockscale import (
    native_quant_linear,
    quantize_fp8,
    dequantize_fp8_weight,
)
from atom.model_ops.blockscale_kernels.quantization import AMAX_FLOOR_VALUE


def prepare(attn, model_dir):
    if attn.spec.original_layer not in (0, 1) or attn.ratio:
        raise ValueError("Only the frozen uncompressed layer 0 is supported")
    layers = [attn.wq_a, attn.wkv, attn.wq_b, attn.q_norm, attn.kv_norm]
    if any(
        m.weight.requires_grad or hasattr(m, "lora") or m.weight.dtype != torch.bfloat16
        for m in layers
    ):
        raise ValueError("A frozen BF16 projection with no LoRA hook is required")
    dev = attn.wq_a.weight.device
    root = Path(model_dir)
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(name):
        key = f"layers.{attn.spec.original_layer}.attn." + name
        with safe_open(root / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(dev)

    def packed(names, pieces):
        weights = []
        scales = []
        for name in names:
            w, s = get(name + ".weight"), get(name + ".scale")
            real = dequantize_fp8_weight(w, s)
            if not torch.equal(real, getattr(attn, name).weight):
                raise ValueError("Frozen training weight differs from release: " + name)
            weights.append(w.view(torch.uint8))
            scales.append(s.view(torch.uint8))
        w = torch.cat(weights).view(torch.float8_e4m3fn)
        s = torch.cat(scales).view(torch.float8_e8m0fnu)
        return tuple(
            (shuffle_weight(a.contiguous(), layout=(16, 16)), b.contiguous())
            for a, b in zip(w.chunk(pieces), s.chunk(pieces))
        )

    for key in ("q_norm", "kv_norm"):
        if not torch.equal(get(key + ".weight"), getattr(attn, key).weight):
            raise ValueError("Norm weight mismatch: " + key)
    (pa,) = packed(("wq_a", "wkv"), 1)
    pb = packed(("wq_b",), 4)
    return pa, pb


def gemm(pair, w):
    return native_quant_linear(
        pair[0],
        w[0],
        w[1],
        x_scale=pair[1],
        weight_group_rows=32,
        weight_preshuffled=True,
        dtype=torch.bfloat16,
    )


class FrozenQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, attn, weights):
        pa, pb = weights
        a = x.reshape(-1, x.shape[-1])
        raw = gemm(quantize_fp8(a), pa)
        q, k = raw.split((1280, 512), dim=-1)
        q8, qs, kn = fused_dual_rmsnorm_mxfp8_quant(
            q,
            k,
            attn.q_norm.weight,
            attn.kv_norm.weight,
            attn.q_norm.eps,
            eps_k=attn.kv_norm.eps,
            amax_floor=AMAX_FLOOR_VALUE,
        )
        query = torch.cat([gemm((q8, qs), weight) for weight in pb], -1)
        ctx.shape = x.shape
        ctx.attn = attn
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(raw)
        return query.view(*x.shape[:-1], -1), kn.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dq, dk):
        # The backbone is held fixed. VJP of the dequantized GEMMs, with the
        # same straight-through activation quantization as AtomRL's QLinear.
        (raw,) = ctx.saved_tensors
        a = ctx.attn
        with torch.enable_grad():
            q, k = raw.detach().requires_grad_(True).split((1280, 512), dim=-1)
            dq0 = dq.reshape(-1, dq.shape[-1]) @ a.wq_b.weight
            gq, gk = torch.autograd.grad(
                (a.q_norm(q), a.kv_norm(k)), (q, k), (dq0, dk.reshape_as(k))
            )
        return (gq @ a.wq_a.weight + gk @ a.wkv.weight).reshape(ctx.shape), None, None


def project(attn, x, model_dir):
    if not hasattr(attn, "_kl_l0"):
        attn._kl_l0 = prepare(attn, model_dir)
        print(
            "KL_L0 independent projection verified against frozen checkpoint",
            flush=True,
        )
    return FrozenQKV.apply(x, attn, attn._kl_l0)
