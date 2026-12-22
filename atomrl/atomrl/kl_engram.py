# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Independent training-side Engram computation with the frozen release projection."""

# import order kept as in the measured runs (I001)
from pathlib import Path  # noqa: I001
import json, torch
from safetensors import safe_open
from aiter.ops.shuffle import shuffle_weight
from atom.model_ops.blockscale import native_quant_linear, dequantize_fp8_weight
from atom.model_ops.engram.device.gate import engram_post_wkv, engram_post_wkv_reference


class ResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kv, w, mask, eps):
        if kv.requires_grad or w.requires_grad:
            raise RuntimeError("This gate requires frozen keys, values and table.")
        ctx.save_for_backward(x, kv, w, mask)
        ctx.eps = eps
        return engram_post_wkv(
            x.contiguous(), kv.contiguous(), w.contiguous(), mask, eps
        )

    @staticmethod
    def backward(ctx, dy):
        x, kv, w, mask = ctx.saved_tensors
        with torch.enable_grad():
            r = x.detach().requires_grad_()
            y = engram_post_wkv_reference(r, kv, w, mask, ctx.eps)
            (dx,) = torch.autograd.grad(y, r, dy)
        return dx, None, None, None, None


def load(module, root, layer):
    if any(p.requires_grad for p in module.parameters()):
        raise ValueError("The release Engram must be frozen")
    root = Path(root)
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        key = f"layers.{layer}.engram." + name
        with safe_open(root / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(module.q_weight.device)

    w, s = read("wkv.weight"), read("wkv.scale")
    if not torch.equal(dequantize_fp8_weight(w, s), module.wkv.weight):
        raise ValueError("Engram wkv checkpoint mismatch")
    for field in ("q_weight", "k_weight"):
        if not torch.equal(read(field), getattr(module, field)):
            raise ValueError(field + " checkpoint mismatch")
    return shuffle_weight(w, layout=(16, 16)), s


def project_table(module, hash_ids, root, layer):
    if not hasattr(module, "_frozen_wkv"):
        module._frozen_wkv = load(module, root, layer)
    w, s = module._frozen_wkv
    x = module.embed(hash_ids).flatten(-2)
    return native_quant_linear(
        x.reshape(-1, x.size(-1)).contiguous(),
        w,
        s,
        weight_group_rows=32,
        weight_preshuffled=True,
        dtype=torch.bfloat16,
    ).reshape(*x.shape[:-1], -1)


def forward(module, x, hash_ids, root, layer, mask=None):
    kv = project_table(module, hash_ids, root, layer)
    return ResidualGate.apply(
        x, kv, module.q_weight.float() * module.k_weight.float(), mask, module.eps
    )
