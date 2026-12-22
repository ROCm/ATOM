# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Full-sequence ratio-2 KV compression shared by training forward and update replay."""

# import order kept as in the measured runs (I001)
from types import SimpleNamespace  # noqa: I001
import torch
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.deepseek_v41.compressor import compress_batch
from atom.model_ops.v4_kernels.compress_plan import CompressPlan
from kl_fixed_bf import fixed


class Arena:
    def __init__(self, device):
        self.state = tuple(
            torch.zeros((1, 2, 512), device=device, dtype=torch.float32)
            for _ in range(2)
        )

    def compress_state(self, owner):
        return self.state


def project_rows(x, w, norm, eps, table):
    n = len(x)
    assert n >= 2
    d = x.device
    # Each sequence owns distinct pages and its own pair of state slots.
    c = n // 2
    pages = torch.empty(((c + 7) // 8, 8, 512), device=d, dtype=x.dtype)
    pages.fill_(float("nan"))
    bt = torch.arange(len(pages), device=d, dtype=torch.int32)[None]
    t = torch.arange(n, device=d, dtype=torch.int32)
    z = torch.zeros_like(t)
    indices = torch.stack((t, z, t, (t == 0).int()), 1)
    plan = CompressPlan(indices[1::2].contiguous(), indices[-2:], c, 2)
    step = SimpleNamespace(plans={2: plan}, slots=z[:1], max_q_len=n)
    comp = SimpleNamespace(
        ratio=2,
        ape=torch.zeros((2, 512), device=d),
        norm=SimpleNamespace(weight=norm.float().contiguous(), eps=eps),
    )
    v, g = fixed(x.contiguous(), w).chunk(2, -1)
    latent = compress_batch(
        Arena(d), 0, comp, v[None], g[None], step, table, scatter=(pages, bt)
    )
    return latent[0], pages.flatten(0, 1)[:c]


class FrozenCompressor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, compressor, table, freqs):
        if compressor.ratio != 2 or any(
            p.requires_grad for p in compressor.parameters()
        ):
            raise RuntimeError("Only the ratio-2 frozen compressor is supported")
        if x.dtype != torch.bfloat16 or x.ndim != 3 or not len(x) or x.size(1) < 2:
            raise ValueError("Expected at least one compressed key")
        ctx.comp = compressor
        ctx.save_for_backward(x, freqs)
        weights = [compressor.wkv.weight, compressor.wgate.weight]
        w = torch.cat(weights).bfloat16().contiguous()
        if not torch.equal(w.float(), torch.cat(weights).float()):
            raise ValueError("Expected release BF16 weights")
        result = [
            project_rows(a, w, compressor.norm.weight, compressor.norm.eps, table)
            for a in x
        ]
        return tuple(torch.stack(t) for t in zip(*result))

    @staticmethod
    def backward(ctx, dl, dk):
        # Recover the training VJP for both uses of the latent, before and after RoPE.
        from atomrl.models.deepseek_v41.model import rotate

        x, freqs = ctx.saved_tensors
        with torch.enable_grad():
            h = x.detach().requires_grad_()
            latent = ctx.comp(h)
            kv = rotate(latent, freqs[: 2 * latent.size(1) : 2], 64)
            (dx,) = torch.autograd.grad((latent, kv), h, (dl, dk))
        return dx, None, None, None


def compress(attn, x, freqs):
    if attn.ratio != 2 or attn.spec.original_layer not in (2, 8, 14):
        raise RuntimeError("Unsupported layer")
    if x.size(1) < 2:
        return None, None
    dim, orig, theta, factor, bf, bs = attn._rope
    if not hasattr(attn, "_kl_compress_table") or len(
        attn._kl_compress_table.cos_cache
    ) < x.size(1):
        with torch.device(x.device):
            attn._kl_compress_table = RotaryEmbedding(
                dim,
                max(4096, x.size(1)),
                base=theta,
                original_length=orig,
                factor=factor,
                beta_fast=bf,
                beta_slow=bs,
            )
    return FrozenCompressor.apply(x, attn.compressor, attn._kl_compress_table, freqs)
