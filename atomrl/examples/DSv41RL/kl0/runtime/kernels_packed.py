# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
from types import SimpleNamespace

# import kept as in the measured runs (F401)
from atom.model_ops.layernorm import rmsnorm2d_fwd_  # noqa: F401
from atom.model_ops.deepseek_v41.mhc import SinglePassHCState
from atomrl.models.deepseek_v41.model import Block

# import kept as in the measured runs (F401)
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding  # noqa: F401
from atom.model_ops.deepseek_v41.compressor import compress_batch
from atom.model_ops.v4_kernels.compress_plan import CompressPlan
from atom.model_ops.deepseek_v41.index_write import write_index_rows
from atom.model_ops.deepseek_v41.index_plane import IndexUnits
from atom.model_ops.deepseek_v41.paged_scoring import score_topk_paged
from atom.model_ops.attentions.pool_layout.v4_pool_fields import (
    fp8_indexer_block_fields,
    indexer_block_regions,
)
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import INDEX_FP8_SCALE_FMT
from atom.model_ops.deepseek_v41.candidate_table import bind_candidates

# import kept as in the measured runs (F401)
from atom.model_ops.blockscale import native_quant_linear, quantize_fp8  # noqa: F401
from atom.model_ops.lora import dequantize_mxfp8
from atomrl.models.deepseek_v41.model import rotate
from atomrl.kl_window import rotate_vjp
import atomrl.kl_window as _kw
from kl_grouped import fixed_grouped as batched_gemm_a8w8_mxscale_bpreshuffle
from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant
from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
from atom.model_ops.blockscale_kernels.quantization import AMAX_FLOOR_VALUE
from kl_fixed_bf import fixed
from kl_adapter import Adapter, packed_adapt
from kl_compress import Arena
from kl_shared import silu_and_mul_mxfp8_available, silu_and_mul_mxfp8_fuse


def gemm(x, s, weight):
    return native_quant_linear(
        x,
        *weight,
        x_scale=s,
        weight_group_rows=32,
        weight_preshuffled=True,
        dtype=torch.bfloat16,
    )


class Inverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, table):
        batch, width, heads, dim = x.shape
        assert (heads, dim) == (16, 512)
        pos = torch.arange(width, device=x.device, dtype=torch.long).repeat(batch)
        a, s = inverse_rope_group_quant(
            x.reshape(-1, heads, dim).contiguous(),
            pos,
            table.cos_cache,
            table.sin_cache,
            num_groups=2,
            quant_group_size=32,
        )
        ctx.table = table
        ctx.shape = x.shape
        ctx.mark_non_differentiable(a, s)
        return dequantize_mxfp8(a, s).view(-1, 2, 4096), a, s

    @staticmethod
    def backward(ctx, g, *unused):
        table = ctx.table
        if getattr(_kw, "C5", False):
            return (
                _kw.rotate_vjp_(g.view(ctx.shape), table.cos_cache, -table.sin_cache),
                None,
            )
        return rotate_vjp(g.view(ctx.shape), table.cos_cache, -table.sin_cache), None


class Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pair, a, s, w):
        ctx.save_for_backward(w)
        return batched_gemm_a8w8_mxscale_bpreshuffle(
            pair[0], a, pair[1], s, dtype=torch.bfloat16
        )

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return (
            torch.einsum("ngo,gok->ngk", g, w.view(2, 1024, 4096)),
            None,
            None,
            None,
            None,
        )


def output(m, o, table, release):
    ua, ub = m.wo_a.lora, m.wo_b.lora
    parts = []
    for v, (w, s, z, t), a, b, ra, rb in zip(
        o.chunk(4, 2),
        release,
        ub.lora_A.weight.chunk(4, 1),
        ua.lora_B.weight.chunk(4),
        m.wo_a.weight.chunk(4),
        m.wo_b.weight.chunk(4, 1),
    ):
        x, q, qs = Inverse.apply(v, table)
        base = Grouped.apply(x, (q, qs), w, s, ra)
        y = Adapter.apply(
            base.view(-1, 2, 1024), x, ua.lora_A.weight, b.contiguous(), 1.0, (q, qs), 2
        )
        parts.append(
            packed_adapt(
                y.view(-1, 2048), (z, t), rb.contiguous(), None, a, ub.lora_B.weight
            )
        )
    return torch.stack(parts).float().sum(0).bfloat16()


class Act(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        assert silu_and_mul_mxfp8_available()
        u, s = silu_and_mul_mxfp8_fuse(z, 10.0)
        ctx.mark_non_differentiable(u, s)
        ctx.save_for_backward(z)
        return dequantize_mxfp8(u, s), u, s

    @staticmethod
    def backward(ctx, g, *ignored):
        (z,) = ctx.saved_tensors
        with torch.enable_grad():
            a = z.detach().requires_grad_()
            gate, up = a.float().chunk(2, -1)
            h = torch.nn.functional.silu(gate.clamp_max(10.0)) * up.clamp(-10.0, 10.0)
            (dx,) = torch.autograd.grad(h, a, g.float())
        return dx


def train_shared(m, x, packed):
    pieces = []
    a, b, c = m.w1.lora, m.w3.lora, m.w2.lora
    gate_a = torch.cat([a.lora_A.weight, b.lora_A.weight])
    # Atom's dual-stream MoE sends the original BF16 x to the adapter.
    # FrozenLinear still quantizes x independently for the native base GEMM.
    for j, (up, down) in enumerate(packed):

        def part(t):
            # the closure runs within this iteration (B023)
            return t.chunk(4)[j]  # noqa: B023

        gate_b = torch.block_diag(part(a.lora_B.weight), part(b.lora_B.weight))
        real = torch.cat((part(m.w1.weight), part(m.w3.weight)))
        z = packed_adapt(x, up, real, None, gate_a, gate_b)
        v, p, s = Act.apply(z)
        u = packed_adapt(
            v,
            down,
            m.w2.weight.chunk(4, 1)[j].contiguous(),
            (p, s),
            c.lora_A.weight.chunk(4, 1)[j],
            c.lora_B.weight,
        )
        pieces.append(u)
    return pieces


def pooled(x, w, r, table, one):
    n = len(x)
    dev = x.device
    comp = SimpleNamespace(
        ratio=1,
        ape=torch.zeros((1, 512), device=dev, dtype=torch.float32),
        # cfg is set on this module by stage_packed.py (F821)
        norm=SimpleNamespace(
            weight=r.float().contiguous(), eps=cfg.norm_eps  # noqa: F821
        ),
    )
    pages = torch.full(
        ((n + 15) // 16, 16, 512), float("nan"), device=dev, dtype=x.dtype
    )
    bt = torch.arange(len(pages), device=dev, dtype=torch.int32)[None]
    t = torch.arange(n, device=dev, dtype=torch.int32)
    z = torch.zeros_like(t)
    indices = torch.stack((z if one else t, z, t, z), 1)
    arena = Arena(dev)

    def apply(part, p):
        vals = fixed(part, w, torch.bfloat16)
        wr = p[-2:]
        plan = CompressPlan(p, wr, len(p), len(wr))
        step = SimpleNamespace(plans={1: plan}, slots=z[:1], max_q_len=len(part))
        return compress_batch(
            arena, 20, comp, vals[None], None, step, table, scatter=(pages, bt)
        )[0]

    chunk = 1 if one else n
    latent = torch.cat(
        [apply(a, b) for a, b in zip(x.split(chunk), indices.split(chunk))]
    )
    return latent, pages.view(-1, 512)[:n]


class CompressOne(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, table):
        ctx.model = m
        ctx.save_for_backward(h)
        return pooled(
            h, m.compressor.wkv.weight, m.compressor.norm.weight, table, False
        )

    @staticmethod
    def backward(ctx, dl, dk):
        (x,) = ctx.saved_tensors
        with torch.enable_grad():
            a = x.detach().requires_grad_()
            latent = ctx.model.compressor(a[None])
            rotated = rotate(latent, ctx.model.freqs(len(a), a.device), 64)
            (g,) = torch.autograd.grad((latent, rotated), a, (dl[None], dk[None]))
        return g, None, None


def reindex(h, z, idx, table, plane, blocks, one):
    rows = len(h)
    dev = h.device
    pos = torch.arange(rows, device=dev, dtype=torch.long)
    # cfg is set on this module by stage_packed.py (F821)
    tile = cfg.candidate_block_size  # noqa: F821
    bt = torch.arange(len(plane), device=dev, dtype=torch.int32)[None]
    width = 1 if one else rows

    def run(a, b, p, candidates):
        q, s, _ = fused_dual_rmsnorm_mxfp8_quant(
            *b.split((1280, 512), -1),
            *idx.norm,
            # cfg is set on this module by stage_packed.py (F821)
            cfg.norm_eps,  # noqa: F821
            # cfg is set on this module by stage_packed.py (F821)
            eps_k=cfg.norm_eps,  # noqa: F821
            amax_floor=AMAX_FLOOR_VALUE,
        )
        query = table(gemm(q, s, idx.qb).view(1, -1, 32, 128), p)[0]
        w = fixed(a, idx.wg, torch.bfloat16)
        visible = (p + 1).int()
        bound = bind_candidates(
            candidates, bt, torch.zeros_like(visible), 1, visible, rows_per_block=tile
        )
        selected, _ = score_topk_paged(
            query,
            w,
            IndexUnits(plane),
            bt,
            visible,
            candidates=bound,
            # cfg is set on this module by stage_packed.py (F821)
            topk=cfg.index_topk,  # noqa: F821
            weights_scale=128**-0.5 * 32**-0.5,
            block_size=tile,
        )
        return selected

    selection = torch.cat(
        [
            run(*part)
            for part in zip(
                h.split(width), z.split(width), pos.split(width), blocks.split(width)
            )
        ]
    )
    valid(selection, rows)
    return selection


class Collapse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, normalizer, *args):
        ctx.normalizer = normalizer
        ctx.save_for_backward(*args)
        return normalizer(SinglePassHCState(*args).collapse().reshape(-1, 5120))

    @staticmethod
    def backward(ctx, dy):
        with torch.enable_grad():
            args = tuple(a.detach().requires_grad_() for a in ctx.saved_tensors)
            x, pre, v, b, c = args
            z = Block.hc_post(v, x, b, c)
            q = Block.hc_pre(z, pre)[0].float()
            h = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + ctx.normalizer.eps)
            y = (h * ctx.normalizer.weight.float()).bfloat16()
            grads = torch.autograd.grad(y, args, dy)
        return None, *grads


def paged(q, k, w, ratio, cfg):
    n = len(q)
    assert (
        q.shape == (n, 32, 128) and w.shape == (n, 32) and k.shape == (n // ratio, 128)
    )
    tile = cfg.candidate_block_size
    assert tile == 8
    width = (
        indexer_block_regions(fp8_indexer_block_fields(tile, 128, torch.float8_e4m3fn))[
            1
        ]
        // tile
    )
    plane = torch.zeros(
        ((len(k) + tile - 1) // tile, tile, width), device=q.device, dtype=torch.uint8
    )
    bt = torch.arange(len(plane), device=q.device, dtype=torch.int32)[None]
    pos = torch.arange(1, n + 1, device=q.device, dtype=torch.int32)
    visible = pos // ratio
    ids = pos[ratio - 1 :: ratio] - 1
    one = False
    z = torch.zeros_like(ids)
    plan = torch.stack((z if one else ids, z, ids, z), 1)

    def write(a, meta):
        write_index_rows(
            a,
            plane,
            meta,
            bt,
            tile,
            ratio=ratio,
            rows_per_block=tile,
            scale_fmt=INDEX_FP8_SCALE_FMT,
        )

    def score(a, b, v):
        chosen, blocks = score_topk_paged(
            a,
            b,
            IndexUnits(plane),
            bt.expand(len(a), -1).contiguous(),
            v,
            topk=cfg.index_topk,
            weights_scale=128**-0.5 * 32**-0.5,
            block_size=tile,
            candidate_count=cfg.candidate_topk_blocks if ratio == 1 else 0,
        )
        return chosen, blocks

    if one:
        selected = []
        for t in range(n):
            write(k[t : t + 1], plan[t : t + 1])
            selected.append(score(q[t : t + 1], w[t : t + 1], visible[t : t + 1]))
        rows, candidates = map(torch.cat, zip(*selected))
    else:
        write(k, plan)
        rows, candidates = score(q, w, visible)
    return rows, candidates, plane


def valid(rows, n):
    vis = torch.arange(1, n + 1, device=rows.device)
    # cfg is set on this module by stage_packed.py (F821)
    assert rows.shape == (n, cfg.index_topk)  # noqa: F821
    # cfg is set on this module by stage_packed.py (F821)
    lengths = ((rows >= 0).sum(1) == vis.clamp_max(cfg.index_topk)).all()  # noqa: F821
    in_range = ((rows >= -1) & (rows < vis[:, None])).all()
    ordered = ((rows[:, 1:] < 0) | (rows[:, 1:] > rows[:, :-1])).all()
    assert lengths & in_range & ordered
