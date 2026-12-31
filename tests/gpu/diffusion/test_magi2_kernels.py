# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 modules on aiter kernels against plain FP32 references.

Weights are random; shapes are the released model's, with fewer layers.
"""

import math

import pytest
import torch
from torch.nn import functional as F

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.dit import (
    Attention,
    HyperConnection,
    Magi2DiT,
    MoEMLP,
    RoutedExperts,
    _swiglu,
)
from atom.diffusion.models.magi2.layout import SequenceLayout
from atom.diffusion.ulysses import UlyssesGroup

pytestmark = pytest.mark.arch("gfx950")

ARCH = Magi2Arch(num_layers=3, multimodal_layers=(0, 2))
LAYOUT = SequenceLayout((5, 12, 20), audio=20, text=99)
BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield
    torch.cuda.empty_cache()


@torch.no_grad()
def init_random(module):
    """Weights that keep activations near unit scale."""
    for name, p in module.named_parameters():
        if "norm" in name:
            p.uniform_(0.5, 1.5)
        elif p.ndim == 1:
            p.normal_(0, 0.1)
        else:
            p.normal_(0, p.shape[-1] ** -0.5)
    for m in module.modules():
        if isinstance(m, RoutedExperts):
            m.router.weight.normal_(0, 1)
    return module


def build(cls, *args, **kwargs):
    with torch.device("cuda"):
        return init_random(cls(*args, **kwargs))


def error(got, want):
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm()).item()


def randn(*shape, dtype=BF16):
    return torch.randn(*shape, device="cuda", dtype=torch.float32).to(dtype)


# --- references -----------------------------------------------------------


def ref_modal(x, ranges, weights, fn):
    return torch.cat([fn(x[a:b].float(), w) for (a, b), w in zip(ranges, weights)])


def split(weight, size, ranges):
    """One weight per modality range; a shared weight repeats."""
    parts = weight.float().split(size)
    return parts if len(parts) > 1 else parts * len(ranges)


def ref_linear(layer, x, ranges):
    weights = split(layer.weight, layer.outputs, ranges)
    return ref_modal(x, ranges, weights, F.linear)


def ref_norm(layer, x, ranges):
    def norm(x, w):
        return x / (x.pow(2).mean(-1, keepdim=True) + layer.eps).sqrt() * w

    return ref_modal(x, ranges, split(layer.weight, layer.size, ranges), norm)


def ref_rope(x, cache):
    cos, sin = cache.unsqueeze(1).chunk(2, dim=-1)
    a, b, rest = x.split((48, 48, 32), dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), dim=-1)


def ref_attention(m, x, rope, layout):
    a, r = m.arch, layout.modality_ranges
    x = ref_norm(m.pre_norm, x, r)
    gate = ref_linear(m.linear_g, x, r).sigmoid()
    qkv = ref_linear(m.linear_qkv, x, r).view(len(x), -1, a.head_dim)
    q, k, v = qkv.split((a.num_heads, a.num_kv_heads, a.num_kv_heads), dim=1)
    q = ref_rope(ref_norm(m.q_norm, q, r), rope)[: layout.used].transpose(0, 1)
    k = ref_rope(ref_norm(m.k_norm, k, r), rope)[: layout.used].transpose(0, 1)
    v = v[: layout.used].transpose(0, 1)
    repeat = a.num_heads // a.num_kv_heads
    k, v = (t.repeat_interleave(repeat, dim=0) for t in (k, v))
    score = q @ k.transpose(1, 2) / a.head_dim**0.5
    out = score.softmax(-1) @ v
    out = out * (score.logsumexp(-1) - m.sinks[:, None]).sigmoid().unsqueeze(-1)
    full = out.new_zeros(len(x), a.num_heads, a.head_dim)
    full[: layout.used] = out.transpose(0, 1)
    return ref_linear(m.linear_proj, (full * gate.unsqueeze(-1)).flatten(1), r)


def ref_swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    gate, up = gate.clamp(max=7), up.clamp(-7, 7)
    return gate * (1.702 * gate).sigmoid() * (up + 1)


def ref_route(m, x, head):
    a = m.arch
    pool = slice(head * a.experts_per_head, (head + 1) * a.experts_per_head)
    score = (x.float() @ m.router.weight[pool].T).sigmoid()
    ids = (score + m.router.expert_bias[pool]).topk(a.experts_per_token, dim=-1)[1]
    w = score.gather(1, ids)
    return w / w.sum(-1, keepdim=True) * a.route_scale, ids + pool.start


def ref_experts(m, x, gate_up, down):
    out = torch.zeros_like(x, dtype=torch.float32)
    for head in range(m.heads):
        weights, ids = ref_route(m, x[:, head], head)
        for expert in ids.unique().tolist():
            row, slot = (ids == expert).nonzero(as_tuple=True)
            y = ref_swiglu(x[row, head].float() @ gate_up[expert].float().T)
            y = y @ down[expert].float().T
            out[:, head].index_add_(0, row, y * weights[row, slot, None])
    return out


def ref_moe(m, x, layout, gate_up, down):
    a, r = m.arch, layout.modality_ranges
    x = ref_norm(m.pre_norm, x, r)
    heads = ref_linear(m.split_linear, x, r).view(-1, a.moe_heads, a.moe_head_dim)
    out = ref_linear(
        m.merge_linear, ref_experts(m.moe_mlp, heads, gate_up, down).flatten(1), r
    )
    for up, dn in (
        (m.shared_gate_up_proj, m.shared_down_proj),
        (m.modality_gate_up_proj, m.modality_down_proj),
    ):
        out += ref_linear(dn, ref_swiglu(ref_linear(up, x, r)), r)
    return out


def ref_mhc(m, streams, branch, ranges):
    flat = streams.float().flatten(1)
    flat = flat / (flat.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
    weights = split(m.proj.weight, m.outputs, ranges)
    logits = ref_modal(flat, ranges, weights, F.linear) + m.bias
    pre, post, mix = logits.split((4, 4, 16), dim=-1)
    mix = mix.view(-1, 4, 4).softmax(-1) + 1e-12
    for _ in range(20):
        mix = mix / mix.sum(-2, keepdim=True)
        mix = mix / mix.sum(-1, keepdim=True)
    x = (pre.sigmoid().unsqueeze(-1) * streams.float()).sum(1)
    out = 2 * post.sigmoid().unsqueeze(-1) * branch(x).float().unsqueeze(1)
    return mix @ streams.float() + out


# --- tests ----------------------------------------------------------------


def rope_for(layout):
    model = Magi2DiT.__new__(Magi2DiT)
    torch.nn.Module.__init__(model)
    model.arch = ARCH
    return model.rope_cache(layout, fps=25.0, device="cuda")


@pytest.mark.parametrize("modalities", [1, 3])
@torch.no_grad()
def test_attention(modalities):
    layout = SequenceLayout((5, 12, 20), audio=20, text=99, world=8)
    # One rank's view of a padded sequence.
    layout = SequenceLayout(
        layout.grid, layout.audio, layout.text + layout.total - layout.used
    )
    m = build(Attention, ARCH, modalities=modalities)
    # Around the LSE of unit-scale scores, so that the gate is half open.
    m.sinks.normal_(math.log(layout.used) + 0.5, 1)
    x, rope = randn(layout.total, ARCH.hidden_size), rope_for(layout)
    got = m(x, rope=rope, layout=layout, ulysses=UlyssesGroup())
    assert error(got, ref_attention(m, x, rope, layout)) < 2e-2
    # The bound above would notice a gate that is missing or shifted.
    for shift in (-1e4, 0.5):
        sinks = m.sinks.clone()
        m.sinks.add_(shift)
        assert error(got, ref_attention(m, x, rope, layout)) > 1e-1
        m.sinks.copy_(sinks)


@torch.no_grad()
def test_swiglu():
    x = randn(4096, 2 * 2048) * 4
    assert error(_swiglu(x), ref_swiglu(x.float())) < 5e-3


@pytest.mark.parametrize("rows", [77, 1319, 65536])
@torch.no_grad()
def test_router(rows):
    m = build(RoutedExperts, ARCH, heads=2)
    x = randn(rows, ARCH.moe_head_dim)
    weights, ids = m._route(x, 1)
    want_weights, want_ids = ref_route(m, x, 1)
    order, want_order = ids.argsort(-1), want_ids.argsort(-1)
    same = (ids.gather(1, order) == want_ids.gather(1, want_order)).all(-1)
    assert same.float().mean() > 0.999
    got = weights.gather(1, order)[same]
    torch.testing.assert_close(
        got, want_weights.gather(1, want_order)[same], rtol=1e-4, atol=1e-5
    )


# The last one is a full chunk (MOE_INTERMEDIATE_BYTES) and a short second one.
@pytest.mark.parametrize("rows", [77, 1319, 20000, 65536 + 1000])
@torch.no_grad()
def test_experts(rows):
    m = build(RoutedExperts, ARCH, heads=2)
    gate_up, down = m.W_gate_up.clone(), m.W_down.clone()
    m.prepare_weights()
    x = randn(rows, 2, ARCH.moe_head_dim)
    assert error(m(x), ref_experts(m, x, gate_up, down)) < 2e-2


# Large inputs reach the SwiGLU clamp, which the FP8 kernels must apply too.
@pytest.mark.parametrize("scale", [1, 6])
@pytest.mark.parametrize("rows", [1, 77, 20000, 65536 + 1000])
@torch.no_grad()
def test_mxfp8_experts(rows, scale):
    m = build(RoutedExperts, ARCH, heads=2)
    with torch.device("cuda"):
        q = RoutedExperts(ARCH, heads=2, quant="mxfp8")
    q.router.load_state_dict(m.router.state_dict())
    for name in ("W_gate_up", "W_down"):
        q.load_quantized(name, getattr(m, name))
    q.prepare_weights()
    x = randn(rows, 2, ARCH.moe_head_dim) * scale
    error_to_bf16_weights = error(q(x), ref_experts(m, x, m.W_gate_up, m.W_down))
    print(f"mxfp8 rows={rows} scale={scale} error={error_to_bf16_weights:.4f}")
    assert error_to_bf16_weights < 0.1


@torch.no_grad()
def test_mxfp8_experts_need_both_tensors():
    with torch.device("cuda"):
        q = RoutedExperts(ARCH, heads=2, quant="mxfp8")
    with pytest.raises(RuntimeError, match="load_quantized"):
        q.prepare_weights()


@torch.no_grad()
def test_moe_mlp():
    m = build(MoEMLP, ARCH, world=1)
    gate_up, down = m.moe_mlp.W_gate_up.cpu(), m.moe_mlp.W_down.cpu()
    m.moe_mlp.prepare_weights()
    x = randn(LAYOUT.total, ARCH.hidden_size)
    got = m(x, layout=LAYOUT, ulysses=UlyssesGroup())
    # Routing sees BF16 inputs here and FP32 in the reference, so a few rows
    # pick another expert at the top-k boundary.
    assert error(got, ref_moe(m, x, LAYOUT, gate_up.cuda(), down.cuda())) < 5e-2


@pytest.mark.parametrize("modalities", [1, 3])
@torch.no_grad()
def test_hyper_connection(modalities):
    m = build(HyperConnection, ARCH, modalities=modalities)
    # Trained logits are not near zero; make the mix far from uniform.
    m.bias.normal_(0, 2)
    streams = randn(LAYOUT.total, ARCH.num_streams, ARCH.hidden_size)

    def branch(x):
        return x.roll(1, dims=-1)

    got = m(streams, branch, LAYOUT.modality_ranges)
    assert error(got, ref_mhc(m, streams, branch, LAYOUT.modality_ranges)) < 1e-2


@torch.no_grad()
def test_model_runs():
    model = build(Magi2DiT, ARCH)
    for m in model.modules():
        if isinstance(m, RoutedExperts):
            m.prepare_weights()
    video = randn(LAYOUT.video, 48, dtype=torch.float32)
    audio = randn(LAYOUT.audio, 64, dtype=torch.float32)
    text = randn(LAYOUT.text, 5120, dtype=torch.float32)
    rope = model.rope_cache(LAYOUT, fps=25.0, device="cuda")
    out = model(video, audio, text, video_t=0.9, audio_t=0.8, layout=LAYOUT, rope=rope)
    assert [tuple(o.shape) for o in out] == [(LAYOUT.video, 48), (LAYOUT.audio, 64)]
    assert all(o.isfinite().all() and o.std() > 0 for o in out)
