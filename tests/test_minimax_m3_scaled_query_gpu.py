# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The softmax scale in MiniMax-M3's prefill query (ATOM_MINIMAX_M3_QKV_SCALED_QUERY) and P = 2**score behind it
(``p_bf16``) on gfx1250, through the layer's own ops: K, V, the index and the blocks a layer selects are the bytes of a
step without them, and o_proj's input is as near to an FP64 attention over the cache as before. Needs an aiter, or an
extension (``ATOM_EXTENSIONS``), with both.
"""

import math
from types import SimpleNamespace

import pytest
import test_minimax_m3_last_layer_rows_gpu as layer_gpu
import test_minimax_m3_qkv_head_norm_gpu as front_gpu
import torch

from atom.model_ops.minimax_m3 import sparse_attn_nvfp4 as nvfp4

pytestmark = pytest.mark.arch("gfx1250")

D, PAGE, NQ, NKV = 128, 128, 64, 4
# (tokens cached by an earlier step, tokens of this one): 9000 rows, which aiter's v3 kernel runs itself
REQUESTS = ((3000, 8200), (2100, 30), (384, 641), (5000, 129))
ROWS = sum(new for _, new in REQUESTS)
# its fixtures: the switches of a server with ATOM_MINIMAX_M3_QKV_HEAD_NORM, a projection and its norms
_on, layer = front_gpu._on, front_gpu.layer


@pytest.fixture
def arm(monkeypatch):
    """Sets the switches of one run; what was parsed of them is cached."""
    asked_once = nvfp4._prefill_reuse_impl, nvfp4.free_p_limit

    def set_run(on):
        opts = "mxfp8=1,pair_by=1,p_bf16=1" if on else "mxfp8=1"
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_OPTS", opts)
        monkeypatch.setenv("ATOM_MINIMAX_M3_QKV_SCALED_QUERY", str(int(on)))
        for choice in asked_once:
            choice.cache_clear()

    yield set_run
    for choice in asked_once:
        choice.cache_clear()


def dequantized(plane, scale):
    """NVFP4 ``[..., 64]`` codes and ``[..., 8]`` scales in FP64."""
    code = torch.stack([plane & 15, plane >> 4], -1).flatten(-2).long()
    sizes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda").double()
    value = sizes[code & 7] * torch.where(code > 7, -1.0, 1.0)
    scale = scale.view(torch.float8_e4m3fn).double()
    return value * scale.repeat_interleave(16, -1)


def exact(cache, q, table, context, rows):
    """The attention of ``rows`` ([row * 4 + KV head]) over its selected pages, in FP64: [n, 16, 128]."""
    planes = cache["layer_0"]
    out = []
    for r in rows.split(16):
        page, head = table[r].long() // NKV, (r % NKV)[:, None]
        k, v = (
            dequantized(p[page, head], s[page, head]).flatten(1, 2)
            for p, s in (
                (planes.k_cache, planes.k_scale),
                (planes.v_cache, planes.v_scale),
            )
        )
        score = q[r].double() @ k.transpose(1, 2) * D**-0.5
        hidden = torch.arange(16 * PAGE, device="cuda") >= context[r][:, None]
        score = score.masked_fill(hidden[:, None], -torch.inf)
        out.append(score.softmax(-1) @ v)
    return torch.cat(out)


@torch.inference_mode()
def test_only_the_query_and_the_attention_change(monkeypatch, arm, layer):
    batch, max_len = len(REQUESTS), 1 << 16
    *rigs, table, _ = layer_gpu.rigs(monkeypatch, REQUESTS, batch, max_len)
    codes, scales = front_gpu.activation(layer, ROWS, False)
    sized = layer_gpu.split(
        torch.empty(ROWS, layer_gpu.WIDTH, dtype=torch.bfloat16, device="cuda")
    )  # q, k and v only say how many rows there are
    real, results = nvfp4._flydsl_attention, []
    for rig, on in zip(rigs, (False, True), strict=True):
        arm(on)
        rig.impl.fused_qkv_linear = (layer.linear,)
        rig.impl.note_score_bound()
        assert rig.impl._free_p is on
        seen = {}

        def attention(q, *args, seen=seen, **kw):
            seen.update(q=q.clone(), table=args[4].clone(), context=args[5].clone())
            seen.update(scale=args[6], bounded=kw["bounded"])
            return real(q, *args, **kw)

        monkeypatch.setattr(nvfp4, "_flydsl_attention", attention)
        _, positions = layer_gpu.make_step(
            monkeypatch, rig.cache, REQUESTS, table, batch
        )
        ran = layer.linear.ran
        out = (
            torch.empty(ROWS, NQ * D, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.empty(ROWS, NQ * 4, dtype=torch.float8_e8m0fnu, device="cuda"),
        )
        rig.impl.forward_impl(
            *sized,
            position=positions,
            q_scale=scales,
            qkv=codes,
            quantized_output=out[0],
            output_scale=out[1],
        )

        assert layer.linear.ran == ran  # the GEMM with the insert, not the plain one
        assert seen["bounded"] is on
        results.append(SimpleNamespace(rig=rig, out=out, **seen))
    off, on = results

    # what the switch does to the query, and the rest of the scale
    factor = D**-0.5 * math.log2(math.e)
    assert off.scale == D**-0.5 and on.scale == pytest.approx(1 / math.log2(math.e))
    ratio = on.q.double() / off.q.double()
    big = off.q.abs() > 0.05 * off.q.abs().amax(-1, keepdim=True)
    assert ((ratio[big] / factor - 1).abs() < 2.1 * 2**-8).all()
    # the caches, the index and the selection
    for a, b in zip(off.rig.pools, on.rig.pools, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(off.table, on.table) and torch.equal(off.context, on.context)
    # o_proj's input against FP64, each run over its own query
    picked = torch.randperm(ROWS * NKV, device="cuda")[:512]
    errors = []
    for run in results:
        q = run.q.view(-1, 16, D).double() * (run.scale / D**-0.5)
        want = exact(run.rig.cache, q, run.table, run.context, picked)
        c, s = (t.view(ROWS * NKV, -1)[picked] for t in run.out)
        got = c.double() * s.double().repeat_interleave(32, -1)
        assert got.isfinite().all()
        want = want.flatten(1)
        errors.append((got - want).norm(dim=1) / want.norm(dim=1))
    assert errors[1].mean() < errors[0].mean() * 1.02
    assert errors[1].max() < errors[0].max() * 1.1
