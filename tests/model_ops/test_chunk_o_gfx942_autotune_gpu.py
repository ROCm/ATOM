# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""On gfx942 the chunk_fwd_o autotune list has BV 128 tiles that match FP32."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a gfx942 GPU", allow_module_level=True)
_props = torch.cuda.get_device_properties(torch.cuda.current_device())
if getattr(_props, "gcnArchName", "").split(":")[0] != "gfx942":
    pytest.skip("exercises the gfx942 chunk_o autotune list", allow_module_level=True)

from triton.runtime.autotuner import Autotuner

from atom.model_ops.fla_ops import chunk_o

H, HG, D, BT = 24, 8, 128, 64
LENGTHS = [(257,), (1,), (63, 64, 65), (129, 257), (1024,)]
BV128 = [(bk, 128, warps, 2) for bk in (32, 64) for warps in chunk_o.NUM_WARPS]


@pytest.fixture(autouse=True)
def _fp32_reference():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


def _autotuner():
    fn = chunk_o.chunk_fwd_kernel_o
    while not isinstance(fn, Autotuner):
        fn = fn.fn
    return fn


def _tile(config):
    return config.kwargs["BK"], config.kwargs["BV"], config.num_warps, config.num_stages


def _inputs(lengths, head_major):
    torch.manual_seed(8791)
    total = sum(lengths)
    offsets, chunks = [0], []
    for seq, length in enumerate(lengths):
        offsets.append(offsets[-1] + length)
        chunks.extend((seq, i) for i in range((length + BT - 1) // BT))
    dev = "cuda"
    q = torch.nn.functional.normalize(torch.randn(1, total, HG, D, device=dev), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(1, total, HG, D, device=dev), dim=-1)
    v = 0.1 * torch.randn(1, H, total, D, device=dev)
    g = -0.002 * torch.rand(1, H, total, device=dev).cumsum(-1)
    if not head_major:
        v, g = v.transpose(1, 2).contiguous(), g.transpose(1, 2).contiguous()
    return {
        "head_major": head_major,
        "offsets": offsets,
        "chunks": chunks,
        "cu_seqlens": torch.tensor(offsets, dtype=torch.int32, device=dev),
        "chunk_indices": torch.tensor(chunks, dtype=torch.int32, device=dev),
        "q": q.to(torch.bfloat16),
        "k": k.to(torch.bfloat16),
        "v": v.to(torch.bfloat16),
        "h": (0.1 * torch.randn(1, len(chunks), H, D, D, device=dev)).to(
            torch.bfloat16
        ),
        "g": g,
    }


def _reference(x):
    # FP32 formula that keeps the kernel's BF16 cast of the causal score matrix.
    q, k, v, h, g = x["q"], x["k"], x["v"], x["h"], x["g"]
    exp = torch.exp2 if x["head_major"] else torch.exp
    out = torch.empty(1, q.shape[1], H, D, dtype=torch.float32, device=q.device)
    for chunk, (seq, i) in enumerate(x["chunks"]):
        lo = x["offsets"][seq] + BT * i
        hi = min(x["offsets"][seq + 1], lo + BT)
        qr = q[0, lo:hi].float().transpose(0, 1).repeat_interleave(H // HG, dim=0)
        kr = k[0, lo:hi].float().transpose(0, 1).repeat_interleave(H // HG, dim=0)
        if x["head_major"]:
            gr, vr, hr = g[0, :, lo:hi], v[0, :, lo:hi], h[0, chunk].transpose(-1, -2)
        else:
            gr, vr, hr = g[0, lo:hi].T, v[0, lo:hi].transpose(0, 1), h[0, chunk]
        acc = torch.matmul(qr, hr.float())
        acc *= exp(gr).unsqueeze(-1)
        causal = torch.matmul(qr, kr.transpose(-1, -2))
        causal *= exp(gr.unsqueeze(-1) - gr.unsqueeze(-2))
        causal = torch.tril(causal).to(torch.bfloat16).float()
        acc += torch.matmul(causal, vr.float())
        out[0, lo:hi] = (acc * D**-0.5).transpose(0, 1)
    return out.to(torch.bfloat16)


def _launch(x):
    return chunk_o.chunk_fwd_o(
        x["q"],
        x["k"],
        x["v"],
        x["h"],
        x["g"],
        cu_seqlens=x["cu_seqlens"],
        chunk_size=BT,
        head_major_vk=x["head_major"],
        chunk_indices=x["chunk_indices"],
    )


def test_gfx942_autotune_list_includes_bv128():
    assert set(BV128) <= {_tile(config) for config in _autotuner().configs}


@pytest.mark.parametrize("lengths", LENGTHS, ids=str)
@pytest.mark.parametrize("head_major", [True, False], ids=["head", "token"])
@pytest.mark.parametrize("tile", BV128, ids=lambda t: "BK{}-BV{}-w{}-s{}".format(*t))
def test_each_bv128_config_matches_reference(monkeypatch, tile, head_major, lengths):
    tuner = _autotuner()
    config = next(config for config in tuner.configs if _tile(config) == tile)
    monkeypatch.setattr(tuner, "configs", [config])
    x = _inputs(lengths, head_major)
    torch.testing.assert_close(_launch(x), _reference(x), rtol=0.02, atol=0.002)


@pytest.mark.parametrize("lengths", LENGTHS, ids=str)
def test_autotuned_launch_matches_reference(lengths):
    x = _inputs(lengths, head_major=True)
    torch.testing.assert_close(_launch(x), _reference(x), rtol=0.02, atol=0.002)
