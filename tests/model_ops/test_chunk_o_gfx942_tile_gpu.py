# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx942 80-CU fixed chunk_fwd_o tile matches the autotuned launch."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a gfx942 GPU with 80 CUs", allow_module_level=True)

from atom.model_ops.fla_ops import chunk_o

_props = torch.cuda.get_device_properties(torch.cuda.current_device())
if (
    getattr(_props, "gcnArchName", "").split(":")[0] != "gfx942"
    or _props.multi_processor_count != 80
):
    pytest.skip("exercises the gfx942 80-CU tile", allow_module_level=True)

H, HG, D, BT = 24, 8, 128, 64
LENGTHS = [(257,), (1,), (63, 64, 65), (129, 257), (1024,)]
FIXED = {"BK": 64, "BV": 128, "num_warps": 4, "num_stages": 2}


@pytest.fixture(autouse=True)
def _fp32_reference():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


def _inputs(lengths):
    torch.manual_seed(8791)
    total = sum(lengths)
    offsets, chunks = [0], []
    for seq, length in enumerate(lengths):
        offsets.append(offsets[-1] + length)
        chunks.extend((seq, i) for i in range((length + BT - 1) // BT))
    dev = "cuda"
    q = torch.nn.functional.normalize(torch.randn(1, total, HG, D, device=dev), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(1, total, HG, D, device=dev), dim=-1)
    return {
        "offsets": offsets,
        "chunks": chunks,
        "cu_seqlens": torch.tensor(offsets, dtype=torch.int32, device=dev),
        "chunk_indices": torch.tensor(chunks, dtype=torch.int32, device=dev),
        "q": q.to(torch.bfloat16),
        "k": k.to(torch.bfloat16),
        "v": (0.1 * torch.randn(1, H, total, D, device=dev)).to(torch.bfloat16),
        "h": (0.1 * torch.randn(1, len(chunks), H, D, D, device=dev)).to(
            torch.bfloat16
        ),
        "g": -0.002 * torch.rand(1, H, total, device=dev).cumsum(-1),
    }


def _reference(x):
    # FP32 formula that keeps the kernel's BF16 cast of the causal score matrix.
    q, k, v, h, g = x["q"], x["k"], x["v"], x["h"], x["g"]
    out = torch.empty(1, q.shape[1], H, D, dtype=torch.float32, device=q.device)
    for chunk, (seq, i) in enumerate(x["chunks"]):
        lo = x["offsets"][seq] + BT * i
        hi = min(x["offsets"][seq + 1], lo + BT)
        qr = q[0, lo:hi].float().transpose(0, 1).repeat_interleave(H // HG, dim=0)
        kr = k[0, lo:hi].float().transpose(0, 1).repeat_interleave(H // HG, dim=0)
        gr = g[0, :, lo:hi]
        acc = torch.matmul(qr, h[0, chunk].float().transpose(-1, -2))
        acc *= torch.exp2(gr).unsqueeze(-1)
        causal = torch.matmul(qr, kr.transpose(-1, -2))
        causal *= torch.exp2(gr.unsqueeze(-1) - gr.unsqueeze(-2))
        causal = torch.tril(causal).to(torch.bfloat16).float()
        acc += torch.matmul(causal, v[0, :, lo:hi].float())
        out[0, lo:hi] = (acc * D**-0.5).transpose(0, 1)
    return out.to(torch.bfloat16)


def _launch(monkeypatch, x, enabled, out=None):
    monkeypatch.setattr(chunk_o, "_USE_GFX942_TILE", enabled)
    if out is None:
        out = torch.empty(1, x["q"].shape[1], H, D, dtype=torch.bfloat16, device="cuda")
    return chunk_o.chunk_fwd_o(
        x["q"],
        x["k"],
        x["v"],
        x["h"],
        x["g"],
        cu_seqlens=x["cu_seqlens"],
        chunk_size=BT,
        o=out,
        head_major_vk=True,
        chunk_indices=x["chunk_indices"],
    )


def _selected(x, **overrides):
    args = {
        "q": x["q"],
        "k": x["k"],
        "v": x["v"],
        "h": x["h"],
        "g": x["g"],
        "cu_seqlens": x["cu_seqlens"],
        "chunks": x["chunk_indices"],
        "BT": BT,
        "NT": len(x["chunks"]),
        "head_major_vk": True,
    }
    args.update(overrides)
    return chunk_o._use_gfx942_tile(**args)


def test_selection_is_opt_in_and_shape_exact(monkeypatch):
    assert chunk_o._is_gfx942_80cu(torch.cuda.current_device())
    x = _inputs((129,))
    q, k, v, h, g = x["q"], x["k"], x["v"], x["h"], x["g"]
    monkeypatch.setattr(chunk_o, "_USE_GFX942_TILE", False)
    assert not _selected(x)
    monkeypatch.setattr(chunk_o, "_USE_GFX942_TILE", True)
    assert _selected(x)
    assert not _selected(x, head_major_vk=False)
    assert not _selected(x, BT=32)
    assert not _selected(x, h=h.float())
    assert not _selected(x, g=None)
    assert not _selected(x, g=g.to(torch.bfloat16))
    assert not _selected(x, cu_seqlens=None)
    assert not _selected(x, q=q.transpose(1, 2).contiguous().transpose(1, 2))
    assert not _selected(x, q=q[..., :64].contiguous(), k=k[..., :64].contiguous())
    assert not _selected(x, q=q.repeat(1, 1, 2, 1), k=k.repeat(1, 1, 2, 1))
    assert not _selected(
        x, v=v.repeat(1, 2, 1, 1), h=h.repeat(1, 1, 2, 1, 1), g=g.repeat(1, 2, 1)
    )
    assert not _selected(x, q=torch.cat([q, q]), k=torch.cat([k, k]))
    assert not _selected(x, NT=len(x["chunks"]) + 1)


def _record_fixed_launches(monkeypatch):
    seen = []
    launcher = chunk_o._chunk_fwd_kernel_o_gfx942_tile

    class Recorder:
        def __getitem__(self, grid):
            launch = launcher[grid]

            def run(*args, **kwargs):
                seen.append({key: kwargs[key] for key in FIXED})
                return launch(*args, **kwargs)

            return run

    monkeypatch.setattr(chunk_o, "_chunk_fwd_kernel_o_gfx942_tile", Recorder())
    return seen


def test_fixed_tile_launch_config(monkeypatch):
    seen = _record_fixed_launches(monkeypatch)
    _launch(monkeypatch, _inputs((257,)), True)
    torch.cuda.synchronize()
    assert seen == [FIXED]


@pytest.mark.parametrize("lengths", LENGTHS, ids=str)
def test_fixed_tile_matches_autotuned_and_reference(monkeypatch, lengths):
    x = _inputs(lengths)
    seen = _record_fixed_launches(monkeypatch)
    autotuned = _launch(monkeypatch, x, False)
    assert seen == []
    fixed = _launch(monkeypatch, x, True)
    assert seen == [FIXED]
    torch.cuda.synchronize()
    expected = _reference(x)
    for got in (autotuned, fixed):
        torch.testing.assert_close(got, expected, rtol=0.02, atol=0.002)
    torch.testing.assert_close(fixed, autotuned, rtol=0.02, atol=0.002)


def test_fixed_tile_graph_replay_reads_updated_state(monkeypatch):
    x = _inputs((257,))
    seen = _record_fixed_launches(monkeypatch)
    out = _launch(monkeypatch, x, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(monkeypatch, x, True, out)
    assert seen == [FIXED, FIXED]
    x["h"].mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, _reference(x), rtol=0.02, atol=0.002)
