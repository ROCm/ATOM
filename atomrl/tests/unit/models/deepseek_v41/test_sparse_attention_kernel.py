# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused sparse-attention kernels against the fp32 gather of `ops._sparse_attention`: forward,
dq, dkv and d(attn_sink), over empty slots, repeated slots, rows with no slot, and the sink.

On a host without a GPU they run under Triton's interpreter (TRITON_INTERPRET=1), in fp32.
"""

import os

import pytest
import torch
from atomrl.models.deepseek_v41 import ops

triton = pytest.importorskip("triton")
if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("needs a GPU, or TRITON_INTERPRET=1", allow_module_level=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _inputs(case, dtype=torch.float32, b=2, s=5, h=4, n=24, t=40, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, s, h, d, generator=g)
    kv = torch.randn(b, n, d, generator=g)
    sink = torch.randn(h, generator=g)
    idx = torch.randint(0, n, (b, s, t), generator=g)
    idx[torch.rand(b, s, t, generator=g) < 0.3] = -1
    if case == "repeated":
        idx[:, :, 1::2] = idx[:, :, ::2]
    elif case == "empty-rows":
        idx[0, 1] = -1
        idx[-1, 4] = -1
    elif case == "large-sink":
        sink = sink * 20
    elif case == "no-empty-slots":
        idx = idx.clamp_min(0)
    tensors = [x.to(DEVICE, dtype).requires_grad_() for x in (q, kv)]
    return (*tensors, sink.to(DEVICE).requires_grad_(), idx.to(DEVICE))


def _run(fn, q, kv, sink, idx, scale, dout):
    out = fn(q, kv, sink, idx, scale)
    out.backward(dout)
    grads = [x.grad.clone() for x in (q, kv, sink)]
    for x in (q, kv, sink):
        x.grad = None
    return out.detach(), grads


@pytest.mark.parametrize(
    "case", ["random", "repeated", "empty-rows", "large-sink", "no-empty-slots"]
)
def test_the_kernels_are_the_fp32_gather(case):
    from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

    q, kv, sink, idx = _inputs(case)
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    want, want_grads = _run(ops._sparse_attention, q, kv, sink, idx, 0.17, dout)
    got, got_grads = _run(sparse_attention, q, kv, sink, idx, 0.17, dout)

    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    for name, g, w in zip(("dq", "dkv", "dsink"), got_grads, want_grads):
        torch.testing.assert_close(
            g, w, rtol=1e-4, atol=1e-5, msg=lambda m, name=name: f"{name}: {m}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE == "cpu", reason="the interpreter has no bf16 dot")
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param({}, id="small"),
        pytest.param(
            {"b": 2, "s": 32, "h": 64, "n": 700, "t": 640, "d": 512},
            id="release-heads",
        ),
    ],
)
@pytest.mark.parametrize("case", ["random", "repeated", "empty-rows"])
def test_bf16_inputs_cost_no_more_than_their_rounding(case, shape):
    """The model's dtype. P and dS are rounded to bf16 before the dots, so the kernels are off the
    fp32 gather of the same bf16 inputs by a few bf16 roundings (2^-9 each)."""
    from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

    q, kv, sink, idx = _inputs(case, dtype=torch.bfloat16, **shape)
    scale = q.size(-1) ** -0.5
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1))
    dout = dout.to(DEVICE, torch.bfloat16)
    want, want_grads = _run(ops._sparse_attention, q, kv, sink, idx, scale, dout)
    got, got_grads = _run(sparse_attention, q, kv, sink, idx, scale, dout)

    for name, g, w in zip(
        ("out", "dq", "dkv", "dsink"), (got, *got_grads), (want, *want_grads)
    ):
        assert g.dtype == w.dtype, name
        error = (g.double() - w.double()).norm() / w.double().norm()
        assert error < 1e-2, f"{name}: {error:.2e}"


def test_a_row_with_no_slot_outputs_zero_and_passes_no_gradient():
    from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

    q, kv, sink, idx = _inputs("empty-rows")
    out = sparse_attention(q, kv, sink, idx, 0.17)
    out.sum().backward()
    assert out[0, 1].abs().max() == 0 and out[1, 4].abs().max() == 0
    assert q.grad[0, 1].abs().max() == 0 and q.grad[1, 4].abs().max() == 0


@pytest.mark.parametrize(
    "config, heads",
    [
        pytest.param(
            (16, 16, 32, 4, 1), 4, id="two-slot-blocks-a-program-short-last-program"
        ),
        pytest.param((16, 16, 48, 4, 1), 4, id="one-program-a-query-short-last-block"),
        pytest.param((16, 16, 32, 4, 1), 20, id="heads-in-two-blocks"),
    ],
)
def test_the_sorted_kv_gradient_holds_for_every_parts_layout(
    monkeypatch, config, heads
):
    from atomrl.models.deepseek_v41.kernels import sparse_attention as kernels

    monkeypatch.setattr(kernels, "PARTS_CONFIG", config)
    q, kv, sink, idx = _inputs("repeated", h=heads)
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    _, want = _run(ops._sparse_attention, q, kv, sink, idx, 0.17, dout)
    _, got = _run(kernels.sparse_attention, q, kv, sink, idx, 0.17, dout)
    for name, g, w in zip(("dq", "dkv", "dsink"), got, want):
        torch.testing.assert_close(
            g, w, rtol=1e-4, atol=1e-5, msg=lambda m, name=name: f"{name}: {m}"
        )


def test_bf16_parts_round_each_slot_once(monkeypatch):
    from atomrl.models.deepseek_v41.kernels import sparse_attention as kernels

    monkeypatch.setattr(kernels, "PARTS_DTYPE", torch.bfloat16)
    q, kv, sink, idx = _inputs("repeated")
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    _, (_, want, _) = _run(ops._sparse_attention, q, kv, sink, idx, 0.17, dout)
    _, (_, got, _) = _run(kernels.sparse_attention, q, kv, sink, idx, 0.17, dout)
    assert not torch.equal(got, want)
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def test_the_sorted_kv_gradient_is_deterministic_across_query_chunks(monkeypatch):
    """Summed a kv row at a time in a fixed order, chunk after chunk: two runs agree bit for bit,
    and chunking the queries changes nothing but the rounding."""
    from atomrl.models.deepseek_v41.kernels import sparse_attention as kernels

    q, kv, sink, idx = _inputs("repeated")
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    grads = []
    for chunk in (1024, 1024, 3):
        monkeypatch.setattr(kernels, "DKV_QUERY_CHUNK", chunk)
        _, (_, dkv, _) = _run(kernels.sparse_attention, q, kv, sink, idx, 0.17, dout)
        grads.append(dkv)
    assert torch.equal(grads[0], grads[1])
    torch.testing.assert_close(grads[2], grads[0], rtol=1e-5, atol=1e-6)


def test_shapes_the_kernels_would_read_out_of_bounds_are_refused():
    from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

    q, kv, sink, idx = _inputs("random")
    for args, message in (
        ((q, kv[:1], sink, idx), "kv .* does not match q"),
        ((q, kv[..., :16], sink, idx), "kv .* does not match q"),
        ((q, kv, sink, idx[:, :4]), "topk_idxs .* does not match q"),
        ((q, kv, sink[:3], idx), "one logit per head"),
        ((q[..., :24], kv[..., :24], sink, idx), "not a power of two"),
    ):
        with pytest.raises(ValueError, match=message):
            sparse_attention(*args, 0.17)
