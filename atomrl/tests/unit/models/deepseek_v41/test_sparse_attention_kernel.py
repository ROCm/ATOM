# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sparse attention through AITER's `sparse_mla_dsv4_train` against the fp32 gather of
`ops._sparse_attention`: forward, dq, dkv and d(attn_sink), over empty slots, repeated slots, rows
with no slot, and the sink.

Without a GPU the op is replaced by its contract (one pool of kv rows, no batch) in torch, which
leaves what `lumen.kernels.dsv41.sparse_attention` does around it."""

import importlib
import sys
from types import ModuleType

import pytest
import torch
from atomrl.lumen.kernels.dsv41 import sparse_attention as adapter
from atomrl.lumen.kernels.dsv41.sparse_attention import sparse_attention
from atomrl.models.deepseek_v41 import ops

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OP = "aiter.ops.triton.attention.sparse_mla_dsv4_train"


@pytest.fixture(autouse=True)
def op(monkeypatch):
    if DEVICE == "cuda":
        return importlib.import_module(OP)
    module = ModuleType(OP)
    module.calls = []

    def contract(q, kv, attn_sink, indices, scale, query_chunk):
        module.calls.append(query_chunk)
        assert indices.dtype == torch.int32 and attn_sink.dtype == torch.float32
        assert all(t.is_contiguous() for t in (q, kv, indices))
        out = ops._sparse_attention(q[None], kv[None], attn_sink, indices[None], scale)
        return out[0]

    module.sparse_mla_dsv4_train = contract
    names = OP.split(".")
    for n in range(1, len(names)):
        name = ".".join(names[:n])
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, OP, module)
    return module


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
@pytest.mark.skipif(DEVICE == "cpu", reason="the kernels' bf16 rounding")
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
    q, kv, sink, idx = _inputs("empty-rows")
    out = sparse_attention(q, kv, sink, idx, 0.17)
    out.sum().backward()
    assert out[0, 1].abs().max() == 0 and out[1, 4].abs().max() == 0
    assert q.grad[0, 1].abs().max() == 0 and q.grad[1, 4].abs().max() == 0


def test_the_kv_gradient_is_the_same_twice_and_in_query_chunks(monkeypatch):
    """Two runs agree bit for bit, and chunking the queries changes only the rounding."""
    q, kv, sink, idx = _inputs("repeated")
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
    grads = []
    for chunk in (1024, 1024, 3):
        monkeypatch.setattr(adapter, "QUERY_CHUNK", chunk)
        grads.append(_run(sparse_attention, q, kv, sink, idx, 0.17, dout)[1])
    assert all(torch.equal(a, b) for a, b in zip(grads[0], grads[1]))
    for a, b in zip(grads[2], grads[0]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(DEVICE == "cuda", reason="reads what the stand-in was called with")
def test_the_backward_is_asked_to_run_in_query_chunks(op):
    """Without a chunk the op holds an fp32 kv row for every (query, slot)."""
    sparse_attention(*_inputs("random"), 0.17)
    assert op.calls == [adapter.QUERY_CHUNK] and adapter.QUERY_CHUNK <= 1024


def test_shapes_that_do_not_match_are_refused():
    q, kv, sink, idx = _inputs("random")
    for args, message in (
        ((q, kv[:1], sink, idx), "kv .* does not match q"),
        ((q, kv[..., :16], sink, idx), "kv .* does not match q"),
        ((q, kv, sink, idx[:, :4]), "topk_idxs .* does not match q"),
        ((q, kv, sink[:3], idx), "one logit per head"),
    ):
        with pytest.raises(ValueError, match=message):
            sparse_attention(*args, 0.17)
