# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import math
import os

import pytest
import torch
from atomrl.models.deepseek_v41 import ops


def test_e2m1_grid_values_are_fixed_points():
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert torch.equal(ops.round_e2m1(grid), grid)
    assert torch.equal(ops.round_e2m1(-grid), -grid)


@pytest.mark.parametrize(
    "x,want",
    [
        (0.25, 0.0),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (5.0, 4.0),
        (-2.5, -2.0),
    ],
)
def test_e2m1_ties_go_to_the_even_mantissa(x, want):
    assert ops.round_e2m1(torch.tensor([x])).item() == want


def test_e2m1_rounds_to_the_nearest_value_off_ties():
    x = torch.tensor([0.26, 0.74, 1.3, 2.6, 4.9, 5.1])
    assert ops.round_e2m1(x).tolist() == [0.5, 0.5, 1.5, 3.0, 4.0, 6.0]


def test_pow2_ceil_keeps_powers_of_two_and_rounds_others_up():
    x = torch.tensor([0.25, 1.0, 1.5, 3.0, 2.0**-20, 2.0**-20 * 1.01])
    assert ops.pow2_ceil(x).tolist() == [0.25, 1.0, 2.0, 4.0, 2.0**-20, 2.0**-19]


def _nearest(v: float, mantissa_bits: int, min_exponent: int) -> float:
    """`v` rounded to a float format of so many mantissa bits, ties to even."""
    if v == 0:
        return 0.0
    exponent = max(math.floor(math.log2(abs(v))), min_exponent)
    step = 2.0 ** (exponent - mantissa_bits)
    return round(v / step) * step


def _quantized(x, block, top, scale_of, mantissa_bits, min_exponent):
    """Each block over its scale, rounded and clamped to `top`, in float64 and one value at a time."""
    out = []
    for group in x.double().reshape(-1, block).tolist():
        scale = scale_of(max(abs(v) for v in group))
        for v in group:
            q = _nearest(max(-top, min(top, v / scale)), mantissa_bits, min_exponent)
            out.append(q * scale)
    return torch.tensor(out, dtype=torch.float64).view(x.shape)


def _next_power(v: float) -> float:
    return 2.0 ** math.ceil(math.log2(v))


def _values(seed):
    """Blocks of ordinary values, of tiny ones (the scale's floor) and one of zeros."""
    x = 3 * torch.randn(4, 64, generator=torch.Generator().manual_seed(seed))
    x[1] *= 1e-7
    x[2, :32] = 0
    return x


def test_fp8_fake_quant_scales_each_block_by_a_power_of_two():
    x = _values(0)
    want = _quantized(x, 32, 448, lambda m: _next_power(max(m, 1e-4) / 448), 3, -6)
    got = ops.fp8_fake_quant(x, 32, True)
    assert torch.equal(got.double(), want)

    exact = _quantized(x, 32, 448, lambda m: max(m, 1e-4) / 448, 3, -6)
    unrounded = ops.fp8_fake_quant(x, 32, False)
    torch.testing.assert_close(unrounded.double(), exact, rtol=1e-5, atol=0)
    assert not torch.allclose(want, exact, rtol=1e-3)


def test_fp4_fake_quant_takes_the_scale_format_asked_for():
    x = _values(1)
    floor = 6 * 2.0**-126
    power = _quantized(x, 16, 6, lambda m: _next_power(max(m, floor) / 6), 1, 0)
    assert torch.equal(ops.fp4_fake_quant(x, 16, "e8m0").double(), power)

    e4m3 = _quantized(
        x, 16, 6, lambda m: _nearest(max(m, 6 * 2.0**-9) / 6, 3, -6), 1, 0
    )
    got = ops.fp4_fake_quant(x, 16, "e4m3").double()
    torch.testing.assert_close(got, e4m3, rtol=1e-6, atol=0)
    assert not torch.allclose(power, e4m3, rtol=1e-3)
    with pytest.raises(ValueError, match="unknown FP4 scale format"):
        ops.fp4_fake_quant(x, 16, "e5m2")


def _dense_reference(q, kv, sink, idxs, scale):
    b, s, h, d = q.shape
    out = torch.zeros(b, s, h, d)
    for bi in range(b):
        for si in range(s):
            valid = [int(i) for i in idxs[bi, si] if i >= 0]
            rows = kv[bi, valid].float()
            for hi in range(h):
                logits = torch.cat(
                    [(rows @ q[bi, si, hi].float()) * scale, sink[hi : hi + 1].float()]
                )
                p = logits.softmax(-1)[:-1]
                out[bi, si, hi] = p @ rows if valid else 0
    return out


def test_sparse_attention_matches_a_dense_softmax_with_a_sink():
    torch.manual_seed(0)
    b, s, h, d, n, t = 2, 5, 3, 8, 11, 4
    q, kv, sink = torch.randn(b, s, h, d), torch.randn(b, n, d), torch.randn(h)
    idxs = torch.stack(
        [torch.stack([torch.randperm(n)[:t] for _ in range(s)]) for _ in range(b)]
    ).int()
    idxs[0, 1, 2:] = -1
    idxs[1, 3, :] = -1

    got = ops.sparse_attention(q, kv, sink, idxs, 0.3)

    assert torch.allclose(got, _dense_reference(q, kv, sink, idxs, 0.3), atol=1e-6)
    assert torch.equal(got[1, 3], torch.zeros(h, d))


def test_sparse_attention_over_query_chunks_is_the_same_and_so_is_its_gradient(
    monkeypatch,
):
    g = torch.Generator().manual_seed(3)
    q = torch.randn(2, 13, 4, 16, generator=g).requires_grad_()
    kv = torch.randn(2, 20, 16, generator=g).requires_grad_()
    sink = torch.randn(4, generator=g).requires_grad_()
    idxs = torch.randint(-1, 20, (2, 13, 7), generator=g).int()
    w = torch.randn(2, 13, 4, 16, generator=g)

    want = ops.sparse_attention(q, kv, sink, idxs, 0.25)
    grads = torch.autograd.grad((want * w).sum(), (q, kv, sink))
    monkeypatch.setattr(ops, "SPARSE_ATTENTION_QUERY_CHUNK", 4)
    got = ops.sparse_attention(q, kv, sink, idxs, 0.25)
    chunked = torch.autograd.grad((got * w).sum(), (q, kv, sink))

    assert torch.equal(got, want)
    for a, b in zip(chunked, grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def _csr_kernel(calls=None):
    """ATOM's `sparse_attn_v4_paged_2src` contract in plain torch (fp32 inside, bf16 out): each
    query attends to its CSR rows of the pool (-1 skipped, a repeat counted twice) plus a sink.
    """

    def kernel(
        q, pool, indices, indptr, kv, indices_extend, indptr_extend, attn_sink, scale
    ):
        if calls is not None:
            calls.append(q.shape)
        assert (
            q.dtype == pool.dtype == torch.bfloat16
            and indices.dtype == indptr.dtype == torch.int32
        )
        assert indices_extend.numel() == 0 and not indptr_extend.any()
        # ATOM's fast path does not skip -1: the list holds valid rows only
        assert (indices >= 0).all() and indptr[-1] == indices.numel()
        out = torch.zeros(q.shape, dtype=torch.float32)
        for t in range(q.size(0)):
            rows = indices[indptr[t] : indptr[t + 1]].long()
            if rows.numel() == 0:
                continue
            k = pool[rows].float()
            scores = torch.einsum("hd,td->ht", q[t].float(), k) * scale
            p = torch.cat([scores, attn_sink.view(-1, 1)], dim=-1).softmax(dim=-1)[
                :, :-1
            ]
            out[t] = p @ k
        return out.to(torch.bfloat16)

    return kernel


def _bf16_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(2, 13, 4, 16, generator=g).to(torch.bfloat16)
    kv = torch.randn(2, 20, 16, generator=g).to(torch.bfloat16)
    sink = torch.randn(4, generator=g)
    idxs = torch.randint(-1, 20, (2, 13, 7), generator=g).int()
    idxs[1, 3] = -1
    idxs[0, 2, :3] = 5  # a row read three times
    return q, kv, sink, idxs


def test_sparse_attention_through_a_csr_kernel_is_the_gather():
    q, kv, sink, idxs = _bf16_inputs(4)

    got = ops.sparse_attention_csr(q, kv, sink, idxs, 0.25, _csr_kernel())

    assert got.shape == q.shape and got.dtype == q.dtype
    torch.testing.assert_close(
        got, ops._sparse_attention(q, kv, sink, idxs, 0.25), rtol=0, atol=2e-2
    )
    assert torch.equal(got[1, 3], torch.zeros(4, 16, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "setting,forward_only,grad,taken",
    [
        ("atom", True, False, True),
        ("atom", False, False, False),
        ("atom", True, True, False),
        ("reference", True, False, False),
    ],
)
def test_only_the_log_prob_forward_takes_the_atom_kernel(
    monkeypatch, setting, forward_only, grad, taken
):
    """An update's forward also runs without autograd under a reentrant checkpoint, and its
    backward recomputes with this module's attention, so it must keep it."""
    calls = []
    monkeypatch.setattr(ops, "LOGPROB_ATTENTION", setting)
    monkeypatch.setattr(
        ops, "_atom_sparse_attention_kernel", lambda: _csr_kernel(calls)
    )
    q, kv, sink, idxs = _bf16_inputs(5)
    with ops.forward_only(forward_only), torch.set_grad_enabled(grad):
        ops.sparse_attention(q, kv, sink, idxs, 0.25)
    assert bool(calls) is taken
    assert ops._FORWARD_ONLY is False


@pytest.mark.parametrize(
    "logprob,forward_only,grad,taken",
    [
        ("reference", False, True, "triton"),
        ("reference", True, False, "triton"),
        ("atom", True, False, "atom"),
        ("atom", False, False, "triton"),
    ],
)
def test_the_triton_kernels_take_the_sparse_attention_once_on(
    monkeypatch, logprob, forward_only, grad, taken
):
    """...all of it but a log-prob forward that ATOM's kernel takes: an update's forward under a
    reentrant checkpoint (no autograd) and its recompute must run the same attention."""
    from atomrl.lumen.kernels.dsv41 import sparse_attention as kernels

    calls = []
    monkeypatch.setattr(ops, "SPARSE_ATTENTION_KERNEL", True)
    monkeypatch.setattr(ops, "LOGPROB_ATTENTION", logprob)
    monkeypatch.setattr(
        ops,
        "_atom_sparse_attention_kernel",
        lambda: lambda *a: calls.append("atom") or _csr_kernel()(*a),
    )
    monkeypatch.setattr(
        kernels,
        "sparse_attention",
        lambda *a: calls.append("triton") or ops._sparse_attention(*a),
    )
    q, kv, sink, idxs = _bf16_inputs(11)
    with ops.forward_only(forward_only), torch.set_grad_enabled(grad):
        ops.sparse_attention(q, kv, sink, idxs, 0.25)
    assert calls == [taken]


def test_gathered_rows_and_their_gradient_are_those_of_indexing():
    g = torch.Generator().manual_seed(4)
    kv = torch.randn(2, 9, 8, generator=g).requires_grad_()
    batch, idx = torch.arange(2).unsqueeze(1), torch.randint(
        0, 9, (2, 15), generator=g
    )  # with repeats
    w = torch.randn(2, 15, 8, generator=g)

    want = kv[batch, idx]
    (grad_want,) = torch.autograd.grad((want * w).sum(), kv)
    got = ops.gather_rows(kv, batch, idx)
    (grad_got,) = torch.autograd.grad((got * w).sum(), kv)

    assert torch.equal(got, want)
    torch.testing.assert_close(grad_got, grad_want)


def test_the_kv_gradient_is_accumulated_outside_deterministic_mode(monkeypatch):
    """The backward of the row gather was an accumulating index_put, which on the GPU sorts the
    indices and adds the repeats of each one after another; a kv row is read by most queries, and
    it was 73% of the GPU time of a 2K-response V4.1 update (180 s of 248 s). `index_add_` takes
    atomics once deterministic mode is off around it; only the rounding of the sum depends on the
    order, and the forward stays deterministic, as does everything else."""
    seen, real = [], torch.Tensor.index_add_

    def spy(self, dim, index, source, **kwargs):
        seen.append(torch.are_deterministic_algorithms_enabled())
        return real(self, dim, index, source, **kwargs)

    monkeypatch.setattr(torch.Tensor, "index_add_", spy)
    g = torch.Generator().manual_seed(5)
    q = torch.randn(1, 6, 2, 8, generator=g)
    kv = torch.randn(1, 9, 8, generator=g).requires_grad_()
    idxs = torch.randint(-1, 9, (1, 6, 5), generator=g).int()
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        ops.sparse_attention(q, kv, torch.zeros(2), idxs, 0.5).sum().backward()
        still_on = torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(before)

    assert seen == [False] and still_on


def test_the_deterministic_kv_gradient_is_the_indexing_one(monkeypatch):
    seen, real = [], torch.Tensor.index_add_
    monkeypatch.setattr(
        torch.Tensor,
        "index_add_",
        lambda self, *a, **k: seen.append(1) or real(self, *a, **k),
    )
    monkeypatch.setattr(ops, "DETERMINISTIC_KV_GRAD", True)
    g = torch.Generator().manual_seed(6)
    kv = torch.randn(1, 9, 8, generator=g).requires_grad_()
    batch, idx = torch.zeros(1, 1, dtype=torch.long), torch.randint(
        0, 9, (1, 12), generator=g
    )

    (grad,) = torch.autograd.grad(ops.gather_rows(kv, batch, idx).sum(), kv)

    assert not seen
    assert torch.equal(grad, torch.autograd.grad(kv[batch, idx].sum(), kv)[0])


def test_hc_comb_is_doubly_stochastic_and_pre_post_in_range():
    torch.manual_seed(0)
    hc = 4
    mixes = torch.randn(2, 3, (2 + hc) * hc)
    pre, post, comb = ops.hc_split_sinkhorn(
        mixes, torch.rand(3), torch.randn((2 + hc) * hc), hc, 20, 1e-6
    )

    assert ((pre > 0) & (pre <= 1 + 1e-6)).all() and ((post >= 0) & (post <= 2)).all()
    # the last of the 20 iterations normalizes columns, so those are exact and rows converge
    assert torch.allclose(comb.sum(-2), torch.ones(2, 3, hc), atol=1e-5)
    assert torch.allclose(comb.sum(-1), torch.ones(2, 3, hc), atol=1e-3)


def test_the_hc_split_is_the_sinkhorn_written_out_in_float64():
    """The reference model's stand-in kernel calls `hc_split_sinkhorn` itself, so what it
    computes is checked here, an entry at a time."""
    g = torch.Generator().manual_seed(0)
    hc, eps = 4, 1e-6
    mixes = torch.randn((2 + hc) * hc, generator=g)
    scale = torch.rand(3, generator=g) + 0.5
    base = torch.randn((2 + hc) * hc, generator=g)

    def sigmoid(v):
        return 1 / (1 + math.exp(-v))

    part = [0] * hc + [1] * hc + [2] * hc * hc
    m = [
        x * scale[k].item() + y for x, k, y in zip(mixes.tolist(), part, base.tolist())
    ]
    comb = []
    for r in range(hc):
        row = [math.exp(v) for v in m[(2 + r) * hc : (3 + r) * hc]]
        comb.append([v / sum(row) + eps for v in row])
    for step in range(20):
        if step:
            sums = [sum(row) + eps for row in comb]
            comb = [[v / n for v in row] for row, n in zip(comb, sums)]
        sums = [sum(col) + eps for col in zip(*comb)]
        comb = [[v / n for v, n in zip(row, sums)] for row in comb]

    got = ops.hc_split_sinkhorn(mixes, scale, base, hc, 20, eps)

    want = (
        [sigmoid(v) + eps for v in m[:hc]],
        [2 * sigmoid(v) for v in m[hc : 2 * hc]],
        comb,
    )
    for ours, gold in zip(got, want):
        torch.testing.assert_close(ours, torch.tensor(gold), rtol=1e-5, atol=1e-6)


def test_straight_through_passes_the_gradient_unchanged():
    x = torch.randn(4, 32, requires_grad=True)
    y = ops.straight_through(x, ops.fp8_fake_quant(x, 32))
    y.sum().backward()

    assert torch.equal(x.grad, torch.ones_like(x))
    assert torch.equal(y.detach(), ops.fp8_fake_quant(x.detach(), 32))


def test_qlinear_quantizes_its_input_and_passes_the_gradient_straight_through():
    torch.manual_seed(0)
    layer = ops.QLinear(64, 16, act_fp8=True)
    x = (torch.randn(3, 64) * 5).requires_grad_()

    y = layer(x)
    y.sum().backward()

    want = torch.nn.functional.linear(
        ops.fp8_fake_quant(x.detach(), 32, pow2_scale=True), layer.weight
    )
    assert torch.equal(y, want) and not torch.equal(
        y, torch.nn.functional.linear(x, layer.weight)
    )
    assert torch.equal(x.grad, layer.weight.sum(0).expand(3, -1))


def test_qlinear_without_act_fp8_is_a_plain_linear():
    layer = ops.QLinear(64, 16)
    x = torch.randn(3, 64)

    assert layer.bias is None and torch.equal(
        layer(x), torch.nn.functional.linear(x, layer.weight)
    )


def test_topk_breaks_ties_to_the_lowest_index():
    x = torch.tensor([[1.0, 3.0, 3.0, 0.0, 3.0]])

    top = ops.topk(x, 4)

    assert top.indices.tolist() == [[1, 2, 4, 0]]
    assert top.values.tolist() == [[3.0, 3.0, 3.0, 1.0]]
    assert ops.topk(x, 2, dim=-1)[1].tolist() == [[1, 2]]


def test_topk_is_torch_topk_when_stable_topk_is_off(monkeypatch):
    monkeypatch.setattr(ops, "STABLE_TOPK", False)
    calls = []
    original = torch.topk
    monkeypatch.setattr(
        torch, "topk", lambda *a, **k: calls.append(k) or original(*a, **k)
    )

    ops.topk(torch.tensor([[2.0, 1.0]]), 1, sorted=False)

    assert calls == [{"dim": -1, "sorted": False}]


def test_torchs_topk_stays_its_own_when_stable_topk_is_off(monkeypatch):
    """Patched to `ops.topk`, which then calls `torch.topk`, it would call itself."""
    monkeypatch.setattr(ops, "STABLE_TOPK", False)
    original = torch.topk

    with ops.stable_torch_topk():
        assert torch.topk is original
        assert torch.topk(torch.tensor([[2.0, 1.0]]), 1).indices.tolist() == [[0]]


def test_a_width_that_the_blocks_do_not_fill_is_refused():
    with pytest.raises(ValueError, match="last dim 48 is not a multiple"):
        ops.fp8_fake_quant(torch.ones(2, 48), 32)


def test_stable_torch_topk_replaces_torch_topk_only_inside_the_block():
    x = torch.tensor([[0.0, 5.0, 5.0, 5.0]])
    original = torch.topk

    with pytest.raises(RuntimeError), ops.stable_torch_topk():
        assert torch.topk(x, k=2, dim=1).indices.tolist() == [[1, 2]]
        assert torch.equal(
            torch.topk(x, 1, largest=False).indices,
            original(x, 1, largest=False).indices,
        )
        raise RuntimeError

    assert torch.topk is original


def test_megatron_router_routing_runs_with_the_stable_topk():
    from atomrl.models.deepseek_v41.megatron_moe import _stable_topk_routing

    seen = []
    routing = _stable_topk_routing(
        lambda logits, padding_mask=None: seen.append(torch.topk)
        or torch.topk(logits, 2)
    )

    out = routing(torch.tensor([[1.0, 1.0, 1.0]]), padding_mask=None)

    assert seen[0] is not torch.topk
    assert out.indices.tolist() == [[0, 1]]


def test_the_compiled_hc_split_is_the_eager_one_and_so_is_its_gradient(monkeypatch):
    import torch._dynamo
    from torch._dynamo.utils import counters

    # as the launchers leave a process: the variable set, Dynamo's config read from it
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    monkeypatch.setattr(ops, "_HC_SPLIT_COMPILED", None)
    torch._dynamo.reset()
    counters.clear()
    ops.compile_hc_split(True)
    assert ops._HC_SPLIT_COMPILED is not None and torch._dynamo.config.disable is False
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1"
    hc = 4
    g = torch.Generator().manual_seed(6)
    scale, base = torch.rand(3, generator=g), torch.randn((2 + hc) * hc, generator=g)
    for shape in ((2, 7), (1, 5), (3, 11)):
        mixes = torch.randn(*shape, (2 + hc) * hc, generator=g)
        weights = [
            torch.randn(*shape, hc, generator=g),
            torch.randn(*shape, hc, generator=g),
            torch.randn(*shape, hc, hc, generator=g),
        ]
        outs = []
        for fn in (ops.hc_split_sinkhorn, ops._hc_split_sinkhorn):
            x = mixes.clone().requires_grad_()
            got = fn(x, scale, base, hc, 20, 1e-6)
            sum((o * w).sum() for o, w in zip(got, weights)).backward()
            outs.append((got, x.grad))
        (got, grad), (want, want_grad) = outs
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(grad, want_grad, rtol=1e-4, atol=1e-6)
    assert (
        counters["frames"]["ok"] >= 1
    )  # Dynamo traced it rather than running it eagerly
    ops.compile_hc_split(False)
    assert ops._HC_SPLIT_COMPILED is None


def test_the_bf16_gemm_compressor_is_the_fp32_one(monkeypatch):
    from types import SimpleNamespace

    from atomrl.models.deepseek_v41.model import Compressor
    from atomrl.utils import torch_functional

    comp = Compressor(SimpleNamespace(dim=64, head_dim=32, norm_eps=1e-6), ratio=4)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in (
            comp.wkv.weight,
            comp.wgate.weight,
        ):  # fp32 holding the release's bf16 values
            p.copy_((0.1 * torch.randn(p.shape, generator=g)).bfloat16().float())
    x = torch.randn(2, 10, 64, generator=g).bfloat16().requires_grad_()
    upstream = torch.randn(2, 2, 32, generator=g)
    runs, real = [], torch_functional.linear_bf16_f32
    for bf16 in (False, True):
        monkeypatch.setattr(ops, "BF16_GEMM", bf16)
        calls = []
        monkeypatch.setattr(
            torch_functional,
            "linear_bf16_f32",
            lambda *a, calls=calls: calls.append(1) or real(*a),
        )
        out = comp(x)
        runs.append(
            (out, torch.autograd.grad((out.float() * upstream).sum(), x)[0], len(calls))
        )
    (want, want_grad, plain_calls), (got, got_grad, bf16_calls) = runs

    assert (plain_calls, bf16_calls) == (0, 2)
    assert torch.equal(got, want)
    torch.testing.assert_close(got_grad, want_grad)
