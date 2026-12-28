# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 C4 attention modes and the indexer KL loss, against naive full computations (CPU).

The function tests compare ``indexer_training`` with direct formulas: the KL target from
the kernel's LSE with a softmax over window, compressed rows and sink together; the KL
and the indexer gradients with autograd through the full score tensor. The module tests
run the real ``DeepSeekV4Attention`` with CPU stand-ins for the Lumen linears and the
sparse attention kernel (a PyTorch reference that also returns the LSE).
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from .dsv4_attention_cpu import (
    BSZ,
    HIDDEN,
    SEQ,
    attention_config,
    load_module,
    sparse_attn_ref,
)

it = load_module(
    "_dsv4_indexer_training", "atomrl/lumen/models/dsv4/megatron/indexer_training.py"
)


def _visible_rows(s, p, ratio=4):
    pos = torch.arange(s)
    cols = torch.arange(p)
    return torch.where(cols[None, :] < (pos[:, None] + 1) // ratio, cols[None, :], -1)


# ---------------------------------------------------------------- KL target


@pytest.mark.parametrize("selected", [None, 3], ids=["all-rows", "selected-rows"])
@pytest.mark.parametrize("chunk", [1 << 25, 7], ids=["one-chunk", "chunked"])
def test_target_from_lse_matches_full_softmax(selected, chunk, monkeypatch):
    monkeypatch.setattr(it, "_CHUNK_ELEMENTS", chunk)
    torch.manual_seed(0)
    b, s, h, d, win, ratio = 2, 24, 4, 8, 5, 4
    p = s // ratio
    scale = d**-0.5
    q = torch.randn(b, s, h, d)
    kv = torch.randn(b, s + p, d)
    sink = torch.randn(h)
    pos = torch.arange(s)
    window = (pos[:, None] - win + 1).clamp(min=0) + torch.arange(win)
    window = torch.where(window > pos[:, None], -1, window).expand(b, -1, -1)
    rows = _visible_rows(s, p).expand(b, -1, -1)
    if selected is not None:
        # A random subset of the visible rows, as the indexer's top-k would be.
        keys = torch.rand(b, s, p).masked_fill(rows < 0, -1.0)
        top = keys.topk(selected, dim=-1)
        rows = torch.where(top.values >= 0, top.indices, -1)
    idx = torch.cat([window, torch.where(rows >= 0, rows + s, -1)], dim=-1)
    _, lse = sparse_attn_ref(q, kv, sink, idx, scale, return_lse=True)

    target, has_rows = it.indexer_kl_target(q, kv[:, s:], lse, rows, scale)

    # Naive: softmax over window, compressed rows and sink together, compressed part only.
    logits = (
        torch.einsum(
            "bshd,bskd->bshk", q, kv[torch.arange(b)[:, None, None], idx.clamp(min=0)]
        )
        * scale
    )
    logits = logits.masked_fill(~(idx >= 0)[:, :, None, :], float("-inf"))
    full = torch.cat(
        [logits, sink.view(1, 1, h, 1).expand(b, s, h, 1)], dim=-1
    ).softmax(-1)
    compressed = full[..., win : win + rows.shape[-1]].sum(2)
    expected = compressed / compressed.sum(-1, keepdim=True).clamp(min=1e-30)
    assert torch.equal(has_rows, (rows >= 0).any(-1))
    torch.testing.assert_close(
        target[has_rows], expected[has_rows], rtol=1e-5, atol=1e-6
    )
    assert torch.all(target[~has_rows] == 0)
    assert torch.all(target[rows < 0] == 0)


# ------------------------------------------------------ indexer scores and KL


def _naive_scores(q, k, w, cu_ke):
    s = q.shape[0]
    scores = (
        F.relu(torch.einsum("sbhd,pbd->bshp", q, k)) * w.permute(1, 0, 2).unsqueeze(-1)
    ).sum(2)
    cols = torch.arange(k.shape[0])
    return scores.masked_fill(~(cols[None, :] < cu_ke[:s, None]), float("-inf"))


def _naive_kl(scores, target, rows):
    total, tokens = 0.0, 0
    for bi in range(scores.shape[0]):
        for t in range(scores.shape[1]):
            valid = rows[bi, t] >= 0
            if not valid.any():
                continue
            r = rows[bi, t][valid]
            logp = torch.log_softmax(scores[bi, t, r], dim=-1)
            tt = target[bi, t][valid]
            total = total + (tt * (torch.log(tt) - logp)).sum()
            tokens += 1
    return total / tokens


@pytest.mark.parametrize("selected", [None, 3], ids=["all-rows", "selected-rows"])
@pytest.mark.parametrize("chunk", [1 << 25, 5], ids=["one-chunk", "chunked"])
def test_kl_and_indexer_grads_match_autograd(selected, chunk, monkeypatch):
    monkeypatch.setattr(it, "_CHUNK_ELEMENTS", chunk)
    torch.manual_seed(1)
    s, b, h, d = 20, 2, 3, 8
    p = s // 4
    q = torch.randn(s, b, h, d, requires_grad=True)
    k = torch.randn(p, b, d, requires_grad=True)
    w = torch.randn(s, b, h, requires_grad=True)
    cu_ks = torch.zeros(s, dtype=torch.int32)
    cu_ke = ((torch.arange(s) + 1) // 4).to(torch.int32)
    rows = _visible_rows(s, p).expand(b, -1, -1)
    if selected is not None:
        keys = torch.rand(b, s, p).masked_fill(rows < 0, -1.0)
        top = keys.topk(selected, dim=-1)
        rows = torch.where(top.values >= 0, top.indices, -1)
    has_rows = (rows >= 0).any(-1)
    target = torch.rand(b, s, rows.shape[-1]).masked_fill(rows < 0, 0.0)
    target = target / target.sum(-1, keepdim=True).clamp(min=1e-30)

    scores = it.indexer_scores(q, k, w, cu_ks, cu_ke)
    kl, kl_sum = it.indexer_kl(scores, target, rows, has_rows)
    grads = torch.autograd.grad(kl, (q, k, w))

    ref_scores = _naive_scores(q, k, w, cu_ke)
    ref_kl = _naive_kl(ref_scores, target, rows)
    ref_grads = torch.autograd.grad(ref_kl, (q, k, w))

    torch.testing.assert_close(scores, ref_scores, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kl, ref_kl, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(kl_sum, ref_kl * has_rows.sum())
    for got, ref in zip(grads, ref_grads):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-6)


def test_coverage_is_target_mass_on_the_indexer_top_k():
    rows = torch.tensor([[[0, 1, 2, 3], [0, 1, -1, -1]]])
    target = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.0, 0.0]]])
    scores = torch.tensor(
        [[[9.0, 1.0, 8.0, 0.0], [1.0, 2.0, float("-inf"), float("-inf")]]]
    )
    tokens = torch.tensor([[True, False]])
    cov = it.indexer_topk_coverage(scores, target, rows, tokens, topk=2)
    torch.testing.assert_close(cov, torch.tensor(0.4))
    assert (
        it.indexer_topk_coverage(scores, target, rows, torch.zeros_like(tokens), topk=2)
        is None
    )


def test_logger_metrics_average_layers_with_an_indexer_only():
    values = torch.zeros(4, 4)
    values[1] = torch.tensor([0.6, 2.0, 1.8, 2.0])
    values[3] = torch.tensor([0.2, 2.0, 0.0, 0.0])
    metrics = it.DSV4IndexerLossLogger.metrics(values)
    assert metrics["indexer kl"] == pytest.approx(0.2)
    assert metrics["indexer kl/layer 1"] == pytest.approx(0.3)
    assert metrics["indexer kl/layer 3"] == pytest.approx(0.1)
    assert metrics["indexer top-k coverage"] == pytest.approx(0.9)
    assert (
        "indexer kl/layer 0" not in metrics
        and "indexer top-k coverage/layer 3" not in metrics
    )
    assert it.DSV4IndexerLossLogger.metrics(torch.zeros(4, 4)) == {}


@pytest.mark.parametrize("num_layers", [1, 3])
def test_reinstall_resets_indexer_metrics(dsv4, logger, monkeypatch, num_layers):
    from megatron.core.transformer.experimental_attention_variant import dsa

    helper = dsa.DSAIndexerLossLoggingHelper
    # Restore Megatron's original callback after the installer replaces it.
    monkeypatch.setattr(helper, "track_indexer_metrics", None)
    install = dsv4.training.install_dsv4_indexer_loss_logging
    install(1)
    logger.save(0, torch.tensor(0.25), torch.tensor(0.75))

    install(num_layers)
    assert helper.track_indexer_metrics is logger.track
    logger.save(num_layers - 1, torch.tensor(0.5), None)
    expected = torch.zeros(num_layers, 4)
    expected[-1, :2] = torch.tensor([0.5, 1.0])
    torch.testing.assert_close(logger.values, expected)


# ------------------------------------------------------------ attention module


def _attention(dsv4, pg_collection, mode, coeff, seed=0):
    torch.manual_seed(seed)
    config = attention_config(mode, coeff)
    attn = dsv4.attention.DeepSeekV4Attention(
        config, layer_number=1, pg_collection=pg_collection
    )
    with torch.no_grad():
        attn.attn_sink.normal_()
        for name, param in attn.named_parameters():
            if name.endswith("ape"):
                param.normal_(std=0.1)
    return attn


def _run(attn, seed=0):
    """Forward and backward of a fixed random projection of the output; returns (output, dx)."""
    torch.manual_seed(100 + seed)
    x = torch.randn(SEQ, BSZ, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
    out, _ = attn(x)
    proj = torch.randn(out.shape, dtype=torch.float32)
    (out.float() * proj).sum().backward()
    return out.detach(), x.grad


def _grads(attn, indexer):
    return {
        name: param.grad
        for name, param in attn.named_parameters()
        if it._is_indexer_param(name) == indexer and param.grad is not None
    }


def test_warmup_attends_like_dense_and_sparse_selects(dsv4, pg_collection, logger):
    dense, _ = _run(_attention(dsv4, pg_collection, "dense", 0.0))
    warmup, _ = _run(_attention(dsv4, pg_collection, "warmup", 0.1))
    sparse, _ = _run(_attention(dsv4, pg_collection, "sparse", 0.0))
    sparse_kl, _ = _run(_attention(dsv4, pg_collection, "sparse", 0.01))
    assert torch.equal(dense, warmup)
    assert torch.equal(sparse, sparse_kl)
    assert not torch.equal(dense, sparse)


def test_sparse_kl_trains_the_indexer_only(dsv4, pg_collection, logger):
    plain = _attention(dsv4, pg_collection, "sparse", 0.0)
    _, dx_plain = _run(plain)
    # A large coefficient, so a KL gradient reaching the main model would show in BF16.
    with_kl = _attention(dsv4, pg_collection, "sparse", 1e3)
    _, dx_kl = _run(with_kl)

    assert torch.equal(dx_plain, dx_kl)
    main_plain, main_kl = _grads(plain, indexer=False), _grads(with_kl, indexer=False)
    assert main_plain.keys() == main_kl.keys()
    for name in main_plain:
        assert torch.equal(main_plain[name], main_kl[name]), name
    assert _grads(plain, indexer=True) == {}
    indexer = _grads(with_kl, indexer=True)
    assert indexer and all(bool(g.abs().sum() > 0) for g in indexer.values())
    assert logger.values[0, 1] == 1 and logger.values[0, 0] > 0
    assert logger.values[0, 3] == 0


def test_indexer_grads_scale_with_the_coefficient_and_the_loss_scale(
    dsv4, pg_collection, logger
):
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )

    def indexer_grads(coeff, loss_scale):
        DSAIndexerLossAutoScaler.main_loss_backward_scale = torch.tensor(loss_scale)
        attn = _attention(dsv4, pg_collection, "warmup", coeff)
        _run(attn)
        return _grads(attn, indexer=True)

    try:
        base = indexer_grads(0.1, 1.0)
        doubled = indexer_grads(0.2, 1.0)
        halved = indexer_grads(0.1, 0.5)
    finally:
        DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    for name, grad in base.items():
        torch.testing.assert_close(
            doubled[name].float(), 2 * grad.float(), rtol=2e-2, atol=1e-6
        )
        torch.testing.assert_close(
            halved[name].float(), 0.5 * grad.float(), rtol=2e-2, atol=1e-6
        )


def test_per_token_backward_uses_kl_sum_but_logs_mean(dsv4, pg_collection, logger):
    def run(per_token):
        logger.values = None
        attn = _attention(dsv4, pg_collection, "warmup", 0.1)
        attn.config.calculate_per_token_loss = per_token
        _run(attn)
        return _grads(attn, indexer=True), logger.values

    mean_grads, mean_log = run(False)
    sum_grads, sum_log = run(True)
    torch.testing.assert_close(sum_log, mean_log)
    # Each sample's first three tokens have no complete C4 row.
    count = BSZ * (SEQ - 3)
    assert sum_grads
    for name, grad in sum_grads.items():
        expected = mean_grads[name].float()
        error = (grad.float() / count - expected).norm()
        assert error <= 0.03 * expected.norm(), name


def test_warmup_logs_coverage(dsv4, pg_collection, logger, monkeypatch):
    monkeypatch.setattr(dsv4.training, "DSV4_INDEXER_COVERAGE_MIN_POSITION", 16)
    _run(_attention(dsv4, pg_collection, "warmup", 0.1))
    assert logger.values[0, 3] == 1
    assert 0 < logger.values[0, 2] <= 1


def test_eval_and_no_grad_skip_the_kl(dsv4, pg_collection, logger):
    attn = _attention(dsv4, pg_collection, "warmup", 0.1)
    attn.eval()
    with torch.no_grad():
        attn(torch.randn(SEQ, BSZ, HIDDEN, dtype=torch.bfloat16))
    attn.train()
    with torch.no_grad():
        attn(torch.randn(SEQ, BSZ, HIDDEN, dtype=torch.bfloat16))
    assert logger.values is None


@pytest.mark.parametrize("coeff", [0.0, 0.01], ids=["no-kl", "kl"])
def test_sparse_picks_the_same_rows_with_and_without_grad(
    dsv4, pg_collection, logger, coeff
):
    """A full recompute's first forward runs without grad, its recompute with; so do the
    old log-probs and the update. With LUMEN_DSV4_INDEXER_CHUNKED=1 all of them score with
    ``indexer_scores``."""
    attn = _attention(dsv4, pg_collection, "sparse", coeff)
    torch.manual_seed(7)
    x = torch.randn(SEQ, BSZ, HIDDEN, dtype=torch.bfloat16)
    with torch.no_grad():
        first, _ = attn(x)
        attn.eval()
        old_log_probs, _ = attn(x)
    attn.train()
    recompute, _ = attn(x.clone().requires_grad_())
    assert torch.equal(first, recompute.detach())
    assert torch.equal(old_log_probs, recompute.detach())


@pytest.mark.parametrize("chunked", ["1", "0"], ids=["chunked", "aiter"])
def test_no_grad_scorer_follows_the_env(
    dsv4, pg_collection, logger, monkeypatch, chunked
):
    """Without LUMEN_DSV4_INDEXER_CHUNKED=1 the no-grad forward scores with aiter's
    ``indexer_fwd``, as main does; the KL's forward scores by chunks either way."""
    monkeypatch.setenv("LUMEN_DSV4_INDEXER_CHUNKED", chunked)
    calls = []

    def aiter_fwd(q, k, weights, cu_ks, cu_ke):
        calls.append(torch.is_grad_enabled())
        return it.indexer_scores(q, k, weights, cu_ks, cu_ke).detach()

    for coeff in (0.0, 0.01):
        attn = _attention(dsv4, pg_collection, "sparse", coeff)
        indexer_module = sys.modules[type(attn.indexer).__module__]
        monkeypatch.setattr(
            indexer_module, "get_batched_indexer_fwd", lambda: aiter_fwd
        )
        with torch.no_grad():
            attn(torch.randn(SEQ, BSZ, HIDDEN, dtype=torch.bfloat16))
        _run(attn)
    # Without the KL both forwards score with aiter; with it, the no-grad forward only.
    assert calls == ([False, True, False] if chunked == "0" else [])


@pytest.mark.parametrize(
    ("mode", "coeff", "trainable"),
    [
        ("dense", 0.0, "main"),
        ("warmup", 0.1, "indexer"),
        ("sparse", 0.01, "all"),
        ("sparse", 0.0, "all"),
    ],
)
def test_freezing_and_grad_coverage_per_mode(
    dsv4, pg_collection, logger, mode, coeff, trainable
):
    attn = _attention(dsv4, pg_collection, mode, coeff)
    frozen = dsv4.training.freeze_for_dsv4_csa_mode(attn)
    names = [name for name, _ in attn.named_parameters()]
    indexer = {name for name in names if it._is_indexer_param(name)}
    expected_frozen = {"main": indexer, "indexer": set(names) - indexer, "all": set()}[
        trainable
    ]
    assert set(frozen) == expected_frozen

    _run(attn)
    with_grad = {
        name
        for name, param in attn.named_parameters()
        if param.grad is not None and bool((param.grad != 0).any())
    }
    if trainable == "all" and coeff == 0:
        assert with_grad == set(names) - indexer
    else:
        assert with_grad == set(names) - expected_frozen


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and aiter")


def _c4_inputs(s, p, h, d, topk, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(1, s, h, d, device=device, generator=g).to(torch.bfloat16)
    kv = torch.randn(1, s + p, d, device=device, generator=g).to(torch.bfloat16)
    sink = torch.randn(h, device=device, generator=g)
    pos = torch.arange(s, device=device)
    window = (pos[:, None] - 127).clamp(min=0) + torch.arange(
        min(s, 128), device=device
    )
    window = torch.where(window > pos[:, None], -1, window)
    keys = torch.rand(1, s, p, device=device, generator=g)
    keys = keys.masked_fill(
        ~(torch.arange(p, device=device)[None, :] < (pos[:, None] + 1) // 4), -1.0
    )
    top = keys.topk(min(topk, p), dim=-1)
    rows = torch.where(top.values >= 0, top.indices, -1)
    idx = torch.cat(
        [window.unsqueeze(0), torch.where(rows >= 0, rows + s, -1)], dim=-1
    ).int()
    return q, kv, sink, idx, rows


@gpu
def test_aiter_lse_matches_reference():
    from atomrl.lumen.kernels.dsv4.sparse_mla.triton_sparse_mla import (
        sparse_attn_triton,
    )

    q, kv, sink, idx, _ = _c4_inputs(512, 128, 16, 512, 64, "cuda")
    scale = 512**-0.5
    q, kv, sink = (t.clone().requires_grad_() for t in (q, kv, sink))
    out, lse = sparse_attn_triton(q, kv, sink, idx, scale, return_lse=True)
    ref_out, ref_lse = sparse_attn_ref(q, kv, sink, idx, scale, return_lse=True)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=2e-2, atol=2e-2)
    grad = torch.randn(
        out.shape,
        dtype=out.dtype,
        device=out.device,
        generator=torch.Generator(device=out.device).manual_seed(0),
    )
    got = torch.autograd.grad(out, (q, kv, sink), grad)
    ref = torch.autograd.grad(ref_out, (q, kv, sink), grad)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a.float(), b.float(), rtol=5e-2, atol=5e-2)
    assert torch.equal(out, sparse_attn_triton(q, kv, sink, idx, scale))


@gpu
@pytest.mark.parametrize("selected", [None, 512], ids=["warmup", "sparse"])
def test_kl_time_and_memory_at_4k(selected):
    """One C4 layer at 4K: 64 attention heads, 64 indexer heads; prints time and peak memory."""
    s, p = 4096, 1024
    q, kv, sink, idx, rows = _c4_inputs(s, p, 64, 512, selected or p, "cuda")
    from atomrl.lumen.kernels.dsv4.sparse_mla.triton_sparse_mla import (
        sparse_attn_triton,
    )

    _, lse = sparse_attn_triton(q, kv, sink, idx, 512**-0.5, return_lse=True)
    iq = torch.randn(s, 1, 64, 128, device="cuda").to(torch.bfloat16).requires_grad_()
    ik = torch.randn(p, 1, 128, device="cuda").to(torch.bfloat16).requires_grad_()
    w = torch.randn(s, 1, 64, device="cuda").requires_grad_()
    ks = torch.zeros(s, device="cuda", dtype=torch.int32)
    ke = ((torch.arange(s, device="cuda") + 1) // 4).int()
    compress = torch.where(rows >= 0, rows + s, -1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    scores = it.indexer_scores(iq, ik, w, ks, ke)
    kl, _, _ = it.dsv4_indexer_loss(
        q=q,
        kv_compress=kv[:, s:],
        lse=lse,
        scale=512**-0.5,
        index_scores=scores,
        compress_topk_idxs=compress,
        offset=s,
        q_positions=torch.arange(s, device="cuda"),
        coverage_topk=512 if selected is None else None,
    )
    kl.backward()
    end.record()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    mode = "warmup" if selected is None else "sparse"
    print(
        f"\nC4 KL at 4K ({mode}): {start.elapsed_time(end):.1f} ms, peak +{peak:.2f} GiB, kl={kl.item():.4f}"
    )
    assert torch.isfinite(kl) and all(t.grad is not None for t in (iq, ik, w))


@gpu
def test_scores_time_and_memory_at_10k():
    """One C4 layer's no-grad scores at an RL length, 64 indexer heads: ``indexer_scores``
    against aiter's whole-block ``indexer_fwd``; prints time and peak memory of each."""
    from aiter.ops.triton.attention.dsv4_indexer import indexer_fwd

    s, p, h = 10240, 2560, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(s, 1, h, 128, device="cuda", generator=g).to(torch.bfloat16)
    k = torch.randn(p, 1, 128, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.randn(s, 1, h, device="cuda", generator=g)
    ks = torch.zeros(s, device="cuda", dtype=torch.int32)
    ke = ((torch.arange(s, device="cuda") + 1) // 4).int()

    def measure(fn):
        with torch.no_grad():
            fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            out = fn()
            end.record()
        torch.cuda.synchronize()
        return (
            out,
            start.elapsed_time(end),
            (torch.cuda.max_memory_allocated() - base) / 2**30,
        )

    chunked, chunked_ms, chunked_gib = measure(
        lambda: it.indexer_scores(q, k, w, ks, ke)
    )
    whole, whole_ms, whole_gib = measure(
        lambda: indexer_fwd(q[:, 0], k[:, 0], w[:, 0], 4)
    )
    print(
        f"\nC4 indexer scores at 10K: indexer_scores {chunked_ms:.1f} ms, peak +{chunked_gib:.2f} GiB; "
        f"aiter indexer_fwd {whole_ms:.1f} ms, peak +{whole_gib:.2f} GiB"
    )
    torch.testing.assert_close(chunked[0], whole, rtol=1e-4, atol=1e-3)


def test_warmup_freezing_makes_the_embedding_output_require_grad(dsv4):
    model = torch.nn.Module()
    model.config = SimpleNamespace(dsv4_csa_mode="warmup")
    model.embedding = torch.nn.Embedding(10, 4)
    model.indexer = torch.nn.Linear(4, 4)
    dsv4.training.freeze_for_dsv4_csa_mode(model)
    assert (
        not model.embedding.weight.requires_grad and model.indexer.weight.requires_grad
    )
    assert model.embedding(torch.tensor([1, 2])).requires_grad


def test_warmup_rejects_non_tensor_embedding_output(dsv4):
    model = torch.nn.Module()
    model.config = SimpleNamespace(dsv4_csa_mode="warmup")
    model.embedding = torch.nn.Identity()
    dsv4.training.freeze_for_dsv4_csa_mode(model)
    with pytest.raises(TypeError, match="embedding.*Tensor.*tuple"):
        model.embedding((torch.ones(1),))
