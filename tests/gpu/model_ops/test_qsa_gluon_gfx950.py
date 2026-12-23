# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx950 Gluon QSA kernels against the portable Triton ones and torch."""

import pytest
import torch
from aiter.jit.utils.chip_info import get_cu_num

from atom.model_ops.qwen4_exp.ops import qsa
from atom.model_ops.qwen4_exp.ops.qsa_gluon_gfx950 import (
    gluon_qsa_supports,
    qsa_gluon_paged_gqa_gfx950,
)
from atom.model_ops.qwen4_exp.ops.qsa_indexer_gluon_gfx950 import (
    gluon_indexer_supports,
    qsa_gluon_block_scores_gfx950,
    qsa_gluon_select_groups_gfx950,
)

pytestmark = pytest.mark.arch("gfx950")


# -- sparse attention ---------------------------------------------------------


def _attn_case(
    num_tokens, num_requests, context, width, invalid_frac, heads, seed, page=16
):
    num_heads, num_kv_heads = heads
    g = torch.Generator(device="cpu").manual_seed(seed)
    head_dim = 256
    pages_per_req = (context + page - 1) // page
    pages = num_requests * pages_per_req + 5
    shape = (pages, page, num_kv_heads, head_dim)
    k = (torch.randn(*shape, generator=g) * 0.5).to(torch.bfloat16)
    v = (torch.randn(*shape, generator=g) * 0.5).to(torch.bfloat16)
    q = torch.randn(num_tokens, num_heads, head_dim, generator=g).to(torch.bfloat16)
    table = torch.randperm(pages, generator=g)[: num_requests * pages_per_req]
    table = table.view(num_requests, pages_per_req).to(torch.int32)
    token_to_req = (torch.arange(num_tokens) * num_requests // num_tokens).to(
        torch.int32
    )
    rows = []
    for _ in range(num_tokens):
        row = torch.full((width,), -1, dtype=torch.int32)
        n = min(width, context)
        row[:n] = torch.randperm(context, generator=g)[:n].to(torch.int32)
        row[torch.rand(width, generator=g) < invalid_frac] = -1
        rows.append(row)
    idx = torch.stack(rows)
    return [x.to("cuda") for x in (q, k, v, idx, table, token_to_req)]


def _fp8_rows(cache):
    scale = cache.float().abs().amax(-1).clamp_min(1e-12) / qsa.FP8_MAX
    rows = (cache.float() / scale[..., None]).clamp(-qsa.FP8_MAX, qsa.FP8_MAX)
    return rows.to(qsa.FP8_DTYPE), scale.contiguous()


_ATTN_CASES = [
    # num_tokens, num_requests, context, width, invalid_frac, (q heads, kv heads)
    (64, 16, 8192, 2051, 0.02, (12, 1)),  # MTP 3 verify at 16 requests, split
    (288, 72, 16384, 2051, 0.02, (12, 1)),  # MTP 3 verify at 72 requests
    (8, 2, 100, 103, 0.1, (12, 1)),  # short context, head + tail widths
    (4, 1, 30, 31, 0.0, (24, 2)),  # selection narrower than one tile
    (2100, 1, 4096, 2051, 0.0, (12, 1)),  # prefill chunk, no split
    (64, 16, 8192, 2051, 0.02, (6, 1)),  # TP2: 6 query heads, masked MFMA rows
    (64, 16, 8192, 2051, 0.02, (3, 1)),  # TP4: 3 query heads
    (2100, 1, 4096, 2051, 0.0, (3, 1)),  # TP4 prefill chunk
]


@pytest.mark.parametrize("page", [16, 64])  # kv_cache_block_size
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("case", _ATTN_CASES)
def test_gluon_attention_matches_portable_kernel(monkeypatch, case, fp8, page):
    *shape, heads = case
    q, k, v, idx, table, token_to_req = _attn_case(
        *shape, heads, seed=shape[0] + shape[3], page=page
    )
    token_to_req[min(1, q.shape[0] - 1)] = -1  # an unmapped row comes out zero
    kwargs = {"softmax_scale": 256**-0.5}
    if fp8:
        k, kwargs["k_scale"] = _fp8_rows(k)
        v, kwargs["v_scale"] = _fp8_rows(v)
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "0")
    portable = qsa.qsa_sparse_paged_gqa(
        q, k, v, idx, table, token_to_req, kv_splits=1, **kwargs
    )
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "1")
    dispatched = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req, **kwargs)
    assert gluon_qsa_supports(
        q, k, v, idx, table, kwargs.get("k_scale"), kwargs.get("v_scale")
    )
    direct = qsa_gluon_paged_gqa_gfx950(
        q,
        k,
        v,
        idx,
        table,
        token_to_req,
        kwargs["softmax_scale"],
        qsa._table_width_bucket(table.shape[1]),
        get_cu_num(),
        k_scale=kwargs.get("k_scale"),
        v_scale=kwargs.get("v_scale"),
    )
    torch.testing.assert_close(dispatched, direct, rtol=0, atol=0)
    torch.testing.assert_close(direct, portable, rtol=1e-2, atol=4e-3)
    assert not direct[min(1, q.shape[0] - 1)].any()


def test_gluon_attention_switch_off_keeps_portable_kernel(monkeypatch):
    q, k, v, idx, table, token_to_req = _attn_case(8, 2, 256, 259, 0.0, (12, 1), seed=3)
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "0")
    out = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req)
    ref = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req, kv_splits=1)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_gluon_attention_rejects_unsupported_layouts():
    q, k, v, idx, table, _ = _attn_case(8, 2, 256, 259, 0.0, (24, 2), seed=4)
    assert gluon_qsa_supports(q, k, v, idx, table, None, None)
    k_t = k.transpose(1, 2).contiguous().transpose(1, 2)  # heads not packed
    assert not gluon_qsa_supports(q, k_t, v, idx, table, None, None)
    q40 = torch.randn(8, 40, 256, device="cuda").to(torch.bfloat16)  # group 20
    assert not gluon_qsa_supports(q40, k, v, idx, table, None, None)
    assert not gluon_qsa_supports(q, k, v, idx[:, :8], table, None, None)
    wide = torch.zeros(8, 8193, dtype=torch.int32, device="cuda")  # slots LDS
    assert not gluon_qsa_supports(q, k, v, wide, table, None, None)
    assert gluon_qsa_supports(q, k, v, wide[:, :8192], table, None, None)
    q128, k128, v128 = (x[..., :128].contiguous() for x in (q, k, v))
    assert not gluon_qsa_supports(q128, k128, v128, idx, table, None, None)
    assert not gluon_qsa_supports(q, k[:0], v[:0], idx, table, None, None)  # no pages


def test_gluon_kernels_stay_off_other_archs(monkeypatch):
    """Off gfx950 (here reported as gfx942) neither Gluon launcher runs."""
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "1")
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "1")
    calls = []
    for name in (
        "qsa_gluon_paged_gqa_gfx950",
        "qsa_gluon_select_groups_gfx950",
        "qsa_gluon_block_topk_gfx950",
    ):
        monkeypatch.setattr(qsa, name, lambda *a, _n=name, **k: calls.append(_n))
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: "gfx942")
    q, k, v, idx, table, token_to_req = _attn_case(8, 2, 256, 259, 0.0, (12, 1), 6)
    qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req)
    for rows in (4, 1):
        case = _index_case(rows, 64, [40003, 19990], padded_rows=0)
        qsa.qsa_select_paged_groups(*case, 2048, compress_ratio=RATIO)
    assert calls == []


def _spy_gluon_launchers(monkeypatch):
    """Wrap the three Gluon launchers; returns the list of names called."""
    calls = []
    for name in (
        "qsa_gluon_paged_gqa_gfx950",
        "qsa_gluon_select_groups_gfx950",
        "qsa_gluon_block_topk_gfx950",
    ):
        kernel = getattr(qsa, name)

        def spy(*args, _kernel=kernel, _name=name, **kwargs):
            calls.append(_name)
            return _kernel(*args, **kwargs)

        monkeypatch.setattr(qsa, name, spy)
    return calls


def test_gluon_attention_skips_explicit_kv_splits(monkeypatch):
    """An explicit kv_splits keeps the Triton split-K kernel; without it the
    same call takes the Gluon kernel."""
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "1")
    calls = _spy_gluon_launchers(monkeypatch)
    q, k, v, idx, table, token_to_req = _attn_case(8, 2, 256, 259, 0.0, (12, 1), 8)
    for splits in (1, 2):
        qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req, kv_splits=splits)
    assert calls == []
    qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req)
    assert calls == ["qsa_gluon_paged_gqa_gfx950"]


def test_gluon_indexer_skips_narrow_scores(monkeypatch):
    """Below GLUON_INDEXER_MIN_COLUMNS score columns the Triton path runs; with
    the minimum lowered the same call takes the Gluon kernels."""
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "1")
    calls = _spy_gluon_launchers(monkeypatch)
    case = _index_case(4, 64, [16000, 9000])
    columns = case[2].shape[1] * case[1].shape[1]
    assert 0 < columns < qsa.GLUON_INDEXER_MIN_COLUMNS
    narrow = qsa.qsa_select_paged_groups(*case, 2048, compress_ratio=RATIO)
    assert calls == []
    monkeypatch.setattr(qsa, "GLUON_INDEXER_MIN_COLUMNS", columns)
    wide = qsa.qsa_select_paged_groups(*case, 2048, compress_ratio=RATIO)
    assert calls == ["qsa_gluon_select_groups_gfx950"]
    assert wide[1] == narrow[1]
    _assert_same_selection(wide[0], narrow[0], _reference_scores(*case)[0])


def test_dispatchers_say_why_gluon_is_unavailable(monkeypatch):
    """With the Gluon API missing, both dispatchers ask _gluon_on_gfx950 (which
    warns) and give the switch-off result."""
    q, k, v, idx, table, token_to_req = _attn_case(8, 2, 256, 259, 0.0, (12, 1), 7)
    case = _index_case(4, 64, [40003, 19990])
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "0")
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "0")
    attn_off = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req)
    index_off = qsa.qsa_select_paged_groups(*case, 2048, compress_ratio=RATIO)
    warned = []
    monkeypatch.setattr(qsa, "_GLUON_UNAVAILABLE", "no Gluon CDNA4 API")
    monkeypatch.setattr(qsa, "_warn_gluon_unavailable", lambda: warned.append(1))
    monkeypatch.setenv("ATOM_QSA_GLUON_ATTN", "1")
    out = qsa.qsa_sparse_paged_gqa(q, k, v, idx, table, token_to_req)
    torch.testing.assert_close(out, attn_off, rtol=0, atol=0)
    assert len(warned) == 1
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "1")
    groups, count = qsa.qsa_select_paged_groups(*case, 2048, compress_ratio=RATIO)
    assert len(warned) == 2
    assert count == index_off[1]
    torch.testing.assert_close(groups, index_off[0], rtol=0, atol=0)


def test_gluon_gates_need_the_validated_triton_api(monkeypatch):
    """A Triton without Gluon's cdna4.buffer API keeps both Triton paths."""
    import atom.model_ops.qwen4_exp.ops.qsa_gluon_gfx950 as attn_mod
    import atom.model_ops.qwen4_exp.ops.qsa_indexer_gluon_gfx950 as index_mod

    q, k, v, idx, table, _ = _attn_case(8, 2, 256, 259, 0.0, (12, 1), seed=5)
    iq, keys, itable = _index_case(1, 64, [40003])[:3]
    assert gluon_qsa_supports(q, k, v, idx, table, None, None)
    assert gluon_indexer_supports(iq, keys, None, itable, 512)
    monkeypatch.setattr(attn_mod, "GLUON_RUNTIME_OK", False)
    monkeypatch.setattr(index_mod, "GLUON_RUNTIME_OK", False)
    assert not gluon_qsa_supports(q, k, v, idx, table, None, None)
    assert not gluon_indexer_supports(iq, keys, None, itable, 512)


# -- index scoring and top-k --------------------------------------------------
INDEX_HEADS, INDEX_DIM, RATIO = 4, 128, 4


def _index_case(
    rows_per_request, page_size, contexts, padded_rows=3, seed=0, heads=INDEX_HEADS
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = max(-(-(ctx // RATIO) // page_size) for ctx in contexts) + 2
    pages = len(contexts) * width + 5
    table = torch.full((len(contexts), width), -1, dtype=torch.int32, device="cuda")
    order = torch.randperm(pages, generator=g, device="cuda").to(torch.int32)
    for req, ctx in enumerate(contexts):
        used = -(-(ctx // RATIO) // page_size)
        table[req, :used] = order[req * width : req * width + used]
    keys = torch.randn(pages, page_size, 1, INDEX_DIM, generator=g, device="cuda")
    keys = keys.to(torch.bfloat16)
    requests, positions = [], []
    for req, ctx in enumerate(contexts):
        requests += [req] * rows_per_request
        positions += range(ctx - rows_per_request, ctx)
    requests += [-1] * padded_rows
    positions += [0] * padded_rows
    num_rows = len(requests)
    q = torch.randn(num_rows, heads, INDEX_DIM, generator=g, device="cuda")
    q = q.to(torch.bfloat16)
    token_to_request = torch.tensor(requests, dtype=torch.int32, device="cuda")
    query_positions = torch.tensor(positions, dtype=torch.int64, device="cuda")
    context_lens = torch.tensor(contexts, dtype=torch.int32, device="cuda")
    return q, keys, table, token_to_request, query_positions, context_lens


def _reference_scores(q, keys, table, token_to_request, query_positions, context_lens):
    page_size = keys.shape[1]
    logits = torch.full(
        (q.shape[0], table.shape[1] * page_size), -float("inf"), device="cuda"
    )
    visible = torch.zeros(q.shape[0], dtype=torch.int64, device="cuda")
    for row in range(q.shape[0]):
        req = int(token_to_request[row])
        if req < 0:
            continue
        n = min(
            (int(query_positions[row]) + 1) // RATIO, int(context_lens[req]) // RATIO
        )
        visible[row] = n
        groups = torch.arange(n, device="cuda")
        k = keys[table[req, groups // page_size].long(), groups % page_size, 0]
        scores = torch.relu(q[row].float() @ k.float().T).sum(0) / INDEX_DIM**0.5
        logits[row, :n] = scores
    return logits, visible


def _assert_same_selection(got, want, scores):
    """Equal group sets per row; a group may differ only at a tied threshold."""
    for row in range(got.shape[0]):
        ids = got[row][got[row] >= 0]
        assert ids.unique().numel() == ids.numel(), f"row {row}: repeated groups"
        a = set(got[row].tolist())
        b = set(want[row].tolist())
        if a == b:
            continue
        assert -1 not in a ^ b, f"row {row}: different counts of selected groups"
        threshold = scores[row, sorted(b - {-1})].min()
        for group in a ^ b:
            assert scores[row, group] == threshold, f"row {row}, group {group}"


@pytest.mark.parametrize("heads", [1, 4, 16])  # 16: the most the gate admits
@pytest.mark.parametrize("page_size", [16, 64])
def test_gluon_block_scores_match_reference(page_size, heads):
    case = _index_case(4, page_size, [40003, 37, 19990, 8, 65536, 515], heads=heads)
    q, keys, table = case[:3]
    assert gluon_indexer_supports(q, keys, None, table, 512)
    ref, visible = _reference_scores(*case)
    logits = torch.empty(
        (q.shape[0], table.shape[1] * page_size), dtype=torch.float32, device="cuda"
    )
    qsa_gluon_block_scores_gfx950(
        *case, logits, RATIO, INDEX_DIM**0.5, large_tile=False
    )
    columns = torch.arange(logits.shape[1], device="cuda")
    seen = columns[None, :] < visible[:, None]
    torch.testing.assert_close(logits[seen], ref[seen], rtol=1e-4, atol=1e-4)


def _select_both(monkeypatch, case, token_topk):
    """qsa_select_paged_groups with the Gluon indexer on, then off; asserts the
    on run took a Gluon kernel and the off run did not."""
    calls = []
    for name in ("qsa_gluon_select_groups_gfx950", "qsa_gluon_block_topk_gfx950"):
        kernel = getattr(qsa, name)

        def spy(*args, _kernel=kernel, **kwargs):
            calls.append(_kernel)
            return _kernel(*args, **kwargs)

        monkeypatch.setattr(qsa, name, spy)
    selected = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", flag)
        before = len(calls)
        selected[flag] = qsa.qsa_select_paged_groups(
            *case, token_topk, compress_ratio=RATIO
        )
        assert (len(calls) > before) == (flag == "1")
    return selected


@pytest.mark.parametrize("heads", [4, 16])
@pytest.mark.parametrize("rows_per_request", [1, 4])
@pytest.mark.parametrize("block_topk", [512, 2048, 8192])
def test_gluon_selection_matches_portable(
    monkeypatch, rows_per_request, block_topk, heads
):
    page_size = 64
    # One row per request and no padded rows: the Triton scorer feeds the
    # Gluon top-k; otherwise both are the Gluon kernels.
    case = _index_case(
        rows_per_request,
        page_size,
        [40003, 37, 19990, 8, 65536, 515],
        padded_rows=0 if rows_per_request == 1 else 3,
        heads=heads,
    )
    ref, _ = _reference_scores(*case)
    selected = _select_both(monkeypatch, case, block_topk * RATIO)
    assert selected["1"][1] == selected["0"][1]
    _assert_same_selection(selected["1"][0], selected["0"][0], ref)


@pytest.mark.parametrize("block_topk", [256, 1024, 4096])
@pytest.mark.parametrize("rows", [300, 600, 1100, 2048])
def test_gluon_selection_prefill_chunks(monkeypatch, rows, block_topk):
    """Prefill-sized chunks: the large score tile (>= 512 rows), the 4-warp
    top-k (>= 1024 rows), the unroll-1 group pass and grouped top-k budgets."""
    case = _index_case(rows, 64, [65536], padded_rows=0)
    ref, _ = _reference_scores(*case)
    selected = _select_both(monkeypatch, case, block_topk * RATIO)
    assert selected["1"][1] == selected["0"][1]
    _assert_same_selection(selected["1"][0], selected["0"][0], ref)


def test_gluon_selection_checks_metadata_like_triton(monkeypatch):
    """The Gluon branch rejects the metadata qsa_paged_mqa_logits rejects."""
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "1")
    q, keys, table, token_to_request, positions, context_lens = _index_case(
        4, 64, [40003, 19990]
    )
    strided = torch.stack([positions, positions], 1)[:, 0]
    assert not strided.is_contiguous()
    with pytest.raises(ValueError, match="query_positions"):
        qsa.qsa_select_paged_groups(
            q,
            keys,
            table,
            token_to_request,
            strided,
            context_lens,
            2048,
            compress_ratio=RATIO,
        )
    with pytest.raises(ValueError, match="context_lens"):
        qsa.qsa_select_paged_groups(
            q,
            keys,
            table,
            token_to_request,
            positions,
            context_lens[:1],
            2048,
            compress_ratio=RATIO,
        )


def test_gluon_selection_ties_keep_smallest_ids():
    """All-zero keys tie every score: each row keeps its smallest visible ids."""
    page_size, block_topk = 64, 512
    case = _index_case(4, page_size, [40003, 1000, 65536])
    case[1].zero_()
    q, table = case[0], case[2]
    _, visible = _reference_scores(*case)
    columns = table.shape[1] * page_size
    groups = torch.empty((q.shape[0], block_topk), dtype=torch.int32, device="cuda")
    qsa_gluon_select_groups_gfx950(
        *case,
        groups,
        columns,
        block_topk,
        RATIO,
        INDEX_DIM**0.5,
        logits_workspace_bytes=columns * 4 * q.shape[0],
    )
    for row in range(q.shape[0]):
        n = min(int(visible[row]), block_topk)
        got = groups[row].tolist()
        assert sorted(g for g in got if g >= 0) == list(range(n)), f"row {row}"
        assert got.count(-1) == block_topk - n


def test_gluon_select_groups_chunks_rows(monkeypatch):
    """A workspace smaller than the batch's scores runs several row chunks."""
    page_size, block_topk = 64, 512
    case = _index_case(4, page_size, [40003, 19990, 65536])
    q, table = case[0], case[2]
    columns = table.shape[1] * page_size
    ref, _ = _reference_scores(*case)
    groups = torch.empty((q.shape[0], block_topk), dtype=torch.int32, device="cuda")
    qsa_gluon_select_groups_gfx950(
        *case,
        groups,
        columns,
        block_topk,
        RATIO,
        INDEX_DIM**0.5,
        logits_workspace_bytes=columns * 4 * 5,
    )
    monkeypatch.setenv("ATOM_QSA_GLUON_INDEXER", "0")
    want, _ = qsa.qsa_select_paged_groups(
        *case, block_topk * RATIO, compress_ratio=RATIO
    )
    _assert_same_selection(groups, want, ref)


def test_gluon_indexer_rejects_quantized_and_odd_topk():
    case = _index_case(1, 64, [40003])
    q, keys, table = case[:3]
    assert not gluon_indexer_supports(q, keys, torch.ones(1), table, 512)
    assert not gluon_indexer_supports(q, keys, None, table, 384)
    assert gluon_indexer_supports(q, keys, None, table, 8192)
    assert not gluon_indexer_supports(q, keys, None, table, 16384)  # LDS
    small_pages = keys.view(-1, 2, 1, INDEX_DIM)
    assert not gluon_indexer_supports(q, small_pages, None, table, 512)
    q64, keys64 = q[..., :64].contiguous(), keys[..., :64].contiguous()
    assert not gluon_indexer_supports(q64, keys64, None, table, 512)
