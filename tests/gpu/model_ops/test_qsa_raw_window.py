# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The QSA raw index-key cache kept as a window of rows a page
(`qsa_cache_rules.qsa_raw_rows_per_page`): the window store, the group pooling over a
run of steps, and the indexer's token selection, each against a cache that
keeps every token, bit for bit."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.qwen4_exp.ops import qsa

PAGE_SIZE = 64
HEAD_DIM = 128
COMPRESS_RATIO = 4
POOL_PAGES = 64
PAGES_PER_REQUEST = 4


def _page_table(num_requests, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    order = torch.randperm(POOL_PAGES, generator=gen, device="cuda").to(torch.int32)
    used = num_requests * PAGES_PER_REQUEST
    return order[:used].view(num_requests, PAGES_PER_REQUEST).contiguous()


def _step(table, spans, num_padded=0, seed=0):
    """One forward's rows: `spans` of `(request, first position, num_tokens)`
    in row order, then `num_padded` padded rows (request -1, slot -1)."""
    token_to_request = [r for r, _, n in spans for _ in range(n)]
    positions = [p for _, s, n in spans for p in range(s, s + n)]
    token_to_request = torch.tensor(
        token_to_request + [-1] * num_padded, dtype=torch.int32, device="cuda"
    )
    positions = torch.tensor(positions + [0] * num_padded, device="cuda")
    live = token_to_request >= 0
    pages = table[token_to_request.clamp(min=0).long(), positions // PAGE_SIZE]
    slots = torch.where(
        live,
        pages.long() * PAGE_SIZE + positions % PAGE_SIZE,
        torch.full_like(positions, -1),
    )
    compressed_slots = torch.where(
        live & ((positions + 1) % COMPRESS_RATIO == 0),
        slots // COMPRESS_RATIO,
        torch.full_like(slots, -1),
    )
    gen = torch.Generator(device="cuda").manual_seed(seed)
    raw_key = torch.randn(len(positions), 1, HEAD_DIM, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    return token_to_request, positions, slots, compressed_slots, raw_key


def _reference_window_slots(slots, token_to_request, positions, rows_per_page):
    """Each row's window slot, -1 unless it is among its request's newest
    `rows_per_page` rows of the step (rows of a request are contiguous)."""
    rows = slots.shape[0]
    later = torch.full_like(token_to_request, -2)
    if rows > rows_per_page:
        later[: rows - rows_per_page] = token_to_request[rows_per_page:]
    keep = (slots >= 0) & (later != token_to_request)
    window = (slots // PAGE_SIZE) * rows_per_page + positions % rows_per_page
    return torch.where(keep, window, torch.full_like(slots, -1))


@pytest.mark.parametrize("rows_per_page", [16, 32])
@torch.inference_mode()
def test_window_store_matches_the_row_store_at_the_window_slots(rows_per_page):
    table = _page_table(4)
    spans = [(0, 0, 37), (1, 60, 4), (2, 5, 16), (3, 100, 17)]
    token_to_request, positions, slots, _, raw_key = _step(table, spans, num_padded=3)
    cache = torch.randn(POOL_PAGES, rows_per_page, 1, HEAD_DIM, device="cuda").to(
        torch.bfloat16
    )
    want = cache.clone()
    qsa.qsa_store_rows(
        want,
        _reference_window_slots(slots, token_to_request, positions, rows_per_page),
        raw_key,
    )
    qsa.qsa_store_window_rows(
        cache, slots, token_to_request, positions, PAGE_SIZE, raw_key
    )
    assert torch.equal(cache.view(torch.int16), want.view(torch.int16))


# Prefill chunks (longer than the window, across a page boundary, shorter than
# a group), MTP verify rows with a rollback, and padded rows.
_STEPS = [
    ([(0, 0, 37), (1, 0, 70), (2, 0, 5)], 0),
    ([(0, 37, 4), (1, 70, 4), (2, 5, 4)], 2),
    ([(0, 38, 4), (1, 72, 4), (2, 9, 8)], 0),
    ([(0, 42, 30), (1, 76, 1), (2, 17, 3)], 1),
    ([(0, 72, 4), (1, 77, 4), (2, 20, 4)], 0),
]


@pytest.mark.parametrize("rows_per_page", [16, 32])
@torch.inference_mode()
def test_windowed_pooling_matches_a_cache_of_every_token(rows_per_page):
    table = _page_table(3, seed=1)
    full = _keys(POOL_PAGES, PAGE_SIZE)
    window = _keys(POOL_PAGES, rows_per_page)
    pooled_groups = 0
    for step, (spans, num_padded) in enumerate(_STEPS):
        token_to_request, positions, slots, compressed_slots, raw_key = _step(
            table, spans, num_padded, seed=step
        )
        # Every token kept: the step's rows are stored, then pooled.
        qsa.qsa_store_rows(full, slots, raw_key)
        want, want_first = qsa.qsa_compress_groups(
            full, table, token_to_request, positions, compressed_slots, COMPRESS_RATIO
        )
        # Windowed: pooled from the step's own rows and the window, then stored.
        got, got_first = qsa.qsa_compress_groups(
            window,
            table,
            token_to_request,
            positions,
            compressed_slots,
            COMPRESS_RATIO,
            page_size=PAGE_SIZE,
            step_raw_key=raw_key,
        )
        qsa.qsa_store_window_rows(
            window, slots, token_to_request, positions, PAGE_SIZE, raw_key
        )
        closes = compressed_slots >= 0
        pooled_groups += int(closes.sum())
        assert torch.equal(
            got[closes].view(torch.int16), want[closes].view(torch.int16)
        ), f"step {step}"
        assert torch.equal(got_first[closes], want_first[closes]), f"step {step}"
    assert pooled_groups > 30


def test_window_store_refuses_a_window_that_does_not_tile_the_page():
    cache = torch.zeros(4, 24, 1, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    one = torch.zeros(1, dtype=torch.int64, device="cuda")
    values = torch.zeros(1, 1, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="divide page_size"):
        qsa.qsa_store_window_rows(cache, one, one.int(), one, PAGE_SIZE, values)


@pytest.mark.parametrize(
    "name, shape, message",
    [
        ("cache", (4 * 16, 1, HEAD_DIM), "cache must be"),
        ("values", (2, HEAD_DIM), "cache must be"),
        ("values", (2, 2, HEAD_DIM), "heads/dim"),
        ("values", (2, 1, HEAD_DIM // 2), "heads/dim"),
        ("slot_mapping", (1,), "shorter"),
        ("token_to_request", (1,), "shorter"),
        ("positions", (1,), "shorter"),
    ],
    ids=["cache-3d", "values-2d", "heads", "dim", "slots", "requests", "positions"],
)
def test_window_store_refuses_malformed_inputs(name, shape, message):
    args = {
        "cache": _keys(4, 16),
        "slot_mapping": torch.zeros(2, dtype=torch.int64, device="cuda"),
        "token_to_request": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "positions": torch.zeros(2, dtype=torch.int64, device="cuda"),
        "page_size": PAGE_SIZE,
        "values": torch.zeros(2, 1, HEAD_DIM, dtype=torch.bfloat16, device="cuda"),
    }
    args[name] = torch.zeros(shape, dtype=args[name].dtype, device="cuda")
    with pytest.raises(ValueError, match=message):
        qsa.qsa_store_window_rows(**args)


@pytest.mark.parametrize("case", ["window-does-not-tile", "short-step-keys"])
def test_compress_groups_refuses_malformed_inputs(case):
    table = _page_table(1)
    token_to_request, positions, _, compressed_slots, raw_key = _step(
        table, [(0, 0, 8)]
    )
    rows, step_raw_key = (
        (24, raw_key) if case == "window-does-not-tile" else (16, raw_key[:7])
    )
    message = "divide page_size" if case == "window-does-not-tile" else "fewer rows"
    with pytest.raises(ValueError, match=message):
        qsa.qsa_compress_groups(
            _keys(POOL_PAGES, rows),
            table,
            token_to_request,
            positions,
            compressed_slots,
            COMPRESS_RATIO,
            page_size=PAGE_SIZE,
            step_raw_key=step_raw_key,
        )


def _indexer():
    from atom.model_ops.layernorm import GemmaRMSNorm
    from atom.model_ops.qwen4_exp import qsa_attention

    rope = qsa_attention.build_qwen4_exp_rope(
        SimpleNamespace(
            head_dim=256,
            max_position_embeddings=8192,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        ),
        HEAD_DIM,
    ).to("cuda")
    indexer = qsa_attention.Qwen4ExpIndexer.__new__(qsa_attention.Qwen4ExpIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads, indexer.index_kv_heads = 4, 1
    indexer.index_head_dim = HEAD_DIM
    indexer.token_topk, indexer.compress_ratio = 2048, COMPRESS_RATIO
    indexer.rotary_emb = rope
    indexer.fused_norm_rope = qsa_attention.qsa_norm_rope_supported(rope)
    indexer.q_layernorm = GemmaRMSNorm(HEAD_DIM).to(device="cuda", dtype=torch.bfloat16)
    indexer.k_layernorm = GemmaRMSNorm(HEAD_DIM).to(device="cuda", dtype=torch.bfloat16)
    # The packed projection output is the hidden state itself.
    indexer.index_qk_proj = lambda hidden, otype: hidden
    return indexer


def _keys(pages, rows):
    return torch.zeros(pages, rows, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("is_draft", [False, True])
@torch.inference_mode()
def test_indexer_selection_with_a_window_matches_whole_pages(monkeypatch, is_draft):
    """`Qwen4ExpAttention._select_tokens` over prefill chunks (one far past the
    window, short ones inside a group), MTP verify and draft steps: the
    selection and the compressed keys match a raw cache of every token."""
    from atom.model_ops.qwen4_exp import qsa_attention

    torch.manual_seed(2026)
    pages = 160
    indexer = _indexer()
    context = SimpleNamespace(is_draft=is_draft, is_prefill=True)
    monkeypatch.setattr(
        qsa_attention,
        "get_forward_context",
        lambda: SimpleNamespace(context=context),
    )
    layers = [
        SimpleNamespace(indexer=indexer, rotary_emb=None, q_norm=None) for _ in range(2)
    ]
    # Bound as the allocators bind them, so the window is the one
    # `bind_caches` decides.
    for layer, rows in zip(layers, (PAGE_SIZE, 16)):
        qsa_attention.Qwen4ExpAttention.bind_caches(
            layer,
            None,
            None,
            _keys(pages, rows),
            _keys(pages, PAGE_SIZE // COMPRESS_RATIO),
        )
    assert [layer.is_raw_key_windowed for layer in layers] == [False, True]
    table = torch.randperm(pages, device="cuda").to(torch.int32)[None]
    start = 0
    for count in (15, 2, 1, 4075, 4, 1, 1, 4, 37):
        context.is_prefill = count > 4
        logical = torch.arange(start, start + count, device="cuda")
        slots = table[0, logical // PAGE_SIZE].long() * PAGE_SIZE + logical % PAGE_SIZE
        positions = (logical + int(is_draft))[None].expand(3, -1)
        logical = torch.cat((logical, logical.new_full((2,), -1)))
        slots = torch.cat((slots, slots.new_full((2,), -1)))
        positions = torch.cat((positions, positions.new_zeros((3, 2))), dim=1)
        requests = torch.zeros(count + 2, device="cuda", dtype=torch.int32)
        requests[-2:] = -1
        compressed = torch.empty_like(slots)
        qsa.qsa_compressed_slots(slots, logical, COMPRESS_RATIO, compressed)
        metadata = SimpleNamespace(
            block_tables=table,
            token_to_req=requests,
            logical_positions=logical,
            slot_mapping=slots,
            compressed_slot_mapping=compressed,
            seq_lens=torch.tensor([start + count], device="cuda", dtype=torch.int32),
            max_seq_len=start + count,
        )
        hidden = torch.randn(count + 2, 640, device="cuda", dtype=torch.bfloat16)
        selected = [
            qsa_attention.Qwen4ExpAttention._select_tokens(
                layer, hidden, positions, metadata
            )
            for layer in layers
        ]
        assert torch.equal(selected[0], selected[1]), f"{count} tokens at {start}"
        assert torch.equal(
            layers[0].compressed_key_cache.view(torch.int16),
            layers[1].compressed_key_cache.view(torch.int16),
        )
        start += count


@pytest.mark.parametrize("query_length", [1, 4])
@torch.inference_mode()
def test_mono_draft_index_prepare_with_a_window_matches_whole_pages(query_length):
    """The mono fallback draft's index preparation (`qsa_index.prepare`) over
    draft steps that wrap the window and redo rejected rows: the index query
    and the compressed keys match a raw cache of every token."""
    from atom.models.qwen38.mono.kernels import qsa_index

    torch.manual_seed(7)
    pages = 8
    indexer = _indexer()
    modules = [
        SimpleNamespace(
            indexer=indexer,
            k_cache=torch.empty(pages, PAGE_SIZE, 1, 1, device="cuda"),
            raw_key_cache=_keys(pages, rows),
            rope_position_cache=torch.zeros(
                pages, PAGE_SIZE, 1, 3, device="cuda", dtype=torch.int64
            ),
            compressed_key_cache=_keys(pages, PAGE_SIZE // COMPRESS_RATIO),
        )
        for rows in (PAGE_SIZE, 16)
    ]
    table = torch.randperm(pages, device="cuda").to(torch.int32)[None]
    start = 0
    # The next step starts after the rows the verify accepted.
    for accepted in (4, 4, 2, 3, 1, 4, 4, 4, 2, 4, 4, 3, 4, 4, 4, 1, 4, 4, 4, 4, 4, 4):
        logical = torch.arange(start, start + query_length, device="cuda")
        slots = table[0, logical // PAGE_SIZE].long() * PAGE_SIZE + logical % PAGE_SIZE
        compressed = torch.empty_like(slots)
        qsa.qsa_compressed_slots(slots, logical, COMPRESS_RATIO, compressed)
        meta = SimpleNamespace(
            block_tables=table,
            token_to_req=torch.zeros(query_length, device="cuda", dtype=torch.int32),
            logical_positions=logical,
            slot_mapping=slots,
            compressed_slot_mapping=compressed,
        )
        hidden = torch.randn(
            query_length, 5 * HEAD_DIM, device="cuda", dtype=torch.bfloat16
        )
        positions = logical[None].expand(3, -1).contiguous()
        got = [
            qsa_index.prepare(m, hidden, positions, meta, query_length=query_length)
            for m in modules
        ]
        assert torch.equal(got[0].view(torch.int16), got[1].view(torch.int16))
        assert torch.equal(
            modules[0].compressed_key_cache.view(torch.int16),
            modules[1].compressed_key_cache.view(torch.int16),
        ), f"step at {start}"
        start += min(accepted, query_length)
    assert start > 16  # the window wrapped
