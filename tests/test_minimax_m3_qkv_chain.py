# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 QKV front chain wiring, on the CPU job against the AITER stand-ins: static eligibility, the per-step
decision, the M3 layer's qkv front (chain: quantize + park on its attention impl; otherwise its qkv linear), the
impl's rope_cache consuming / ignoring parked codes, the ``qkv_chain_insert`` call and the post-load warm-up.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qkv_chain=load("atom.model_ops.minimax_m3.qkv_chain"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
            attention_mha=load("atom.model_ops.attention_mha"),
            model=load("atom.models.minimax_m3.model"),
            export=load("atom.model_loader.weight_cache.export"),
        )


ELIGIBLE = (16, 1, 1, 64, "nvfp4", "nvfp4", False, False)


@pytest.mark.parametrize(
    "i, value",
    [(0, 8), (1, 2), (2, 4), (3, 128), (4, "fp8"), (5, "fp8"), (6, True), (7, True)],
)
def test_layer_ok_needs_the_tp4_layout_and_nvfp4_caches(m, i, value):
    assert m.qkv_chain.layer_ok(*ELIGIBLE) is True
    args = list(ELIGIBLE)
    args[i] = value
    assert m.qkv_chain.layer_ok(*args) is False


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"native_a8_group_rows": 32},
        {"native_a8_group_rows": None},
        {"params_dtype": torch.bfloat16},
        {"runs_bf16": True},
        {"bias": torch.zeros(1)},
        {"weight": torch.empty((2560, 8192), dtype=torch.uint8)},  # hidden 8192
        {"weight": torch.empty((3072, 6144), dtype=torch.uint8)},  # another N
    ],
)
def test_linear_ok_needs_a_native_1x32_mxfp8_weight(monkeypatch, m, change):
    # aiter's chain shape (its N x K constants; stand-ins on the CPU job)
    monkeypatch.setattr(m.qkv_chain, "N", 2560)
    monkeypatch.setattr(m.qkv_chain, "K", 6144)
    linear = SimpleNamespace(
        weight=torch.empty((2560, 6144), dtype=torch.uint8),
        native_a8_group_rows=1,
        params_dtype=torch.float8_e4m3fn,
        runs_bf16=False,
        bias=None,
    )
    vars(linear).update(change)
    assert m.qkv_chain.linear_ok(linear) is (not change)


@pytest.mark.parametrize(
    "md_chain, tr_graph, supported, want",
    [
        (True, None, True, True),
        (False, None, True, False),  # prefill / warmup step
        (True, "record", True, False),  # token-graph recording
        (True, "replay", True, False),  # token-graph replay
        (True, None, False, False),  # rows aiter does not serve
        (None, None, True, False),  # no sparse metadata at all
    ],
)
def test_takes_chain_per_step_flag_token_graph_and_rows(
    monkeypatch, m, md_chain, tr_graph, supported, want
):
    qc = m.qkv_chain
    md = None if md_chain is None else SimpleNamespace(qkv_chain=md_chain)
    fctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(sparse_attention_metadata=md), tr_graph=tr_graph
    )
    asked = []
    monkeypatch.setattr(qc, "get_forward_context", lambda: fctx)
    monkeypatch.setattr(qc, "chain_supported", lambda r: asked.append(r) or supported)
    assert bool(qc.takes_chain(77)) is want
    if md_chain and tr_graph is None:
        assert asked == [77]  # gated on aiter's own row window, for this m


def test_the_step_flag_defaults_off_and_decode_metadata_carries_it(monkeypatch, m):
    sa = m.sparse_attn
    md = sa.MiniMaxM3SparseMetadata(
        seq_lens=torch.ones(1),
        max_seq_len=1,
        slot_mapping=torch.zeros(1),
        num_prefills=1,
    )
    assert md.qkv_chain is False  # prefill metadata never sets it
    monkeypatch.setattr(sa, "build_n_valid_column_per_row", lambda *a, **k: None)
    kw = {
        "seq_lens": torch.ones(2, dtype=torch.int32),
        "block_table": torch.zeros((2, 1), dtype=torch.int32),
        "slot_mapping": torch.zeros(2, dtype=torch.int64),
        "max_seq_len": 1,
        "num_idx_heads": 1,
    }
    assert sa.make_sparse_decode_metadata(**kw).qkv_chain is True
    assert sa.make_sparse_decode_metadata(**kw, qkv_chain=False).qkv_chain is False


class _Linear:
    def __init__(self, width):
        self.weight = torch.zeros(4, 8)
        self.weight_scale = torch.zeros(4, 1)
        self.width = width
        self.calls = []

    def __call__(self, x, x_scale=None):
        self.calls.append((x, x_scale))
        return torch.ones((x.shape[0], self.width))


class _Impl:
    def __init__(self):
        self.parked = []

    def park_qkv_chain_codes(self, codes):
        self.parked.append(codes)


def _layer(m, chain=True):
    cls = m.model.MiniMaxM3SparseAttention
    layer = object.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.q_size, layer.kv_size, layer.index_q_size, layer.idx_head_dim = 8, 2, 2, 2
    layer.qkv_width = 16
    layer.qkv_proj = _Linear(16)
    layer.attn = SimpleNamespace(impl=_Impl())
    layer.qkv_chain = chain
    layer.qkv_chain_scale = torch.full((1,), 3.0)
    layer.qkv_chain_eligible = chain
    layer.qkv_front_name = "L.self_attn"
    return layer


def test_qkv_front_on_a_chain_step_parks_codes_and_skips_the_linear(monkeypatch, m):
    layer = _layer(m)
    codes, scales = torch.zeros(5, 8), torch.zeros(5, 1)
    monkeypatch.setattr(m.qkv_chain, "takes_chain", lambda rows: rows == 5)
    monkeypatch.setattr(m.qkv_chain, "quant_activation", lambda x: (codes, scales))
    out = layer.qkv_front(torch.zeros(5, 8))
    assert out.shape == (5, 16)
    assert layer.qkv_proj.calls == []
    (parked,) = layer.attn.impl.parked
    assert parked.codes is codes and parked.scales is scales
    assert parked.weight is layer.qkv_proj.weight
    assert parked.weight_scale is layer.qkv_chain_scale


def test_qkv_front_off_a_chain_step_runs_the_linear(monkeypatch, m):
    layer = _layer(m)
    monkeypatch.setattr(m.qkv_chain, "takes_chain", lambda rows: False)
    x = torch.zeros(3, 8)
    assert torch.equal(layer.qkv_front(x), torch.ones(3, 16))
    assert len(layer.qkv_proj.calls) == 1 and layer.attn.impl.parked == []


@pytest.mark.parametrize(
    "chain, x_scale, via_op",
    [(True, None, True), (False, None, False), (True, torch.ones(1), False)],
)
def test_forward_routes_a_chain_layer_through_the_m3_op(
    monkeypatch, m, chain, x_scale, via_op
):
    layer = _layer(m, chain)
    seen = []

    def op(x, name):
        seen.append(name)
        return torch.ones((x.shape[0], 16))

    monkeypatch.setattr(m.model, "minimax_m3_qkv_front", op)
    layer.attn = lambda q, k, v, positions, qkv: q
    layer.o_proj = lambda x: x
    layer.forward(torch.zeros(2), torch.zeros(2, 8), x_scale)
    assert seen == (["L.self_attn"] if via_op else [])
    assert len(layer.qkv_proj.calls) == (0 if via_op else 1)


def test_the_op_and_its_fake_find_the_layer_by_name(monkeypatch, m):
    layer = _layer(m)
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"L": layer})
    )
    monkeypatch.setattr(m.model, "get_current_atom_config", lambda: cfg)
    monkeypatch.setattr(layer, "qkv_front", lambda x: x + 1, raising=False)
    assert torch.equal(
        m.model._minimax_m3_qkv_front(torch.zeros(2, 3), "L"), torch.ones(2, 3)
    )
    assert m.model._minimax_m3_qkv_front_fake(torch.zeros(4, 3), "L").shape == (4, 16)


@pytest.mark.parametrize(
    "eligible, shuffled, want",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_post_load_prepares_and_warms_only_a_preshuffled_eligible_layer(
    monkeypatch, m, eligible, shuffled, want
):
    layer = _layer(m, chain=True)  # e.g. restored by a weight-cache hit
    layer.qkv_chain_eligible = eligible
    layer.qkv_chain_scale = None
    layer.qkv_proj.weight.is_shuffled = shuffled
    warmed = []
    monkeypatch.setattr(m.qkv_chain, "chain_weight_scale", lambda s: "chain-scale")
    monkeypatch.setattr(m.qkv_chain, "warm", lambda w, s: warmed.append((w, s)))
    layer.post_load()
    assert layer.qkv_chain is want
    assert warmed == ([(layer.qkv_proj.weight, "chain-scale")] if want else [])


def test_run_post_load_hooks_calls_every_module_hook(m):
    class Hooked(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ran = 0

        def post_load(self):
            self.ran += 1

    root = torch.nn.Sequential(Hooked(), torch.nn.Linear(1, 1), Hooked())
    assert m.export.run_post_load_hooks(root) == 2
    assert root[0].ran == root[2].ran == 1


class _Stop(Exception):
    pass


class _NoCache:
    def __getitem__(self, key):
        raise _Stop


def _impl(m):
    impl = object.__new__(m.attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.qkv_chain_codes = {}
    impl.layer_num = 0
    impl.kv_cache_dtype = "nvfp4"
    return impl


@pytest.mark.parametrize(
    "park_ub, run_ub, consumed",
    [(0, 0, True), (1, 1, True), (1, 0, False), (0, 1, False)],
)
def test_rope_cache_consumes_only_its_micro_batchs_parked_codes(
    monkeypatch, m, park_ub, run_ub, consumed
):
    am = m.attention_mha
    impl = _impl(m)
    ub = [park_ub]
    monkeypatch.setattr(am, "tbo_current_ubatch_id", lambda: ub[0])
    impl.park_qkv_chain_codes("codes")
    ub[0] = run_ub
    taken = []
    monkeypatch.setattr(
        impl,
        "rope_cache_chain",
        lambda *a: taken.append(a[3]) or "chain",
        raising=False,
    )
    fctx = SimpleNamespace(attn_metadata=SimpleNamespace(), kv_cache_data=_NoCache())
    q = torch.zeros(2, 4)
    if consumed:
        assert impl.rope_cache(q, q, q, q, q, fctx) == "chain"
        assert taken == ["codes"] and impl.qkv_chain_codes == {}
    else:
        with pytest.raises(_Stop):  # today's path, which reads the KV cache first
            impl.rope_cache(q, q, q, q, q, fctx)
        assert taken == [] and impl.qkv_chain_codes == {park_ub: "codes"}


def test_rope_cache_without_parked_codes_takes_todays_path(m):
    impl = _impl(m)
    fctx = SimpleNamespace(attn_metadata=SimpleNamespace(), kv_cache_data=_NoCache())
    q = torch.zeros(2, 4)
    with pytest.raises(_Stop):
        impl.rope_cache(q, q, q, q, q, fctx)


def _chain_impl(m):
    impl = _impl(m)
    impl.num_heads, impl.head_dim, impl.num_kv_heads, impl.num_idx_heads = 2, 4, 1, 1
    impl.index_q_size = 4
    norm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
    impl.q_norm = impl.k_norm = impl.index_q_norm = impl.index_k_norm = norm
    impl.rotary_emb = None
    impl.index_cache = torch.zeros(2, 128 * 72, dtype=torch.uint8)
    impl.nvfp4_k_scale = impl.nvfp4_v_scale = torch.ones(1)
    impl._stash_index_q = lambda *a: None
    return impl


def test_rope_cache_chain_calls_qkv_chain_insert_with_m_positional(monkeypatch, m):
    impl = _chain_impl(m)
    calls = []
    monkeypatch.setattr(
        m.qkv_chain, "qkv_chain_insert", lambda *a, **k: calls.append((a, k))
    )
    monkeypatch.setattr(m.model, "_minimax_m3_cos_sin_cache", lambda rope, t: "cs")
    k_cache = torch.zeros(2, 2 * 128 * 72, dtype=torch.uint8)
    slots = torch.arange(3)
    fctx = SimpleNamespace(
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=k_cache, v_cache=k_cache)},
        attn_metadata=SimpleNamespace(
            sparse_attention_metadata=SimpleNamespace(slot_mapping=slots)
        ),
    )
    codes = m.sparse_attn.QkvChainCodes(
        torch.zeros(3, 8, dtype=torch.uint8), "s", "w", "ws"
    )
    q = torch.zeros(3, 8)
    out = impl.rope_cache_chain(q, q, q, codes, "pos", fctx)
    ((args, kw),) = calls
    assert args[4] == 3  # aiter's qkv_chain_insert dispatches on args[4]
    assert args[1:4] == ("s", "w", "ws")
    assert args[11] is slots and args[12] is slots
    assert args[13].shape == (2, 2, 128, 72)
    assert kw["num_heads"] == 2 and out[0].shape == (3, 2, 4)


def test_rope_cache_chain_refuses_codes_of_another_row_count(m):
    impl = _chain_impl(m)
    codes = m.sparse_attn.QkvChainCodes(torch.zeros(4, 8), "s", "w", "ws")
    q = torch.zeros(3, 8)
    with pytest.raises(RuntimeError, match="parked codes for 4 rows"):
        impl.rope_cache_chain(q, q, q, codes, None, SimpleNamespace())


def test_warm_runs_every_served_row_count_once_per_device(monkeypatch, m):
    qc = m.qkv_chain
    rows = []
    monkeypatch.setattr(qc, "COOP_ROWS", (1, 64))
    monkeypatch.setattr(qc, "SPLIT_ROWS", (65, 128))
    monkeypatch.setattr(qc, "K", 64)
    monkeypatch.setattr(qc, "chain_supported", lambda r: 1 <= r <= 128)
    monkeypatch.setattr(
        qc, "quant_activation", lambda x: (torch.zeros(x.shape[0], 64), None)
    )
    monkeypatch.setattr(qc, "qkv_chain_insert", lambda *a, **k: rows.append(a[4]))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(qc, "_warmed", set())
    w = torch.zeros(2, 2)
    qc.warm(w, None)
    assert rows == list(range(1, 129))  # every tier, 121-128 included
    qc.warm(w, None)
    assert len(rows) == 128
