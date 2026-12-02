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
            aiter_attention=load("atom.model_ops.attentions.aiter_attention"),
        )


ELIGIBLE = (16, 1, 1, 64, "nvfp4", "nvfp4", False, False)


@pytest.fixture(autouse=True)
def _rot(monkeypatch, m):
    # aiter's chain rotary dim (its ROT; a stand-in on the CPU job)
    monkeypatch.setattr(m.qkv_chain, "ROT", 64)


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
    monkeypatch.setattr(m.sparse_attn, "get_forward_context", lambda: fctx)
    monkeypatch.setattr(qc, "chain_supported", lambda r: asked.append(r) or supported)
    assert bool(qc.takes_chain(77)) is want
    # the per-step flag is read first: a step that cannot take the chain never
    # reaches the row check
    assert asked == ([77] if md_chain and tr_graph is None else [])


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
    layer._takes_chain = lambda rows: rows == 5
    layer._quant_activation = lambda x: (codes, scales)
    out = layer.qkv_front(torch.zeros(5, 8))
    assert out.shape == (5, 16)
    assert layer.qkv_proj.calls == []
    (parked,) = layer.attn.impl.parked
    assert parked.codes is codes and parked.scales is scales
    assert parked.weight is layer.qkv_proj.weight
    assert parked.weight_scale is layer.qkv_chain_scale


def test_qkv_front_off_a_chain_step_runs_the_linear(monkeypatch, m):
    layer = _layer(m)
    layer._takes_chain = lambda rows: False
    x = torch.zeros(3, 8)
    assert torch.equal(layer.qkv_front(x), torch.ones(3, 16))
    assert len(layer.qkv_proj.calls) == 1 and layer.attn.impl.parked == []


@pytest.mark.parametrize(
    "step, chain, x_scale, via_op",
    [
        (True, True, None, True),
        (False, True, None, False),  # a step that cannot take it: no op
        (True, False, None, False),
        (True, True, torch.ones(1), False),
    ],
)
def test_forward_routes_a_chain_layer_through_qkv_front(
    monkeypatch, m, step, chain, x_scale, via_op
):
    layer = _layer(m, chain)
    seen = []

    def front(x):
        seen.append("front")
        return torch.ones((x.shape[0], 16))

    layer.qkv_front = front
    layer.attn = lambda q, k, v, positions, qkv: q
    layer.o_proj = lambda x: x
    layer.forward(torch.zeros(2), torch.zeros(2, 8), x_scale, qkv_chain=step)
    assert seen == (["front"] if via_op else [])
    assert len(layer.qkv_proj.calls) == (0 if via_op else 1)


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
    if want:  # bound once, not imported per call
        assert layer._takes_chain is m.qkv_chain.takes_chain
        assert layer._quant_activation is m.qkv_chain.quant_activation


def _m3_model(m, rows=None):
    model = object.__new__(m.model.MiniMaxM3Model)
    torch.nn.Module.__init__(model)
    model._qkv_chain_rows = rows
    return model


@pytest.mark.parametrize(
    "rows_fn, compiling, flag, rows_ok, want",
    [
        (False, False, True, True, False),  # no chain layer: nothing is read
        (True, True, True, True, False),  # compiled code never holds the chain
        (True, False, True, True, True),
        (True, False, False, True, False),  # prefill / token graph
        (True, False, True, False, False),  # rows aiter does not serve
    ],
)
def test_the_model_decides_the_chain_once_per_step_and_never_compiled(
    monkeypatch, m, rows_fn, compiling, flag, rows_ok, want
):
    reads = []
    monkeypatch.setattr(m.model, "qkv_chain_step", lambda: reads.append(1) or flag)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    model = _m3_model(m, (lambda r: rows_ok) if rows_fn else None)
    assert model._qkv_chain_step(7) is want
    assert len(reads) == (1 if rows_fn and not compiling else 0)


def test_the_model_forward_hands_one_decision_to_every_layer(monkeypatch, m):
    model = _m3_model(m)
    seen, decided = [], []
    monkeypatch.setattr(
        type(model), "_qkv_chain_step", lambda self, rows: decided.append(rows) or True
    )
    monkeypatch.setattr(
        m.model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        m.model, "fused_allreduce_gemma_rms_norm", lambda h, r, norm: (h, r)
    )

    def layer(positions, h, residual, qkv_chain=False, capture_aux=False):
        seen.append(qkv_chain)
        return h, residual

    model.start_layer, model.end_layer = 0, 3
    model.layers = [layer, layer, layer]
    model.aux_hidden_state_layers = ()
    model.norm = None
    model.get_input_embeddings = lambda ids: torch.zeros(ids.shape[0], 4)
    m.model.MiniMaxM3Model.forward(model, torch.zeros(5, dtype=torch.long), None)
    assert decided == [5] and seen == [True, True, True]


def test_the_decoder_layer_hands_the_decision_to_its_attention(monkeypatch, m):
    layer = object.__new__(m.model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    got = {}

    def attn(**kw):
        got.update(kw)
        return kw["hidden_states"]

    layer.self_attn = attn
    attn.qkv_proj = None
    layer.is_moe_layer = True
    layer.block_sparse_moe = lambda h: h
    layer.input_layernorm = lambda h: h
    layer.post_attention_layernorm = None
    monkeypatch.setattr(m.model, "_linear_consumes_per_token_fp8", lambda lin: False)
    monkeypatch.setattr(
        m.model, "fused_allreduce_gemma_rms_norm", lambda h, r, norm: (h, r)
    )
    layer.forward(torch.zeros(2), torch.zeros(2, 4), None, qkv_chain=True)
    assert got["qkv_chain"] is True


@pytest.mark.parametrize(
    "eligible, enabled, want",
    [
        (False, False, False),
        (True, False, False),  # eligible, weight not preshuffled: post_load left it off
        (True, True, True),
    ],
)
def test_the_model_binds_the_row_window_only_with_an_enabled_chain_layer(
    monkeypatch, m, eligible, enabled, want
):
    model = _m3_model(m, rows="stale")
    model.start_layer, model.end_layer = 0, 2
    off = SimpleNamespace(qkv_chain_eligible=False, qkv_chain=False)
    on = SimpleNamespace(qkv_chain_eligible=eligible, qkv_chain=enabled)
    model.layers = [SimpleNamespace(self_attn=off), SimpleNamespace(self_attn=on)]
    m.model.MiniMaxM3Model.post_load(model)
    assert model._qkv_chain_rows is (m.qkv_chain.chain_supported if want else None)


@pytest.mark.parametrize(
    "rows_fn, in_hipgraph, step, want",
    [
        (False, True, True, False),  # no chain layer
        (True, False, True, False),  # not a capture: the compiled code runs
        (True, True, False, False),  # a capture the chain does not take
        (True, True, True, True),  # a captured chain decode step: eager forward
    ],
)
def test_only_a_captured_chain_decode_step_runs_the_eager_forward(
    monkeypatch, m, rows_fn, in_hipgraph, step, want
):
    model = _m3_model(m, (lambda r: True) if rows_fn else None)
    asked = []
    monkeypatch.setattr(
        m.model,
        "get_forward_context",
        lambda: SimpleNamespace(in_hipgraph=in_hipgraph),
    )
    monkeypatch.setattr(
        type(model), "_qkv_chain_step", lambda self, rows: asked.append(rows) or step
    )
    assert model.runs_eager(torch.zeros(6), torch.zeros(6)) is want
    assert asked == ([6] if rows_fn and in_hipgraph else [])


@pytest.mark.parametrize("eager", [False, True])
def test_the_compile_wrapper_runs_the_eager_forward_where_the_model_asks(eager):
    with atom_without_aiter() as load:
        decorators = load("atom.utils.decorators")

        class Toy(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return "eager"

            def runs_eager(self, x):
                return eager

        Toy = decorators._support_torch_compile(Toy, {"x": 0})
        toy = object.__new__(Toy)
        torch.nn.Module.__init__(toy)
        toy.do_not_compile = False
        toy.compiled_codes = [object()]
        toy.use_custom_dispatcher = True
        toy.dispatch_to_code = lambda i: pytest.fail("the compiled code ran")
        if eager:
            assert toy(torch.zeros(2)) == "eager"
        else:
            with pytest.raises(pytest.fail.Exception, match="compiled code ran"):
                toy(torch.zeros(2))


@pytest.mark.parametrize("dummy", [False, True])
def test_a_drafter_warmup_mid_step_builds_metadata_without_the_chain(
    monkeypatch, m, dummy
):
    """prepare_mtp_decode: a warmup's attention is skipped (forward_impl returns
    early on a dummy run), so its metadata must not let a layer park codes."""
    aa = m.aiter_attention
    built = {}

    class _Launch:
        def __getitem__(self, grid):
            return lambda *a, **k: None

    monkeypatch.setattr(aa, "_mtp_prepare_decode_metadata_kernel", _Launch())
    # the launch grid (a stand-in Triton on the CPU job)
    monkeypatch.setattr(aa, "triton", SimpleNamespace(cdiv=lambda a, b: -(-a // b)))
    monkeypatch.setattr(
        aa, "make_sparse_decode_metadata", lambda **kw: built.update(kw) or "md"
    )
    monkeypatch.setattr(
        aa,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_dummy_run=dummy)),
    )
    gpu = lambda t: SimpleNamespace(gpu=t)
    builder = object.__new__(aa.AiterAttentionMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars={
            "slot_mapping": gpu(torch.zeros(4, dtype=torch.int64)),
            "block_tables": gpu(torch.zeros((4, 2), dtype=torch.int32)),
            "context_lens": gpu(torch.ones(4, dtype=torch.int32)),
        },
        block_size=128,
    )
    builder._has_sparse_attention = True
    builder._get_sparse_attention_block_tables = lambda *a: None
    builder._num_idx_heads = 1
    builder._n_valid_column_per_row_buffer = lambda *a: None
    builder._index_scorers = {}
    builder.refresh_flydsl_plan = lambda lens: None
    out = builder.prepare_mtp_decode(4, 1, 8, torch.zeros(4, dtype=torch.int64))
    assert out["sparse_attention_metadata"] == "md"
    assert built["qkv_chain"] is (not dummy)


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


def test_run_post_load_hooks_runs_children_before_their_parent(m):
    order = []

    class Hooked(torch.nn.Module):
        def __init__(self, name, *children):
            super().__init__()
            self.name = name
            self.kids = torch.nn.ModuleList(children)

        def post_load(self):
            order.append(self.name)

    root = Hooked("model", Hooked("layer0", Hooked("attn0")), Hooked("layer1"))
    m.export.run_post_load_hooks(root)
    assert order.index("attn0") < order.index("layer0") < order.index("model")
    assert order.index("layer1") < order.index("model")


def test_the_sglang_sparse_forward_takes_the_decoder_layers_qkv_chain(m):
    """SGLang replaces the sparse attention's forward; the decoder layer passes
    ``qkv_chain`` to it on every step (False under a plugin host)."""
    with atom_without_aiter() as load:
        sglang_m3 = load("atom.plugin.sglang.models.minimax_m3")
        layer = _layer(m, chain=False)
        layer.attn = lambda q, k, v, positions, qkv: q
        layer.o_proj = lambda x: x
        out = sglang_m3._sparse_forward_native_for_sglang(
            layer, torch.zeros(2), torch.zeros(2, 8), None, qkv_chain=False
        )
    assert out.shape == (2, 8) and len(layer.qkv_proj.calls) == 1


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
