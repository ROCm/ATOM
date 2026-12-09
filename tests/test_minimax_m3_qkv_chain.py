# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 QKV front chain wiring, on the CPU job against the AITER stand-ins: static eligibility, the per-step
decision, the M3 layer's qkv front (chain: quantize + park on its attention impl; otherwise its qkv linear), the
impl's rope_cache consuming / ignoring parked codes, the ``qkv_chain_insert`` call and the post-load warm-up.
"""

import inspect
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


def test_takes_chain_asks_aiter_for_the_layout_only_when_shuffled(monkeypatch, m):
    """The split tier's 129-512 rows pay only on the shuffled activation: aiter's
    `chain_supported` is asked with the layout when it is shuffled (and as before
    otherwise, so an aiter without the argument still serves row steps)."""
    qc = m.qkv_chain
    asked = []
    monkeypatch.setattr(qc, "qkv_chain_step", lambda: True)
    monkeypatch.setattr(
        qc, "chain_supported", lambda r, **kw: asked.append((r, kw)) or True
    )
    qc.takes_chain(300)
    qc.takes_chain(300, "shuffled")
    assert asked == [(300, {}), (300, {"shuffle": True})]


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
    layer._qkv_linear = layer.qkv_proj.__call__  # as post_load binds it
    layer.attn = SimpleNamespace(impl=_Impl())
    layer.qkv_chain = chain
    layer.qkv_chain_scale = torch.full((1,), 3.0)
    layer.qkv_chain_eligible = chain
    layer.qkv_front_name = "L.self_attn"
    layer.attn_qout = False  # as __init__ sets it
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
    seen = []
    # the linear as post_load bound it (a plain attribute: no submodule lookup)
    layer._qkv_linear = lambda x, x_scale=None: seen.append(x) or torch.ones(3, 16)
    x = torch.zeros(3, 8)
    assert torch.equal(layer.qkv_front(x), torch.ones(3, 16))
    assert seen == [x] and layer.attn.impl.parked == []


@pytest.mark.parametrize("scaled", [False, True])
def test_qkv_front_while_compiling_runs_the_linear_unasked(monkeypatch, m, scaled):
    """Compiled code (traced once, it serves every step) holds no chain: it does
    not even ask the step, pre-quantized input or not."""
    layer = _layer(m)
    asked = []
    layer._takes_chain = lambda rows: asked.append(rows) or True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x, x_scale = torch.zeros(3, 8), (torch.ones(1) if scaled else None)
    assert torch.equal(layer.qkv_front(x, x_scale=x_scale), torch.ones(3, 16))
    assert layer.qkv_proj.calls == [(x, x_scale)] and asked == []
    assert layer.attn.impl.parked == []


def test_qkv_front_parks_a_prequantized_input_as_it_is(monkeypatch, m):
    """The fused AR + RMSNorm's MXFP8 (the bytes `quant_activation` writes) is
    parked unchanged on a chain step: no second quant, no linear."""
    layer = _layer(m)
    layer._takes_chain = lambda rows: rows == 5
    layer._quant_activation = lambda x: pytest.fail("quantized twice")
    codes, scales = torch.zeros(5, 8), torch.zeros(5, 1)
    out = layer.qkv_front(codes, x_scale=scales)
    assert out.shape == (5, 16)
    assert layer.qkv_proj.calls == []
    (parked,) = layer.attn.impl.parked
    assert parked.codes is codes and parked.scales is scales
    assert parked.weight is layer.qkv_proj.weight
    assert parked.weight_scale is layer.qkv_chain_scale


def test_qkv_front_off_a_chain_step_hands_a_prequantized_input_to_the_linear(m):
    layer = _layer(m)
    layer._takes_chain = lambda rows: False
    x, x_scale = torch.zeros(3, 8), torch.ones(3, 1)
    assert torch.equal(layer.qkv_front(x, x_scale=x_scale), torch.ones(3, 16))
    assert layer.qkv_proj.calls == [(x, x_scale)] and layer.attn.impl.parked == []


@pytest.mark.parametrize("x_scale", [None, torch.ones(1)])
def test_forward_calls_the_bound_qkv_projection_with_mains_arguments(m, x_scale):
    """`forward` calls whatever `post_load` bound as `project_qkv`, with the
    linear's own arguments; it takes no per-step argument of its own."""
    layer = _layer(m)
    seen = []
    layer.project_qkv = lambda x, x_scale=None: seen.append((x, x_scale)) or (
        torch.ones((x.shape[0], 16))
    )
    layer.attn = lambda q, k, v, positions, qkv: q
    layer.o_proj = lambda x: x
    x = torch.zeros(2, 8)
    layer.forward(torch.zeros(2), x, x_scale)
    assert seen == [(x, x_scale)] and layer.qkv_proj.calls == []


def test_the_sparse_layer_starts_on_its_qkv_linear(monkeypatch, m):
    """Built, before any load: `project_qkv` is the qkv linear itself (main's call)
    and not a registered submodule (no second name for its weights)."""
    src = inspect.getsource(m.model.MiniMaxM3SparseAttention.__init__)
    assert "self.project_qkv = self.qkv_proj.__call__" in src
    layer = _layer(m, chain=False)
    layer.qkv_proj = torch.nn.Linear(8, 16)
    layer.project_qkv = layer.qkv_proj.__call__
    assert [name for name, _ in layer.named_modules()] == ["", "qkv_proj"]
    assert list(layer.state_dict()) == ["qkv_proj.weight", "qkv_proj.bias"]


@pytest.mark.parametrize(
    "eligible, shuffled, want",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_post_load_prepares_and_warms_only_a_preshuffled_eligible_layer(
    monkeypatch, m, eligible, shuffled, want
):
    layer = _layer(m, chain=True)  # e.g. restored by a weight-cache hit
    layer.project_qkv = layer.qkv_front  # likewise restored
    layer._qkv_linear = None
    layer.qkv_chain_eligible = eligible
    layer.qkv_chain_scale = None
    layer.qkv_proj.weight.is_shuffled = shuffled
    warmed = []
    monkeypatch.setattr(m.qkv_chain, "chain_weight_scale", lambda s: "chain-scale")
    monkeypatch.setattr(
        m.qkv_chain,
        "warm",
        lambda w, s, shuffled=False: warmed.append((w, s, shuffled)),
    )
    layer.post_load()
    assert layer.qkv_chain is want
    assert warmed == (
        [(layer.qkv_proj.weight, "chain-scale", layer.qkv_chain_shuffled_input)]
        if want
        else []
    )
    # the route each layer's forward calls: qkv_front only where the chain is on
    want_route = layer.qkv_front if want else layer.qkv_proj.__call__
    assert layer.project_qkv == want_route
    if want:  # bound once, not imported per call
        assert layer._qkv_linear == layer.qkv_proj.__call__
        assert layer._takes_chain is m.qkv_chain.takes_chain
        assert layer._quant_activation is m.qkv_chain.quant_activation


def test_a_weight_discarding_sleep_drops_the_chain_scale_and_the_chain(m):
    """`MemoryManagerMixin._release_weights` calls `release_weight_memory` on every
    module that has `resume_weight_memory`: the layer frees the chain's weight scale
    (GPU memory outside the parameters) and goes back to its qkv linear; the wake
    does not bring the chain back (only `post_load` does)."""
    layer = _layer(m, chain=True)
    layer.project_qkv = layer.qkv_front
    assert hasattr(layer, "resume_weight_memory")  # how the memory manager finds it
    layer.release_weight_memory()
    assert layer.qkv_chain_scale is None
    assert layer.qkv_chain is False
    assert layer.project_qkv == layer.qkv_proj.__call__
    layer.resume_weight_memory()
    assert layer.qkv_chain_scale is None
    assert layer.project_qkv == layer.qkv_proj.__call__


def test_a_weight_discarding_sleep_unbinds_the_models_chain_rows(m):
    """With every layer's chain dropped, no capture may run the eager forward for it."""
    model = _m3_model(m, rows=m.qkv_chain.chain_supported)
    assert hasattr(model, "resume_weight_memory")
    model.release_weight_memory()
    assert model._qkv_chain_rows is None
    model.resume_weight_memory()
    assert model._qkv_chain_rows is None


def _m3_model(m, rows=None):
    model = object.__new__(m.model.MiniMaxM3Model)
    torch.nn.Module.__init__(model)
    model._qkv_chain_rows = rows
    model.norm_input_reduced = False
    return model


def test_the_model_forward_calls_every_layer_as_main_does(monkeypatch, m):
    """No per-step argument is threaded through the layers (each keyword on an
    nn.Module call costs host time on every eager step of every M3 model), and
    the model forward reads no chain flag: a chain layer's qkv_front does."""
    model = _m3_model(m, rows=lambda r: True)
    monkeypatch.setattr(
        m.model, "qkv_chain_step", lambda: pytest.fail("forward read the step flag")
    )
    monkeypatch.setattr(
        m.model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        m.model,
        "fused_allreduce_gemma_rms_norm",
        lambda h, r, norm, reduced=False: (h, r),
    )
    calls = []

    def layer(*args, **kwargs):
        calls.append((len(args), kwargs))
        return (args[1], args[2]) if not kwargs else (args[1], args[2], args[1])

    model.start_layer, model.end_layer = 0, 3
    model.layers = [layer, layer, layer]
    model.aux_hidden_state_layers = (1,)
    model.norm = None
    model.get_input_embeddings = lambda ids: torch.zeros(ids.shape[0], 4)
    m.model.MiniMaxM3Model.forward(model, torch.zeros(5, dtype=torch.long), None)
    assert calls == [(3, {}), (3, {"capture_aux": True}), (3, {})]


def test_the_decoder_layer_calls_its_attention_as_main_does(monkeypatch, m):
    layer = object.__new__(m.model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    got = {}

    def attn(**kw):
        got.update(kw)
        return kw["hidden_states"]

    layer.self_attn = attn
    attn.qkv_proj = None
    layer.tp1 = False  # the generic forward, not `_forward_tp1`
    layer.is_moe_layer = True
    layer.block_sparse_moe = lambda h: h
    layer.input_layernorm = lambda h: h
    layer.post_attention_layernorm = None
    # The construction-time MXFP8 gates (`_fused_ar_mxfp8`), off: both norms bf16.
    layer.input_ar_mxfp8 = layer.post_attention_ar_mxfp8 = False
    monkeypatch.setattr(m.model, "_linear_consumes_per_token_fp8", lambda lin: False)
    monkeypatch.setattr(
        m.model, "fused_allreduce_gemma_rms_norm", lambda h, r, norm: (h, r)
    )
    layer.forward(torch.zeros(2), torch.zeros(2, 4), None)
    assert set(got) == {"positions", "hidden_states", "hidden_states_scale"}


@pytest.mark.parametrize(
    "fn",
    [
        "MiniMaxM3Model.forward",
        "MiniMaxM3DecoderLayer.forward",
        "MiniMaxM3Attention.forward",
        "MiniMaxM3SparseAttention.forward",
    ],
)
def test_no_layer_forward_takes_a_qkv_chain_argument(m, fn):
    cls, meth = fn.split(".")
    params = inspect.signature(getattr(getattr(m.model, cls), meth)).parameters
    assert "qkv_chain" not in params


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


def test_a_shuffled_input_layer_binds_the_capture_rows_with_the_split_tier(m):
    """A layer whose input is written preshuffled makes a capture of the split
    tier's shuffled-only rows (129-512) run the eager forward too."""
    model = _m3_model(m, rows="stale")
    model.start_layer, model.end_layer = 0, 1
    attn = SimpleNamespace(qkv_chain=True, qkv_chain_shuffled_input=True)
    model.layers = [SimpleNamespace(self_attn=attn)]
    m.model.MiniMaxM3Model.post_load(model)
    assert model._qkv_chain_rows is m.qkv_chain.capture_rows


@pytest.mark.parametrize(
    "rows, shuffled_ok, want",
    [(64, False, True), (128, False, True), (256, True, True), (256, False, False)],
)
def test_capture_rows_takes_the_split_tier_only_shuffled(
    monkeypatch, m, rows, shuffled_ok, want
):
    qc = m.qkv_chain
    monkeypatch.setattr(
        qc, "chain_supported", lambda r, shuffle=False: r <= 128 or shuffle
    )
    monkeypatch.setattr(qc, "shuffled_rows", lambda r: shuffled_ok)
    assert qc.capture_rows(rows) is want


def test_serves_falls_back_for_an_aiter_without_the_shuffle_argument(monkeypatch, m):
    qc = m.qkv_chain
    monkeypatch.setattr(qc, "chain_supported", lambda r: True)
    monkeypatch.setattr(qc, "COOP_ROWS", (1, 64))
    assert qc._serves(32, "shuffled") and not qc._serves(256, "shuffled")


@pytest.mark.parametrize(
    "rows_fn, in_hipgraph, flag, rows_ok, want",
    [
        (False, True, True, True, False),  # no chain layer: nothing is read
        (True, False, True, True, False),  # not a capture: the compiled code runs
        (True, True, False, True, False),  # a capture the step flag refuses
        (True, True, True, False, False),  # rows aiter does not serve
        (True, True, True, True, True),  # a captured chain decode step: eager forward
    ],
)
def test_only_a_captured_chain_decode_step_runs_the_eager_forward(
    monkeypatch, m, rows_fn, in_hipgraph, flag, rows_ok, want
):
    rows_asked, reads = [], []
    model = _m3_model(
        m, (lambda r: rows_asked.append(r) or rows_ok) if rows_fn else None
    )
    monkeypatch.setattr(
        m.model,
        "get_forward_context",
        lambda: SimpleNamespace(in_hipgraph=in_hipgraph),
    )
    monkeypatch.setattr(m.model, "qkv_chain_step", lambda: reads.append(1) or flag)
    assert bool(model.runs_eager(torch.zeros(6), torch.zeros(6))) is want
    assert len(reads) == (1 if rows_fn and in_hipgraph else 0)
    assert rows_asked == ([6] if rows_fn and in_hipgraph and flag else [])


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


def test_the_sglang_sparse_forward_keeps_mains_signature(m):
    """SGLang replaces the sparse attention's forward (no QKV chain under a plugin
    host); the decoder layer calls it exactly as it calls ATOM's."""
    with atom_without_aiter() as load:
        sglang_m3 = load("atom.plugin.sglang.models.minimax_m3")
        fwd = sglang_m3._sparse_forward_native_for_sglang
        assert "qkv_chain" not in inspect.signature(fwd).parameters
        layer = _layer(m, chain=False)
        layer.attn = lambda q, k, v, positions, qkv: q
        layer.o_proj = lambda x: x
        out = fwd(
            layer,
            positions=torch.zeros(2),
            hidden_states=torch.zeros(2, 8),
            hidden_states_scale=None,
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
    with pytest.raises(RuntimeError, match="parked row codes for 4 rows"):
        impl.rope_cache_chain(q, q, q, codes, None, SimpleNamespace())
    # shuffled: exactly the 16-row padded count, not merely enough rows
    codes = m.sparse_attn.QkvChainCodes(torch.zeros(32, 8), "s", "w", "ws", "shuffled")
    with pytest.raises(
        RuntimeError, match="shuffled codes for 32 rows, attention needs 16"
    ):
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


def test_warm_with_the_shuffled_input_also_builds_each_padded_shuffled_kernel(
    monkeypatch, m
):
    """aiter compiles one shuffled-activation kernel per ceil16(m): warm builds
    each one ``shuffled_rows`` reaches (17-64 -> 32, 48, 64), with codes padded
    to 16 rows and scales to 32, so a graph capture compiles none."""
    qc = m.qkv_chain
    calls = []
    monkeypatch.setattr(qc, "COOP_ROWS", (1, 64))
    monkeypatch.setattr(qc, "SPLIT_ROWS", (65, 128))
    monkeypatch.setattr(qc, "K", 64)
    monkeypatch.setattr(qc, "chain_supported", lambda r, shuffle=False: 1 <= r <= 128)
    monkeypatch.setattr(qc, "shuffled_rows", lambda r: 17 <= r <= 64)
    monkeypatch.setattr(
        qc,
        "quant_activation",
        lambda x: (torch.zeros(x.shape[0], 64), torch.zeros(x.shape[0], 2)),
    )
    monkeypatch.setattr(
        qc,
        "qkv_chain_insert",
        lambda *a, **k: calls.append(
            (
                a[4],
                "shuffled" if k.get("shuffle") else "row",
                a[0].shape[0],
                a[1].shape[0],
            )
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(qc, "_warmed", set())
    qc.warm(torch.zeros(2, 2), None, shuffled=True)
    assert [c[0] for c in calls if c[1] == "row"] == list(range(1, 129))
    assert [c for c in calls if c[1] == "shuffled"] == [
        (32, "shuffled", 32, 32),
        (48, "shuffled", 48, 64),
        (64, "shuffled", 64, 64),
    ]


def test_warm_with_the_shuffled_input_builds_the_split_tier_shuffled_kernels(
    monkeypatch, m
):
    """aiter#9444's split tier serves 129-512 rows on the shuffled activation
    only (row-major stays at 1-128): warm builds a shuffled call for every
    16-row padded count from 144 to 512 (256 included), with codes padded to
    16 rows and scales to 32, and no row-major call above 128 rows."""
    qc = m.qkv_chain
    calls = []
    monkeypatch.setattr(qc, "COOP_ROWS", (1, 64))
    monkeypatch.setattr(qc, "SPLIT_ROWS", (65, 512))
    monkeypatch.setattr(qc, "K", 64)
    monkeypatch.setattr(
        qc,
        "chain_supported",
        lambda r, shuffle=False: (
            1 <= r <= 64 or 129 <= r <= 512 if shuffle else 1 <= r <= 128
        ),
    )
    monkeypatch.setattr(qc, "shuffled_rows", lambda r: 17 <= r <= 64 or 129 <= r <= 512)
    monkeypatch.setattr(
        qc,
        "quant_activation",
        lambda x: (torch.zeros(x.shape[0], 64), torch.zeros(x.shape[0], 2)),
    )
    monkeypatch.setattr(
        qc,
        "qkv_chain_insert",
        lambda *a, **k: calls.append(
            (
                a[4],
                "shuffled" if k.get("shuffle") else "row",
                a[0].shape[0],
                a[1].shape[0],
            )
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(qc, "_warmed", set())
    qc.warm(torch.zeros(2, 2), None, shuffled=True)
    assert [c[0] for c in calls if c[1] == "row"] == list(range(1, 129))
    shuffled = [c for c in calls if c[1] == "shuffled"]
    assert [c[0] for c in shuffled] == [32, 48, 64] + list(range(144, 513, 16))
    assert (256, "shuffled", 256, 256) in shuffled
    assert (272, "shuffled", 272, 288) in shuffled
    # a capture at 256 rows records the eager forward, which then takes the chain
    monkeypatch.setattr(qc, "qkv_chain_step", lambda: True)
    assert qc.capture_rows(256) and qc.takes_chain(256, "shuffled")
    assert not qc.takes_chain(256)


# ---- the preshuffled activation from the input AR (`takes_shuffled_input`) ----


def _shuffled_layer(m, monkeypatch, *, served=True, capturing=True, chain_rows=True):
    layer = _layer(m)
    layer.qkv_chain_shuffled_input = served
    layer._chain_shuffled_rows = lambda rows: 17 <= rows <= 64
    layer._takes_chain = lambda rows, layout="row": chain_rows
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    return layer


@pytest.mark.parametrize(
    "kw, rows, want",
    [
        ({}, 64, True),
        ({}, 65, False),  # the split tier reads the row-major activation only
        ({}, 8, False),  # aiter keeps small row counts row-major (no gain)
        ({"served": False}, 32, False),  # aiter does not write it in the AR launch
        ({"capturing": False}, 32, False),  # eager: a separate relayout, slower
        ({"chain_rows": False}, 32, False),  # the step does not take the chain
    ],
)
def test_takes_shuffled_input_only_on_a_captured_one_launch_chain_step(
    monkeypatch, m, kw, rows, want
):
    layer = _shuffled_layer(m, monkeypatch, **kw)
    assert layer.takes_shuffled_input(rows) is want


def test_takes_shuffled_input_is_off_without_the_chain_or_while_compiling(
    monkeypatch, m
):
    layer = _shuffled_layer(m, monkeypatch)
    layer.qkv_chain = False
    assert not layer.takes_shuffled_input(32)
    layer.qkv_chain = True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not layer.takes_shuffled_input(32)


def test_qkv_front_parks_a_shuffled_input_with_its_layout_and_true_rows(m):
    """The shuffled operand carries padding rows: the qkv placeholder has the
    step's rows, and the parked codes say their layout."""
    layer = _layer(m)
    layer._takes_chain = lambda rows: pytest.fail("decided before the AR")
    codes, scales = torch.zeros(16, 8), torch.zeros(32, 1)
    out = layer.qkv_front(codes, scales, rows=5, layout="shuffled")
    assert out.shape == (5, 16) and layer.qkv_proj.calls == []
    (parked,) = layer.attn.impl.parked
    assert parked.codes is codes and parked.scales is scales
    assert parked.layout == "shuffled"


def test_forward_sends_a_shuffled_input_to_the_chain_front(m):
    layer = _layer(m)
    layer.project_qkv = lambda *a, **k: pytest.fail("the linear cannot read it")
    seen = []
    layer.qkv_front = lambda x, s, rows, layout: seen.append((rows, layout)) or (
        torch.ones((rows, 16))
    )
    layer.attn = lambda q, k, v, positions, qkv: q
    layer.o_proj = lambda x: x
    layer.forward(torch.zeros(3), torch.zeros(16, 8), torch.ones(32, 1), "shuffled")
    assert seen == [(3, "shuffled")]


def test_rope_cache_chain_passes_a_shuffled_layout_and_its_padded_codes(monkeypatch, m):
    impl = _chain_impl(m)
    calls = []
    monkeypatch.setattr(
        m.qkv_chain, "qkv_chain_insert", lambda *a, **k: calls.append((a, k))
    )
    monkeypatch.setattr(m.model, "_minimax_m3_cos_sin_cache", lambda rope, t: "cs")
    k_cache = torch.zeros(2, 2 * 128 * 72, dtype=torch.uint8)
    fctx = SimpleNamespace(
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=k_cache, v_cache=k_cache)},
        attn_metadata=SimpleNamespace(
            sparse_attention_metadata=SimpleNamespace(slot_mapping=torch.arange(3))
        ),
    )
    codes = m.sparse_attn.QkvChainCodes(
        torch.zeros(16, 8, dtype=torch.uint8), "s", "w", "ws", "shuffled"
    )
    q = torch.zeros(3, 8)
    impl.rope_cache_chain(q, q, q, codes, "pos", fctx)
    ((args, kw),) = calls
    assert args[4] == 3 and kw["shuffle"] is True


def test_rope_cache_chain_passes_no_layout_for_row_codes(monkeypatch, m):
    """An aiter without ``shuffle`` still serves the row layout."""
    impl = _chain_impl(m)
    calls = []
    monkeypatch.setattr(
        m.qkv_chain, "qkv_chain_insert", lambda *a, **k: calls.append(k)
    )
    monkeypatch.setattr(m.model, "_minimax_m3_cos_sin_cache", lambda rope, t: "cs")
    k_cache = torch.zeros(2, 2 * 128 * 72, dtype=torch.uint8)
    fctx = SimpleNamespace(
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=k_cache, v_cache=k_cache)},
        attn_metadata=SimpleNamespace(
            sparse_attention_metadata=SimpleNamespace(slot_mapping=torch.arange(3))
        ),
    )
    codes = m.sparse_attn.QkvChainCodes(
        torch.zeros(3, 8, dtype=torch.uint8), "s", "w", "ws"
    )
    q = torch.zeros(3, 8)
    impl.rope_cache_chain(q, q, q, codes, "pos", fctx)
    assert "shuffle" not in calls[0]


@pytest.mark.parametrize("shuffle", [False, True])
def test_the_decoder_layer_asks_its_input_ar_for_the_shuffled_activation(
    monkeypatch, m, shuffle
):
    layer = object.__new__(m.model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    got, ar = {}, {}

    def attn(**kw):
        got.update(kw)
        return kw["hidden_states"]

    layer.self_attn = attn
    attn.qkv_proj = None
    attn.qkv_chain = True
    attn.takes_shuffled_input = lambda rows: shuffle
    layer.tp1 = False
    layer.is_moe_layer = True
    layer.prev_tp_small_block = None
    layer.input_reduced = False
    layer.block_sparse_moe = lambda h: h
    layer.input_layernorm = "in_norm"
    layer.post_attention_layernorm = None
    layer.input_ar_mxfp8, layer.post_attention_ar_mxfp8 = True, False
    monkeypatch.setattr(m.model, "_linear_consumes_per_token_fp8", lambda lin: False)

    def fused_quant(h, r, norm, qt, qd, reduced=False, **kw):
        ar.update(kw)
        return h, "scale", r

    monkeypatch.setattr(m.model, "fused_allreduce_gemma_rms_norm_quant", fused_quant)
    monkeypatch.setattr(
        m.model, "fused_allreduce_gemma_rms_norm", lambda h, r, norm: (h, r)
    )
    layer.forward(torch.zeros(2), torch.zeros(2, 4), torch.zeros(2, 4))
    if shuffle:
        assert ar == {"shuffle": True}
        assert got["hidden_states_layout"] == "shuffled"
    else:
        assert ar == {} and "hidden_states_layout" not in got


@pytest.mark.parametrize(
    "takes, small, want",
    [(True, True, True), (True, False, True), (False, True, False)],
)
def test_the_paired_tp_mega_norm_asks_for_the_shuffled_activation(
    monkeypatch, m, takes, small, want
):
    """After a TP MegaMoE block (`prev_tp_small_block`): the shuffled norm op
    wherever the chain takes the shuffled input, the step all-reduced here
    (`tp_small_rows`, the AR writes it) or not (a MegaMoE step: the norm's
    own launch does)."""
    layer = object.__new__(m.model.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    got, called = {}, []

    def attn(**kw):
        got.update(kw)
        return kw["hidden_states"]

    layer.self_attn = attn
    attn.qkv_proj = None
    attn.qkv_chain = True
    attn.takes_shuffled_input = lambda rows: takes
    block = SimpleNamespace(
        layer_name="L0.moe",
        tp_small_rows=lambda rows: small,
        tp_mega_next_norm=lambda h, r, mxfp8, shuffle: called.append(
            ("direct", mxfp8, shuffle)
        )
        or (h, "s", r),
    )
    layer.prev_tp_small_block = (block,)
    layer.tp1 = False
    layer.is_moe_layer = True
    layer.input_reduced = True
    layer.block_sparse_moe = lambda h: h
    layer.input_layernorm = "in_norm"
    layer.post_attention_layernorm = None
    layer.input_ar_mxfp8, layer.post_attention_ar_mxfp8 = True, False
    monkeypatch.setattr(m.model, "_linear_consumes_per_token_fp8", lambda lin: False)
    monkeypatch.setattr(
        m.model,
        "tp_mega_next_norm_mxfp8_op",
        lambda h, r, ln: called.append(("op", ln)) or (h, "s", r),
    )
    monkeypatch.setattr(
        m.model, "fused_allreduce_gemma_rms_norm", lambda h, r, norm: (h, r)
    )
    layer.forward(torch.zeros(2), torch.zeros(2, 4), torch.zeros(2, 4))
    assert called == ([("direct", True, True)] if want else [("op", "L0.moe")])
    assert got.get("hidden_states_layout", "row") == ("shuffled" if want else "row")


@pytest.mark.parametrize(
    "served, quants, want",
    [
        (False, {"mxfp8": 0, "mxfp8_shuffled": 1}, False),  # no MXFP8 AR here
        (True, {"mxfp8": 0}, False),  # an aiter without the shuffled output
        (True, None, False),  # an aiter without ar_rms_quant
        (True, {"mxfp8": 0, "mxfp8_shuffled": 1}, True),
    ],
)
def test_the_ar_writes_the_shuffled_activation_only_where_aiter_builds_it(
    monkeypatch, m, served, quants, want
):
    """`fused_ar_mxfp8_shuffled_served`: the MXFP8 input AR is served here and
    aiter's AR + RMSNorm quant table has the shuffled MXFP8 output."""
    import sys

    probe = m.qkv_chain.fused_ar_mxfp8_shuffled_served
    layernorm = sys.modules["atom.model_ops.layernorm"]
    monkeypatch.setattr(layernorm, "fused_ar_mxfp8_served", lambda: served)
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.ar_rms_quant",
        None if quants is None else SimpleNamespace(GROUP_QUANTS=quants),
    )
    probe.cache_clear()
    try:
        assert probe() is want
    finally:
        probe.cache_clear()
