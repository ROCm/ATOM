# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's NVFP4 K/V pool from the switch to the kernels' calls: the layer it is
built on, the binding, the write, the attention, its plans and the P/D units. AITER, Triton and the
kernels are stand-ins; the kernels themselves are tested in tests/gpu."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.aiter_stub import atom_without_aiter, stubbed_flydsl

HEADS, KV_HEADS, D, TOPK, BLOCK = 32, 2, 128, 16, 128


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load, stubbed_flydsl():
        yield SimpleNamespace(
            mha=load("atom.model_ops.attention_mha"),
            topk=load("atom.model_ops.minimax_m3.index_topk"),
            attn=load("atom.model_ops.minimax_m3.sparse_attn_nvfp4"),
            store=load("atom.model_ops.minimax_m3.nvfp4_kernels.store"),
            pages=load("atom.model_ops.minimax_m3.nvfp4_pages"),
            mxfp4=load("atom.model_ops.minimax_m3.mxfp4_pages"),
            pool=load("atom.model_ops.attentions.mha_kv_pool"),
            builder=load("atom.model_ops.attentions.aiter_attention"),
            model=load("atom.models.minimax_m3.model"),
            base=load("atom.model_ops.base_attention"),
            flydsl_pa=load("aiter.ops.flydsl.pa_decode"),
            gluon=load("aiter.ops.triton.gluon.pa_decode_gluon"),
        )


@pytest.fixture
def make_impl(mods, monkeypatch):
    """A sparse layer's attention through its own constructor, on the CPU."""

    def base_init(self, **kw):  # the base class allocates on the GPU
        torch.nn.Module.__init__(self)
        for name in ("num_heads", "num_kv_heads", "head_dim", "scale", "layer_num"):
            setattr(self, name, kw[name])
        self.kv_cache_dtype = kw["kv_cache_dtype"]

    monkeypatch.setattr(mods.mha.PagedAttentionImpl, "__init__", base_init)
    monkeypatch.setattr(mods.mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr("atom.distributed.indexer_cp.indexer_cp_enabled", lambda: False)

    def make(pool=True, layer_num=0, local_blocks=1):
        monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", str(int(pool)))
        return mods.mha.SparseMHAPagedAttentionImpl(
            HEADS,
            D,
            D**-0.5,
            KV_HEADS,
            kv_cache_dtype="fp8",
            index_cache_dtype="fp8",
            layer_num=layer_num,
            index_head_dim=D,
            topk=TOPK,
            local_blocks=local_blocks,
        )

    return make


def test_the_switch_puts_a_sparse_layer_on_the_pool(mods, make_impl):
    on, off = make_impl(), make_impl(pool=False)
    assert on.kv_layout is mods.pages.TOKEN_NVFP4
    with pytest.raises(ValueError, match="128 tokens of head_dim 128"):
        on.kv_layout.check(64, D, 1)
    assert off.kv_layout is None and off._select_page_kwargs == {}


def test_the_other_layouts_bind_nothing_and_name_the_caches_dtype(mods):
    pool = SimpleNamespace(head_dim=D, kv_dtype=torch.bfloat16)
    others = (mods.pool.ShuffleLayout(torch.bfloat16), mods.pages.Nvfp4KvLayout())
    for layout in (*others, mods.mxfp4.Mxfp4KvLayout()):
        layout.bind(object(), pool, None)  # `object()` takes no attribute
        assert layout.unit_format(pool, "k") == (D, torch.bfloat16)


@pytest.mark.parametrize(
    "pool, o_proj, writes",
    [
        (True, {}, True),
        (False, {}, False),  # the fp8 KV
        (True, {"native_a8_group_rows": None}, False),
        (True, {"runs_bf16": True}, False),  # refuses a quantized input
    ],
)
def test_a_layer_hands_a_native_o_proj_the_mxfp8_codes(
    mods, monkeypatch, pool, o_proj, writes
):
    """Decided by the layer's own constructor, its parts stand-ins. ``attend``, whose
    callers run o_proj themselves, returns the BF16 output."""

    class OProj(SimpleNamespace):
        native_a8_group_rows, runs_bf16 = 1, False

        def __call__(self, x, x_scale=None):
            return x, x_scale

    class Attention:
        impl = SimpleNamespace(kv_layout=mods.pages.TOKEN_NVFP4 if pool else None)
        __call__ = lambda self, *_args, **_kw: "bf16"
        forward_mxfp8 = lambda self, *_args, **_kw: ("codes", "scales")

    model = mods.model
    for name, part in (
        ("MinimaxM3QKVParallelLinearWithIndexer", lambda x, x_scale=None: x),
        ("RowParallelLinear", OProj(**o_proj)),
        ("GemmaRMSNorm", SimpleNamespace(weight=None)),
        ("get_rope", None),
        ("Attention", Attention()),
    ):
        monkeypatch.setattr(model, name, lambda *_args, part=part, **_kw: part)
    monkeypatch.setattr(model, "_minimax_m3_cos_sin_cache", lambda *_args: None)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model, "indexer_cp_enabled", lambda: False)
    monkeypatch.setattr(model, "effective_layer_quant", lambda *_args: None)
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=1e6,
        sparse_attention_config={
            "sparse_block_size": BLOCK,
            "sparse_num_index_heads": 1,
            "sparse_index_dim": 4,
            "sparse_topk_blocks": TOPK,
        },
    )
    layer = model.MiniMaxM3SparseAttention(config, 0, cache_config="fp8")
    x = torch.zeros(3, 8 + 2 * 4 + 4 + 4)
    assert layer(None, x) == (("codes", "scales") if writes else ("bf16", None))
    assert layer.attend(None, x) == "bf16"


@pytest.fixture
def bind(mods, make_impl, monkeypatch):
    """Two sparse layers and their metadata builder, bound to a pool of its own making."""

    fp8 = torch.float8_e4m3fn
    monkeypatch.setattr(mods.builder, "kv_cache_torch_dtype", lambda _dtype: fp8)

    def run(blocks=16):
        layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
        for n, layer in enumerate(layers):
            layer.base_attention, layer.use_mla = None, False
            layer.num_kv_heads, layer.head_dim, layer.layer_num = KV_HEADS, D, 5 + n
            layer.impl = make_impl(layer_num=5 + n)
            layer.k_scale = layer.v_scale = None
        cls = mods.builder.AiterAttentionMetadataBuilder
        builder = cls.__new__(cls)
        config = SimpleNamespace(
            kv_cache_dtype="fp8",
            torch_dtype=torch.float16,
            max_model_len=4096,
            max_num_batched_tokens=600,
        )
        builder.model_runner = SimpleNamespace(config=config)
        builder.block_size, builder.block_ratio = BLOCK, 1
        builder._pool_rows = None
        builder._pooled_models = lambda: [layers]
        builder._index_cache_spec = lambda _entry_tokens: mods.builder._IndexCacheSpec(
            2, (BLOCK * D,), fp8, (-1, BLOCK, D)
        )
        builder.kv_pools = builder._declare_kv_pools()
        (pool,) = builder.kv_pools.values()
        pool.allocate(blocks, "cpu")
        bound = {
            f"layer_{m.layer_num}": builder.build_kv_cache_tensor(m) for m in layers
        }
        return SimpleNamespace(builder=builder, pool=pool, layers=layers, bound=bound)

    return run


def test_the_layers_share_one_stage_of_the_pool_that_a_release_drops(bind):
    """600 tokens a step are five pages in the model's dtype, all this pool has."""
    b = bind(blocks=5)
    # Two layers, K and V of 64 B of payload and 8 B of scales a token and head.
    kv_bytes = 2 * 2 * KV_HEADS * BLOCK * 72
    assert b.pool.entry_bytes == kv_bytes + 2 * BLOCK * D  # the index keys
    planes = b.bound["layer_6"]
    for field, plane, width in (
        ("k", planes.k_cache, 64),
        ("v", planes.v_cache, 64),
        ("k_scale", planes.k_scale, 8),
        ("v_scale", planes.v_scale, 8),
    ):
        assert plane.shape == (5, KV_HEADS, BLOCK, width)
        assert plane.data_ptr() == b.pool._views[field][1].data_ptr()
    first, second = (layer.impl for layer in b.layers)
    stage = first.kv_stage
    assert stage.shape == (5, 2, BLOCK, KV_HEADS, D) and stage.dtype == torch.float16
    assert torch.equal(first.kv_stage_slots, torch.arange(5 * BLOCK))
    assert second.kv_stage is stage
    b.builder.release_kv_pools()
    assert b.pool.layout_state is None
    with pytest.raises(ValueError, match="4 pages < 5 staging pages"):
        bind(blocks=4)


def test_the_builder_publishes_the_pools_units_by_head(bind):
    """A P/D unit is one run of this rank's heads and names its format, so a peer whose
    cache is fp8 does not pair with it."""
    b = bind()
    assert [str(geometry) for geometry in b.builder.kv_pools] == ["h2d128nvfp4"]
    pages = b.builder.get_kv_transfer_tensors().pages
    units = {
        (p.unit_spec.field, p.unit_spec.dim, p.unit_spec.dtype, p.head_major_runs)
        for p in pages
        if p.unit_spec.field != "index"
    }
    assert units == {
        ("k", 128, "nvfp4", (KV_HEADS, (BLOCK * 64,))),
        ("v", 128, "nvfp4", (KV_HEADS, (BLOCK * 64,))),
        ("k_scale", 8, "e4m3", (KV_HEADS, (BLOCK * 8,))),
        ("v_scale", 8, "e4m3", (KV_HEADS, (BLOCK * 8,))),
    }
    assert {p.unit_spec.layer for p in pages} == {5, 6}


def test_a_step_goes_through_the_stage_to_its_slots(mods, bind, monkeypatch):
    """`rope_cache`: the fused kernel writes the step into three of the five stage pages
    at identity slots, the store takes it to the step's own."""
    b = bind()
    impl, tokens = b.layers[1].impl, 300
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    impl.q_norm = impl.k_norm = impl.index_q_norm = impl.index_k_norm = norm
    impl.rotary_emb = SimpleNamespace(rotary_dim=64)
    monkeypatch.setattr(mods.model, "_minimax_m3_cos_sin_cache", lambda *_args: None)
    seen = {}
    monkeypatch.setattr(
        mods.mha.aiter,
        "fused_qknorm_idxrqknorm",
        lambda *args, **kw: seen.update(kw, write=args),
    )
    monkeypatch.setattr(
        mods.store, "kv_nvfp4_store", lambda *args: seen.update(store=args)
    )
    slots = torch.randperm(16 * BLOCK)[:tokens]
    qkv = torch.empty(tokens, (HEADS + 3 * KV_HEADS + 1) * D, dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(slot_mapping=slots), kv_cache_data=b.bound
    )
    impl.rope_cache(None, None, None, qkv, None, ctx)

    stage_slots, k_stage, v_stage, index_cache, page = seen["write"][12:17]
    assert torch.equal(stage_slots, torch.arange(tokens)) and page == BLOCK
    assert len(k_stage) == len(v_stage) == 3
    assert k_stage.data_ptr() == impl.kv_stage.data_ptr()
    assert v_stage.data_ptr() == impl.kv_stage[:, 1].data_ptr()
    # The index keys go to the step's own slots, not through the stage.
    assert seen["write"][19] is slots and index_cache is impl.index_cache
    assert (seen["kv_cache_dtype"], seen["index_cache_dtype"]) == ("auto", "fp8")
    assert seen["k_scale"] is seen["v_scale"] is None and seen["asm_layout"] is False
    t = b.bound["layer_6"]
    want = (impl.kv_stage, slots, t.k_cache, t.k_scale, t.v_cache, t.v_scale)
    assert all(a is b for a, b in zip(seen["store"], want, strict=True))


def test_the_planners_row_bound_does_not_hold_for_the_pool(mods, monkeypatch):
    """65,536 tokens x 4 KV heads outgrow one plan; the pool runs them in chunks."""
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setenv("ATOM_PA_FLYDSL", "1")
    monkeypatch.setattr(mods.model, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(mods.model, "_flydsl_arch_supported", lambda: True)
    monkeypatch.setattr(mods.model, "local_num_kv_heads", lambda _heads: 4)
    monkeypatch.setattr(mods.model, "_flydsl_plan_max_batch", lambda: 81792)
    config = SimpleNamespace(
        num_key_value_heads=4,
        sparse_attention_config={"sparse_attention_freq": [1]},
    )
    mods.model._validate_sparse_flydsl_config(
        SimpleNamespace(max_num_batched_tokens=65536), config
    )


@pytest.mark.parametrize("quantized, local_blocks", [(False, 1), (True, 1), (False, 0)])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_the_attention_of_a_padded_step(
    mods, make_impl, monkeypatch, mode, quantized, local_blocks
):
    """Six rows in a bucket of eight: the attention reads the table the selector emits,
    and an FP8 output takes the whole bucket, a BF16 one zeros past the step."""
    rows, bucket = 6, 8
    impl = make_impl(local_blocks=local_blocks)
    impl._index_q = torch.zeros(bucket, KV_HEADS, D)
    ids = torch.zeros(KV_HEADS, rows, TOPK, dtype=torch.int32)
    table, lengths = ids.flatten(0, 1), torch.ones(rows * KV_HEADS, dtype=torch.int32)
    seen = {}

    def select(*_args, **kw):
        seen.update(kw)
        return ids, table, lengths

    def attend(*args):
        seen["args"] = args
        return args[0] + 1

    monkeypatch.setattr(mods.topk, "minimax_m3_index_topk", select)
    monkeypatch.setattr(mods.topk, "minimax_m3_index_topk_decode", select)
    monkeypatch.setattr(mods.attn, "_flydsl_attention", attend)
    seq_lens = torch.full((rows,), 300, dtype=torch.int32)
    md = SimpleNamespace(
        block_table=torch.zeros(rows, 4, dtype=torch.int32),
        seq_lens=seq_lens,
        max_query_len=1,
        max_seq_len=300,
        context_lens=seq_lens - 1,
        cu_seqlens_q=torch.arange(rows + 1),
        qo_indptr=torch.arange(rows),
    )
    sparse_md = SimpleNamespace(
        prefill=md, decode=md, max_seq_len=300, n_valid_column_per_row=None
    )
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(sparse_attention_metadata=sparse_md)
    )
    q = torch.randn(bucket, HEADS, D, dtype=torch.bfloat16)
    k, v, k_scale, v_scale = (torch.empty(0) for _ in range(4))
    out = (torch.zeros(bucket, HEADS * D), torch.zeros(bucket, 1)) if quantized else ()
    run = getattr(impl, f"_sparse_{mode}")
    got = run(q, None, q, k, v, k_scale, v_scale, ctx, *out)

    assert seen["emit_sparse_block_table"] is True
    assert seen["pages_per_block"] == seen["block_page_stride"] == 1
    # The step owns the plan only where the tail block is forced.
    step_owner = md if local_blocks else None
    cache_owner = md if mode == "prefill" else None
    want = (k, k_scale, v, v_scale, table, lengths, impl.scale, step_owner, cache_owner)
    want += (*(out or (None, None)), mode == "prefill")
    assert torch.equal(seen["args"][0], q[:rows])
    assert all(a is b for a, b in zip(seen["args"][1:], want, strict=True))
    if quantized:
        assert got.data_ptr() == out[0].data_ptr()
    else:
        assert torch.equal(got[:rows], q[:rows] + 1) and not got[rows:].any()
        assert got.shape == q.shape


@pytest.fixture
def planner(mods, monkeypatch):
    """aiter's planner, a stub: a plan holds its split, budget and last lengths."""
    calls = []

    def plan_pa_decode(lengths, num_kv_heads, *, plan=None, **kw):
        if plan is None:
            plan = SimpleNamespace(
                split=(kw["max_partitions"], kw.get("workgroup_budget")),
                max_partitions=kw["max_partitions"],
                capacity=lengths.numel(),
                num_kv_heads=num_kv_heads,
            )
        plan.lengths = lengths.clone()
        calls.append(plan)
        return plan

    monkeypatch.setattr(mods.flydsl_pa, "plan_pa_decode", plan_pa_decode)
    monkeypatch.setattr(mods.base, "_FLYDSL_RUNTIME_PLANS", {})
    monkeypatch.setattr(mods.base, "_FLYDSL_PLAN_SCRATCH", {})
    stream = SimpleNamespace(cuda_stream=0)
    card = SimpleNamespace(multi_processor_count=256)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: card)
    return calls


def _inputs(rows, kv_heads):
    """q, the planes, table and lengths of a small step, every length its own."""
    q = torch.randn(rows, kv_heads * 2, 8, dtype=torch.bfloat16)
    payload = torch.zeros(6, kv_heads, 4, 4, dtype=torch.uint8)
    scale = torch.zeros(6, kv_heads, 4, 1, dtype=torch.uint8)
    table = torch.arange(rows * kv_heads * 3, dtype=torch.int32).view(-1, 3)
    lengths = torch.arange(1, rows * kv_heads + 1, dtype=torch.int32)
    return (q, payload, scale, payload, scale, table, lengths, 1.0)


@pytest.fixture
def launches(mods, monkeypatch):
    """pa_decode stub: out = q + ctx (per sequence); records each launch."""
    launches = []

    def pa_decode(out, q, k, v, ctx, table, scale, ql, *, work_plan, **kw):
        assert torch.equal(work_plan.lengths, ctx), "launched on a stale plan"
        out.copy_(q + ctx.view(-1, 1, 1).to(q.dtype))
        launches.append((table, kw))

    monkeypatch.setattr(mods.flydsl_pa, "pa_decode", pa_decode)
    monkeypatch.setattr(
        mods.gluon, "get_recommended_splits", lambda n, _heads: -(-512 // n)
    )
    return launches


@pytest.mark.parametrize("forced_tail", [True, False])
@pytest.mark.parametrize("rows, scratch_sets", [(8, 1), (9, 2)])
def test_a_long_step_plans_each_chunk_once_for_all_layers(
    mods, monkeypatch, planner, launches, rows, scratch_sets, forced_tail
):
    """At most five tokens a plan (20448 on gfx1250). Every chunk runs on a plan of its own
    lengths; without a forced tail block the layers' lengths differ and each refreshes its
    plans. Chunks of one size share the scratch."""
    monkeypatch.setattr(mods.base, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(mods.base, "_flydsl_plan_max_batch", lambda: 20)
    q, *planes, table, ctx, scale = _inputs(rows, 4)
    md = SimpleNamespace()
    for layer in range(3):
        lengths = ctx if forced_tail else ctx + layer
        out = mods.attn.nvfp4_sparse_attention(
            *(q, *planes, table, lengths, scale),
            plan_step_owner=md if forced_tail else None,
            plan_cache_owner=md,
        )
        want = q.view(rows * 4, -1) + lengths.view(-1, 1).to(q.dtype)
        assert torch.equal(out.view_as(want), want)
    assert len(launches) == 6  # two chunks a layer
    assert len(planner) == (2 if forced_tail else 6)
    assert len(md._flydsl_plan_scratch) == scratch_sets
    assert torch.equal(torch.cat([t for t, _ in launches[:2]]), table)


@pytest.mark.parametrize("kv_heads, mxfp8", [(1, False), (4, True)])
def test_the_last_chunk_writes_the_fp8_outputs_padding(
    mods, monkeypatch, planner, launches, kv_heads, mxfp8
):
    """An FP8 output splits with its (row, KV head) sequences, each with its slice of its
    row's scales. The MXFP8 one keeps the BF16 output's plan."""
    monkeypatch.setattr(mods.base, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(mods.base, "_flydsl_plan_max_batch", lambda: 4 * kv_heads)
    rows, pad = 7, 3
    quant = torch.zeros(rows + pad, kv_heads * 2, 8, dtype=torch.uint8)
    scale = torch.arange((rows + pad) * kv_heads, dtype=torch.uint8)
    scale = scale.view(torch.float8_e8m0fnu) if mxfp8 else scale.float()
    mods.attn.nvfp4_sparse_attention(
        *_inputs(rows, kv_heads),
        quantized_output=quant,
        output_scale=scale.view(rows + pad, -1),
    )
    first, last = (kw for _, kw in launches)
    pads = (first["quantized_pad_rows"], last["quantized_pad_rows"])
    assert pads == (0, pad * kv_heads)
    assert first["quantized_output"].data_ptr() == quant.data_ptr()
    assert last["quantized_output"].data_ptr() == quant[4:].data_ptr()
    scales = torch.cat([first["output_scale"], last["output_scale"]])
    assert torch.equal(scales.view(torch.uint8), scale.view(-1, 1).view(torch.uint8))
    assert last["store_output"] is False
    assert {plan.split[1] for plan in planner} == {None if mxfp8 else 6 * 256}


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("rows, splits", [(64, 8), (600, 1)])
def test_an_fp8_output_is_planned_as_the_fp8_caches(
    mods, planner, launches, rows, splits, prefill
):
    """Its split and six workgroups a CU; a BF16 output keeps aiter's default budget."""
    step = SimpleNamespace()
    quantized = {
        "quantized_output": torch.zeros(rows, 2, 8, dtype=torch.uint8),
        "output_scale": torch.zeros(rows, 1),
    }
    for output in ({}, quantized):
        mods.attn.nvfp4_sparse_attention(
            *_inputs(rows, 1),
            plan_step_owner=step,
            plan_cache_owner=step if prefill else None,
            **output,
        )
    assert [plan.split for plan in planner] == [(splits, None), (splits, 6 * 256)]
    with pytest.raises(AssertionError, match="one kv head"):
        mods.attn.nvfp4_sparse_attention(*_inputs(rows, 4), **quantized)
    quantized["output_scale"] = quantized["output_scale"][1:]
    with pytest.raises(AssertionError):
        mods.attn.nvfp4_sparse_attention(*_inputs(rows, 1), **quantized)


@pytest.fixture
def reuse(mods, monkeypatch):
    """aiter's module of the reuse kernel, a stand-in; the kernel is looked up once."""
    module = SimpleNamespace(
        M31_PREFILL_CALL={"impl": "v3", "tile_rows": 8, "v3": {"mxfp8": True}},
        pa_sparse_prefill_nvfp4=Mock(),
        pa_sparse_prefill_nvfp4_supported=Mock(return_value=True),
    )
    monkeypatch.setitem(sys.modules, mods.attn.REUSE_PREFILL_MODULE, module)
    mods.attn.reuse_prefill_module.cache_clear()
    yield module
    mods.attn.reuse_prefill_module.cache_clear()


def _prefill(mods, rows=256, kv_heads=1, scales=None, prefill=True):
    """One step, in a bucket three rows larger with an FP8 output."""
    output = {}
    if scales is not None:
        output["quantized_output"] = torch.zeros(rows + 3, kv_heads * 2, 8)
        output["output_scale"] = torch.zeros(rows + 3, kv_heads, dtype=scales)
    mods.attn.nvfp4_sparse_attention(
        *_inputs(rows, kv_heads), prefill=prefill, **output
    )


@pytest.mark.parametrize("scales", [None, torch.float8_e8m0fnu])  # BF16, MXFP8
@pytest.mark.parametrize("kv_heads", [1, 4])
def test_a_long_prefill_takes_the_reuse_kernel(mods, reuse, launches, scales, kv_heads):
    """With the arguments aiter names for MiniMax-M3.1, over the paged decode's views."""
    named = dict(reuse.M31_PREFILL_CALL)
    _prefill(mods, kv_heads=kv_heads, scales=scales)
    assert launches == []
    args, kw = reuse.pa_sparse_prefill_nvfp4.call_args
    assert args[1].shape == (256 * kv_heads, 2, 8)
    assert kw["kv_heads"] == kv_heads
    assert {name: kw[name] for name in named} == named == reuse.M31_PREFILL_CALL
    if scales:
        assert kw["quantized_pad_rows"] == 3 * kv_heads
        assert kw["quantized_output"].shape == (259 * kv_heads, 2, 8)
        assert kw["output_scale"].shape == (259 * kv_heads, 1)


@pytest.mark.parametrize(
    "step, served",
    [
        ({"rows": 255}, True),
        ({"prefill": False}, True),
        ({"scales": torch.float32}, True),  # the per-token FP8 output
        ({}, False),  # a shape aiter does not serve
    ],
)
def test_every_other_step_runs_the_paged_decode(
    mods, planner, reuse, launches, step, served
):
    reuse.pa_sparse_prefill_nvfp4_supported.return_value = served
    _prefill(mods, **step)
    assert len(launches) == 1 and not reuse.pa_sparse_prefill_nvfp4.called


def test_an_aiter_without_the_kernel_is_logged_once(
    mods, make_impl, planner, reuse, launches, monkeypatch, caplog
):
    name = mods.attn.REUSE_PREFILL_MODULE
    monkeypatch.setitem(sys.modules, name, None)  # the import fails
    with caplog.at_level("INFO", logger="atom"):
        make_impl()
        _prefill(mods)
        _prefill(mods)
    assert len(launches) == 2
    assert [r.levelname for r in caplog.records if name in r.message] == ["INFO"]


def test_a_broken_reuse_kernel_stops_the_start(mods, make_impl, reuse, monkeypatch):
    """Falling back would hide a broken aiter build behind a slower prefill."""
    for name in list(vars(reuse)):  # each name ATOM uses
        with monkeypatch.context() as patch, pytest.raises(AttributeError, match=name):
            patch.delattr(reuse, name)
            make_impl()
    error = ModuleNotFoundError("No module named 'flydsl.new'", name="flydsl.new")
    monkeypatch.setattr(mods.attn.importlib, "import_module", Mock(side_effect=error))
    with pytest.raises(ModuleNotFoundError, match="flydsl.new"):
        make_impl()
    make_impl(pool=False)  # no other cache asks for it
