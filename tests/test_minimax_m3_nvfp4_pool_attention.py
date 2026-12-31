# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's NVFP4 K/V pool from the switch to the kernels' calls: the layer it is
built on, the binding, the write, the attention, its plans and the P/D units. The same for
the NVFP4 index beside it. AITER, Triton and the kernels are stand-ins; the kernels
themselves are tested in tests/gpu."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers
from atom.rollout.memory_manager import _POOL_VIEW_ATTRS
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

    def make(pool=True, layer_num=0, index="fp8"):
        monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", str(int(pool)))
        return mods.mha.SparseMHAPagedAttentionImpl(
            HEADS,
            D,
            D**-0.5,
            KV_HEADS,
            kv_cache_dtype="fp8",
            index_cache_dtype=index,
            layer_num=layer_num,
            index_head_dim=D,
            topk=TOPK,
            local_blocks=1,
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


@pytest.fixture
def bind(mods, make_impl, monkeypatch):
    """Two sparse layers and their metadata builder, bound to a pool of its own making."""

    fp8 = torch.float8_e4m3fn
    monkeypatch.setattr(mods.builder, "kv_cache_torch_dtype", lambda _dtype: fp8)

    def run(blocks=16, index="fp8"):
        layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
        for n, layer in enumerate(layers):
            layer.base_attention, layer.use_mla = None, False
            layer.num_kv_heads, layer.head_dim, layer.layer_num = KV_HEADS, D, 5 + n
            layer.impl = make_impl(layer_num=5 + n, index=index)
            layer.k_scale = layer.v_scale = None
        cls = mods.builder.AiterAttentionMetadataBuilder
        builder = cls.__new__(cls)
        config = SimpleNamespace(
            kv_cache_dtype="fp8",
            index_cache_dtype=index,
            torch_dtype=torch.float16,
            max_model_len=4096,
            max_num_batched_tokens=600,
            hf_config=SimpleNamespace(sparse_attention_config={"sparse_index_dim": D}),
        )
        builder.model_runner = SimpleNamespace(config=config)
        builder.block_size, builder.block_ratio = BLOCK, 1
        builder._pool_rows = None
        builder._has_sparse_attention = True
        builder._pooled_models = lambda: [layers]
        builder.kv_pools = builder._declare_kv_pools()
        (pool,) = builder.kv_pools.values()
        pool.allocate(blocks, "cpu")
        bound = {
            f"layer_{m.layer_num}": builder.build_kv_cache_tensor(m) for m in layers
        }
        return SimpleNamespace(builder=builder, pool=pool, layers=layers, bound=bound)

    return run


@pytest.mark.parametrize("index, key_bytes", [("fp8", D), ("nvfp4", 72)])
def test_the_layers_share_one_stage_of_the_pool_that_a_release_drops(
    bind, index, key_bytes
):
    """600 tokens a step are five pages in the model's dtype, all this pool has. The keys
    of an NVFP4 index have a stage of their own."""
    b = bind(blocks=5, index=index)
    # Two layers, K and V of 64 B of payload and 8 B of scales a token and head.
    kv_bytes = 2 * 2 * KV_HEADS * BLOCK * 72
    assert b.pool.entry_bytes == kv_bytes + 2 * BLOCK * key_bytes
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
    assert second.kv_stage is stage and second.index_stage is first.index_stage
    if index == "nvfp4":
        assert first.index_cache.shape == (5, BLOCK * 72)
        assert first.index_stage.shape == (5, BLOCK, D)
        assert first.index_stage.dtype == torch.float16
    else:
        assert first.index_stage is None
    # A rollout sleep takes back every view of the pool and its stages.
    tensors = {**vars(b.layers[0]), **vars(first)}.items()
    tensors = {name for name, value in tensors if isinstance(value, torch.Tensor)}
    assert "index_cache" in tensors and tensors <= set(_POOL_VIEW_ATTRS)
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


@pytest.mark.parametrize("index", ["fp8", "nvfp4"])
def test_a_step_goes_through_the_stage_to_its_slots(mods, bind, monkeypatch, index):
    """`rope_cache`: the fused kernel writes the step into three of the five stage pages
    at identity slots, the store takes it to the step's own."""
    b = bind(index=index)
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
    monkeypatch.setattr(mods.store, "_nvfp4_store", lambda *args: seen.update(key=args))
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
    assert seen["write"][18].dtype == torch.bfloat16  # the index query
    if index == "nvfp4":  # the index keys too, as rows of one head
        assert seen["write"][19] is stage_slots and len(index_cache) == 3
        assert index_cache.data_ptr() == impl.index_stage.data_ptr()
        rows, strides, heads, width, at, codes, scales = seen["key"]
        assert rows is impl.index_stage and at is slots
        assert (strides, heads, width) == ((BLOCK * D, D, 0), 1, D)
        assert codes.data_ptr() == impl.index_cache.data_ptr()
        assert (codes.shape[1:], scales.shape[1:]) == ((1, BLOCK, 64), (1, BLOCK, 8))
    else:  # they go to the step's own slots, not through the stage
        assert seen["write"][19] is slots and index_cache is impl.index_cache
        assert "key" not in seen
    dtypes = seen["kv_cache_dtype"], seen["index_cache_dtype"]
    assert dtypes == ("auto", "fp8" if index == "fp8" else "auto")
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


@pytest.mark.parametrize("index", ["fp8", "nvfp4"])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_the_attention_of_a_padded_step(
    mods, make_impl, monkeypatch, mode, quantized, index
):
    """Six rows in a bucket of eight: the attention reads the table the selector emits,
    and an FP8 output takes the whole bucket, a BF16 one zeros past the step."""
    rows, bucket = 6, 8
    impl = make_impl(index=index)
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

    assert seen.get("pool_index", False) is (index == "nvfp4")
    assert seen["emit_sparse_block_table"] is True
    assert seen["pages_per_block"] == seen["block_page_stride"] == 1
    # The tail block is forced: the step owns the plan.
    cache_owner = md if mode == "prefill" else None
    want = (k, k_scale, v, v_scale, table, lengths, impl.scale, md, cache_owner)
    want += out or (None, None)
    assert torch.equal(seen["args"][0], q[:rows])
    assert all(a is b for a, b in zip(seen["args"][1:], want, strict=True))
    if quantized:
        assert got.data_ptr() == out[0].data_ptr()
    else:
        assert torch.equal(got[:rows], q[:rows] + 1) and not got[rows:].any()
        assert got.shape == q.shape


def test_what_aiters_scorers_of_an_nvfp4_index_are_handed(mods, monkeypatch):
    """aiter scores a prefill, whose blocks are then selected as from every index, and
    scores and selects a decode step. Neither keeps state between steps."""
    topk, seen, plane = mods.topk, {}, torch.zeros(1)

    def note(name):
        return lambda *args, **kw: seen.update({name: args, f"{name}_kw": kw})

    ops = note("prefill"), note("decode"), lambda *of: seen.update(plane=of) or plane
    for name, stand_in in (
        ("_pool_index_ops", lambda: ops),
        ("_launch_select", note("select")),
        ("_prefill_score_config", lambda *_args: SimpleNamespace(chunk_blocks=4)),
        ("_prefill_topk_block_size_k", lambda _blocks: 8),
        ("_compute_units", lambda _index: 256),
        ("get_gfx_runtime", lambda: "gfx1250"),
    ):
        monkeypatch.setattr(topk, name, stand_in)
    monkeypatch.setattr(topk.triton, "cdiv", lambda a, b: -(-a // b))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    q = torch.zeros(16, KV_HEADS, D)
    pages = torch.zeros(9, BLOCK * 72, dtype=torch.uint8)
    table, lens = torch.zeros(2, 5), torch.ones(2)
    starts, cached = torch.zeros(3), torch.zeros(2)
    pins = (TOPK, 0, 1, KV_HEADS, 0.5, True)
    layout = {"block_page_stride": 1, "pages_per_block": 1, "pool_index": True}

    def views(query, codes, scales):
        assert query is q and codes.data_ptr() == pages.data_ptr()
        assert (codes.shape, scales.shape) == ((9, BLOCK, 64), (9, BLOCK, 8))

    ids, *_ = topk.minimax_m3_index_topk(
        q, pages, table, starts, lens, cached, 10, 600, *pins, **layout
    )
    views(*seen["prefill"][:3])
    score, *rest = seen["prefill"][3:]
    assert score.shape == (KV_HEADS, 16, 5) and score.dtype == torch.float32
    assert all(a is b for a, b in zip(rest[:4], (table, starts, lens, cached)))
    assert rest[4:] == [0.5, 10, 4]
    select = seen.pop("select")
    assert select[0] is score and select[1] is ids

    ids, *emitted = topk.minimax_m3_index_topk_decode(
        q, pages, table, lens, 600, *pins, 8, **layout
    )
    views(*seen["decode"][:3])
    score, *rest = seen["decode"][3:]
    assert score is plane and seen["plane"] == (KV_HEADS, 16, 5, q.device)
    assert rest[0] is table and rest[1] is lens and rest[4] is ids
    assert (rest[2:4], rest[5:]) == ([0.5, 8], [0, 1])
    emit = seen["decode_kw"]
    assert emit.pop("sparse_bt") is emitted[0] and emit.pop("sparse_ctx") is emitted[1]
    assert emit == {"pages_per_block": 1, "block_page_stride": 1}
    assert "select" not in seen

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    config, sizes = SimpleNamespace(index_cache_dtype="nvfp4"), (16, 8, KV_HEADS)
    sizes = dict(zip(("max_bs", "max_qlen", "num_idx_heads"), sizes))
    assert allocate_index_scorers(config, "cpu", **sizes) == {}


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


def test_the_last_chunk_writes_the_fp8_outputs_padding(
    mods, monkeypatch, planner, launches
):
    """A per-token FP8 output (one KV head) splits with its rows."""
    monkeypatch.setattr(mods.base, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(mods.base, "_flydsl_plan_max_batch", lambda: 4)
    rows, pad = 7, 3
    quant = torch.zeros(rows + pad, 2, 8, dtype=torch.uint8)
    scale = torch.arange(rows + pad, dtype=torch.float32).view(-1, 1)
    mods.attn.nvfp4_sparse_attention(
        *_inputs(rows, 1), quantized_output=quant, output_scale=scale
    )
    first, last = (kw for _, kw in launches)
    assert (first["quantized_pad_rows"], last["quantized_pad_rows"]) == (0, pad)
    assert first["quantized_output"].data_ptr() == quant.data_ptr()
    assert last["quantized_output"].data_ptr() == quant[4:].data_ptr()
    assert torch.equal(first["output_scale"], scale[:4])
    assert torch.equal(last["output_scale"], scale[4:])
    assert last["store_output"] is False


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
