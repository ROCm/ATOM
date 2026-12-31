# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's NVFP4 K/V pool from the switch to the kernels' calls: the layer it is
built on, the binding, the write, the attention and the P/D units. AITER, Triton and the
kernels are stand-ins; the kernels themselves are tested in tests/gpu."""

from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import atom_without_aiter, stubbed_flydsl

HEADS, KV_HEADS, D, TOPK, BLOCK = 32, 2, 128, 16, 128
SCALE = D**-0.5


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load, stubbed_flydsl():
        yield SimpleNamespace(
            mha=load("atom.model_ops.attention_mha"),
            topk=load("atom.model_ops.minimax_m3.index_topk"),
            attn=load("atom.model_ops.minimax_m3.sparse_attn_nvfp4"),
            store=load("atom.model_ops.minimax_m3.nvfp4_kernels.store"),
            pages=load("atom.model_ops.minimax_m3.nvfp4_pages"),
            builder=load("atom.model_ops.attentions.aiter_attention"),
            model=load("atom.models.minimax_m3.model"),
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

    def make(pool=True, layer_num=0):
        monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", str(int(pool)))
        return mods.mha.SparseMHAPagedAttentionImpl(
            HEADS,
            D,
            SCALE,
            KV_HEADS,
            kv_cache_dtype="fp8",
            index_cache_dtype="fp8",
            layer_num=layer_num,
            index_head_dim=D,
            topk=TOPK,
            local_blocks=1,
        )

    return make


def test_the_switch_puts_a_sparse_layer_on_the_pool(mods, make_impl):
    on, off = make_impl(), make_impl(pool=False)
    assert on.kv_layout is mods.pages.TOKEN_NVFP4
    assert on._select_page_kwargs == {"pages_per_block": 1, "block_page_stride": 1}
    assert off.kv_layout is None and off._select_page_kwargs == {}


def test_a_broken_reuse_kernel_stops_the_start(mods, make_impl, monkeypatch):
    """The layer resolves aiter's reuse prefill kernel when it is built."""
    real = mods.attn.importlib.import_module

    def import_module(name, *args):
        if name == mods.attn.REUSE_PREFILL_MODULE:
            raise ImportError("a broken build")
        return real(name, *args)

    mods.attn.reuse_prefill_module.cache_clear()
    monkeypatch.setattr(mods.attn.importlib, "import_module", import_module)
    make_impl(pool=False)  # no other cache asks for it
    with pytest.raises(ImportError, match="a broken build"):
        make_impl()


@pytest.fixture
def bind(mods, make_impl, monkeypatch):
    """Two sparse layers and their metadata builder, bound to a pool of its own making."""

    fp8 = torch.float8_e4m3fn
    monkeypatch.setattr(mods.builder, "kv_cache_torch_dtype", lambda _dtype: fp8)

    def run(blocks=16, tokens=600, dtype=torch.bfloat16):
        layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
        for n, layer in enumerate(layers):
            layer.base_attention, layer.use_mla = None, False
            layer.num_kv_heads, layer.head_dim, layer.layer_num = KV_HEADS, D, 5 + n
            layer.impl = make_impl(layer_num=5 + n)
            layer.k_scale = layer.v_scale = None
        cls = mods.builder.AiterAttentionMetadataBuilder
        builder = cls.__new__(cls)
        builder.model_runner = SimpleNamespace(
            config=SimpleNamespace(
                kv_cache_dtype="fp8",
                torch_dtype=dtype,
                max_model_len=4096,
                max_num_batched_tokens=tokens,
            )
        )
        builder.block_size, builder.block_ratio = BLOCK, 1
        builder._pool_rows = None
        builder._pooled_models = lambda: [layers]
        builder._index_cache_spec = lambda _entry_tokens: mods.builder._IndexCacheSpec(
            2, (BLOCK * D,), fp8, (-1, BLOCK, D)
        )
        builder.kv_pools = builder._declare_kv_pools()
        for pool in builder.kv_pools.values():
            pool.allocate(blocks, "cpu")
        bound = {
            f"layer_{m.layer_num}": builder.build_kv_cache_tensor(m) for m in layers
        }
        return SimpleNamespace(builder=builder, layers=layers, bound=bound)

    return run


def test_a_sparse_layer_is_bound_to_the_pools_planes_and_the_step_stage(bind):
    b = bind()
    (geometry,) = b.builder.kv_pools
    assert str(geometry) == f"h{KV_HEADS}d{D}nvfp4"
    first, second = b.layers
    tensors = b.bound["layer_5"]
    assert tensors.k_cache.shape == tensors.v_cache.shape == (16, KV_HEADS, BLOCK, 64)
    assert tensors.k_scale.shape == tensors.v_scale.shape == (16, KV_HEADS, BLOCK, 8)
    # 600 tokens a step are five pages, in the model's dtype, one buffer for all layers.
    assert first.impl.kv_stage.shape == (5, 2, BLOCK, KV_HEADS, D)
    assert first.impl.kv_stage.dtype == torch.bfloat16
    assert torch.equal(first.impl.kv_stage_slots, torch.arange(5 * BLOCK))
    assert second.impl.kv_stage is first.impl.kv_stage


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_stage_holds_any_step_in_the_models_dtype(bind, dtype):
    """max_num_batched_tokens bounds every step, and graph capture with it: 512 requests
    of 8 verify rows would be 32 pages, 1024 tokens are 8, all the pool has."""
    from atom.model_engine.mixed_budget import max_schedulable_decode_bs

    stage = bind(blocks=8, tokens=1024, dtype=dtype).layers[0].impl.kv_stage
    assert stage.dtype == dtype and len(stage) == 8
    assert max_schedulable_decode_bs(512, 1024, 8) * 8 <= len(stage) * BLOCK


@pytest.mark.parametrize(
    "blocks, tokens, stage", [(2, 600, 5), (7, 1024, 8), (1, 256, 2)]
)
def test_a_pool_smaller_than_a_step_is_refused_at_bind_time(
    bind, blocks, tokens, stage
):
    with pytest.raises(ValueError, match=f"{blocks} pages < {stage} staging pages"):
        bind(blocks=blocks, tokens=tokens)


def test_the_pool_owns_the_stage_and_releases_it(bind):
    b = bind()
    (pool,) = b.builder.kv_pools.values()
    old = b.layers[0].impl.kv_stage
    b.builder.release_kv_pools()
    assert pool.layout_state is None
    pool.allocate(16, "cpu")
    for layer in b.layers:
        b.builder.build_kv_cache_tensor(layer)
    first, second = (layer.impl.kv_stage for layer in b.layers)
    assert first is second is not old and first.shape == old.shape


def test_the_builder_publishes_the_pools_units_by_head(bind):
    pages = bind().builder.get_kv_transfer_tensors().pages
    units = {(p.unit_spec.field, p.unit_spec.layer): p for p in pages}
    assert set(units) == {
        (field, layer)
        for field in ("k", "v", "k_scale", "v_scale", "index")
        for layer in (5, 6)
    }
    for field, width in (("k", 64), ("v", 64), ("k_scale", 8), ("v_scale", 8)):
        assert units[field, 6].head_major_runs == (KV_HEADS, (BLOCK * width,))
    assert units["k", 6].unit_spec.dtype == "nvfp4"


def kv_rows(qkv):
    """The packed projection's K and V rows, ``[tokens, KV heads, D]`` each."""
    rows = qkv[:, HEADS * D : (HEADS + 2 * KV_HEADS) * D]
    return rows.unflatten(1, (2, KV_HEADS, D)).unbind(1)


def test_a_step_lands_in_the_pool_at_its_slots(mods, bind, monkeypatch):
    """`rope_cache`: the fused kernel writes a step into three of the five stage pages, at
    identity slots, and the store moves every row to its own slot, padding excepted."""
    b = bind()
    impl, tokens = b.layers[1].impl, 300
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    impl.q_norm = impl.k_norm = impl.index_q_norm = impl.index_k_norm = norm
    impl.rotary_emb = SimpleNamespace(rotary_dim=64)
    monkeypatch.setattr(mods.model, "_minimax_m3_cos_sin_cache", lambda *_args: None)
    seen = {}

    def write(*args, **kw):
        qkv, slots, k_stage, v_stage, index_cache = args[0], *args[12:16]
        seen.update(kw, block_size=args[16], index_slots=args[19], index=index_cache)
        k, v = kv_rows(qkv)
        k_stage[slots // BLOCK, slots % BLOCK] = k
        v_stage[slots // BLOCK, slots % BLOCK] = v
        seen["stage_pages"] = len(k_stage)

    def store(stage, slots, k, k_scale, v, v_scale):
        for token, slot in enumerate(slots.tolist()):
            for side, (data, scale) in enumerate(((k, k_scale), (v, v_scale))):
                if slot >= 0:
                    row = stage[token // BLOCK, side, token % BLOCK]
                    data[slot // BLOCK, :, slot % BLOCK] = row[:, :64].to(torch.uint8)
                    scale[slot // BLOCK, :, slot % BLOCK] = row[:, :8].to(torch.uint8)

    monkeypatch.setattr(mods.mha.aiter, "fused_qknorm_idxrqknorm", write)
    monkeypatch.setattr(mods.store, "kv_nvfp4_store", store)
    slots = torch.randperm(16 * BLOCK)[:tokens]
    slots[[0, 299]] = -1
    qkv = torch.randint(1, 200, (tokens, (HEADS + 3 * KV_HEADS + 1) * D)).bfloat16()
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(slot_mapping=slots), kv_cache_data=b.bound
    )
    *_, k, v, k_scale, v_scale = impl.rope_cache(None, None, None, qkv, None, ctx)

    assert seen["stage_pages"] == 3 and seen["block_size"] == BLOCK
    assert (seen["kv_cache_dtype"], seen["index_cache_dtype"]) == ("auto", "fp8")
    assert seen["k_scale"] is seen["v_scale"] is None and seen["asm_layout"] is False
    # The index keys go to the step's own slots, not through the stage.
    assert seen["index_slots"] is slots and seen["index"] is impl.index_cache
    want_k, want_v = kv_rows(qkv)
    kept = slots[1:299]
    for got, scales, want in ((k, k_scale, want_k), (v, v_scale, want_v)):
        rows = got[kept // BLOCK, :, kept % BLOCK]
        assert torch.equal(rows, want[1:299, :, :64].to(torch.uint8))
        assert torch.equal(scales[kept // BLOCK, :, kept % BLOCK], rows[..., :8])
        assert int(got.any(-1).all(1).sum()) == len(kept)
    # The other layer's rows stay as they were.
    assert not b.bound["layer_5"].k_cache.any()


@pytest.mark.parametrize("pool", [True, False])
def test_the_planners_row_bound_does_not_hold_for_the_pool(mods, monkeypatch, pool):
    """65,536 tokens x 4 KV heads outgrow one plan; the pool runs them in chunks."""
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", str(int(pool)))
    monkeypatch.setenv("ATOM_PA_FLYDSL", "1")
    for name, value in (
        ("pa_decode_gluon_supports_arch", False),
        ("_flydsl_arch_supported", True),
        ("local_num_kv_heads", 4),
        ("_flydsl_plan_max_batch", 81792),
    ):
        monkeypatch.setattr(mods.model, name, lambda *_args, value=value: value)
    config = SimpleNamespace(
        num_key_value_heads=4,
        sparse_attention_config={"sparse_attention_freq": [1]},
    )
    start = lambda: mods.model._validate_sparse_flydsl_config(
        SimpleNamespace(max_num_batched_tokens=65536), config
    )
    if pool:
        start()
    else:
        with pytest.raises(ValueError, match="lower --max-num-batched-tokens"):
            start()


@pytest.fixture
def step(mods, make_impl, monkeypatch):
    """Run one step's attention; returns its output and what was called."""

    def run(mode, rows, bucket, quantized=False):
        impl = make_impl()
        impl._index_q = torch.zeros(bucket, KV_HEADS, D)
        monkeypatch.setattr(impl, "_index_scorer", lambda _md: None, raising=False)
        ids = torch.zeros(KV_HEADS, rows, TOPK, dtype=torch.int32)
        table = torch.zeros(rows * KV_HEADS, TOPK, dtype=torch.int32)
        ctx = torch.ones(rows * KV_HEADS, dtype=torch.int32)
        seen = {}

        def select(*_args, **kwargs):
            seen["select"] = kwargs
            return ids, table, ctx

        def attend(*args):
            seen["attend"] = args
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
        ctx_md = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                sparse_attention_metadata=SimpleNamespace(
                    prefill=md, decode=md, max_seq_len=300, n_valid_column_per_row=None
                )
            )
        )
        q = torch.randn(bucket, HEADS, D, dtype=torch.bfloat16)
        caches = [torch.empty(0) for _ in range(4)]  # k, v, k_scale, v_scale
        out = None
        if quantized:
            out = (torch.zeros(bucket, HEADS * D), torch.zeros(bucket, 1))
        got = getattr(impl, f"_sparse_{mode}")(
            q, None, q, *caches, ctx_md, *(out or ())
        )
        return SimpleNamespace(
            q=q, got=got, caches=caches, table=table, ctx=ctx, md=md, out=out, **seen
        )

    return run


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_the_attention_reads_the_table_the_selector_emits(step, mode):
    r = step(mode, rows=6, bucket=6)
    assert r.select["emit_sparse_block_table"] is True
    assert r.select["pages_per_block"] == r.select["block_page_stride"] == 1
    q, k, k_scale, v, v_scale, table, ctx, scale, step_owner, cache_owner = r.attend[
        :10
    ]
    assert torch.equal(q, r.q) and scale == SCALE
    want_k, want_v, want_ks, want_vs = r.caches
    assert (k is want_k, v is want_v) == (True, True)
    assert (k_scale is want_ks, v_scale is want_vs) == (True, True)
    assert table is r.table and ctx is r.ctx
    # the tail block is forced: one plan refresh a step
    assert step_owner is r.md and cache_owner is (r.md if mode == "prefill" else None)
    assert r.attend[12] is (mode == "prefill")
    assert torch.equal(r.got, r.q + 1)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_rows_past_the_step_are_zero(step, mode):
    r = step(mode, rows=6, bucket=8)
    assert r.attend[0].shape[0] == 6 and r.got.shape == r.q.shape
    assert torch.equal(r.got[:6], r.q[:6] + 1) and not r.got[6:].any()


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_an_fp8_output_takes_the_whole_bucket(step, mode):
    r = step(mode, rows=6, bucket=8, quantized=True)
    assert r.attend[10] is r.out[0] and r.attend[11] is r.out[1]
    assert r.got.data_ptr() == r.out[0].data_ptr()
