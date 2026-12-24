# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""NVFP4 MLA (`--kv-cache-dtype nvfp4` on DeepSeek MLA) on the CPU: the BF16
tail, the paged pool's FP4 planes, the tail rows that follow a request, the
dtype selection, and the MLA metadata builder's NVFP4 format (refusals,
sizing, binding, sleep release, the release of a finished request)."""

import gc
import sys
import weakref
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

# Without AITER (the CPU job) the builder's AITER imports are stand-ins; these
# tests reach none of its kernels.
with atom_without_aiter() as _load:
    aiter_mla = _load("atom.model_ops.attentions.aiter_mla")
    nvfp4_mla = _load("atom.model_ops.attentions.nvfp4_mla")
    nvfp4_hp_ring = _load("atom.model_ops.attentions.nvfp4_hp_ring")
    mla_kv_pool = _load("atom.model_ops.attentions.mla_kv_pool")
    engine_core = _load("atom.model_engine.engine_core")
    model_runner = _load("atom.model_engine.model_runner")
    state_runtime = _load("atom.model_engine.state_runtime")
    atom_config = _load("atom.config")

MLA_ROWS = aiter_mla.MLA_ROWS
AiterMLAMetadataBuilder = aiter_mla.AiterMLAMetadataBuilder
HP_BLOCK_SIZE = nvfp4_hp_ring.HP_BLOCK_SIZE
Nvfp4HpRing = nvfp4_hp_ring.Nvfp4HpRing
NVFP4_AUX_BYTES = nvfp4_mla.NVFP4_AUX_BYTES
NVFP4_NOPE_BYTES = nvfp4_mla.NVFP4_NOPE_BYTES
MlaKvPool = mla_kv_pool.MlaKvPool
Nvfp4MlaCache = nvfp4_mla.Nvfp4MlaCache
Nvfp4MlaFormat = nvfp4_mla.Nvfp4MlaFormat

DIM = 576


# The BF16 tail: one 16-token tile per request per layer.

HEAD = 576


def _ring():
    return Nvfp4HpRing(num_reqs=2, layers=3, head_dim=HEAD)


def test_bytes_follow_the_ring_not_the_page():
    ring = _ring()
    assert ring.ring_size == HP_BLOCK_SIZE
    assert ring.nbytes() == 2 * 3 * HP_BLOCK_SIZE * HEAD * 2


# Under NVFP4 the paged MLA pool holds the FP4 planes and no FP8 rows.

LAYERS = 3


def _pool(nvfp4, block_size=64):
    return MlaKvPool(
        layers=LAYERS,
        block_size=block_size,
        entry_dim=DIM,
        kv_dtype=torch.float8_e4m3fn,
        cache_fields=(
            Nvfp4MlaFormat.cache_fields(LAYERS, block_size) if nvfp4 else None
        ),
    )


def test_nvfp4_block_costs_fp4_planes_only():
    fp8, fp4 = _pool(False), _pool(True)
    assert fp8.entry_bytes == LAYERS * 64 * DIM
    assert fp4.entry_bytes == LAYERS * (NVFP4_NOPE_BYTES + NVFP4_AUX_BYTES)
    # 384 B per token per layer against FP8's 576.
    assert fp4.entry_bytes * 3 == fp8.entry_bytes * 2


def test_nvfp4_planes_bind_as_contiguous_aligned_layers():
    pool = _pool(True)
    blocks = 5
    pool.allocate(blocks, "cpu")
    nope, aux = pool.field("kv_nope"), pool.field("kv_aux")
    assert tuple(nope.shape) == (LAYERS, blocks, NVFP4_NOPE_BYTES)
    assert tuple(aux.shape) == (LAYERS, blocks, NVFP4_AUX_BYTES)
    base = nope.untyped_storage().data_ptr()
    for layer in range(LAYERS):
        for plane in (nope[layer], aux[layer]):
            assert plane.is_contiguous()
            assert (plane.data_ptr() - base) % 256 == 0
    # The two planes and every layer are disjoint.
    nope[1].fill_(7)
    assert nope[0].sum() == 0 and nope[2].sum() == 0 and aux.sum() == 0
    assert pool.layer("kv_nope", 1).data_ptr() == nope[1].data_ptr()
    with pytest.raises(KeyError):
        pool.layer("kv", 0)

    cache = Nvfp4MlaCache(
        LAYERS, blocks, 2, DIM, device="cpu", kv_nope=nope, kv_aux=aux
    )
    assert cache.kv_nope[1].data_ptr() == nope[1].data_ptr()


def test_nvfp4_pool_needs_page64_blocks():
    with pytest.raises(ValueError, match="64 tokens"):
        _pool(True, block_size=16)


# The BF16 tail follows the request, not its batch row.


def _cache(max_reqs=4, pages=8):
    return Nvfp4MlaCache(1, pages, max_reqs, DIM, device="cpu")


def test_reordered_rows_keep_their_own_tail_row():
    cache = _cache()
    a, b = cache.bind_rows([11, 22])
    # Request 22 is now batch row 0 and request 11 is row 1.
    assert cache.bind_rows([22, 11]).tolist() == [b, a]


def test_released_row_goes_to_the_next_request_only():
    """A new request's first write is at position 0, which discards whatever
    the row's previous owner left in it."""
    cache = _cache()
    a, b = cache.bind_rows([11, 22])
    cache.release([11, 99])  # an unknown id is ignored
    assert cache.bind_rows([22, 33]).tolist() == [b, a]


def test_prefill_plan_writes_every_tile_once_and_keeps_the_short_tails():
    lengths = [21, 16, 5]
    tables = [[3, 4], [1], [6]]
    cache = _cache(max_reqs=4)
    rows = cache.bind_rows([1, 2, 3])
    plan = cache.plan_prefill(rows, [0, 0, 0], lengths, tables)
    # One update per tile, (page, tile) -> (valid, its tokens in the step).
    expect = {
        (3, 0): (16, list(range(16))),
        (3, 1): (5, list(range(16, 21))),
        (1, 0): (16, list(range(21, 37))),
        (6, 0): (5, list(range(37, 42))),
    }
    got = {
        (int(page), int(tile)): (int(v), plan["gather"][16 * i : 16 * i + v].tolist())
        for i, (page, tile, v) in enumerate(
            zip(plan["pages"], plan["tile_ids"], plan["valid"])
        )
    }
    assert got == expect
    # Rows past a tile's valid repeat its last token, which the writer ignores.
    assert plan["gather"][16 + 5 : 32].tolist() == [20] * 11
    # The short last tiles' BF16 goes to their requests' tail rows.
    assert plan["ring_rows"].tolist() == [rows[0]] * 5 + [rows[2]] * 5
    assert plan["ring_slots"].tolist() == [0, 1, 2, 3, 4] * 2
    assert plan["ring_tokens"].tolist() == list(range(16, 21)) + list(range(37, 42))


def test_prefill_plan_refuses_a_mid_tile_start():
    cache = _cache()
    with pytest.raises(ValueError, match="tile start"):
        cache.plan_prefill([0], [8], [4], [[0]])


def test_padding_rows_bind_to_the_scratch_row():
    cache = _cache(max_reqs=4)
    assert cache.pad_row == 4
    assert cache.bind_rows([11], pad_to=3).tolist() == [0, 4, 4]
    assert cache.bind_rows([], pad_to=2).tolist() == [4, 4]
    with pytest.raises(ValueError, match="pad_to"):
        cache.bind_rows([11, 22], pad_to=1)


def test_ring_full_raises():
    cache = _cache(max_reqs=1)
    cache.bind_rows([1])
    with pytest.raises(RuntimeError, match="ring is full"):
        cache.bind_rows([1, 2])
    cache.release([1])
    assert cache.bind_rows([2]).tolist() == [0]


# The dtype selection and the MLA metadata builder under NVFP4.

_DEEPSEEK_V3 = {"model_type": "deepseek_v3", "kv_lora_rank": 512}


@pytest.mark.parametrize(
    "hf_config,pages",
    [
        ({**_DEEPSEEK_V3, "architectures": ["DeepseekV3ForCausalLM"]}, True),
        ({**_DEEPSEEK_V3, "index_topk": 2048}, False),  # V3.2's sparse indexer
        ({**_DEEPSEEK_V3, "architectures": ["DeepseekV4ForCausalLM"]}, False),
        ({"model_type": "kimi_linear", "kv_lora_rank": 512}, False),
    ],
)
def test_kv_cache_dtype_nvfp4_selects_the_mla_pages_on_deepseek_mla(hf_config, pages):
    """On DeepSeek-V3/R1 MLA, nvfp4 is the NVFP4 page format and the rest of
    what the KV dtype sets stays FP8's; anywhere else it stays nvfp4, which
    only MiniMax-M3 takes."""
    config = SimpleNamespace(
        kv_cache_dtype="nvfp4",
        mla_kv_format=None,
        plugin_config=None,
        hf_config=SimpleNamespace(**hf_config),
    )
    atom_config.Config._check_kv_cache_dtype(config)
    if pages:
        assert (config.mla_kv_format, config.kv_cache_dtype) == ("nvfp4", "fp8")
    else:
        assert (config.mla_kv_format, config.kv_cache_dtype) == (None, "nvfp4")
        with pytest.raises(ValueError, match="nvfp4"):
            atom_config._check_fp4_kv("nvfp4", is_m3=False, is_v41=False)


def test_kv_cache_dtype_nvfp4_on_deepseek_mla_is_refused_under_a_bridge():
    """The bridges build their own MLA attention and never read
    `mla_kv_format`: nvfp4 is refused there rather than run as FP8."""
    config = SimpleNamespace(
        kv_cache_dtype="nvfp4",
        mla_kv_format=None,
        plugin_config=SimpleNamespace(),
        hf_config=SimpleNamespace(
            **_DEEPSEEK_V3, architectures=["DeepseekV3ForCausalLM"]
        ),
    )
    with pytest.raises(ValueError, match="native ATOM only"):
        atom_config.Config._check_kv_cache_dtype(config)
    assert (config.mla_kv_format, config.kv_cache_dtype) == (None, "nvfp4")


class _Layer:
    """An attention wrapper as the bind walk sees it: hashable, with an impl."""

    def __init__(self):
        self.impl = SimpleNamespace(
            kv_format=None, scale=1.0, _decode_q_writer=object()
        )


def _builder(**config):
    settings = {
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "speculative_config": None,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "pipeline_parallel_size": 1,
        "enable_rapidserve": False,
        "kv_transfer_config": {},
        "mla_kv_format": "nvfp4",
        "hf_config": SimpleNamespace(
            kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128
        ),
    }
    settings.update(config)
    builder = AiterMLAMetadataBuilder.__new__(AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        block_size=64,
        has_mla_indexer=False,
        device="cpu",
        config=SimpleNamespace(**settings),
    )
    builder.num_attention_heads = 128
    builder.max_bs = 3
    builder.block_table_cols = 5
    builder.kv_pool = None
    builder.kv_format = None
    return builder


@pytest.mark.parametrize(
    "config,env,refused",
    [
        ({"pipeline_parallel_size": 2}, {}, "pipeline parallelism"),
        ({"enable_rapidserve": True}, {}, "RapidServe"),
        ({"kv_transfer_config": {"kv_connector": "mooncake"}}, {}, "KV transfer"),
        ({"enable_chunked_prefill": True}, {}, "chunked prefill"),
        ({}, {"ATOM_MLA_ABSORB_BF16": "0"}, "ATOM_MLA_ABSORB_BF16"),
        ({}, {"ATOM_USE_TRITON_MXFP4_BMM": "1"}, "ATOM_USE_TRITON_MXFP4_BMM"),
    ],
)
def test_startup_refuses(config, env, refused, monkeypatch):
    monkeypatch.setenv("ATOM_MLA_ABSORB_BF16", "1")
    monkeypatch.delenv("ATOM_USE_TRITON_MXFP4_BMM", raising=False)
    Nvfp4MlaFormat.check(_builder())
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=refused):
        Nvfp4MlaFormat.check(_builder(**config))


def test_tail_and_csr_are_sized_by_requests_before_the_pool():
    kv_format = Nvfp4MlaFormat(3, 2, 576, 5, "cpu")
    ring = kv_format.ring
    # One row per request plus the padding row, every layer, the 576 latent.
    assert (ring.num_reqs, ring.layers, ring.head_dim) == (4, 2, 576)
    assert [t.numel() for t in kv_format.csr] == [4, 3 * 5, 3]
    cache = kv_format.build_cache(2, 8, 576, None, None, "cpu")
    assert cache.ring is ring


def test_bind_points_a_layer_at_its_rows_and_drops_its_q_out_writer():
    kv_format = Nvfp4MlaFormat(3, 2, 576, 5, "cpu")
    kv_format.build_cache(2, 8, 576, None, None, "cpu")
    kv_format.cache.params = lambda scale: None
    layer = _Layer()
    kv_format.bind(layer.impl, 1)
    assert (layer.impl.kv_format.cache, layer.impl.kv_format.layer) == (
        kv_format.cache,
        1,
    )
    assert layer.impl._decode_q_writer is None


def test_release_drops_every_reference_to_the_fp4_planes():
    builder = _builder()
    builder.kv_format = Nvfp4MlaFormat(3, 2, 576, 5, "cpu")
    cache = builder.kv_format.build_cache(2, 4, 576, None, None, "cpu")
    cache.params = lambda scale: None
    layers = [_Layer(), _Layer()]
    builder._pool_rows = {MLA_ROWS: {layer: row for row, layer in enumerate(layers)}}
    for row, layer in enumerate(layers):
        builder.kv_format.bind(layer.impl, row)
    alive = weakref.ref(cache)
    del cache
    builder.release_kv_pools()
    gc.collect()
    assert builder.kv_format.cache is None
    assert all(layer.impl.kv_format is None for layer in layers)
    assert alive() is None


@pytest.mark.parametrize("nvfp4", [True, False])
def test_a_finished_request_frees_its_tail_row_through_the_runner(nvfp4):
    """The builder's per-request state reaches EngineCore through the sizing
    handshake (`get_num_blocks`'s block_info); then a finished request's
    release reaches the builder, which gives its tail row back. Without the
    NVFP4 format the builder keeps nothing and the engine sends nothing."""
    builder = _builder()
    kv_format = Nvfp4MlaFormat(3, 1, 576, 5, "cpu")
    cache = kv_format.build_cache(1, 4, 576, None, None, "cpu")
    builder.kv_format = kv_format if nvfp4 else None
    first, second = cache.bind_rows([7, 8])
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    runner.attn_metadata_builder = builder
    calls = []

    def call_func(name, *args):
        calls.append(name)
        return getattr(runner, name)(*args)

    core = engine_core.EngineCore.__new__(engine_core.EngineCore)
    block_info = {
        "state_runtime": state_runtime.StateRuntime().to_wire(),
        "keeps_request_state": builder.keeps_request_state(),
    }
    core._take_block_info(SimpleNamespace(), block_info)
    core.runner_mgr = SimpleNamespace(call_func=call_func)
    core._release_request_resources([SimpleNamespace(id=7, cache_seed=-1)])
    assert calls == (["release_requests"] if nvfp4 else [])
    # A new request takes request 7's row only if it came back; 8 keeps its own.
    rows = cache.bind_rows([9, 8]).tolist()
    assert rows == ([first, second] if nvfp4 else [2, second])


def test_the_runner_hands_each_kind_of_finished_request_to_its_owner():
    runner = model_runner.ModelRunner.__new__(model_runner.ModelRunner)
    seen = []
    runner.release_constraints = lambda ids: seen.append(("constraints", ids))
    runner.release_multimodal_requests = lambda ids: seen.append(("vision", ids))
    runner.attn_metadata_builder = SimpleNamespace(
        release_requests=lambda ids: seen.append(("attention", ids))
    )
    runner.release_requests([1], [2], [3])
    assert seen == [("constraints", [1]), ("vision", [2]), ("attention", [3])]
    seen.clear()
    runner.release_requests([], [], [4])
    assert seen == [("attention", [4])]


# The wiring into the shared MLA classes: each call into the layer's or the
# builder's kv_format.


class _Reached(Exception):
    """A kv_format call was reached; what follows it is the FP8 path's."""


@pytest.mark.parametrize("prefill", [False, True])
def test_forward_impl_writes_and_decodes_through_the_layer_kv_format(
    projection, prefill
):
    """With a kv_format bound, forward_impl hands the prefill write and the
    decode to it and never writes the FP8 cache."""
    layer, namespace, _ = projection
    tokens, calls = 4, []

    class Recording:
        def publish_prefill(self, attn, k_nope, k_rope, positions, attn_metadata):
            calls.append("publish_prefill")

        def decode(self, attn, q, q_scale, k_nope, k_rope, positions, md, group):
            calls.append("decode")
            return "decoded"

    layer.kv_format = Recording()
    layer._write_kv = lambda *args: calls.append("_write_kv")
    layer._prefill_q = lambda q, *args: q
    layer._forward_prefill_mha = lambda *args: "prefilled"
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(tokens),
        dtype_q=torch.bfloat16,
        run_sparse=False,
        has_cached=False,
        dcp_sparse_prefill_kv=None,
    )
    context = SimpleNamespace(is_prefill=prefill, is_dummy_run=False)
    cache = SimpleNamespace(k_cache=torch.empty(tokens, 1, 10))
    namespace["get_forward_context"] = lambda: SimpleNamespace(
        attn_metadata=metadata, context=context, kv_cache_data={"layer_0": cache}
    )
    out = layer.forward_impl(
        torch.zeros(tokens, 18, dtype=torch.bfloat16),
        torch.zeros(tokens, 8),
        torch.zeros(tokens, 1, 2),
    )
    assert out == ("prefilled" if prefill else "decoded")
    assert calls == (["publish_prefill"] if prefill else ["decode"])


def test_build_kv_cache_tensor_binds_the_layer_to_the_format():
    builder = _builder()
    builder.kv_pool = MlaKvPool(
        layers=2,
        block_size=64,
        entry_dim=DIM,
        kv_dtype=torch.float8_e4m3fn,
        cache_fields=Nvfp4MlaFormat.cache_fields(2, 64),
    )
    builder.kv_pool.allocate(3, "cpu")
    layer = _Layer()
    layer.layer_num, layer.indexer = 0, None
    builder._pool_rows = {MLA_ROWS: {layer: 1}}
    builder._module_kinds = lambda module: (MLA_ROWS,)
    bound = []
    builder.kv_format = SimpleNamespace(
        bind=lambda impl, row: bound.append((impl, row))
    )
    builder.model_runner.config.max_model_len = 128
    builder.build_kv_cache_tensor(layer)
    assert bound == [(layer.impl, 1)]
    # The layer's k_cache is its C plane; no FP8 rows exist.
    assert layer.kv_cache.data_ptr() == builder.kv_pool.layer("kv_nope", 1).data_ptr()


def _parent_method(name):
    return next(cls for cls in AiterMLAMetadataBuilder.__mro__[1:] if name in vars(cls))


def test_stage_prefill_plans_the_step_through_the_format(monkeypatch):
    builder = _builder()
    metadata = SimpleNamespace()
    monkeypatch.setattr(
        _parent_method("stage_prefill"),
        "stage_prefill",
        lambda self, *args: (metadata, "positions"),
    )
    builder._check_metadata_writable = lambda *groups: None
    builder._attach_selection = lambda attn_metadata: None
    builder.prefill_batch = lambda batch, tokens: SimpleNamespace(
        scheduled_bs=2, cached_lens=[0, 0], seqlens_q=[3, 5], block_tables=[[1], [2]]
    )
    seen = []
    builder.kv_format = SimpleNamespace(stage_prefill=lambda *args: seen.append(args))
    batch = SimpleNamespace(is_dummy_run=False, req_ids=[7, 8, 9])
    assert builder.stage_prefill(batch, 3, 8, None) == (metadata, "positions")
    assert seen == [(metadata, [7, 8], [0, 0], [3, 5], [[1], [2]])]


def test_finish_decode_builds_the_step_csr_through_the_format(monkeypatch):
    builder = _builder()
    monkeypatch.setattr(
        _parent_method("finish_decode"), "finish_decode", lambda self, *args: None
    )
    monkeypatch.setattr(aiter_mla, "kv_indices_generate_triton", lambda *args: None)
    builder._attach_selection = lambda attn_metadata: None
    builder.block_ratio = 1

    def finish(attn_metadata, running_bs):
        raise _Reached(running_bs)

    builder.kv_format = SimpleNamespace(finish_decode=finish)
    metadata = SimpleNamespace(
        block_tables=None,
        kv_indices=None,
        kv_indptr=None,
        max_seqlen_k=1,
        kv_format_step=nvfp4_mla.Nvfp4Step(),
    )
    batch = SimpleNamespace(total_seqs_num_decode=2, total_tokens_num_decode=2)
    with pytest.raises(_Reached) as reached:
        builder.finish_decode(batch, metadata, 4, 4, 1)
    assert reached.value.args == (4,)


def test_a_neox_rope_decode_hands_the_rotated_copies_to_the_prep(monkeypatch):
    """Off the fused-RoPE path the model's RoPE runs on copies, and the decode
    prep gets what it returns: a backend may build new tensors rather than
    rotate its inputs in place."""
    rows, seen = 2, {}

    class Rope:
        is_neox_style = True
        cos_cache = sin_cache = None

        def __call__(self, positions, q, k):
            return q + 1, k + 2

    def prep_decode(layer, q_planes, q_pe, tail, k_nope, k_pe, positions, slots, *rope):
        seen.update(q_pe=q_pe, k_pe=k_pe, rope=rope)
        raise _Reached

    monkeypatch.setattr(nvfp4_mla, "kup_quantize_q_nope", lambda q_nope, w_k: None)
    layer = nvfp4_mla.Nvfp4MlaLayer(SimpleNamespace(prep_decode=prep_decode), 0)
    attn = SimpleNamespace(
        num_heads=128,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        rotary_emb=Rope(),
        _q_scale=None,
    )
    metadata = SimpleNamespace(
        max_seqlen_q=1,
        slot_mapping=torch.zeros(rows, dtype=torch.long),
        kv_format_step=nvfp4_mla.Nvfp4Step(
            tail_rows=torch.zeros(rows, dtype=torch.int32), csr=(None, None, None)
        ),
    )
    bf16 = {"dtype": torch.bfloat16}
    q_rope = torch.zeros(rows, 128, 64, **bf16)
    k_rope = torch.zeros(rows, 1, 64, **bf16)
    with pytest.raises(_Reached):
        layer.decode_query(
            attn,
            torch.zeros(rows, 128, 128, **bf16),
            q_rope,
            torch.zeros(rows, 1, 512, **bf16),
            k_rope,
            torch.arange(rows),
            metadata,
            None,
        )
    assert torch.equal(seen["q_pe"], q_rope + 1)
    assert torch.equal(seen["k_pe"], torch.full((rows, 64), 2, **bf16))
    # Already rotated: no cos/sin, so the prep does not rotate again.
    assert seen["rope"] == ()
    assert not q_rope.any() and not k_rope.any()


def test_the_warmup_of_an_unindexed_cuda_device_is_that_of_the_current_gpu(
    monkeypatch,
):
    def missing(name):
        raise _Reached(name)

    ops = ModuleType("aiter.ops.mla_nvfp4")
    ops.__getattr__ = missing
    for name in ("aiter", "aiter.ops"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "aiter.ops.mla_nvfp4", ops)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(nvfp4_mla, "_WARMED_DEVICES", {1})
    nvfp4_mla._warm_nvfp4_ops("cuda")  # GPU 1 is current and warm
    # GPU 0 warm says nothing of GPU 1: its ops are loaded and run.
    monkeypatch.setattr(nvfp4_mla, "_WARMED_DEVICES", {0})
    with pytest.raises(_Reached):
        nvfp4_mla._warm_nvfp4_ops("cuda")


class _TailFormat(Nvfp4MlaFormat):
    """The NVFP4 format's builder side: request r's tail row is 40 + r, a
    padding row the scratch row. Records what the builder hands it."""

    PAD = 31

    def __init__(self):
        self.cache = SimpleNamespace(pad_row=self.PAD)
        self.calls = []

    def decode_rows(self, req_ids, running_bs):
        rows = np.full(running_bs, self.PAD, dtype=np.int32)
        rows[: len(req_ids)] = 40 + np.asarray(req_ids, dtype=np.int32)
        return rows

    def stage_decode(self, attn_metadata, tail_rows):
        self.calls.append(("stage_decode", tail_rows))

    def finish_decode(self, attn_metadata, running_bs):
        self.calls.append(("finish_decode", running_bs))


def _staging_builder(bs=4):
    """An MLA builder over host-only buffers, with the NVFP4 format recorded."""
    from atom.utils import CpuGpuBuffer

    shapes = dict.fromkeys(
        ("slot_mapping", "positions", "context_lens", "kv_last_page_lens"), (bs,)
    )
    shapes.update(
        cu_seqlens_q=(bs + 1,),
        kv_indptr=(bs + 1,),
        kv_indices=(16,),
        block_tables=(bs, 2),
        nvfp4_tail_slots=(bs,),
    )
    var = {
        name: CpuGpuBuffer(*shape, dtype=torch.int32, device="cpu", pin_memory=False)
        for name, shape in shapes.items()
    }
    builder = object.__new__(AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars=var, block_size=64, config=SimpleNamespace(max_model_len=128)
    )
    builder.block_size, builder.dcp_world_size, builder.index_kpool = 64, 1, 1
    builder.is_sparse = builder._publishes_dcp_local_lens = builder._indexer_fp4 = False
    builder.dtype_q = torch.bfloat16
    builder.token_axis_scratch = np.empty(64, dtype=np.int64)
    builder.kv_format = _TailFormat()
    return builder, var, builder.kv_format


def _decode_group(counts):
    return SimpleNamespace(
        set_counts=counts.update,
        set_count=lambda *a: None,
        after_publish=lambda callback: None,
        publish=lambda: None,
    )


def test_dp_decode_warmup_before_nvfp4_cache_allocation(monkeypatch):
    """Only pre-KV warmup can skip the tail rows and the step's page CSR."""
    dp_size = 4
    runner = object.__new__(model_runner.ModelRunner)
    runner.config = SimpleNamespace(
        max_model_len=128,
        max_num_seqs=3,
        max_num_batched_tokens=128,
        enable_dp_attention=True,
        enable_dwdp=False,
        enable_tbo_decode=False,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        prefill_context_parallel_size=1,
        speculative_config=None,
    )
    runner.block_size, runner.label = 64, "test"
    runner.model = torch.nn.Module()
    runner.tokenID_processor = SimpleNamespace(clean=lambda: None, is_pd_producer=False)
    batches = []
    runner.forward = batches.append
    monkeypatch.setattr(
        model_runner, "get_dp_group", lambda: SimpleNamespace(world_size=dp_size)
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    # The DP head probe imports the Triton-backed LM head lazily.
    with atom_without_aiter():
        runner.warmup_model()
    _, batch = batches
    assert batch.is_dummy_run and batch.total_seqs_num_decode == 3

    builder, var, _ = _staging_builder()
    fmt = builder.kv_format = Nvfp4MlaFormat(4, 1, DIM, 2, "cpu")
    builder.block_ratio = 1
    builder.indexes_by_token_table = False
    builder.set_mla_persistent_worker_buffers = lambda *a, **kw: {}
    monkeypatch.setattr(aiter_mla, "kv_indices_generate_triton", lambda *a: None)
    finished = []
    fmt.finish_decode = lambda md, bs: finished.append((md.kv_format_step, bs))
    counts = {}
    builder.model_runner.h2d_groups = {"decode_metadata": _decode_group(counts)}
    var["cu_seqlens_q"].np[:4] = [0, 1, 2, 3]
    md, _ = builder.prepare_decode(batch, 3, 3, 1)
    assert counts["positions"] == 3 and "nvfp4_tail_slots" not in counts
    assert builder.kv_format is fmt
    assert md.kv_format_step is None and not finished

    # With a pool the same dummy rows, including graph padding, need scratch.
    cache = fmt.build_cache(1, 8, DIM, None, None, "cpu")
    var["cu_seqlens_q"].np[4] = 3
    md, _ = builder.prepare_decode(batch, 4, 4, 1)
    assert counts["nvfp4_tail_slots"] == 4
    assert var["nvfp4_tail_slots"].np.tolist() == [cache.pad_row] * 4
    assert md.kv_format_step is not None
    assert finished == [(md.kv_format_step, 4)]


def _decode_batch(var, dummy):
    var["cu_seqlens_q"].np[:] = [0, 1, 2, 3, 3]
    lens = np.array([17, 20, 23], dtype=np.int32)
    return SimpleNamespace(
        req_ids=[0, 1, 2],
        total_seqs_num_decode=3,
        total_seqs_num_prefill=0,
        total_tokens_num_decode=3,
        context_lens=lens,
        last_block_num_tokens=lens,
        num_scheduled_tokens=np.ones(3, dtype=np.int32),
        block_tables=[[5], [6], [7]],
        is_first_decode_without_local_prefill=[False] * 3,
        is_dummy_run=dummy,
    )


def test_live_nvfp4_decode_requires_a_cache():
    builder, var, _ = _staging_builder()
    builder.kv_format = Nvfp4MlaFormat(4, 1, DIM, 2, "cpu")
    with pytest.raises(RuntimeError, match="allocated KV cache"):
        builder.stage_decode(
            _decode_batch(var, dummy=False), 4, 4, 1, _decode_group({})
        )


@pytest.mark.parametrize("dummy", [False, True])
def test_a_decode_stages_each_rows_tail_row_with_the_decode_metadata(dummy):
    builder, var, fmt = _staging_builder()
    batch = _decode_batch(var, dummy)
    counts = {}
    builder.stage_decode(batch, 4, 4, 1, _decode_group(counts))
    rows = [fmt.PAD] * 4 if dummy else [40, 41, 42, fmt.PAD]
    assert var["nvfp4_tail_slots"].np.tolist() == rows
    assert counts["nvfp4_tail_slots"] == 4
    [(name, tail)] = fmt.calls
    assert name == "stage_decode"
    assert tail.data_ptr() == var["nvfp4_tail_slots"].gpu.data_ptr()


def test_a_capture_stages_and_finishes_every_row_at_the_scratch_row():
    builder, var, fmt = _staging_builder()
    for name in (
        "publish_capture_layout",
        "set_mla_persistent_worker_buffers",
        "_build_token_block_tables",
        "_attach_selection",
        "_decode_index_rows",
        "_mtp_index_rows",
    ):
        setattr(builder, name, lambda *a, **kw: {})
    builder.build_for_cudagraph_capture(4)
    [(stage, tail), finish] = fmt.calls
    assert stage == "stage_decode" and tail.tolist() == [fmt.PAD] * 4
    assert tail.data_ptr() == var["nvfp4_tail_slots"].gpu.data_ptr()
    assert finish == ("finish_decode", 4)


def test_a_prefill_without_positions_is_refused():
    layer = nvfp4_mla.Nvfp4MlaLayer(cache=None, layer=0)
    with pytest.raises(RuntimeError, match="positions"):
        layer.publish_prefill(None, None, None, None, SimpleNamespace(has_cached=False))


@pytest.mark.parametrize("nvfp4", [False, True])
def test_the_builder_declares_the_pool_with_its_formats_fields(monkeypatch, nvfp4):
    # The FP8 row's dtype comes from AITER, which the CPU job does not have.
    monkeypatch.setattr(aiter_mla, "kv_cache_torch_dtype", lambda dtype: torch.uint8)
    builder = object.__new__(AiterMLAMetadataBuilder)
    hf_config = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    builder.model_runner = SimpleNamespace(
        block_size=64,
        has_mla_indexer=False,
        config=SimpleNamespace(kv_cache_dtype="fp8", hf_config=hf_config),
    )
    builder._kv_pool_layers = lambda: 2
    builder.kv_format = Nvfp4MlaFormat if nvfp4 else None
    fields = builder._declare_kv_pool().cache_fields
    names = [field.name for field in fields]
    assert names == (["kv_nope", "kv_aux"] if nvfp4 else ["kv"])
