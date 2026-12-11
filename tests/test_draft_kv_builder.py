# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Where a draft's pool learns how many rows it has, and who owns one at all.

The rows a draft occupies and the rows its pool was built for are the same
number asked twice, and `PoolRowsMixin` exists so it is asked once. The pool
used to take `hf_config.num_hidden_layers` while every row index came from the
walk: one layer too many is a whole layer of the pool paid for and never
addressed, one too few is a write past the end, and the startup byte check
sees neither -- both sides read the same inflated `entry_bytes`.

Imports cleanly without aiter (the backend lookup is function-local), so this
runs on CI, which is where such a regression would land.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import, require_gpu_stack
from torch import nn
from transformers import PretrainedConfig

from atom.kv_transfer.disaggregation.sharded_transfer import consumer_head_slices
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.spec_decode.draft_kv import (
    DRAFT_KV_ROWS,
    DraftKvBuilder,
    DraftKvPoolSpec,
    draft_kv_builder,
    draft_owns_kv_pool,
)
from atom.utils.selector import Family


class _PagedAttention(nn.Module):
    """What `_module_kinds` counts: paged, and not MLA."""

    def __init__(self):
        super().__init__()
        self.base_attention = True
        self.use_mla = False
        self.impl = SimpleNamespace(kv_layout=None)
        self.page_tokens = None


class _Norm(nn.Module):
    """A sibling the walk must not count."""


# The target builder's block. A draft's pool takes it rather than picking one,
# because the draft indexes that pool with the target's block tables.
TARGET_BLOCK = 128


def _runner(
    draft_layers: int,
    block_size: int = TARGET_BLOCK,
    builder_block_size: int | None = None,
):
    """A stand-in runner.

    `block_size` is the scheduler's; `builder_block_size` is the target
    builder's, which defaults to the same number because a paged target pages at
    the block it is scheduled in. They are separate arguments because an MLA
    target's builder does NOT: it pages at ATOM_MLA_PAGE_SIZE, a kernel page
    that is 1 by default.
    """
    model = nn.Sequential(
        *[m for _ in range(draft_layers) for m in (_PagedAttention(), _Norm())]
    )
    return SimpleNamespace(
        block_size=block_size,
        drafter=SimpleNamespace(model=model),
        attn_metadata_builder=SimpleNamespace(
            block_size=block_size if builder_block_size is None else builder_block_size
        ),
    )


def _recording_factory(pool):
    """A stand-in for the backend's `make_kv_pool`, keeping what it was asked."""
    asked: list[tuple[int, int]] = []

    def make(*, layers: int, target_block_size: int):
        asked.append((layers, target_block_size))
        return pool

    return make, asked


def test_the_pool_is_built_at_the_row_count_the_walk_found():
    """Not at `num_hidden_layers`. The double carries neither, so the only way
    to get 3 is to have counted the modules."""
    pool = object()
    make, asked = _recording_factory(pool)
    builder = DraftKvBuilder(_runner(draft_layers=3), make)

    assert builder.kv_pool is pool
    assert asked == [(3, TARGET_BLOCK)]


def test_the_pool_is_built_at_the_target_builders_block():
    """Not at one the draft's own backend would pick: `propose` hands the draft
    the target's block tables, and its kernels read the block off the cache it
    was bound to, so the two are the same number or it reads another page.

    An off-default value, because a number every side agrees on by accident
    proves nothing about which side it came from."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers=2, block_size=256), make)

    assert builder.kv_pool is not None
    assert asked == [(2, 256)]


def test_the_gqa_draft_pool_takes_the_schedulers_block():
    """The DSpark GQA draft's pool sits beside an MLA target, whose builder pages at
    ATOM_MLA_PAGE_SIZE -- 1 by default -- a kernel page, not a block id. Its
    block tables count SCHEDULER blocks, so that is the number to size at; at
    the builder's, MhaKvPool's SHUFFLE packing would not even construct.
    """
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(
        _runner(draft_layers=2, block_size=128, builder_block_size=1),
        make,
        block_size=128,
    )

    assert builder.kv_pool is not None
    assert asked == [(2, 128)]


def test_other_pools_keep_the_target_builders_block():
    """MiniMax-M3.1 DSpark and Eagle3 page at the builder's block, and
    `allocate_kv_cache_tensors` refuses a scheduler block that differs."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(
        _runner(draft_layers=2, block_size=256, builder_block_size=128), make
    )

    assert builder.kv_pool is not None
    assert asked == [(2, 128)]


def test_siblings_are_not_rows():
    """The walk's predicate, not the module count: a draft layer is more than
    one `nn.Module`, and charging for the norms would double the pool."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers=4), make)

    assert len(list(builder.model_runner.drafter.model.modules())) > 4 + 1
    assert builder.kv_pool is not None
    assert asked == [(4, TARGET_BLOCK)]


def test_a_draft_with_no_rows_is_a_contradiction_not_an_empty_pool():
    """This builder exists because the flavor owns a pool, so finding no rows
    means the walk's predicate missed the draft's modules. Defaulted to zero
    that prices at nothing and binds nothing -- a draft running on no KV, with
    no error and no log. `pool_rows` promises a `KeyError` for exactly this."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(
        SimpleNamespace(drafter=SimpleNamespace(model=_Norm())), make
    )

    with pytest.raises(KeyError, match=DRAFT_KV_ROWS):
        _ = builder.kv_pool

    assert asked == []


def test_the_pool_is_built_once():
    """Every hook reads `kv_pool`; a second build would be a second pool, and
    the one already bound to modules would be the one nobody allocated."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers=2), make)

    assert builder.kv_pool is builder.kv_pool is builder.kv_pool
    assert asked == [(2, TARGET_BLOCK)]


def test_it_is_not_built_before_the_draft_model_exists():
    """`draft_kv_builder` runs from the proposer's `__init__`, which is
    `build_drafter` still running -- `runner.drafter` is not set yet. Touching
    the pool there is the bug this laziness prevents, so the double has no
    drafter at all and construction still has to succeed."""
    make, asked = _recording_factory(object())

    DraftKvBuilder(SimpleNamespace(), make)

    assert asked == []


def test_invalidating_the_walk_drops_the_pool_that_came_from_it():
    """They are one answer. A pool surviving its walk is the split this whole
    class was rewritten to close, just deferred by one rebind."""
    first, second = object(), object()
    pools = iter((first, second))
    builder = DraftKvBuilder(
        _runner(draft_layers=2), lambda *, layers, target_block_size: next(pools)
    )

    assert builder.kv_pool is first
    builder.invalidate_pool_rows()
    assert builder.kv_pool is second


def test_releasing_before_the_first_build_builds_nothing():
    """A rollout sleep can land before any allocation, and `release` reaching
    through the property would build a pool in order to free it."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers=2), make)

    builder.release_kv_pools()

    assert asked == []


def test_draft_exports_zero_copy_mp_views_and_disables_tp_collapse():
    pool = MhaKvPool(
        layers=1,
        block_size=128,
        num_kv_heads=4,
        head_dim=128,
        kv_dtype=torch.bfloat16,
    )
    pool.allocate(2, "cpu")
    builder = DraftKvBuilder.__new__(DraftKvBuilder)
    builder._kv_pool = pool
    layer = type("Layer", (), {"layer_num": 9, "page_tokens": None})()
    builder._pool_rows = {DRAFT_KV_ROWS: {layer: 0}}

    transfer = builder.get_kv_transfer_tensors()
    transfer.set_block_count(2)

    assert transfer.tp_replication_factor == 1
    assert [region.semantic_role for region in transfer.block_regions] == [
        "draft.k.layer_0",
        "draft.v.layer_0",
    ]
    # Named by its layer under its own namespace, split by head like a target.
    assert [(p.unit_spec.namespace, p.unit_spec.layer) for p in transfer.pages] == [
        ("draft", 9)
    ] * 2
    assert {p.head_major_runs for p in transfer.pages} == {(4, (128 * 128 * 2,))}
    assert [tuple(view.shape[:2]) for view in transfer.block_tensor_views] == [
        (2, 1),
        (2, 1),
    ]
    assert all(
        region.base_addr == view.data_ptr()
        for region, view in zip(
            transfer.block_regions, transfer.block_tensor_views, strict=True
        )
    )


def _paged(page):
    """A binding's K, V and scale views of a pool row, in `page`-token pages."""

    def views(pool, row):
        (k, v), scales = pool.kv_views(row), pool.scale_views(row)
        n, heads, x = k.shape[0] * pool.block_size // page, k.shape[1], k.shape[-1]
        return (
            k.view(n, heads, -1, page, x),
            v.view(n, heads, page // x, -1, x),
            *(s.view(n, heads, page) for s in scales),
        )

    return views


def _cut_into_tp4(binding, views):
    """Fill a TP1 draft per head through `views`, cut it for four TP4 ranks,
    and return the values each rank reads back through `views`."""

    def draft(heads):
        pool = MhaKvPool(
            layers=1,
            block_size=128,
            num_kv_heads=heads,
            head_dim=128,
            kv_dtype=torch.float8_e4m3fn,
        )
        pool.allocate(2, "cpu")
        builder = DraftKvBuilder.__new__(DraftKvBuilder)
        builder._kv_pool = pool
        builder._pool_rows = {DRAFT_KV_ROWS: {binding: 0}}
        return pool, builder.get_kv_transfer_tensors().pages

    src, src_pages = draft(4)
    for t in views(src, 0):
        for head in range(4):
            t[:, head] = torch.tensor(head + 1.0).to(t.dtype)
    received = []
    for rank in range(4):
        dst, dst_pages = draft(1)
        for s, d in zip(src_pages, dst_pages, strict=True):
            cuts = consumer_head_slices(
                s.region.unit_bytes,
                d.region.unit_bytes,
                s.head_major_runs,
                d.head_major_runs,
                rank,
                4,
                str(s.unit_spec),
            )
            for block in range(2):
                for so, do, n in cuts.tolist():
                    d.view[block].view(-1)[do : do + n] = s.view[block].view(-1)[
                        so : so + n
                    ]
        received.append({v for t in views(dst, 0) for v in t.float().unique().tolist()})
    return received


@pytest.mark.parametrize("page", [128, 16])
def test_each_tp4_rank_gets_its_head_in_the_pages_its_binding_views(page):
    binding = type("Binding", (), {"layer_num": 60, "page_tokens": page})()
    assert _cut_into_tp4(binding, _paged(page)) == [{1.0}, {2.0}, {3.0}, {4.0}]


def test_the_m31_dspark_draft_is_cut_as_its_attention_views_it(monkeypatch):
    dspark = gpu_stack_import("atom.models.minimax_m3.dspark")
    from atom.model_ops.minimax_m3.sparse_attn import to_page16_shuffle

    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 4)
    for name in ("QKVParallelLinear", "RowParallelLinear", "GemmaRMSNorm", "get_rope"):
        monkeypatch.setattr(dspark, name, lambda *a, **k: nn.Identity())
    config = SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        hidden_size=6144,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=5e6,
    )
    atom_config = SimpleNamespace(kv_transfer_config={}, kv_cache_dtype="fp8")
    attn = dspark.M3DSparkAttention(atom_config, config, None, layer_num=60)

    def views(pool, row):
        return to_page16_shuffle(*pool.kv_views(row), *pool.scale_views(row))

    received = _cut_into_tp4(attn.kv, views)
    assert received == [{1.0}, {2.0}, {3.0}, {4.0}]


def test_rows_are_the_pool_layers_the_modules_index():
    """The two answers this class is about, taken from one walk: every row
    index a module gets has to fall inside the pool built for them."""
    make, _ = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers=5), make)

    rows = builder.pool_rows[DRAFT_KV_ROWS]

    assert sorted(rows.values()) == list(range(5))
    assert builder.row_counts()[DRAFT_KV_ROWS] == 5


@pytest.mark.parametrize("draft_layers", [1, 3, 8])
def test_the_count_tracks_the_model_it_walked(draft_layers):
    """A fixed number would pass the tests above on one shape only."""
    make, asked = _recording_factory(object())
    builder = DraftKvBuilder(_runner(draft_layers), make)

    assert builder.kv_pool is not None

    assert asked == [(draft_layers, TARGET_BLOCK)]


def _spec_config(method="dspark", draft_hf="draft-hf"):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method, draft_model_hf_config=draft_hf
        )
    )


@pytest.mark.parametrize(
    "config, family, want",
    [
        (_spec_config(), Family.MHA, True),
        (_spec_config(), Family.MLA, False),  # a family outside DRAFT_POOL_FAMILIES
        (_spec_config("eagle3"), Family.MHA, True),  # a draft model of its own
        (_spec_config("eagle3"), Family.MLA, False),  # binds into the target's
        (_spec_config("mtp"), Family.MHA, False),  # MTP runs the target's layers
        (_spec_config(draft_hf=None), Family.MHA, False),
        (SimpleNamespace(speculative_config=None), Family.MHA, False),
    ],
)
def test_a_native_draft_owns_a_pool_when_its_family_is_in_the_draft_pool_table(
    monkeypatch, config, family, want
):
    from atom.utils import selector

    monkeypatch.setattr(selector, "attn_family", lambda _hf: family)
    assert draft_owns_kv_pool(config) is want


def test_a_plugin_config_answers_no_without_reading_native_draft_fields(monkeypatch):
    """The vLLM offload adapter hands over vLLM's own SpeculativeConfig: `method`, no
    `draft_model_hf_config`; and the selector has no backend for every draft flavor
    there. Neither is consulted under a plugin."""
    from atom.plugin import prepare
    from atom.utils import selector

    def refuse(*_a):
        raise AssertionError("the selector was asked")

    monkeypatch.setattr(prepare, "_CURRENT_FRAMEWORK", "vllm")
    monkeypatch.setattr(selector, "attn_family", refuse)
    vllm_spec = SimpleNamespace(method="eagle3", draft_model_config=object())
    assert draft_owns_kv_pool(SimpleNamespace(speculative_config=vllm_spec)) is False


@pytest.mark.parametrize(
    "target, draft",
    [
        ("fp8", "bf16"),  # the draft below its target
        ("bf16", "fp8"),  # ... and above it
        ("fp8", "fp8"),  # no mismatch: the same answer either way
    ],
)
def test_the_real_builder_builds_the_pool_at_the_drafts_dtype_not_the_targets(
    monkeypatch, target, draft
):
    """`draft_kv_builder` hands `make_kv_pool` the dtype of `speculative_config.
    draft_kv_dtype`; reading the target's `config.kv_cache_dtype` there instead
    would allocate the pool at one dtype while the draft's attention (built from
    `draft_kv_dtype`) reads it at another. Every other test replaces the builder,
    so this one runs the real one, stubbing only its two lookups: the backend
    (`selector.get_attn_backend`, whose `make_kv_pool` records its arguments)
    and aiter's dtype map (`aiter.dtypes.d_dtypes`)."""
    from atom.utils import selector

    seen = {}

    class _Backend:
        @staticmethod
        def make_kv_pool(hf, *, world_size, kv_dtype, **kw):
            seen["kv_dtype"] = kv_dtype
            return object()

    d_dtypes = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}
    aiter = types.ModuleType("aiter")
    aiter.dtypes = types.SimpleNamespace(d_dtypes=d_dtypes)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setattr(selector, "get_attn_backend", lambda _family: _Backend)

    runner = _runner(draft_layers=2)
    runner.world_size = 1
    runner.config = SimpleNamespace(
        kv_cache_dtype=target,
        speculative_config=SimpleNamespace(
            draft_kv_dtype=draft, draft_model_hf_config=None
        ),
    )
    builder = draft_kv_builder(
        runner, PretrainedConfig(model_type="llama"), model=nn.Module()
    )
    assert builder is not None
    assert builder.kv_pool is not None  # builds the pool, through the backend

    assert seen == {"kv_dtype": d_dtypes[draft]}


@pytest.mark.parametrize(
    "target, asked, pool_dtype",
    [
        ("fp4", None, "bf16"),  # fp4 has no draft layout
        ("fp8", None, "fp8"),
        ("fp8", "bf16", "bf16"),  # --spec-decode-kv-cache-dtype, either way round
        ("bf16", "fp8", "fp8"),
    ],
)
def test_an_eagle3_draft_attention_is_built_at_the_dtype_of_its_pool(
    target, asked, pool_dtype
):
    """The draft's attention reads its dtype off the config it is built with and its
    pool is built at `draft_kv_dtype`: one value; the target's config keeps its own."""
    # eagle_proposer pulls aiter in through atom.distributed.pcp_utils
    require_gpu_stack(reason="the proposer imports aiter at module load")
    import atom.spec_decode.eagle_proposer as mod
    from atom.config import CompilationConfig, resolve_draft_kv_dtype

    spec = SimpleNamespace(method="eagle3", draft_model_hf_config=SimpleNamespace())
    spec.draft_kv_dtype = resolve_draft_kv_dtype(target, own_pool=True, requested=asked)
    assert spec.draft_kv_dtype == pool_dtype
    p = mod.EagleProposer.__new__(mod.EagleProposer)
    p.speculative_config, p.runner = spec, SimpleNamespace()
    p.config = SimpleNamespace(
        kv_cache_dtype=target,
        hf_config=SimpleNamespace(num_hidden_layers=3),
        compilation_config=CompilationConfig(),
    )
    seen = {}

    def model_class(cfg, layer_offset):
        seen["dtype"] = cfg.kv_cache_dtype
        return object()

    orig, mod.draft_kv_builder = mod.draft_kv_builder, lambda runner, hf, model: None
    try:
        p._build_draft_model(model_class)
    finally:
        mod.draft_kv_builder = orig

    assert seen == {"dtype": pool_dtype} and p.config.kv_cache_dtype == target


# The pool dtypes the DSpark GQA draft runs: bf16, and fp8 as production does.
_GQA_KV_DTYPES = [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fnuz]


def _gqa_draft(blocks, device="cpu", kv_dtype=torch.bfloat16):
    """A flash pool with the DSpark GQA draft's declared unit scale, and its
    builder; returns the builder and the draft's paged layers, numbered from 1."""
    pool = MhaKvPool(
        layers=2,
        block_size=128,
        num_kv_heads=2,
        head_dim=64,
        kv_dtype=kv_dtype,
        flash_layout=True,
    )
    pool.allocate(blocks, device)
    runner = _runner(draft_layers=2)
    runner.config = SimpleNamespace(max_model_len=4096, kv_cache_dtype="fp8")
    builder = DraftKvBuilder(
        runner, lambda **_: pool, kv_scale=DraftKvPoolSpec().kv_scale
    )
    builder._kv_pool = pool
    layers = [m for m in runner.drafter.model if isinstance(m, _PagedAttention)]
    for i, m in enumerate(layers, start=1):
        m.layer_num = i
    return builder, layers


def test_gqa_draft_layers_share_one_bound_unit_scale_tensor():
    """The DSpark GQA draft's pool binds every layer the same one-element tensor
    at the scale its spec declares, at bind time: both its write and its read
    take the scale as a device pointer, and nothing may be built for it inside
    a captured forward."""
    builder, layers = _gqa_draft(2)
    for m in layers:
        builder.build_kv_cache_tensor(m)

    scale = layers[0].k_scale
    assert torch.is_tensor(scale) and scale.numel() == 1 and float(scale) == 1.0
    assert all(m.k_scale is scale and m.v_scale is scale for m in layers)


@pytest.mark.parametrize("kv_dtype", _GQA_KV_DTYPES)
def test_a_per_tensor_scale_stays_off_the_blockwise_kv_cache_data(kv_dtype):
    """The shared unit scale is the layers' own binding, not per-block data:
    the entries published to `kv_cache_data` carry the draft's K/V only, so a
    block-wise walker such as the LMCache offload codec accepts them and moves
    exactly the draft's K and V bytes per block."""
    from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

    blocks = 4
    builder, layers = _gqa_draft(blocks, kv_dtype=kv_dtype)
    entries = {f"layer_{m.layer_num}": builder.build_kv_cache_tensor(m) for m in layers}

    assert all(e.k_scale is None and e.v_scale is None for e in entries.values())
    assert all(m.k_scale.numel() == 1 for m in layers)  # the binding keeps it
    codec = DenseKVByteCodec(entries, num_blocks=blocks)
    assert codec.bytes_per_block * blocks == sum(
        t.nbytes for e in entries.values() for t in (e.k_cache, e.v_cache)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused GPU staging")
@pytest.mark.parametrize("kv_dtype", _GQA_KV_DTYPES)
def test_an_offload_round_trip_restores_the_draft_rows_at_new_block_ids(kv_dtype):
    """What an LMCache tier save and a later tier load do to the draft's pool:
    the codec gathers some blocks into a staging buffer and scatters it back
    into other block ids. The draft's K/V rows come back byte for byte, beside
    a target-like block-major cache, and nothing else is written."""
    pytest.importorskip("triton")
    from atom.config import KVCacheTensor
    from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec

    blocks = 6
    builder, layers = _gqa_draft(blocks, "cuda", kv_dtype)
    entries = {
        # A target layer's block-major cache, as the target builder publishes it.
        "layer_0": KVCacheTensor(
            layer_num=0, k_cache=torch.empty(blocks, 128, 576, device="cuda")
        )
    }
    for m in layers:
        entries[f"layer_{m.layer_num}"] = builder.build_kv_cache_tensor(m)
    # As bytes: the codec moves bytes, and fp8 has no fill or compare of its own.
    caches = [
        t.view(torch.uint8)
        for e in entries.values()
        for t in (e.k_cache, e.v_cache)
        if t is not None and t.numel()
    ]
    for t in caches:
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device="cuda"))
    before = [t.clone() for t in caches]

    codec = DenseKVByteCodec(entries, num_blocks=blocks)
    saved, restored = [1, 4], [0, 3]
    buf = torch.empty(
        len(saved) * codec.bytes_per_block, dtype=torch.uint8, device="cuda"
    )
    codec.gpu_to_chunk_major_device_buffer(buf, [saved])
    sentinel = 0x5A  # not zero, so a stray write of zeros shows too
    for t in caches:
        t.fill_(sentinel)
    codec.chunk_major_device_buffer_to_gpu(buf, [restored])
    torch.cuda.synchronize()

    untouched = [b for b in range(blocks) if b not in restored]
    for t, ref in zip(caches, before):
        assert torch.equal(t[restored], ref[saved])
        assert torch.equal(t[untouched], torch.full_like(t[untouched], sentinel))


def _bind_first_layer(pool, kv_cache_dtype, kv_scale=None):
    """Bind one paged layer through the builder; return the module and the
    entry it publishes to `kv_cache_data`."""
    pool.allocate(2, "cpu")
    runner = _runner(draft_layers=1)
    runner.config = SimpleNamespace(max_model_len=4096, kv_cache_dtype=kv_cache_dtype)
    builder = DraftKvBuilder(runner, lambda **_: pool, kv_scale=kv_scale)
    builder._kv_pool = pool
    module = next(m for m in runner.drafter.model if isinstance(m, _PagedAttention))
    module.layer_num = 0
    return module, builder.build_kv_cache_tensor(module)


def test_a_default_pool_binds_shuffle_views_and_its_own_scale_planes():
    """MiniMax-M3.1 DSpark and Eagle3: the pool's defaults bind what they
    always did, `kv_views` and the per-token `scale_views`."""
    pool = MhaKvPool(
        layers=1,
        block_size=128,
        num_kv_heads=2,
        head_dim=64,
        kv_dtype=torch.float8_e4m3fnuz,
    )
    module, entry = _bind_first_layer(pool, "fp8")

    k, v = pool.kv_views(0)
    k_scale, v_scale = pool.scale_views(0)
    assert module.k_cache.shape == k.shape and module.v_cache.shape == v.shape
    assert module.k_cache.data_ptr() == k.data_ptr()
    assert module.k_scale.shape == k_scale.shape
    assert module.k_scale.data_ptr() == k_scale.data_ptr()
    assert module.v_scale.data_ptr() == v_scale.data_ptr()
    # Per-block planes: published to `kv_cache_data` too, for block-wise walkers.
    assert entry.k_scale.data_ptr() == k_scale.data_ptr()
    assert entry.v_scale.data_ptr() == v_scale.data_ptr()


@pytest.mark.parametrize("blocks_per_entry", [1, 8])
def test_a_flash_pool_binds_entry_wide_flash_views_and_the_declared_scale(
    blocks_per_entry,
):
    """The FLASH order is the pool's own declaration, not inferred from the
    entry width: at one block an entry it still binds `fa_views`. The scale is
    the spec's, which the builder is handed, not one the layout implies."""
    pool = MhaKvPool(
        layers=1,
        block_size=128,
        num_kv_heads=2,
        head_dim=64,
        kv_dtype=torch.float8_e4m3fnuz,
        blocks_per_entry=blocks_per_entry,
        flash_layout=True,
    )
    module, entry = _bind_first_layer(pool, "fp8", kv_scale=DraftKvPoolSpec().kv_scale)

    assert module.k_cache.shape == (2, 128 * blocks_per_entry, 2, 64)
    assert module.k_cache.shape[1] == pool.entry_tokens
    assert module.v_cache.shape == pool.fa_views(0)[1].shape
    assert module.k_scale.numel() == 1 and float(module.k_scale) == 1.0
    # The declared per-tensor scale stays on the binding, off `kv_cache_data`.
    assert entry.k_scale is None and entry.v_scale is None


@pytest.mark.parametrize("dcp", [1, 8])
def test_a_declared_entry_is_the_span_of_the_pool_the_spec_builds(dcp):
    """`entry_tokens` is what a draft builds its reader for; it has to be the
    width of the pool built from the same spec's block and kwargs."""
    spec = DraftKvPoolSpec()
    config = SimpleNamespace(kv_cache_block_size=128, decode_context_parallel_size=dcp)
    pool = MhaKvPool(
        layers=1,
        block_size=spec.block_size(config),
        num_kv_heads=2,
        head_dim=64,
        kv_dtype=torch.bfloat16,
        **spec.pool_kwargs(dcp),
    )
    assert spec.entry_tokens(config) == pool.entry_tokens == 128 * dcp


@pytest.mark.parametrize("dcp", [1, 8])
def test_a_pooled_draft_has_slots_of_its_own_only_under_dcp(dcp):
    """At DCP 1 an entry is one target block, so the target's slots address
    the draft's pool; under DCP they don't."""
    config = SimpleNamespace(kv_cache_block_size=128, decode_context_parallel_size=dcp)
    assert DraftKvPoolSpec().needs_own_ctx_slots(config) is (dcp > 1)


def test_a_layer_refuses_a_cache_its_reader_was_not_built_for():
    """A layer's `check_cache` sees the views before they are bound, and its
    error stops the bind: the layer keeps no cache it would misread."""
    pool = MhaKvPool(
        layers=1,
        block_size=128,
        num_kv_heads=2,
        head_dim=64,
        kv_dtype=torch.bfloat16,
        blocks_per_entry=2,
        flash_layout=True,
    )
    pool.allocate(2, "cpu")
    runner = _runner(draft_layers=1)
    runner.config = SimpleNamespace(max_model_len=4096, kv_cache_dtype="bf16")
    builder = DraftKvBuilder(runner, lambda **_: pool, kv_scale=1.0)
    builder._kv_pool = pool
    module = next(m for m in runner.drafter.model if isinstance(m, _PagedAttention))
    module.layer_num = 0
    seen = []

    def check_cache(k_cache, v_cache):
        seen.append((k_cache.shape, v_cache.shape))
        if k_cache.shape[1] != 128:
            raise ValueError("entry width")

    module.check_cache = check_cache
    with pytest.raises(ValueError, match="entry width"):
        builder.build_kv_cache_tensor(module)
    assert seen == [((2, 256, 2, 64), (2, 256, 2, 64))]
    assert not hasattr(module, "k_cache")


@pytest.mark.parametrize("declared", [True, False])
def test_a_declared_pool_on_a_backend_that_cannot_own_one_is_refused(
    monkeypatch, declared
):
    """A draft that declares a pool of its own on a backend that owns none is
    refused here, not dropped: the target would still stage its slots and
    fail later without a builder. A draft that declares none gets None."""
    pytest.importorskip("aiter")
    from atom.utils import selector

    class _Backend:
        pass

    class _Draft:
        kv_pool_spec = DraftKvPoolSpec() if declared else None

    monkeypatch.setattr(selector, "get_attn_backend", lambda _family: _Backend)
    monkeypatch.setattr(selector, "attn_family", lambda _cfg: selector.Family.MLA)
    runner = SimpleNamespace(config=SimpleNamespace(kv_cache_dtype="bf16"))
    if declared:
        with pytest.raises(ValueError, match="cannot own a draft pool"):
            draft_kv_builder(runner, None, _Draft())
    else:
        assert draft_kv_builder(runner, None, _Draft()) is None


def test_a_declared_scale_other_than_unit_is_refused():
    """The pool has no scale planes and nothing loads a scale into it, so a
    spec declaring any other scale is refused when its builder is asked for,
    before a backend is resolved, rather than bound as if it were 1.0."""

    class _Draft:
        kv_pool_spec = DraftKvPoolSpec(kv_scale=0.5)

    with pytest.raises(ValueError, match="declares a KV scale of 0.5"):
        draft_kv_builder(SimpleNamespace(), None, _Draft())


@pytest.mark.parametrize(
    "draft_kind", ["disabled", "pp_non_last", "shared", "independent"]
)
def test_serving_binding_uses_the_drafts_builder_before_target_fallback(draft_kind):
    from atom.model_engine.kv_cache_binding import kv_cache_bindings

    target, draft, shared = [_PagedAttention() for _ in range(3)]
    norm = _Norm()
    target.layer_num, draft.layer_num, shared.layer_num = 17, 29, 31
    target_calls, draft_calls = [], []
    tensors = {
        target: torch.zeros(1),
        draft: torch.ones(1),
        shared: torch.full((1,), 2),
    }

    def target_bind(module):
        target_calls.append(module)
        return tensors.get(module)

    def draft_bind(module):
        draft_calls.append(module)
        return tensors[draft] if module is draft else None

    runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [target, norm]),
        config=SimpleNamespace(speculative_config=draft_kind != "disabled"),
        attn_metadata_builder=SimpleNamespace(build_kv_cache_tensor=target_bind),
    )
    if draft_kind != "pp_non_last":
        runner.drafter = SimpleNamespace(
            model=SimpleNamespace(modules=lambda: [draft, shared])
        )
    if draft_kind == "independent":
        runner.draft_kv_builder = SimpleNamespace(build_kv_cache_tensor=draft_bind)
    bound = [
        (module, tensor)
        for module, tensor in kv_cache_bindings(runner)
        if tensor is not None
    ]
    assert [module.layer_num for module, _ in bound] == (
        [17] if draft_kind in ("disabled", "pp_non_last") else [17, 29, 31]
    )
    assert all(tensor is tensors[module] for module, tensor in bound)
    assert (
        target_calls
        == {
            "disabled": [target, norm],
            "pp_non_last": [target, norm],
            "shared": [target, norm, draft, shared],
            "independent": [target, norm, shared],
        }[draft_kind]
    )
    assert draft_calls == ([draft, shared] if draft_kind == "independent" else [])
