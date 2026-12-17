# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the dense attention builder's half of the SWA window pool: which
models and engines get it, what it declares and sizes, and the tables the sliding
layers read and write through (`swa_map` -> slot mapping and block tables).

The layers are fake modules carrying the real `PagedAttentionImpl` class, so the
decision reads what a gpt-oss / MiMo-V2 / Llama config builds. The device is a
host tensor, which is all the table arithmetic needs; the kernels that read the
pages are covered on GPU (`tests/test_swa_window_pool_kernel_equiv.py`).
"""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.swa_window_pool import MIN_SWA_PAGES, SWA_POOL_CLASS
from atom.model_ops.attentions.mha_kv_pool import ShuffleLayout, SwaShuffleLayout
from atom.model_ops.attentions.pool_layout.pool_rows import KvGeometry
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    Pool,
    page_entry_bytes,
    plan_pools,
)

with atom_without_aiter() as load:
    aiter_attention = load("atom.model_ops.attentions.aiter_attention")
    triton_mha = load("atom.model_ops.attentions.triton_mha")
    attention_mha = load("atom.model_ops.attention_mha")
    muse_attention = load("atom.models.muse_spark_ps11")
Builder = aiter_attention.AiterAttentionMetadataBuilder
TritonMHAMetadataBuilder = triton_mha.TritonMHAMetadataBuilder
PagedAttentionImpl = attention_mha.PagedAttentionImpl
MuseSparkPs11Attention = muse_attention.MuseSparkPs11Attention

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _kv_dtypes(monkeypatch):
    """`kv_cache_torch_dtype` reads aiter's fp8 dtype, which a CPU host lacks."""
    monkeypatch.setattr(
        aiter_attention,
        "kv_cache_torch_dtype",
        lambda name: torch.uint8 if name == "fp8" else torch.bfloat16,
    )


def _impl(window, cls=PagedAttentionImpl):
    impl = object.__new__(cls)
    impl.sliding_window = window if window else -1
    impl.kv_layout = None
    return impl


class _Attention:
    """What `Attention` shows the pool walk; hashable, as a module is."""

    base_attention = None
    use_mla = False

    def __init__(self, layer_num, heads, head_dim, impl):
        self.layer_num, self.num_kv_heads = layer_num, heads
        self.head_dim, self.impl = head_dim, impl


def _layer(layer_num, *, window, heads=8, head_dim=64, cls=PagedAttentionImpl):
    return _Attention(layer_num, heads, head_dim, _impl(window, cls))


class _Model:
    def __init__(self, layers):
        self.layers = layers

    def modules(self):
        return list(self.layers)


def _gpt_oss(layers=36, window=128, **kw):
    """Even layers slide, odd layers attend to everything (gpt_oss.py)."""
    return _Model(
        [_layer(i, window=window if i % 2 == 0 else None, **kw) for i in range(layers)]
    )


def _config(**kw):
    base = {
        "swa_window_kv_pool": True,
        "kv_cache_dtype": "fp8",
        "kv_transfer_config": {},
        "enable_rapidserve": False,
        "enable_mixed_prefill_decode": False,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "speculative_config": None,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 8192,
        "max_model_len": 131072,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def _builder(model, drafter=None, block_size=16, **cfg):
    runner = SimpleNamespace(
        model=model,
        config=_config(**cfg),
        rank=0,
        block_size=block_size,
        draft_shares_kv_pool=lambda: drafter is not None,
        drafter=SimpleNamespace(model=drafter) if drafter is not None else None,
    )
    builder = object.__new__(Builder)
    builder.model_runner = runner
    builder.block_size = block_size
    builder.block_ratio = 1
    builder._has_sparse_attention = False
    builder.device = torch.device("cpu")
    return builder


# ---------------------------------------------------------------------------------------------------- the decision
def test_a_gpt_oss_shaped_model_gets_a_window_pool():
    builder = _builder(_gpt_oss())
    assert builder.swa_window_tokens() == 128
    assert builder._swa_pool_decision() == (128, None)
    geometries = builder.row_counts()
    swa = KvGeometry(8, 64, SwaShuffleLayout(torch.uint8))
    assert {g.layout.swa_pool if g.layout else False for g in geometries} == {
        True,
        False,
    }
    assert geometries[KvGeometry(8, 64, None)] == 18
    assert (
        sum(n for g, n in geometries.items() if aiter_attention._is_swa_geometry(g))
        == 18
    )
    assert swa.layout.tag == "-swa" and ShuffleLayout(torch.uint8).tag == ""


def test_the_sliding_layers_pool_is_a_state_class_and_the_page_price_halves():
    on = _builder(_gpt_oss())
    off = _builder(_gpt_oss(), swa_window_kv_pool=False)
    page_on, page_off = (page_entry_bytes(b.sub_pool_specs()) for b in (on, off))
    assert off.swa_window_tokens() == 0
    assert page_off == 2 * page_on  # 18 + 18 layers of one geometry -> 18
    [paged, window] = on.sub_pool_specs()
    assert paged.pool is Pool.PAGE
    assert window.pool is Pool.STATE and window.name == SWA_POOL_CLASS
    assert window.entry_bytes == page_on  # the same 18 layers' bytes, per page
    assert on.paged_pool_bytes(10) == 10 * page_on
    assert off.paged_pool_bytes(10) == 10 * page_off
    assert [s.pool for s in off.sub_pool_specs()] == [Pool.PAGE]


def test_the_same_budget_buys_twice_the_blocks_minus_the_window_pool():
    on = _builder(_gpt_oss())
    off = _builder(_gpt_oss(), swa_window_kv_pool=False)
    budget = 200 * GIB
    plan_on = plan_pools(on.sub_pool_specs(), budget, 256)
    plan_off = plan_pools(off.sub_pool_specs(), budget, 256)
    assert plan_on.entries[SWA_POOL_CLASS] >= MIN_SWA_PAGES
    window_bytes = plan_on.reserved_bytes[SWA_POOL_CLASS]
    assert window_bytes < 0.02 * budget  # a window pool is a rounding error
    assert plan_on.paged_entries > 1.95 * plan_off.paged_entries
    assert plan_on.total_reserved_bytes <= budget


def test_a_mimo_shaped_model_keeps_its_two_head_counts_in_two_pools():
    # MiMo-V2-Flash: its sliding layers carry another KV head count than its
    # full layers, so they were a pool of their own already.
    layers = [
        (
            _layer(i, window=128, heads=8, head_dim=192)
            if i % 3
            else _layer(i, window=None, heads=4, head_dim=192)
        )
        for i in range(12)
    ]
    builder = _builder(_Model(layers))
    assert builder.swa_window_tokens() == 128
    counts = builder.row_counts()
    assert counts[KvGeometry(4, 192, None)] == 4
    [swa] = [g for g in counts if aiter_attention._is_swa_geometry(g)]
    assert (swa.num_kv_heads, counts[swa]) == (8, 8)
    [paged, _window] = builder.sub_pool_specs()
    only_full = _builder(
        _Model([layer for layer in layers if layer.impl.sliding_window < 0])
    )
    assert paged.entry_bytes == only_full.sub_pool_specs()[0].entry_bytes


@pytest.mark.parametrize(
    "model, cfg, reason",
    [
        (lambda: _Model([_layer(i, window=None) for i in range(4)]), {}, "no sliding"),
        (
            lambda: _Model([_layer(i, window=128) for i in range(4)]),
            {},
            "no full-attention",
        ),
        (
            lambda: _Model(
                [_layer(0, window=128), _layer(1, window=256), _layer(2, window=None)]
            ),
            {},
            "2 different windows",
        ),
        (
            lambda: _Model(
                [
                    _layer(0, window=128, cls=type("Own", (PagedAttentionImpl,), {})),
                    _layer(1, window=None),
                ]
            ),
            {},
            "Own lays out its own KV",
        ),
        (lambda: _gpt_oss(), {"swa_window_kv_pool": False}, "--no-swa-window-kv-pool"),
        (
            lambda: _gpt_oss(),
            {"kv_transfer_config": {"kv_connector": "x"}},
            "connector",
        ),
        (lambda: _gpt_oss(), {"kv_cache_dtype": "fp4"}, "fp4"),
        (lambda: _gpt_oss(), {"enable_tbo_decode": True}, "two-batch"),
        (lambda: _gpt_oss(), {"pipeline_parallel_size": 2}, "pipeline"),
        (lambda: _gpt_oss(), {"max_model_len": 128}, "whole context"),
    ],
)
def test_what_the_pool_declines(model, cfg, reason, caplog):
    builder = _builder(model(), **cfg)
    window, why = builder._swa_pool_decision()
    assert window == 0 and reason in why
    assert [s.pool for s in builder.sub_pool_specs()] == [Pool.PAGE]
    assert not any(aiter_attention._is_swa_geometry(g) for g in builder.row_counts())


def _muse_spark(cls=MuseSparkPs11Attention):
    """46 sliding layers of 2048 tokens and 16 full-attention ones, 16 KV heads
    of 64 (`muse_spark.py`), all on the Muse paged-attention class."""
    full = set(range(3, 62, 4)) | {61}
    return _Model(
        [
            _layer(
                i,
                window=None if i in full else 2048,
                heads=16,
                cls=cls,
            )
            for i in range(62)
        ]
    )


def test_a_subclass_that_follows_its_pages_gets_the_window_pool():
    assert not PagedAttentionImpl.follows_swa_window_pool
    assert MuseSparkPs11Attention.follows_swa_window_pool
    followed = type("Follows", (PagedAttentionImpl,), {"follows_swa_window_pool": True})
    builder = _builder(
        _Model([_layer(0, window=128, cls=followed), _layer(1, window=None)])
    )
    assert builder._swa_pool_decision() == (128, None)
    # a subclass of it that does not say so is declined like any other
    inherits = type("Inherits", (PagedAttentionImpl,), {})
    builder = _builder(
        _Model([_layer(0, window=128, cls=inherits), _layer(1, window=None)])
    )
    assert "Inherits lays out its own KV" in builder._swa_pool_decision()[1]


@pytest.mark.parametrize("kv_cache_dtype", ["bf16", "fp8"])
def test_a_muse_spark_shaped_model_gets_a_window_pool(kv_cache_dtype):
    cls = MuseSparkPs11Attention if kv_cache_dtype == "fp8" else PagedAttentionImpl
    config = {
        "kv_cache_dtype": kv_cache_dtype,
        "block_size": 256,
        "max_model_len": 32768,
    }
    builder = _builder(_muse_spark(cls), **config)
    assert builder._swa_pool_decision() == (2048, None)
    counts = builder.row_counts()
    [swa] = [g for g in counts if aiter_attention._is_swa_geometry(g)]
    assert (swa.num_kv_heads, swa.head_dim, counts[swa]) == (16, 64, 46)
    [full] = [g for g in counts if not aiter_attention._is_swa_geometry(g)]
    assert (full.num_kv_heads, full.head_dim, counts[full]) == (16, 64, 16)
    [paged, window] = builder.sub_pool_specs()
    off = _builder(_muse_spark(cls), swa_window_kv_pool=False, **config)
    # 62 layers of a block become 16: the same budget buys 3.9x the blocks
    assert page_entry_bytes(off.sub_pool_specs()) == pytest.approx(
        62 / 16 * page_entry_bytes([paged])
    )
    assert window.pool is Pool.STATE


def test_a_muse_spark_block_the_kernel_does_not_read_is_declined():
    builder = _builder(_muse_spark(), block_size=64, max_model_len=32768)
    builder.block_ratio = 4
    assert "kernel" in builder._swa_pool_decision()[1]


def test_a_block_that_is_not_the_kernels_block_is_declined():
    builder = _builder(_gpt_oss())
    builder.block_ratio = 4
    assert "kernel" in builder._swa_pool_decision()[1]


def test_a_sliding_layer_in_the_draft_is_declined():
    builder = _builder(_gpt_oss(), drafter=_Model([_layer(100, window=128)]))
    assert "draft" in builder._swa_pool_decision()[1]
    # a draft that attends to everything rides the target's pool as before
    builder = _builder(_gpt_oss(), drafter=_Model([_layer(100, window=None)]))
    assert builder.swa_window_tokens() == 128
    assert builder.row_counts()[KvGeometry(8, 64, None)] == 19


def test_a_builder_subclass_is_not_the_dense_builder():
    sub = type("Sub", (Builder,), {})
    builder = object.__new__(sub)
    builder.__dict__.update(_builder(_gpt_oss()).__dict__)
    assert "not the dense builder" in builder._swa_pool_decision()[1]


def test_the_unified_attention_builder_admits_the_pool():
    builder = object.__new__(TritonMHAMetadataBuilder)
    builder.__dict__.update(_builder(_gpt_oss()).__dict__)
    assert builder._swa_pool_decision()[1] is None
    # a subclass of it that does not say so is still declined
    sub = type("Sub", (TritonMHAMetadataBuilder,), {})
    builder = object.__new__(sub)
    builder.__dict__.update(_builder(_gpt_oss()).__dict__)
    assert "not the dense builder" in builder._swa_pool_decision()[1]


def test_the_decision_is_logged_once_for_a_model_with_sliding_layers(caplog):
    caplog.set_level("INFO", logger="atom")
    builder = _builder(_gpt_oss(), kv_transfer_config={"kv_connector": "x"})
    builder.swa_window_tokens(), builder.swa_window_tokens()
    assert sum("SWA window pool off" in r.message for r in caplog.records) == 1
    caplog.clear()
    _builder(_Model([_layer(0, window=None)])).swa_window_tokens()
    assert not caplog.records  # a model without sliding layers is not told


# ---------------------------------------------------------------------------------------------------- the tables
BS = 16
MAX_BS = 6
COLS = 160
TOKENS = 96


def _with_tables(blocks=300):
    builder = _builder(_gpt_oss())
    builder.max_bs = MAX_BS
    builder.block_table_cols = COLS
    builder.max_num_batched_tokens = TOKENS
    builder._allocate_swa_tables(blocks)
    return builder


def test_the_table_buffers_are_allocated_once_and_the_map_per_pool():
    builder = _with_tables()
    tables, slots, smap = (
        builder._swa_block_tables,
        builder._swa_slots,
        builder._swa_map,
    )
    assert smap.shape == (300,) and not smap.any()  # every block on the scratch page
    builder._allocate_swa_tables(500)  # a wake at another size
    assert builder._swa_map.shape == (500,)
    assert builder._swa_block_tables is tables and builder._swa_slots is slots


def _meta(tables, slots, max_seqlen_k):
    return SimpleNamespace(
        block_tables=torch.as_tensor(tables, dtype=torch.int32),
        slot_mapping=torch.as_tensor(slots, dtype=torch.int64),
        max_seqlen_k=max_seqlen_k,
        slot_mapping_swa=None,
        block_tables_swa=None,
    )


def test_slots_and_tables_go_through_the_map_and_padding_stays_unwritten():
    builder = _with_tables()
    ids = np.array([5, 9, 200], dtype=np.int32)
    pages = np.array([3, 7, 11], dtype=np.int32)
    builder._swa_apply_assign(SimpleNamespace(swa_assign=(ids, pages)))
    assert builder._swa_map[[5, 9, 200]].tolist() == [3, 7, 11]
    tables = [[5, 9, 200, 0], [9, 9, 5, 0]]
    slots = [5 * BS + 2, 9 * BS + 15, 200 * BS, -1]
    meta = _meta(tables, slots, max_seqlen_k=3 * BS)
    builder._swa_expand(meta)
    assert meta.slot_mapping_swa.tolist() == [3 * BS + 2, 7 * BS + 15, 11 * BS, -1]
    got = meta.block_tables_swa
    assert got.shape == (2, COLS)
    assert got[:, :4].tolist() == [[3, 7, 11, 0], [7, 7, 3, 0]]
    # the buffers are the persistent ones, so a replayed graph reads this step's
    assert meta.slot_mapping_swa.data_ptr() == builder._swa_slots.data_ptr()
    assert got.data_ptr() == builder._swa_block_tables.data_ptr()
    # an assignment of None leaves the map as it was
    builder._swa_apply_assign(SimpleNamespace(swa_assign=None))
    assert builder._swa_map[5].item() == 3


def test_a_stale_entry_is_still_a_page_of_the_pool():
    """What a masked or never-pruned read of a block outside the window sees."""
    builder = _with_tables()
    builder._swa_apply_assign(
        SimpleNamespace(swa_assign=(np.array([1], np.int32), np.array([42], np.int32)))
    )
    meta = _meta([[1, 2, 3]], [1 * BS], max_seqlen_k=3 * BS)
    builder._swa_expand(meta)
    # blocks 2 and 3 were never assigned: they read the scratch page 0, which
    # exists and holds finite bytes; no table entry is out of the pool
    assert meta.block_tables_swa[0, :3].tolist() == [42, 0, 0]


def test_the_tables_are_built_only_as_wide_as_the_longest_context():
    builder = _with_tables()
    builder._swa_block_tables.fill_(-7)
    meta = _meta([[1] * COLS], [0], max_seqlen_k=2 * BS)
    builder._swa_expand(meta)
    assert (meta.block_tables_swa[0, :3] == 0).all()  # ceil(ctx / block) + 1 columns
    assert (meta.block_tables_swa[0, 3:] == -7).all()


def test_a_prefill_without_tables_still_gets_its_slots():
    builder = _with_tables()
    meta = _meta([[1]], [4], max_seqlen_k=8)
    meta.block_tables = None
    builder._swa_expand(meta)
    assert meta.slot_mapping_swa.tolist() == [4]
    assert meta.block_tables_swa is None


def test_without_a_pool_the_step_is_untouched():
    builder = _builder(_gpt_oss(), swa_window_kv_pool=False)
    meta = _meta([[1]], [4], max_seqlen_k=8)
    builder._swa_apply_assign(SimpleNamespace(swa_assign=None))
    builder._swa_expand(meta)
    assert meta.slot_mapping_swa is None and meta.block_tables_swa is None


# ---------------------------------------------------------------------------------------------------- the whole chain
class _Chain:
    """BlockManager -> `swa_assign` -> builder tables -> a fake cache read by the
    tables, for several rows at once: a window layer's view of what it wrote."""

    def __init__(self, window, block, blocks=240, pages=96):
        self.window, self.block = window, block
        cfg = MockConfig(
            num_kvcache_blocks=blocks,
            kv_cache_block_size=block,
            enable_prefix_caching=True,
            max_model_len=2048,
            pool_entries={SWA_POOL_CLASS: pages},
            swa_window_tokens=window,
        )
        self.bm = BlockManager(cfg)
        self.builder = _with_tables(blocks)
        self.builder.model_runner.block_size = block
        self.builder.max_num_batched_tokens = 512
        self.builder._swa_slots = torch.zeros(512, dtype=torch.int64)
        self.mem = {}

    def step(self, rows):
        """rows: [(seq, start, end)], one forward."""
        bm, block = self.bm, self.block
        assign = bm.swa_prepare(rows)
        self.builder._swa_apply_assign(SimpleNamespace(swa_assign=assign))
        slots, tables, lens = [], [], []
        for seq, start, end in rows:
            table = list(seq.block_table)
            tables.append(table + [0] * (COLS - len(table)))
            slots += [table[p // block] * block + p % block for p in range(start, end)]
            lens.append(end)
        meta = _meta(tables, slots, max(lens))
        self.builder._swa_expand(meta)
        i = 0
        for seq, start, end in rows:
            for pos in range(start, end):
                self.mem[meta.slot_mapping_swa[i].item()] = seq.token_ids[pos]
                i += 1
        for row, (seq, start, end) in enumerate(rows):
            for q in range(start, end):
                for k in range(max(0, q - self.window + 1), q + 1):
                    page = meta.block_tables_swa[row, k // block].item()
                    got = self.mem.get(page * block + k % block)
                    assert got == seq.token_ids[k], (row, q, k, got)


@pytest.mark.parametrize("window,block", [(128, 16), (32, 8), (64, 4)])
def test_two_rows_chunked_prefill_and_decode_read_their_windows_through_the_tables(
    window, block, seq_factory
):
    chain = _Chain(window, block)
    rnd = random.Random(window)
    a = seq_factory(list(range(1000, 1000 + 4 * window + 5)), block_size=block)
    b = seq_factory(list(range(5000, 5000 + 3 * window + 9)), block_size=block)
    for seq in (a, b):
        assert chain.bm.can_allocate(seq) >= 0
        chain.bm.allocate(seq)
    chunk = window // 2 + 3
    pos = {a: 0, b: 0}
    while any(pos[s] < s.num_prompt_tokens for s in (a, b)):
        rows = []
        for seq in (a, b):
            if pos[seq] < seq.num_prompt_tokens:
                end = min(seq.num_prompt_tokens, pos[seq] + chunk)
                rows.append((seq, pos[seq], end))
                pos[seq] = end
        chain.step(rows)
    for _ in range(2 * window):
        rows = []
        for seq in (a, b):
            seq.append_token(rnd.randrange(10**6, 2 * 10**6))
            chain.bm.may_append(seq)
            n = seq.num_tokens
            rows.append((seq, n - 1, n))
        chain.step(rows)
    for seq in (a, b):
        chain.bm.deallocate(seq)
    assert chain.bm.swa.num_pinned == 0
