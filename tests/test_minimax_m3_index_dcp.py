# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1's DCP: the index key cache sharded over the TP ranks, a 128-token
block per owner (`atom/model_ops/minimax_m3/index_shards.py`), and its config fold
(`Config.fold_m3_index_dcp`, `minimax_m3.config.index_dcp_refusal`). Pure CPU: the
four ranks are simulated, the all-gather is a concatenation."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.minimax_m3 import index_shards as shard

N = 4  # TP4 == 4 KV heads, DCP4
ENTRY = 128 * N  # tokens a scheduler block spans under the fold


def _kv_slots(entry_table: list[int], positions: np.ndarray) -> np.ndarray:
    """K/V slots over page-128 ids, as the builder writes them for a scheduler
    block of 128 * N tokens: entry e's page j is e * N + j."""
    entries = np.asarray(entry_table)[positions // ENTRY]
    return entries * ENTRY + positions % ENTRY


def test_index_slots_keep_each_key_on_its_owner_only():
    rng = np.random.default_rng(0)
    entry_tables = [rng.permutation(40)[:9].tolist() for _ in range(3)]
    slots, owner_block, entry_of = [], [], []
    for table in entry_tables:
        pos = np.arange(rng.integers(1, 9 * ENTRY))
        slots.append(_kv_slots(table, pos))
        owner_block.append((pos // 128) % N)
        entry_of.append(np.asarray(table)[pos // ENTRY] * 128 + pos % 128)
    kv = torch.from_numpy(np.concatenate(slots + [np.full(5, -1)]))  # + pad rows
    owners = np.concatenate(owner_block + [np.full(5, -1)])
    expect = np.concatenate(entry_of + [np.full(5, -1)])
    seen = np.zeros(kv.shape[0], dtype=np.int64)
    for rank in range(N):
        out = torch.full((kv.shape[0] + 7,), 99, dtype=torch.int64)
        got = shard.index_slot_mapping(kv, N, rank, out=out).numpy()
        assert got.shape[0] == kv.shape[0]
        mine = owners == rank
        # an owned key lands at its entry's row; nothing else is written here
        np.testing.assert_array_equal(got[mine], expect[mine])
        assert (got[~mine] == -1).all()
        seen += got >= 0
    # every real token's key is stored exactly once over the group, pads nowhere
    np.testing.assert_array_equal(seen, (owners >= 0).astype(np.int64))


def test_index_block_table_is_the_entry_on_the_owner():
    entries = torch.tensor([[7, 3, 0], [12, 5, 9]], dtype=torch.int32)
    pages = (entries.repeat_interleave(N, dim=1) * N) + torch.arange(3 * N) % N
    table = shard.index_block_table(pages, N)
    np.testing.assert_array_equal(
        table.numpy(), entries.repeat_interleave(N, dim=1).numpy()
    )
    out = torch.full((4, 20), -7, dtype=torch.int32)
    view = shard.index_block_table(pages, N, out=out)
    assert view.data_ptr() == out.data_ptr()
    np.testing.assert_array_equal(view.numpy(), table.numpy())


def _index_page(entry: int, sub: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The bytes block (entry, sub) holds in a replicated index cache, unique."""
    g = torch.Generator().manual_seed(entry * N + sub)
    return (
        torch.randint(0, 256, (128, 64), dtype=torch.uint8, generator=g),
        torch.randint(0, 256, (128, 8), dtype=torch.uint8, generator=g),
    )


@pytest.mark.parametrize("lens", [[1], [129, 4096, 3 * ENTRY + 1], [ENTRY, 1, 70000]])
def test_gathered_pages_are_the_replicated_cache(lens):
    rng = np.random.default_rng(len(lens))
    num_entries = 400
    width = -(-max(lens) // ENTRY)
    # request 1 shares request 0's first entries (a prefix hit), the rest fresh
    tables = np.zeros((len(lens), width + 2), dtype=np.int32)
    fresh = iter(rng.permutation(num_entries).tolist())
    for i, n in enumerate(lens):
        for e in range(-(-n // ENTRY)):
            tables[i, e] = tables[0, e] if i == 1 and e < 2 else next(fresh)
    # each rank's shard: entry e holds sub-block `rank` of it
    payload = torch.zeros(N, num_entries, 128, 64, dtype=torch.uint8)
    scale = torch.zeros(N, num_entries, 128, 8, dtype=torch.uint8)
    for e in range(num_entries):
        for j in range(N):
            payload[j, e], scale[j, e] = _index_page(e, j)
    plans = [shard.make_index_gather_plan(tables, lens, N, r, "cpu") for r in range(N)]
    rows = plans[0].rows
    assert all(p.rows == rows and torch.equal(p.table, plans[0].table) for p in plans)
    # the all-gather: rank order is owner order
    gathered = torch.cat(
        [shard.pack_index_pages(payload[r], scale[r], plans[r].pack) for r in range(N)]
    )
    got_payload, got_scale = shard.gathered_index_views(gathered)
    assert got_payload.stride()[1:] == (64, 1) and got_scale.stride()[1:] == (8, 1)
    assert got_payload.stride(0) % 16 == 0 and got_scale.stride(0) % 16 == 0
    table = plans[0].table
    for i, n in enumerate(lens):
        for b in range(-(-n // 128)):
            want_payload, want_scale = _index_page(int(tables[i, b // N]), b % N)
            page = int(table[i, b])
            assert torch.equal(got_payload[page], want_payload), (i, b)
            assert torch.equal(got_scale[page], want_scale), (i, b)
    # a rank contributes its largest owner's count, about a quarter of the blocks
    total = sum(-(-n // 128) for n in lens)
    assert rows == max(
        sum(len(range(j, -(-n // 128), N)) for n in lens) for j in range(N)
    )
    assert rows <= -(-total // N) + len(lens)


def test_gather_layout_refuses_a_short_table():
    with pytest.raises(ValueError, match="entries"):
        shard.index_gather_layout(np.zeros((1, 1), np.int32), np.array([ENTRY + 1]), N)


# ---------------------------------------------------------------- config


def _m31_config(**over):
    text = SimpleNamespace(
        architectures=["MiniMaxM3SparseForCausalLM"],
        model_type="minimax_m3",
        num_hidden_layers=60,
        num_key_value_heads=4,
        num_attention_heads=64,
        head_dim=128,
        hidden_size=6144,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": [1] * 60,
            "sparse_index_dim": 128,
            "sparse_block_size": 128,
        },
    )
    draft_text = SimpleNamespace(
        num_hidden_layers=5, num_key_value_heads=4, head_dim=128
    )
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text),
        decode_context_parallel_size=4,
        tensor_parallel_size=4,
        kv_cache_dtype="fp8",
        index_cache_dtype="v4g_fp4",
        kv_cache_block_size=128,
        dcp_config=SimpleNamespace(
            interleave_size=1, indexer_dcp_only=False, enable_query_replication=True
        ),
        kv_transfer_config={},
        prefill_context_parallel_size=1,
        sequence_parallel_size=1,
        pipeline_parallel_size=1,
        enable_dp_attention=False,
        enable_tbo_decode=False,
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_hf_config=draft_text,
            draft_kv_dtype="fp8",
        ),
        index_cache_shards=1,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


GATE = {"gfx": "gfx1250", "sparse_kv_nvfp4": True, "mono": False, "plugin": False}


def test_refusal_admits_the_gfx1250_tp4_stack():
    from atom.models.minimax_m3.config import index_dcp_refusal

    assert index_dcp_refusal(_m31_config(), **GATE) is None
    assert index_dcp_refusal(_m31_config(speculative_config=None), **GATE) is None


@pytest.mark.parametrize(
    "over, gate, words",
    [
        (
            {"tensor_parallel_size": 8, "decode_context_parallel_size": 8},
            {},
            "num_key_value_heads",
        ),
        ({"decode_context_parallel_size": 2}, {}, "must be 4"),
        ({}, {"gfx": "gfx950"}, "gfx1250"),
        ({}, {"sparse_kv_nvfp4": False}, "NVFP4 stack"),
        ({"index_cache_dtype": "fp8"}, {}, "NVFP4 stack"),
        ({"kv_cache_block_size": 256}, {}, "--block-size 128"),
        ({"kv_transfer_config": {"kv_connector": "lmcache_offload"}}, {}, "offload"),
        ({"enable_dp_attention": True}, {}, "dp-attention"),
        ({"enable_tbo_decode": True}, {}, "TBO"),
        ({"pipeline_parallel_size": 2}, {}, "pipeline"),
        ({}, {"mono": True}, "ATOM_MONO_ENABLE=0"),
        ({}, {"plugin": True}, "bridges"),
        ({"speculative_config": SimpleNamespace(method="eagle3")}, {}, "eagle3"),
        (
            {"dspark": SimpleNamespace(draft_window_state=True)},
            {},
            "draft_window_state",
        ),
    ],
)
def test_refusals(over, gate, words):
    from atom.models.minimax_m3.config import index_dcp_refusal

    why = index_dcp_refusal(_m31_config(**over), **{**GATE, **gate})
    assert why is not None and words in why, why


def test_refusal_needs_every_layer_sparse():
    from atom.models.minimax_m3.config import index_dcp_refusal

    cfg = _m31_config()
    cfg.hf_config.text_config.sparse_attention_config["sparse_attention_freq"] = [
        0
    ] * 3 + [1] * 57
    assert "sparse" in index_dcp_refusal(cfg, **GATE)


@pytest.fixture
def gfx1250(monkeypatch):
    """`aiter.jit.utils.chip_info.get_gfx` answering gfx1250 (no aiter on CPU)."""
    chip = types.ModuleType("aiter.jit.utils.chip_info")
    chip.get_gfx = lambda: "gfx1250"
    for name in ("aiter", "aiter.jit", "aiter.jit.utils"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or types.ModuleType(name)
        )
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")


def test_fold_moves_dcp_onto_the_index(gfx1250):
    from atom.config import Config

    cfg = _m31_config()
    Config.fold_m3_index_dcp(cfg)
    assert cfg.index_cache_shards == 4
    assert cfg.kv_cache_block_size == 512
    assert cfg.decode_context_parallel_size == 1
    assert cfg.dcp_config.indexer_dcp_only is True
    assert cfg.dcp_config.enable_query_replication is False
    # idempotent: a folded config has no DCP left to fold
    Config.fold_m3_index_dcp(cfg)
    assert cfg.kv_cache_block_size == 512 and cfg.index_cache_shards == 4
    # the spec-decode gate (MLA's cprr kernel) no longer applies
    Config._check_spec_decode_dcp(cfg)


def test_fold_refuses_rather_than_running_unsharded(gfx1250):
    from atom.config import Config

    cfg = _m31_config(kv_transfer_config={"kv_connector": "lmcache_offload"})
    with pytest.raises(ValueError, match="decode-context-parallel-size 4"):
        Config.fold_m3_index_dcp(cfg)


def test_fold_leaves_other_models_alone(gfx1250):
    from atom.config import Config

    cfg = _m31_config()
    cfg.hf_config.text_config.architectures = ["DeepseekV3ForCausalLM"]
    cfg.hf_config.text_config.model_type = "deepseek_v3"
    Config.fold_m3_index_dcp(cfg)
    assert cfg.decode_context_parallel_size == 4 and cfg.index_cache_shards == 1


# ---------------------------------------------------------------- capacity


def test_kv_bytes_a_token_and_rank(monkeypatch):
    """The capacity arithmetic of the design note: 14,280 B a token on a TP4 rank
    unsharded (block 1,827,840 B), 11,040 sharded (an entry of 512 tokens is
    5,652,480 B, the DEP8 TP1 rank's block)."""
    from atom.models.pp_partition import minimax_m3_stage_kv_costs

    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")
    cfg = _m31_config()
    layers, draft = minimax_m3_stage_kv_costs(cfg)
    assert layers == [216] * 60 and draft == 1320
    assert (sum(layers) + draft) * 128 == 1_827_840
    cfg.index_cache_shards = 4
    layers, draft = minimax_m3_stage_kv_costs(cfg)
    assert layers == [162] * 60 and draft == 1320
    assert (sum(layers) + draft) * 512 == 5_652_480
