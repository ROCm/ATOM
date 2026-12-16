# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import os
import sys
import types
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload import config as offcfg


def _config():
    return SimpleNamespace(
        model="org/model",
        model_tag="org/model",
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        kv_cache_block_size=256,
        tensor_parallel_size=4,
        decode_context_parallel_size=2,
        dcp_config=SimpleNamespace(interleave_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
        ),
        hf_config=SimpleNamespace(
            num_hidden_layers=61,
            num_attention_heads=128,
            num_key_value_heads=16,
            hidden_size=7168,
            head_dim=128,
            kv_head_dim=512,
            index_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            compress_ratios=[4, 128, 0],
            indexer_dtype="fp8",
        ),
    )


def _gdn_config(model_type):
    """`_config()` turned into a GDN hybrid: neither the compressed attention
    the hybrid branch claims nor the latent rank `attn_family` reads as MLA."""
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.kv_lora_rank = None
    config.hf_config.model_type = model_type
    return config


def _lmcache_config():
    return SimpleNamespace(chunk_size=8192)


def test_page_namespace_is_stable_for_equivalent_config():
    first = offcfg.build_page_namespace(_config(), _lmcache_config(), 4)
    second = offcfg.build_page_namespace(
        deepcopy(_config()),
        deepcopy(_lmcache_config()),
        4,
    )

    assert first == second
    assert first.startswith("org/model::atom-page-v")


def test_page_namespace_hashes_a_frontends_stable_speculative_form_even_empty():
    """Supplied, it is what scheduler and workers agree on, empty or not: the
    raw config it stands in for holds per-process fields."""
    first, second = _config(), _config()
    second.speculative_config.num_speculative_tokens = 5
    for config in (first, second):
        config.offload_speculative_config = {}
    assert offcfg.build_page_namespace(
        first, _lmcache_config(), 4
    ) == offcfg.build_page_namespace(second, _lmcache_config(), 4)


def test_page_namespace_stabilises_a_frontends_speculative_form():
    """The frontend's form goes through the same canonical encoding: a dtype
    hashes as its name, and a non-finite value is refused."""
    torch = pytest.importorskip("torch")
    config = _config()
    config.offload_speculative_config = {"dtype": torch.bfloat16}
    offcfg.build_page_namespace(config, _lmcache_config(), 4)
    config.offload_speculative_config = {"acceptance": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        offcfg.build_page_namespace(config, _lmcache_config(), 4)


def test_page_namespace_supports_torch_dtype_in_speculative_config():
    torch = pytest.importorskip("torch")
    config = _config()
    config.speculative_config.draft_model_hf_config = SimpleNamespace(
        torch_dtype=torch.bfloat16
    )

    bf16_namespace = offcfg.build_page_namespace(config, _lmcache_config(), 4)
    config.speculative_config.draft_model_hf_config.torch_dtype = torch.float16
    fp16_namespace = offcfg.build_page_namespace(config, _lmcache_config(), 4)

    assert bf16_namespace != fp16_namespace


@pytest.mark.parametrize(
    "mutate",
    [
        lambda config, cfg: setattr(config, "kv_cache_dtype", "bf16"),
        lambda config, cfg: setattr(config, "index_cache_dtype", "fp4"),
        lambda config, cfg: setattr(config.hf_config, "indexer_dtype", "bf16"),
        lambda config, cfg: setattr(config.hf_config, "kv_head_dim", 576),
        lambda config, cfg: setattr(config.hf_config, "index_head_dim", 160),
        lambda config, cfg: setattr(
            config.hf_config,
            "compress_ratios",
            [4, 64, 0],
        ),
        lambda config, cfg: setattr(config, "kv_cache_block_size", 128),
        lambda config, cfg: setattr(cfg, "chunk_size", 4096),
        lambda config, cfg: setattr(config, "decode_context_parallel_size", 1),
        lambda config, cfg: setattr(
            config.speculative_config,
            "num_speculative_tokens",
            4,
        ),
    ],
    ids=[
        "kv-dtype",
        "effective-index-dtype",
        "index-dtype",
        "kv-head-dim",
        "index-head-dim",
        "compression",
        "block",
        "chunk",
        "dcp",
        "speculative",
    ],
)
def test_page_namespace_changes_for_meaningful_geometry(mutate):
    config = _config()
    cfg = _lmcache_config()
    original = offcfg.build_page_namespace(config, cfg, 4)

    mutate(config, cfg)

    assert offcfg.build_page_namespace(config, cfg, 4) != original


def test_page_namespace_tells_mxfp4_kv_pages_from_fp8_ones():
    plain = offcfg.build_page_namespace(_config(), _lmcache_config(), 4)
    config = _config()
    config.kv_cache_dtype = "fp4"
    assert offcfg.build_page_namespace(config, _lmcache_config(), 4) != plain


def test_page_namespace_changes_when_code_layout_version_changes():
    current = offcfg.build_page_namespace(_config(), _lmcache_config(), 4)
    future = offcfg.build_page_namespace(
        _config(),
        _lmcache_config(),
        4,
        layout_version=offcfg.PAGE_LAYOUT_VERSION + 1,
    )

    assert future != current


def test_page_namespace_separates_explicit_offload_layout_families():
    dense = _config()
    hybrid = deepcopy(dense)
    dense.kv_transfer_config = {"offload_layout": "dense"}
    hybrid.kv_transfer_config = {"offload_layout": "hybrid"}

    assert offcfg.build_page_namespace(
        dense, _lmcache_config(), 4
    ) != offcfg.build_page_namespace(hybrid, _lmcache_config(), 4)


@pytest.mark.parametrize("override", ["typo", True, 1])
def test_unknown_explicit_offload_layout_is_rejected(override):
    config = _config()
    config.kv_transfer_config = {"offload_layout": override}

    with pytest.raises(ValueError, match="unknown offload_layout"):
        offcfg.select_offload_layout(config)


@pytest.mark.parametrize(
    "model_type",
    ["qwen3_next", "qwen3_next_mtp", "qwen3_5_text", "qwen3_5_moe_text"],
)
def test_gdn_linear_model_offload_uses_the_page_image_tier(model_type):
    # The PAGE-image tier already packs `page_unit_views`. Falling through to
    # `dense` would restore KV over a stale slot.
    config = _gdn_config(model_type)

    assert offcfg.select_offload_layout(config) == "qwen"


def _qwen38_config(*, image_input: bool):
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "qwen4_exp"
    config.hf_config.text_config = SimpleNamespace(
        model_type="qwen4_exp_text", num_attention_heads=32
    )
    config.multimodal_config = SimpleNamespace() if image_input else None
    return config


def test_qwen38_offload_uses_the_qwen_tier():
    # Text config, not the wrapper name: `get_hf_text_config` peels it.
    # `dense` must still be refused, or QSA KV comes back over a stale slot.
    config = _qwen38_config(image_input=False)

    assert offcfg.select_offload_layout(config) == "qwen"
    config.kv_transfer_config = {"offload_layout": "dense"}
    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.select_offload_layout(config)


def test_qwen_offload_classes_inherit_the_k3_tier():
    from atom.kv_transfer.offload._offload_common import StateOffloadFace
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
        KimiK3OffloadScheduler,
    )
    from atom.kv_transfer.offload.hybrid.qwen.connector import (
        QwenOffloadConnector,
        QwenOffloadScheduler,
    )

    assert issubclass(QwenOffloadConnector, KimiK3OffloadConnector)
    assert issubclass(QwenOffloadScheduler, KimiK3OffloadScheduler)
    assert issubclass(QwenOffloadScheduler, StateOffloadFace)


@pytest.mark.parametrize(
    "model_type",
    ["qwen3_next", "qwen3_next_mtp", "qwen3_5_text", "qwen3_5_moe_text"],
)
def test_gdn_page_namespace_names_ordinary_mha_pages(model_type):
    # lmcache_mp hashes the PAGE bytes through select_offload_layout. The
    # family name is ``qwen``, which is not a page-mode key, so the pages stay
    # the dense MHA mode. An illegal offload_layout override fails here too.
    config = _gdn_config(model_type)

    namespace = offcfg.build_page_namespace(config, _lmcache_config(), 4)
    assert namespace.startswith("org/model::atom-page-v")
    config.kv_transfer_config = {"offload_layout": "dense"}
    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.build_page_namespace(config, _lmcache_config(), 4)


def test_qwen38_page_namespace_separates_image_input():
    """With image input Qwen3.8 caches `rope_positions` too, so one checkpoint
    stores two byte layouts; a shared tier must not read one as the other."""
    text_only = offcfg.build_page_namespace(
        _qwen38_config(image_input=False), _lmcache_config(), 1
    )
    images = offcfg.build_page_namespace(
        _qwen38_config(image_input=True), _lmcache_config(), 1
    )
    assert text_only != images
    assert text_only == offcfg.build_page_namespace(
        _qwen38_config(image_input=False), _lmcache_config(), 1
    )


def test_qwen38_page_namespace_separates_the_draft_cache_format(monkeypatch):
    """BF16 draft rows under FP8 target rows add `*_draft` PAGE fields; a
    restart that flips the draft format must not read the other block size."""
    config = _qwen38_config(image_input=False)
    monkeypatch.setenv("ATOM_QSA_DRAFT_KV_BF16", "1")
    bf16_draft = offcfg.build_page_namespace(config, _lmcache_config(), 1)
    monkeypatch.setenv("ATOM_QSA_DRAFT_KV_BF16", "0")
    target_draft = offcfg.build_page_namespace(config, _lmcache_config(), 1)
    assert bf16_draft != target_draft


@pytest.mark.parametrize("model_type", [None, "qwen3_5_moe_text"])
def test_draft_cache_format_leaves_other_page_namespaces_unchanged(
    monkeypatch, model_type
):
    config = _config() if model_type is None else _gdn_config(model_type)
    monkeypatch.setenv("ATOM_QSA_DRAFT_KV_BF16", "1")
    before = offcfg.build_page_namespace(config, _lmcache_config(), 4)
    monkeypatch.setenv("ATOM_QSA_DRAFT_KV_BF16", "0")
    assert offcfg.build_page_namespace(config, _lmcache_config(), 4) == before


@pytest.mark.parametrize("model_type", [None, "qwen3_5_moe_text"])
def test_image_input_leaves_other_page_namespaces_unchanged(model_type):
    # Their segment set does not depend on it: keying it would only split a
    # tier that text-only and image servers can share, and orphan what is
    # already stored.
    config = _config() if model_type is None else _gdn_config(model_type)
    before = offcfg.build_page_namespace(config, _lmcache_config(), 4)
    config.multimodal_config = SimpleNamespace()
    assert offcfg.build_page_namespace(config, _lmcache_config(), 4) == before


@pytest.mark.parametrize(
    "model_type",
    ["qwen3_next", "qwen3_next_mtp", "qwen3_5_text", "qwen3_5_moe_text"],
)
def test_gdn_state_tier_is_not_downgraded_to_dense(model_type):
    # An explicit `dense` override must not strip the state tier. Otherwise a
    # KV prefix is restored over a stale slot.
    config = _gdn_config(model_type)
    config.kv_transfer_config = {"offload_layout": "dense"}

    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.select_offload_layout(config)


def test_offload_layout_override_cannot_downgrade_kimi_k3_to_dense():
    # kimi_linear's KDA per-request state is owned only by the kimi_k3 layout;
    # an override to a layout with no tier for it is silent wrong output, so it
    # must be refused rather than silently honoured.
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "kimi_linear"
    config.kv_transfer_config = {"offload_layout": "dense"}

    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.select_offload_layout(config)


@pytest.mark.parametrize(
    ("model_type", "override"), [("kimi_linear", "qwen"), ("qwen3_next", "kimi_k3")]
)
def test_offload_layout_override_cannot_swap_the_two_state_tiers(model_type, override):
    # `qwen` and `kimi_k3` both own a state tier, but each for its own family's
    # state: neither restores the other's, so the swap is refused too.
    config = _gdn_config(model_type)
    config.kv_transfer_config = {"offload_layout": override}

    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.select_offload_layout(config)


def test_offload_layout_override_still_allows_dense_hybrid_choice():
    # The downgrade guard is narrow: dense<->hybrid is a legitimate operator
    # choice (namespace separation), not a recurrent-state downgrade.
    config = _config()  # compress_ratios set -> natural "hybrid"
    config.kv_transfer_config = {"offload_layout": "dense"}
    assert offcfg.select_offload_layout(config) == "dense"


def test_minimax_m2_and_dense_model_types_still_route_to_dense():
    # The refusal must be narrow: a non-GDN model with no compress_ratios is
    # ordinary dense. MiniMax-M2 (standard attention, no NSA index cache) is
    # plain dense; only M3, whose NSA index cache needs its own tier, is carved
    # out to the PAGE-only "m3" layout (see the two tests below).
    for model_type in ("minimax_m2", "llama", None):
        config = _config()
        config.hf_config.compress_ratios = None
        config.hf_config.model_type = model_type
        assert offcfg.select_offload_layout(config) == "dense"


def test_minimax_m3_model_type_routes_to_m3():
    # M3's NSA index cache rides in transfer_tensors.block_regions, which only
    # the PAGE-only "m3" layout sources; `dense` would offload K/V and silently
    # drop the index cache, corrupting restored prefixes.
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "minimax_m3"
    assert offcfg.select_offload_layout(config) == "m3"


@pytest.mark.parametrize("override", ["dense", "hybrid", "kimi_k3"])
def test_minimax_m3_rejects_incompatible_layout_override(override):
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "minimax_m3"
    config.kv_transfer_config = {"offload_layout": override}

    with pytest.raises(ValueError, match="MiniMax-M3 requires offload_layout='m3'"):
        offcfg.select_offload_layout(config)


def test_minimax_m3_accepts_explicit_m3_layout():
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "minimax_m3"
    config.kv_transfer_config = {"offload_layout": "m3"}

    assert offcfg.select_offload_layout(config) == "m3"


def test_minimax_m3_is_detected_by_nested_text_config_model_type():
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "multimodal_wrapper"
    config.hf_config.text_config = SimpleNamespace(model_type="minimax_m3")

    assert offcfg.select_offload_layout(config) == "m3"


def test_minimax_m3_is_detected_by_nested_text_config_architecture():
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "multimodal_wrapper"
    config.hf_config.text_config = SimpleNamespace(
        model_type="minimax_text_01",
        architectures=["MiniMaxM3ForCausalLM"],
    )

    assert offcfg.select_offload_layout(config) == "m3"


def test_minimax_m3_is_detected_by_architecture_name():
    # M3 is identified by architecture name, not a model_type family, so the
    # arch-name path must route to "m3" from the architectures list even when
    # the model_type string does not name M3.
    config = _config()
    config.hf_config.compress_ratios = None
    config.hf_config.model_type = "minimax_text_01"
    config.hf_config.architectures = ["MiniMaxM3ForCausalLM"]
    assert offcfg.select_offload_layout(config) == "m3"


@pytest.mark.parametrize("invalid", [True, 256.0, "256"])
@pytest.mark.parametrize("field", ["block", "chunk", "world", "hf"])
def test_page_namespace_rejects_coerced_integer_geometry(field, invalid):
    config = _config()
    cfg = _lmcache_config()
    world_size = 4
    if field == "block":
        config.kv_cache_block_size = invalid
    elif field == "chunk":
        cfg.chunk_size = invalid
    elif field == "world":
        world_size = invalid
    else:
        config.hf_config.kv_head_dim = invalid

    with pytest.raises(ValueError, match="must be an integer"):
        offcfg.build_page_namespace(config, cfg, world_size)


def test_page_namespace_rejects_numpy_boolean_geometry():
    np = pytest.importorskip("numpy")
    config = _config()
    config.hf_config.kv_head_dim = np.bool_(True)

    with pytest.raises(ValueError, match="must be an integer"):
        offcfg.build_page_namespace(config, _lmcache_config(), 4)


def test_page_namespace_accepts_numpy_integer_geometry():
    np = pytest.importorskip("numpy")
    config = _config()
    config.hf_config.kv_head_dim = np.int64(512)

    assert offcfg.build_page_namespace(config, _lmcache_config(), 4)


def test_unknown_lmcache_override_is_rejected():
    cfg = SimpleNamespace(chunk_size=8192)

    with pytest.raises(ValueError, match="unknown LMCache override"):
        offcfg.apply_extra_overrides(
            cfg,
            {"kv_connector_extra_config": {"lmcache.chunk_szie": 4096}},
        )


def _install_metadata_modules(monkeypatch):
    @dataclass
    class _Metadata:
        model_name: str
        world_size: int
        local_world_size: int
        worker_id: int
        local_worker_id: int
        kv_dtype: object
        kv_shape: tuple
        use_mla: bool
        chunk_size: int
        engine_id: str

    aiter_module = types.ModuleType("aiter")
    aiter_module.dtypes = SimpleNamespace(d_dtypes={"fp8": "torch-fp8"})
    metadata_module = types.ModuleType("lmcache.v1.metadata")
    metadata_module.LMCacheMetadata = _Metadata
    monkeypatch.setitem(sys.modules, "aiter", aiter_module)
    monkeypatch.setitem(sys.modules, "lmcache", types.ModuleType("lmcache"))
    monkeypatch.setitem(sys.modules, "lmcache.v1", types.ModuleType("lmcache.v1"))
    monkeypatch.setitem(sys.modules, "lmcache.v1.metadata", metadata_module)
    return _Metadata


def test_scheduler_and_worker_metadata_share_page_namespace(monkeypatch):
    _install_metadata_modules(monkeypatch)

    scheduler = offcfg.build_lmcache_metadata(_config(), _lmcache_config(), 4, 0)
    worker = offcfg.build_lmcache_metadata(_config(), _lmcache_config(), 4, 3)

    assert scheduler.model_name == worker.model_name
    assert scheduler.worker_id == 0
    assert worker.worker_id == 3


@pytest.mark.parametrize(
    ("world_size", "worker_ids"),
    [(1, [1]), (1, [0, 1]), (4, [4])],
)
def test_lmcache_metadata_rejects_lookup_scope_outside_replica_world(
    monkeypatch,
    world_size,
    worker_ids,
):
    _install_metadata_modules(monkeypatch)
    cfg = _lmcache_config()
    cfg.lookup_server_worker_ids = worker_ids

    with pytest.raises(ValueError) as exc_info:
        offcfg.build_lmcache_metadata(_config(), cfg, world_size, 0)
    expected = (
        "lookup_server_worker_ids must be within the replica-local world "
        f"[0, {world_size})"
    )
    assert expected in str(exc_info.value)


@pytest.mark.parametrize(
    ("world_size", "worker_ids"),
    [(1, []), (1, [0]), (4, [0, 3])],
)
def test_lmcache_metadata_accepts_lookup_scope_within_replica_world(
    monkeypatch,
    world_size,
    worker_ids,
):
    metadata_type = _install_metadata_modules(monkeypatch)
    cfg = _lmcache_config()
    cfg.lookup_server_worker_ids = worker_ids

    metadata = offcfg.build_lmcache_metadata(_config(), cfg, world_size, 0)

    assert isinstance(metadata, metadata_type)
    assert metadata.world_size == world_size
    assert metadata.worker_id == 0


@pytest.mark.parametrize("worker_ids", [0, 3])
def test_lmcache_metadata_rejects_scalar_lookup_scope(monkeypatch, worker_ids):
    _install_metadata_modules(monkeypatch)
    cfg = _lmcache_config()
    cfg.lookup_server_worker_ids = worker_ids

    with pytest.raises(ValueError, match="must be a list or tuple"):
        offcfg.build_lmcache_metadata(_config(), cfg, 4, 0)


def test_lmcache_metadata_rejects_duplicate_lookup_scope(monkeypatch):
    _install_metadata_modules(monkeypatch)
    cfg = _lmcache_config()
    cfg.lookup_server_worker_ids = [0, 0]

    with pytest.raises(ValueError, match="must not contain duplicate"):
        offcfg.build_lmcache_metadata(_config(), cfg, 4, 0)


@pytest.mark.parametrize("kv_dtype", ["fp4", "nvfp4"])
def test_lmcache_metadata_reports_fp4_pages_as_uint8(monkeypatch, kv_dtype):
    import torch

    _install_metadata_modules(monkeypatch)  # its d_dtypes has no FP4 entry
    config = _config()
    config.kv_cache_dtype = kv_dtype
    config.index_cache_dtype = kv_dtype

    metadata = offcfg.build_lmcache_metadata(config, _lmcache_config(), 4, 0)

    assert metadata.kv_dtype is torch.uint8


def test_lmcache_metadata_accepts_tuple_lookup_scope(monkeypatch):
    metadata_type = _install_metadata_modules(monkeypatch)
    cfg = _lmcache_config()
    cfg.lookup_server_worker_ids = (0, 3)

    metadata = offcfg.build_lmcache_metadata(_config(), cfg, 4, 0)

    assert isinstance(metadata, metadata_type)
    assert metadata.world_size == 4


def test_page_namespace_survives_a_worker_normalising_hf_config():
    """Scheduler and worker must hash the same geometry.

    A worker normalises `hf_config` while it builds the model (Kimi-K3 derives
    `head_dim`); the scheduler never builds it. Hashing the live config gave
    them different namespaces, and every `lmcache_mp` lookup missed. `Config`
    snapshots the geometry before the config reaches either process.
    """
    import copy

    shipped = _config()
    shipped.hf_config.head_dim = None
    shipped.offload_page_hf_geometry = offcfg.snapshot_page_hf_geometry(
        shipped.hf_config
    )
    scheduler, worker = copy.deepcopy(shipped), copy.deepcopy(shipped)
    worker.hf_config.head_dim = 192  # what `_normalize_kimi_config` writes

    assert offcfg.build_page_namespace(
        scheduler, _lmcache_config(), 4
    ) == offcfg.build_page_namespace(worker, _lmcache_config(), 4)

    # Without the snapshot the two diverge -- the bug this guards against.
    del scheduler.offload_page_hf_geometry, worker.offload_page_hf_geometry
    assert offcfg.build_page_namespace(
        scheduler, _lmcache_config(), 4
    ) != offcfg.build_page_namespace(worker, _lmcache_config(), 4)


@pytest.mark.parametrize(
    "model_type, compress_ratios", [("deepseek_v4", [4, 128, 0]), ("llama", None)]
)
def test_only_v41_runs_on_its_layout(model_type, compress_ratios):
    """Another model would run the dense codec under V4.1's namespace."""
    config = _config()
    config.hf_config.model_type = model_type
    config.hf_config.compress_ratios = compress_ratios
    config.kv_transfer_config = {"offload_layout": "dsv41"}
    with pytest.raises(ValueError, match="DeepSeek-V4.1's layout"):
        offcfg.select_offload_layout(config)


@pytest.mark.parametrize("override", ["dsv41", "kimi_k3"])
def test_a_state_owning_model_keeps_its_own_layout(override):
    """Another state-owning layout has no tier for this model's state either."""
    config = _gdn_config("qwen3_next")
    config.kv_transfer_config = {"offload_layout": override}
    with pytest.raises(ValueError, match="owns no tier"):
        offcfg.select_offload_layout(config)
    config.kv_transfer_config = {"offload_layout": "qwen"}
    assert offcfg.select_offload_layout(config) == "qwen"


def test_bf16_v41_keeps_the_namespace_hybrid_gave_it(monkeypatch):
    """BF16 PAGE bytes retain their historical layout and namespace.

    Window and candidate-block fields do not change this PAGE format.
    Quantized V4.1 has a separate namespace for its source planes.
    """
    assert offcfg.PAGE_LAYOUT_VERSION == 4

    def namespace(model_type, **fields):
        config = _config()
        config.kv_cache_dtype = "bf16"
        config.hf_config.model_type = model_type
        for name, value in fields.items():
            setattr(config.hf_config, name, value)
        return offcfg.build_page_namespace(config, _lmcache_config(), 4)

    v41 = namespace("deepseek_v41", sliding_window=128, candidate_block_size=8)
    assert v41 == namespace("deepseek_v41", sliding_window=256, candidate_block_size=8)
    assert namespace("llama", compress_ratios=None) == namespace(
        "llama", compress_ratios=None, sliding_window=4096, candidate_block_size=64
    )
    monkeypatch.setattr(offcfg, "select_offload_layout", lambda _config: "hybrid")
    assert v41 == namespace("deepseek_v41", sliding_window=128, candidate_block_size=8)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "fp4"])
def test_v41_persistent_keys_include_the_page_format(monkeypatch, kv_dtype):
    from atom.kv_transfer.offload.kv_store import keys as store_keys
    from atom.kv_transfer.offload.mooncake_store import keys
    from atom.kv_transfer.offload.mp import deployment

    config = _config()
    config.kv_cache_dtype = kv_dtype
    config.hf_config.model_type = "deepseek_v41_text"
    cfg = _lmcache_config()
    world_size = offcfg.lmcache_replica_world_size(config)
    # Old interleaved V4.1 pages used the hybrid PAGE namespace.
    with monkeypatch.context() as legacy:
        legacy.setattr(offcfg, "select_offload_layout", lambda _: "hybrid")
        legacy_page = offcfg.build_page_namespace(config, cfg, world_size)
    monkeypatch.setattr(offcfg, "build_lmcache_config", lambda _: cfg)
    monkeypatch.setattr(store_keys, "kv_storage_formats", lambda _: {"gfx": "gfx950"})

    def namespaces():
        page = offcfg.build_page_namespace(config, cfg, world_size)
        config.kv_transfer_config = {"kv_connector": "lmcache_mp"}
        mp = deployment._model_namespace(config)
        config.kv_transfer_config = {"kv_connector": "mooncake_store"}
        store = keys.store_namespace(config, cfg.chunk_size)
        return {"page": page, "lmcache_mp": mp, "mooncake_store": store}

    current = namespaces()
    with monkeypatch.context() as legacy:
        legacy.setattr(offcfg, "build_page_namespace", lambda *_: legacy_page)
        previous = namespaces()
    # PAGE-only replay has no checkpoint identity to separate versions.
    for name in current:
        assert (current[name] == previous[name]) is (kv_dtype == "bf16"), name


def stub_lmcache_engine_config(monkeypatch):
    """A minimal `lmcache.v1.config.LMCacheEngineConfig` in `sys.modules`, so
    `build_lmcache_config` runs without LMCache; `from_env` reads
    `LMCACHE_CHUNK_SIZE` (default 256)."""

    class EngineConfig:
        chunk_size = 256
        max_local_cpu_size = 5.0
        local_disk = None
        max_local_disk_size = 0.0
        lookup_server_worker_ids = None
        enable_async_loading = False
        enable_p2p = False
        enable_pd = False
        cache_policy = "LRU"
        use_gds = False

        @classmethod
        def from_env(cls):
            cfg = cls()
            cfg.chunk_size = int(os.environ.get("LMCACHE_CHUNK_SIZE", "256"))
            return cfg

    lmcache_config = types.ModuleType("lmcache.v1.config")
    lmcache_config.LMCacheEngineConfig = EngineConfig
    monkeypatch.setitem(sys.modules, "lmcache", types.ModuleType("lmcache"))
    monkeypatch.setitem(sys.modules, "lmcache.v1", types.ModuleType("lmcache.v1"))
    monkeypatch.setitem(sys.modules, "lmcache.v1.config", lmcache_config)


def test_the_state_tier_reads_the_chunk_past_lmcache_mp_transport_options(
    monkeypatch,
):
    """The runbook's LMCache MP config carries `lmcache.mp.*` client options,
    which are no LMCache storage field. The reader drops them as the MP
    deployment does instead of failing. `lmcache_mp` hosts no state tier
    (`_STATE_TIER_BACKENDS`), so BlockManager never calls it there: its one
    caller under that config is the scheduler's anchor floor
    (`ATOM_SCHED_ANCHOR_TIER_CHUNK`), which read no chunk and stayed off."""
    from atom.model_engine import state_offload

    stub_lmcache_engine_config(monkeypatch)
    config = types.SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "lmcache_mp",
            "kv_role": "offload",
            "kv_connector_extra_config": {
                "lmcache.mp.host": "tcp://127.0.0.1",
                "lmcache.mp.port": 5585,
                "lmcache.chunk_size": 1024,
                "lmcache.max_local_cpu_size": 1600,
            },
        }
    )
    assert state_offload.state_tier_chunk_tokens(config) == 1024
    assert state_offload._lmcache_engine_config(config).max_local_cpu_size == 1600
