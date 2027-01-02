# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Admission gates and exact production owner accounting.

The empty-rank and per-forward checks of the runtime model, whose paged cache
reaches AITER, are in tests/gpu/attentions/deepseek_v41/test_runtime_contract.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.models.deepseek_v41.config import (
    normalize_hf_config,
    validate_runtime_config,
    validate_tbo_parallelism,
)
from atom.models.deepseek_v41.mono.config import atom_refusal, config_refusal
from atom.mono.runtime import deployment


@pytest.mark.parametrize("replay, expected", [(True, [19]), (False, [19, 20, 39])])
def test_model_eplb_boundary_and_collection(replay, expected):
    from aiter_stub import atom_without_aiter

    # Exercise the real model and collector on CPU, with only external GPU
    # kernel imports substituted, as the model-op CPU tests do.
    with atom_without_aiter() as load:
        model_cls = load("atom.models.deepseek_v41.runtime").DeepseekV41RuntimeModel
        collect_ep_moe_layers = load("atom.model_ops.eplb").collect_ep_moe_layers
        model = model_cls.__new__(model_cls)
        torch.nn.Module.__init__(model)
        model.replay, model.decoder_start = replay, 20
        model.layers = torch.nn.ModuleList()
        for layer_id in (19, 20, 39):
            layer = torch.nn.Module()
            layer.layer_id, layer.use_ep = layer_id, True
            layer.w13_weight = torch.zeros(1)
            layer.w2_weight = torch.zeros(1)
            model.layers.append(layer)
        assert model.eplb_layer_end == (20 if replay else None)
        assert sorted(collect_ep_moe_layers(model)) == expected


@pytest.mark.parametrize(
    "requested, unsupported, expected",
    [(True, False, 20), (False, False, None), (True, True, None)],
)
def test_runtime_decides_eplb_layout_before_allocating_layers(
    monkeypatch, requested, unsupported, expected
):
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        runtime = load("atom.models.deepseek_v41.runtime")
        captured = []

        def construct_model(model, hf_config, **kwargs):
            torch.nn.Module.__init__(model)
            captured.append(kwargs["eplb_layer_end"])
            model.layers = torch.nn.ModuleList()

        monkeypatch.setattr(
            runtime.DeepseekV41MultimodalModel, "__init__", construct_model
        )
        monkeypatch.setattr(
            runtime.DeepseekV41RuntimeModel, "_build_replay_stages", lambda *args: None
        )
        monkeypatch.setattr(runtime, "_Backbone", lambda **kwargs: torch.nn.Identity())
        hf = SimpleNamespace(
            num_hidden_layers=40,
            kv_source_layer_ids=[2, 8, 14, 20],
            engram_layer_ids=[39] if unsupported else [1, 14],
        )
        config = SimpleNamespace(
            hf_config=hf,
            enable_decoder_swa_bounded_replay=requested,
            max_model_len=8192,
            online_quant_config=None,
            compilation_config=SimpleNamespace(static_forward_context={}),
        )
        model = runtime.DeepseekV41RuntimeModel(config)
        assert captured == [expected]
        assert model.eplb_layer_end == expected


def test_mono_eplb_refusal_is_cpu_tested(monkeypatch):
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "0")
    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    config = runtime_config(
        hf_config=normalize_hf_config(json.loads(fixture.read_text())),
        enable_expert_parallel=False,
        is_multinode_tp=False,
    )
    assert config_refusal(config) is None
    assert atom_refusal(config) is None
    config.eplb_enable = True
    config.eplb_config = SimpleNamespace(
        num_redundant_experts=0, include_draft_layers=False
    )
    assert config_refusal(config) is None
    assert atom_refusal(config) is None
    # ATOM's MoE kernel's constraint alone: the shared premises still hold
    for redundant in (1, 8):
        config.eplb_config = SimpleNamespace(
            num_redundant_experts=redundant, include_draft_layers=False
        )
        assert config_refusal(config) is None
        assert atom_refusal(config) == "EPLB with redundant experts"
    # EPLB on decode load: the mono MoE records no expert load, so neither
    # mono path serves (the steps it served would commit empty load)
    config.eplb_config = SimpleNamespace(
        num_redundant_experts=0, include_draft_layers=False
    )
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    assert "ATOM_EPLB_DECODE_STATS" in config_refusal(config)
    config.eplb_enable = False
    assert config_refusal(config) is None


def test_mono_refuses_eplb_on_the_draft_layers(monkeypatch):
    """EPLB on the draft's MoE layers moves the draft's experts between
    slots; the mono draft MoE routes in load order, so mono is refused while
    both are on, and admitted when either is off."""
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "0")
    monkeypatch.delenv("ATOM_EPLB_DECODE_STATS", raising=False)
    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    config = runtime_config(
        hf_config=normalize_hf_config(json.loads(fixture.read_text())),
        enable_expert_parallel=False,
        is_multinode_tp=False,
    )
    for enable, draft, refused in (
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ):
        config.eplb_enable = enable
        config.eplb_config = SimpleNamespace(
            num_redundant_experts=0, include_draft_layers=draft
        )
        why = config_refusal(config)
        if refused:
            assert why is not None and "include_draft_layers" in why
        else:
            assert why is None


def test_mono_refuses_megamoe_only_under_weight_updates(monkeypatch):
    """MegaMoE's routed experts are its own copies, which a rollout sync does
    not rewrite: the layer-kernel path refuses them under a runner that takes
    weight updates, by name, and serves them under any other."""
    import atom.models.deepseek_v41.mono.config as mono_config

    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "0")
    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    config = runtime_config(
        hf_config=normalize_hf_config(json.loads(fixture.read_text())),
        enable_expert_parallel=False,
        is_multinode_tp=False,
        moe_backend="mega",
    )
    monkeypatch.setattr(mono_config, "_takes_weight_updates", lambda c: False)
    assert atom_refusal(config) is None
    monkeypatch.setattr(mono_config, "_takes_weight_updates", lambda c: True)
    assert atom_refusal(config) == (
        "MegaMoE's routed expert copies under rollout weight updates"
    )
    config.moe_backend = "standard"
    assert atom_refusal(config) is None


def test_production_geometry_has_only_four_global_owners():
    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    config = normalize_hf_config(json.loads(fixture.read_text()))
    geo = V41PoolGeometry(
        config.num_hidden_layers,
        tuple(
            (owner, config.compress_ratios[owner])
            for owner in config.kv_source_layer_ids
        ),
        32,
        config.sliding_window,
        config.head_dim,
        config.index_head_dim,
    )
    assert geo.owners == ((2, 2), (8, 2), (14, 2), (20, 1))
    # Every owner has a compressor ring, ratio-1 included: the width is the
    # widest owner's pool window plus speculative slack, so one field serves
    # both ratios rather than one per ratio.
    assert geo.compress_owners == (2, 8, 14, 20)
    assert geo.compress_ring_slots == 2
    # One field per owner: the index rows are a region of their own, bought
    # with the page and addressed by the same block id.
    assert len(geo.page_fields) == 4
    assert geo.page_bytes == 32 * (3 / 2 + 1) * 512 * 2
    # 132 B per index row: 128 of data and one FP32 scale, the preshuffled
    # block divided by the 16 rows it names.
    assert geo.paged_bytes == 32 * (3 / 2 + 1) * (512 * 2 + 132)
    assert sum(f.bytes_per_entry for f in geo.state_fields) <= geo.state_bytes
    assert geo.state_fields[0].layers == 40
    # Rings and cursor are checkpointed; the compressor tails are not.
    assert [f.name for f in geo.state_fields if f.in_checkpoint] == [
        "window",
        "cursor",
    ]


def runtime_config(**overrides):
    fields = {
        "enforce_eager": True,
        "compilation_config": SimpleNamespace(level=0),
        "speculative_config": None,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "enable_dp_attention": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "kv_transfer_config": None,
        "enable_rapidserve": False,
        "plugin_config": None,
        "online_quant_config": None,
        "eplb_enable": False,
        "moe_backend": "standard",
        "kv_cache_dtype": "bf16",
        "index_cache_dtype": "fp8",
        "kv_cache_block_size": 16,
        "tensor_parallel_size": 4,
        "enable_expert_parallel": True,
        "hf_config": SimpleNamespace(sliding_window=128),
        "enable_encoder_swa_bounded_replay": False,
    }
    fields.update(overrides)
    vars(fields["hf_config"]).setdefault("fp4ptpc", False)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "override",
    [
        {"enforce_eager": False},
        {"compilation_config": SimpleNamespace(level=2)},
        {"speculative_config": SimpleNamespace(method="mtp", num_speculative_tokens=5)},
        {"pipeline_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        {"decode_context_parallel_size": 2},
        {"parallel_config": SimpleNamespace(data_parallel_size=2)},
        {"enable_tbo_decode": True},
        {"kv_transfer_config": {"connector": "moriio"}},
        {"enable_rapidserve": True},
        {"online_quant_config": {}},
        {"kv_cache_dtype": "fp16"},
        {"index_cache_dtype": "bf16"},
        {"kv_cache_block_size": 3},
        # a hit's one-PAGE rebuild would not cover the window
        {"enable_encoder_swa_bounded_replay": True},
    ],
)
def test_unimplemented_modes_fail_before_loading(override):
    validate_runtime_config(runtime_config())
    with pytest.raises(ValueError):
        validate_runtime_config(runtime_config(**override))


def test_mp_store_and_mooncake_are_the_kv_transfers_admitted():
    validate_runtime_config(
        runtime_config(kv_transfer_config={"kv_connector": "lmcache_mp"})
    )
    validate_runtime_config(
        runtime_config(
            kv_transfer_config={"kv_connector": "mooncake_store"},
            enable_encoder_swa_bounded_replay=True,
            kv_cache_block_size=256,
        )
    )
    # The Store's PAGE-only load is sound only where a hit's state is replayed.
    with pytest.raises(ValueError, match="Mooncake Store without encoder SWA"):
        validate_runtime_config(
            runtime_config(kv_transfer_config={"kv_connector": "mooncake_store"})
        )
    for role in ("kv_producer", "kv_consumer"):
        validate_runtime_config(
            runtime_config(
                kv_transfer_config={"kv_connector": "mooncake", "kv_role": role}
            )
        )
    # Mooncake's implicit producer default would escape producer detection.
    with pytest.raises(ValueError, match="without an explicit kv_role"):
        validate_runtime_config(
            runtime_config(kv_transfer_config={"kv_connector": "mooncake"})
        )
    # The shared UMBP L1 pool, like the Store, moves PAGEs and replays state.
    umbp_pool = {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": "unix:///unused"},
    }
    validate_runtime_config(
        runtime_config(
            kv_transfer_config=umbp_pool,
            enable_encoder_swa_bounded_replay=True,
            kv_cache_block_size=256,
        )
    )
    with pytest.raises(ValueError, match="shared UMBP L1 pool without encoder SWA"):
        validate_runtime_config(runtime_config(kv_transfer_config=umbp_pool))
    # The UMBP offload tier stores PAGEs like the Store: `umbp_pool` with
    # share_ratio=0, which the factory resolves to it.
    umbp_offload = {
        "kv_connector": "umbp_pool",
        "kv_role": "offload",
        "kv_connector_extra_config": {
            "address": "unix:///unused",
            "share_ratio": 0,
        },
    }
    validate_runtime_config(
        runtime_config(
            kv_transfer_config=umbp_offload,
            enable_encoder_swa_bounded_replay=True,
            kv_cache_block_size=256,
        )
    )
    with pytest.raises(ValueError, match="UMBP offload .*bounded replay"):
        validate_runtime_config(runtime_config(kv_transfer_config=umbp_offload))
    # The resolved backend decides: the same pool config with a share is the
    # pool, so its refusal is the pool's and the offload's is not raised.
    shared = {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": "unix:///unused", "share_ratio": 0.5},
    }
    with pytest.raises(ValueError, match="shared UMBP L1 pool without encoder SWA"):
        validate_runtime_config(runtime_config(kv_transfer_config=shared))
    # An offload tier beside Mooncake P/D is not admitted for V4.1.
    with pytest.raises(ValueError, match="KV transfer other than"):
        validate_runtime_config(
            runtime_config(
                kv_transfer_config={
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                        {**umbp_offload},
                    ],
                },
                enable_encoder_swa_bounded_replay=True,
                kv_cache_block_size=256,
            )
        )
    for connector in ("lmcache_offload", "moriio"):
        with pytest.raises(
            ValueError,
            match="KV transfer other than lmcache_mp, mooncake_store, mooncake, "
            "umbp_pool",
        ):
            validate_runtime_config(
                runtime_config(kv_transfer_config={"kv_connector": connector})
            )
    # MoRIIO is admitted with `moriio_backend` fabric, an explicit `kv_role`,
    # and consumer `moriio_mode` `write`; under `multi`, a V4.1 P/D producer
    # composes with `lmcache_mp` or `mooncake_store` except `moriio` fabric
    # alongside `lmcache_mp` (CUDA IPC), while RDMA MoRIIO and consumer `read`
    # mode stay refused.
    fab = {"kv_connector": "moriio", "moriio_backend": "fabric"}
    cons = {**fab, "kv_role": "kv_consumer"}
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ATOM_MORIIO_MODE", raising=False)
        validate_runtime_config(
            runtime_config(kv_transfer_config={**fab, "kv_role": "kv_producer"})
        )
        validate_runtime_config(
            runtime_config(kv_transfer_config={**cons, "moriio_mode": "write"})
        )
        for bad_cfg, pattern in (
            (cons, "moriio_mode='write'"),
            ({**cons, "moriio_mode": "read"}, "moriio_mode='write'"),
            (fab, "without an explicit kv_role"),
            (
                {
                    "kv_connector": "multi",
                    "connectors": [
                        {**fab, "kv_role": "kv_producer"},
                        {"kv_connector": "lmcache_mp"},
                    ],
                },
                (
                    r"moriio with moriio_backend fabric alongside lmcache_mp "
                    r"\(FabricPoolMemory cannot be exported over CUDA IPC\)"
                ),
            ),
        ):
            with pytest.raises(ValueError, match=pattern):
                validate_runtime_config(runtime_config(kv_transfer_config=bad_cfg))
        mp.setenv("ATOM_MORIIO_MODE", "write")
        validate_runtime_config(runtime_config(kv_transfer_config=cons))
        mp.setenv("ATOM_MORIIO_MODE", "read")
        with pytest.raises(ValueError, match="moriio_mode='write'"):
            validate_runtime_config(
                runtime_config(kv_transfer_config={**cons, "moriio_mode": "write"})
            )
    # `multi` admits one V4.1 P/D leg plus `lmcache_mp` or `mooncake_store`.
    with pytest.raises(
        ValueError,
        match=(
            r"multi: one of mooncake or moriio with moriio_backend fabric "
            r"plus lmcache_mp or mooncake_store"
        ),
    ):
        validate_runtime_config(
            runtime_config(kv_transfer_config={"kv_connector": "multi"})
        )
    with pytest.raises(ValueError, match="RapidServe"):
        validate_runtime_config(
            runtime_config(
                kv_transfer_config={"kv_connector": "lmcache_mp"},
                enable_rapidserve=True,
            )
        )


def vllm_plugin_config(**overrides):
    """A config the way the vLLM plugin builds one for V4.1.

    `plugin_config.is_vllm` is what distinguishes it from the other plugin
    backends, which still have no V4.1 bridge; `kv_cache_block_size` is 256
    because that is the PAGE size `atom.config` forces for this model and the
    proxy layer's block size on the vLLM side.
    """
    fields = {
        "plugin_config": SimpleNamespace(is_vllm=True),
        "enable_prefix_caching": False,
        "kv_cache_block_size": 256,
    }
    fields.update(overrides)
    return runtime_config(**fields)


def test_vllm_plugin_text_path_is_admitted():
    validate_runtime_config(vllm_plugin_config())


@pytest.mark.parametrize(
    "override",
    [
        # DSpark is admitted (see the test below); every other method still
        # has no driver on this path.
        {
            "speculative_config": SimpleNamespace(
                method="eagle3", num_speculative_tokens=5
            )
        },
    ],
)
def test_vllm_plugin_refuses_what_the_bridge_cannot_drive(override):
    with pytest.raises(ValueError):
        validate_runtime_config(vllm_plugin_config(**override))


def test_vllm_plugin_admits_dspark_speculation():
    """vLLM owns the DSpark draft; the bridge owes only the CSA2 state a
    verification step leaves behind, which it now stages and commits."""
    validate_runtime_config(
        vllm_plugin_config(
            speculative_config=SimpleNamespace(
                method="dspark", num_speculative_tokens=5, model=None
            ),
            # What `--kv-cache-dtype auto` resolves to for this model; the
            # draft's own `fp8_ds_mla` lives in vLLM's speculative config, not
            # here, because the two pools no longer share a CacheConfig.
            kv_cache_dtype="bf16",
            # The native DSpark knobs this gate reads; their defaults are off,
            # and the dynamic-schedule branch below them is a native concern.
            dspark=SimpleNamespace(
                confidence_schedule=None, ragged=False, calibration_profile=None
            ),
        )
    )


def test_plugin_mode_is_not_refused_by_the_model_validator():
    """Which frontend is driving is not this validator's question.

    It used to refuse plugin mode outright, then refuse everything except
    vLLM. Both are statements about frontends living in the model's own
    validator, where every other entry names a capability. The vLLM-specific
    refusals are in `atom.plugin.vllm.platform`, and no other plugin backend
    registers V4.1 at all -- so this gate guarded no reachable configuration
    while reading as though it did.

    The validator does not read `is_vllm` at all; the plugin's transport and
    speculation gates are in `atom.plugin.vllm.platform` too.
    """
    validate_runtime_config(
        runtime_config(plugin_config=SimpleNamespace(is_vllm=False))
    )
    validate_runtime_config(vllm_plugin_config())


@pytest.mark.parametrize("cache_dtype", ["bf16", "fp4"])
@pytest.mark.parametrize("graph", [False, True])
def test_supported_cache_and_piecewise_graph_modes(cache_dtype, graph):
    """The main pool takes either format against the one index plane."""
    from atom.config import CUDAGraphMode

    validate_runtime_config(
        runtime_config(
            kv_cache_dtype=cache_dtype,
            index_cache_dtype="fp8",
            enforce_eager=not graph,
            compilation_config=SimpleNamespace(
                level=0, cudagraph_mode=CUDAGraphMode.TR_HYBRID
            ),
        )
    )


@pytest.mark.parametrize("index_dtype", ["bf16", "fp8_e4m3"])
def test_an_index_plane_other_than_fp8_or_fp4_is_refused(index_dtype):
    """The paged scorer reads FP8 or FP4 and nothing else.

    A plane stored otherwise has no reader, which is a load-time refusal and
    not a slower path.
    """
    with pytest.raises(ValueError, match="index plane other than fp8 or fp4"):
        validate_runtime_config(runtime_config(index_cache_dtype=index_dtype))


@pytest.mark.parametrize("index_dtype", ["fp8", "fp4"])
def test_an_fp8_or_fp4_index_plane_is_admitted(index_dtype):
    validate_runtime_config(runtime_config(index_cache_dtype=index_dtype))


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8", "fp4"])
def test_native_dspark_passes_production_admission(
    graph, dynamic, tp_size, level, kv_dtype
):
    from atom.config import CUDAGraphMode, DSparkConfig

    value = runtime_config(
        model="/model",
        tensor_parallel_size=tp_size,
        kv_cache_dtype=kv_dtype,
        enable_expert_parallel=False,
        enforce_eager=not graph,
        compilation_config=SimpleNamespace(
            level=level,
            cudagraph_mode=(
                CUDAGraphMode.FULL if level == 3 else CUDAGraphMode.TR_HYBRID
            ),
        ),
        hf_config=SimpleNamespace(),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            model="/model",
            synthetic_acceptance_rates=None,
        ),
        dspark=DSparkConfig(
            confidence_schedule=dynamic,
            ragged=dynamic,
            calibration_profile="profile.json" if dynamic else None,
        ),
    )
    validate_runtime_config(value)


def test_level3_requires_full_graph_or_eager_runtime():
    from atom.config import CUDAGraphMode

    validate_runtime_config(runtime_config(compilation_config=SimpleNamespace(level=3)))
    validate_runtime_config(
        runtime_config(
            enforce_eager=False,
            compilation_config=SimpleNamespace(
                level=3, cudagraph_mode=CUDAGraphMode.FULL
            ),
        )
    )
    with pytest.raises(ValueError, match="level 3 CUDA Graph mode"):
        validate_runtime_config(
            runtime_config(
                enforce_eager=False,
                compilation_config=SimpleNamespace(
                    level=3, cudagraph_mode=CUDAGraphMode.TR_HYBRID
                ),
            )
        )


@pytest.mark.parametrize("rows", [8, 16, 32])
def test_shortening_the_index_block_moves_bytes_without_adding_any(rows):
    """A block's length is a layout choice, not a capacity one.

    The data and the scales are packed with nothing between them, so the block
    grows and shrinks in step with the rows it holds and a row's share is the
    same number at every length. Choosing 8 to make a candidate list a block
    table therefore costs no pool capacity -- only the granularity at which
    the two regions interleave changes.
    """
    geo = V41PoolGeometry(
        40, ((2, 2), (20, 1)), 64, 128, 512, 128, kv_dtype="fp4", index_block_rows=rows
    )
    assert geo.index_row_bytes == 132
    assert (
        geo.paged_bytes
        == V41PoolGeometry(
            40, ((2, 2), (20, 1)), 64, 128, 512, 128, kv_dtype="fp4"
        ).paged_bytes
    )


@pytest.mark.parametrize("rows", [4, 12, 24, 20])
def test_an_index_block_the_scorer_cannot_page_over_is_refused(rows):
    """`pa_mqa_logits` takes whole 16-row MFMA tiles, or exactly 8.

    Nothing downstream would report a block of 12: the writer would interleave
    at one length and the scorer read at another, which is a wrong score and
    not a fault. So the geometry is where it has to be caught.
    """
    with pytest.raises(ValueError, match="whole 16-row MFMA tiles"):
        V41PoolGeometry(40, ((2, 2), (20, 1)), 64, 128, 512, 128, index_block_rows=rows)


def test_a_page_that_does_not_hold_whole_index_blocks_is_refused():
    """The second gate: legal block length, but a PAGE that cannot hold it.

    Ratio 2 halves the PAGE before the count is taken, so the floor is twice
    the block -- which is why this fires on 16 rows at a 16-token PAGE.
    """
    with pytest.raises(ValueError, match="needs whole 16-row blocks"):
        V41PoolGeometry(40, ((2, 2), (20, 1)), 16, 128, 512, 128)
    V41PoolGeometry(40, ((2, 2), (20, 1)), 16, 128, 512, 128, index_block_rows=8)


@pytest.mark.parametrize("tp,dp", [(4, 1), (1, 4)])
@pytest.mark.parametrize("tbo", [False, True])
@pytest.mark.parametrize("ep", [False, True])
def test_dpa_admission_before_and_after_engine_normalization(tp, dp, tbo, ep):
    validate_runtime_config(
        runtime_config(
            enable_dp_attention=True,
            enable_tbo=tbo,
            enable_expert_parallel=ep,
            tensor_parallel_size=tp,
            parallel_config=SimpleNamespace(data_parallel_size=dp),
        )
    )


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("dpa", [False, True])
@pytest.mark.parametrize("ep", [False, True])
def test_prefill_tbo_requires_multi_rank_dpa(tp_size, dp_size, dpa, ep):
    cfg = runtime_config(
        enable_tbo=True,
        tensor_parallel_size=tp_size,
        enable_dp_attention=dpa,
        enable_expert_parallel=ep,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
    )
    if dpa:
        # Config construction can precede the legacy DP kwargs, so rank-count
        # admission belongs to the model's startup check below.
        validate_runtime_config(cfg)
    if dpa and tp_size * dp_size > 1:
        validate_tbo_parallelism(cfg)
        cfg.enable_tbo_decode = True
        with pytest.raises(ValueError, match="decode TBO"):
            validate_runtime_config(cfg)
    else:
        with pytest.raises(ValueError, match="prefill TBO"):
            validate_runtime_config(cfg)
            validate_tbo_parallelism(cfg)


@pytest.mark.parametrize("tp,dp", [(4, 1), (2, 1), (1, 4), (2, 2)])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("level", [0, 3])
def test_real_config_accepts_tbo_before_dpa_rank_expansion(
    monkeypatch, tp, dp, ep, level
):
    from atom import config as config_module
    from atom.config import CompilationConfig, Config, ParallelConfig
    from atom.model_engine.engine_core_mgr import iter_dp_rank_assignments

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures"
    # The quantization parser resolves AITER enums. Only bypass that GPU
    # dependency; execute the real Config.__post_init__, HF config load,
    # V4.1 admission check and engine rank planner on CPU.
    monkeypatch.setattr(
        config_module, "QuantizationConfig", lambda *args, **kwargs: None
    )
    cfg = Config(
        model=str(fixture),
        tensor_parallel_size=tp,
        parallel_config=ParallelConfig(data_parallel_size=dp),
        enable_dp_attention=True,
        enable_expert_parallel=ep,
        enable_tbo=True,
        compilation_config=CompilationConfig(level=level),
        enforce_eager=level == 0,
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
    )
    assert cfg.tensor_parallel_size == tp
    assert cfg.parallel_config.data_parallel_size == dp
    assert len(iter_dp_rank_assignments(cfg)) == tp * dp


@pytest.mark.parametrize(
    ("kv_transfer_config", "match"),
    [
        # share_ratio=0 is the host-memory offload: the pool's settings are refused.
        (
            {
                "kv_connector": "umbp_pool",
                "kv_role": "offload",
                "kv_connector_extra_config": {
                    "address": "unix:///unused",
                    "share_ratio": 0,
                    "placement": "shared",
                },
            },
            "belong to the shared pool",
        ),
        # ... and a share beside the offload's settings is refused too.
        (
            {
                "kv_connector": "umbp_pool",
                "kv_connector_extra_config": {
                    "address": "unix:///unused",
                    "chunk_tokens": 256,
                },
            },
            "belong to the host-memory offload",
        ),
    ],
)
def test_real_config_refuses_umbp_settings_of_the_other_mode(
    monkeypatch, kv_transfer_config, match
):
    from atom import config as config_module
    from atom.config import CompilationConfig, Config

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures"
    monkeypatch.setattr(
        config_module, "QuantizationConfig", lambda *args, **kwargs: None
    )
    with pytest.raises(ValueError, match=match):
        Config(
            model=str(fixture),
            enable_dp_attention=True,
            compilation_config=CompilationConfig(level=0),
            enforce_eager=True,
            kv_cache_dtype="bf16",
            index_cache_dtype="fp8",
            kv_transfer_config=kv_transfer_config,
        )


@pytest.mark.parametrize("tp,dp", [(1, 1), (4, 1), (2, 4)])
def test_tbo_admission_is_stable_across_dp_normalization(tp, dp):
    cfg = runtime_config(
        enable_dp_attention=True,
        enable_tbo=True,
        tensor_parallel_size=tp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    for _ in range(2):
        validate_runtime_config(cfg)
        if tp * dp > 1:
            validate_tbo_parallelism(cfg)
        else:
            with pytest.raises(ValueError, match="multi-rank DP attention"):
                validate_tbo_parallelism(cfg)
        cfg.parallel_config.data_parallel_size = tp * dp
        cfg.tensor_parallel_size = 1


@pytest.mark.parametrize("requested_block", [16, 128, 256])
def test_store_geometry_uses_v41_effective_block_size(monkeypatch, requested_block):
    from atom import config as config_module
    from atom.config import CompilationConfig, Config

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures"
    monkeypatch.setattr(config_module, "QuantizationConfig", lambda *a, **k: None)
    cfg = Config(
        model=str(fixture),
        tensor_parallel_size=1,
        compilation_config=CompilationConfig(level=0),
        enforce_eager=True,
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
        kv_cache_block_size=requested_block,
        kv_transfer_config={
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": {
                "mooncake_store.master": "127.0.0.1:50051",
                "mooncake_store.metadata": "http://127.0.0.1:8080/metadata",
                "mooncake_store.local_hostname": "127.0.0.1",
                "mooncake_store.chunk_tokens": 128,
            },
        },
    )
    assert cfg.kv_cache_block_size == 128


@pytest.mark.parametrize("explicit_parallel", [False, True])
def test_legacy_engine_dp_reaches_v41_startup(monkeypatch, explicit_parallel):
    import atom.config as config_module
    import atom.model_engine.llm_engine as engine_module

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    hf = normalize_hf_config(json.loads(fixture.read_text()))
    monkeypatch.setattr(config_module, "get_hf_config", lambda *args, **kwargs: hf)
    monkeypatch.setattr(config_module, "get_generation_config", lambda *args: None)
    # Quantization resolves AITER enums; keep this admission test CPU-only.
    monkeypatch.setattr(
        config_module, "QuantizationConfig", lambda *args, **kwargs: None
    )
    validated = []

    def start_core(config):
        # Exercise the unchanged LLMEngine constructor through its handoff to
        # CoreManager without starting GPU workers.
        validate_tbo_parallelism(config)
        assert (
            config.tensor_parallel_size * config.parallel_config.data_parallel_size == 4
        )
        assert config.parallel_config.data_parallel_master_port == 27123
        validated.append(config.parallel_config)
        return SimpleNamespace()

    monkeypatch.setattr(engine_module, "CoreManager", start_core)
    monkeypatch.setattr(
        engine_module,
        "load_tokenizer",
        lambda *args: SimpleNamespace(bos_token_id=0, eos_token_id=1),
    )
    kwargs = {"data_parallel_size": 4, "data_parallel_master_port": 27123}
    if explicit_parallel:
        parallel = config_module.ParallelConfig(
            data_parallel_size=4,
            data_parallel_size_local=2,
            data_parallel_master_port=27123,
        )
        kwargs.update(
            parallel_config=parallel,
            data_parallel_size=8,
            data_parallel_master_port=27124,
        )
    engine_module.LLMEngine(
        "v41-test",
        tensor_parallel_size=1,
        enable_dp_attention=True,
        enable_tbo=True,
        enable_tbo_decode=False,
        enforce_eager=True,
        kv_cache_dtype="bf16",
        index_cache_dtype="fp8",
        **kwargs,
    )
    assert len(validated) == 1
    if explicit_parallel:
        assert validated[0] is parallel
        assert validated[0].data_parallel_size_local == 2


def test_the_scorer_plane_fits_the_candidate_list_at_short_contexts():
    """The candidate plane is wider than the context one below ~16k tokens.

    `candidate_topk_blocks` comes from the checkpoint and `max_model_len` does
    not bound it, so which of the two planes is widest flips with the context
    length. Sizing from the context alone fits every long-context
    configuration and none of the short ones -- and the failure surfaces as
    "a [8192, 16384] scorer temporary exceeds its workspace", naming the
    scorer rather than the budget it was sized from. This is checkable from a
    geometry alone: no model, no GPU, no vLLM.
    """
    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace

    geo = V41PoolGeometry(
        26, ((20, 1),), 256, 128, 512, 128, index_block_rows=8, index_topk=512
    )
    # 8192 tokens of context: 32 PAGEs of 256, so the context plane is
    # 32 * 256 = 8192 wide. The candidate list is 2048 blocks of 8 = 16384.
    columns, candidate_blocks = 32, 2048
    context_width = columns * geo.rows_per_page(1)
    candidate_width = candidate_blocks * geo.index_block_rows
    assert candidate_width > context_width, "fixture no longer exercises the case"

    ws = ScoreWorkspace(geo, 8192, columns, "cpu", candidate_blocks=candidate_blocks)
    # The call the old sizing refused, at the exact shape it refused it in.
    ws.logits(8192, candidate_width)

    # And the context plane still fits, so this widened rather than traded.
    ws.logits(8192, context_width)

    # Negative control: without the candidate width the same call must fail,
    # or this test would pass against the defect it exists to catch.
    narrow = ScoreWorkspace(geo, 8192, columns, "cpu")
    with pytest.raises(ValueError, match="exceeds its workspace"):
        narrow.logits(8192, candidate_width)


@pytest.mark.parametrize(
    "override",
    [
        {"enable_expert_parallel": True},
        {
            "parallel_config": SimpleNamespace(data_parallel_size=2),
            "enable_dp_attention": True,
        },
    ],
)
def test_fp4ptpc_runs_only_tensor_parallel(override):
    fp4ptpc = {
        "hf_config": SimpleNamespace(sliding_window=128, fp4ptpc=True),
        "online_quant_config": {"layer_quant_config": {"*.ffn.experts*": "ptpc_fp8"}},
        "enable_expert_parallel": False,
    }
    validate_runtime_config(runtime_config(**fp4ptpc))
    with pytest.raises(ValueError, match="FP4PTPC with expert or data parallel"):
        validate_runtime_config(runtime_config(**{**fp4ptpc, **override}))


def test_pd_store_requires_bounded_replay_for_the_offload_leaf():
    from atom.models.deepseek_v41.config import validate_runtime_config

    transfer = {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "mooncake", "kv_role": "kv_producer"},
            {"kv_connector": "mooncake_store", "kv_role": "offload"},
        ],
    }
    with pytest.raises(ValueError, match="Mooncake Store without encoder SWA"):
        validate_runtime_config(runtime_config(kv_transfer_config=transfer))
    validate_runtime_config(
        runtime_config(
            kv_transfer_config=transfer,
            enable_encoder_swa_bounded_replay=True,
            kv_cache_block_size=256,
        )
    )


def test_moriio_fabric_producer_is_admitted_beside_the_store_only():
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        validate_multi_config,
    )
    from atom.models.deepseek_v41.config import validate_runtime_config

    fab_prod = {
        "kv_connector": "moriio",
        "kv_role": "kv_producer",
        "moriio_backend": "fabric",
    }
    mooncake_prod = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    store = {"kv_connector": "mooncake_store", "kv_role": "offload"}
    mp_offload = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
    umbp_pool = {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": "unix:///unused"},
    }
    replay = {"enable_encoder_swa_bounded_replay": True, "kv_cache_block_size": 256}

    for connectors in ([fab_prod, store], [store, fab_prod]):
        transfer = {"kv_connector": "multi", "connectors": connectors}
        validate_multi_config(transfer)
        validate_runtime_config(runtime_config(kv_transfer_config=transfer, **replay))

    # A P/D consumer beside an offload tier is refused by `validate_multi_config`
    # before `validate_runtime_config` runs (same contract as Mooncake + Store).
    consumer_transfer = {
        "kv_connector": "multi",
        "connectors": [
            {
                "kv_connector": "moriio",
                "kv_role": "kv_consumer",
                "moriio_backend": "fabric",
                "moriio_mode": "write",
            },
            store,
        ],
    }
    with pytest.raises(ValueError, match="P/D consumer with an offload tier"):
        validate_multi_config(consumer_transfer)

    # An omitted kv_role defaults to producer in `multi`, then is refused here.
    no_role = {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "moriio", "moriio_backend": "fabric"},
            store,
        ],
    }
    validate_multi_config(no_role)
    with pytest.raises(ValueError, match="without an explicit kv_role"):
        validate_runtime_config(runtime_config(kv_transfer_config=no_role, **replay))

    # Bounded replay is still required for the Store leaf.
    with pytest.raises(ValueError, match="Mooncake Store without encoder SWA"):
        validate_runtime_config(
            runtime_config(
                kv_transfer_config={
                    "kv_connector": "multi",
                    "connectors": [fab_prod, store],
                }
            )
        )

    # `moriio_fabric` + `lmcache_mp` passes `validate_multi_config` and hits
    # V4.1's explicit CUDA IPC refusal.
    fab_mp = {"kv_connector": "multi", "connectors": [fab_prod, mp_offload]}
    validate_multi_config(fab_mp)
    with pytest.raises(
        ValueError,
        match=(
            r"moriio with moriio_backend fabric alongside lmcache_mp "
            r"\(FabricPoolMemory cannot be exported over CUDA IPC\)"
        ),
    ):
        validate_runtime_config(runtime_config(kv_transfer_config=fab_mp, **replay))

    # Every clause of the `multi` rule: 1-leaf, 3-leaf, 2-PD, 2-non-PD, RDMA.
    refused = (
        r"KV transfer other than lmcache_mp, mooncake_store, mooncake, "
        r"umbp_pool or moriio with moriio_backend fabric \(multi: one of "
        r"mooncake or moriio with moriio_backend fabric plus lmcache_mp or "
        r"mooncake_store\)"
    )
    for connectors in (
        [fab_prod],
        [fab_prod, mooncake_prod, store],
        [fab_prod, mooncake_prod],
        [store, umbp_pool],
        [{"kv_connector": "moriio", "kv_role": "kv_producer"}, store],
        [
            {
                "kv_connector": "moriio",
                "kv_role": "kv_producer",
                "moriio_backend": "rdma",
            },
            store,
        ],
    ):
        with pytest.raises(ValueError, match=refused):
            validate_runtime_config(
                runtime_config(
                    kv_transfer_config={
                        "kv_connector": "multi",
                        "connectors": connectors,
                    },
                    **replay,
                )
            )
