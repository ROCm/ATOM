# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for single Flash admission, zero-overhead defaults, and FlashModelRunner."""

from __future__ import annotations

import importlib
import json
import re
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_under_stubs

from atom.utils import envs

ROOT = Path(__file__).resolve().parents[1]


def _flash_hf_dict(**overrides):
    base = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41_text",
        "fp4ptpc": False,
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "moe_intermediate_size": 2304,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
        "compress_ratios": [0, 0, 0, 0, 1] * 8 + [0, 0, 0],
        "kv_source_layer_ids": [4, 24],
        "index_source_layer_ids": [4, 9, 14, 19, 24, 29, 34, 39],
        "candidate_source_layer_id": -1,
        "candidate_topk_blocks": 0,
        "candidate_block_size": 0,
        "index_topk": 2048,
        "quantization_config": {
            "quant_method": "fp8",
            "expert_dtype": "fp4",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic",
        },
    }
    base.update(overrides)
    return base


def _make_config(mode: str = "tp4_c16", **overrides):
    is_dep4 = mode == "dep4"
    hf = NS(**_flash_hf_dict())
    draft_hf = NS(
        architectures=["DeepseekV41DSparkModel"],
        model_type="deepseek_v41_dspark",
        dspark_block_size=5,
        num_nextn_predict_layers=3,
    )
    cfg = NS(
        runner_qualname="atom.model_engine.model_runner.ModelRunner",
        plugin_config=None,
        weight_cache_session=None,
        weight_sync_runner=False,
        sleep_keeps_memory_resident=False,
        hf_overrides=None,
        load_dummy=False,
        hf_config=hf,
        kv_cache_dtype="fp4",
        index_cache_dtype="fp4",
        kv_cache_block_size=128,
        attn_prefill_chunk_size=16384,
        max_num_batched_tokens=16384,
        speculative_config=NS(
            method="dspark",
            num_speculative_tokens=5,
            draft_model_hf_config=draft_hf,
            use_dspark=lambda: True,
            use_dspark_with_draft=lambda: False,
        ),
        compilation_config=NS(level=0),
        moe_backend="standard",
        dp_logical_size=1,
        pipeline_parallel_size=1,
        sequence_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_mixed_prefill_decode=False,
        encoder_only=False,
        enable_low_latency=False,
        enable_rapidserve=False,
        enforce_eager=False,
        online_quant_config=None,
        enable_encoder_swa_bounded_replay=False,
        fake_eplb=False,
        eplb_enable=False,
        kv_transfer_config=None,
        enable_dwdp=False,
        tensor_parallel_size=4,
        enable_expert_parallel=is_dep4,
        enable_dp_attention=is_dep4,
        max_num_seqs=128 if is_dep4 else 64,
        parallel_config=NS(
            data_parallel_size=1,
            tensor_parallel_size_local=4,
            data_parallel_size_local=1,
            tensor_parallel_rank=0,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
        ),
    )
    for key, val in overrides.items():
        setattr(cfg, key, val)
    return cfg


def _install_aiter_profile_stubs(
    monkeypatch, expected_mode: str | None = "tp4_c16"
) -> None:
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    if expected_mode is None:
        monkeypatch.delenv("AITER_DSV41_PROFILE", raising=False)
    else:
        monkeypatch.setenv("AITER_DSV41_PROFILE", expected_mode)

    def _extend(name: str, **attrs):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            mod = NS()
            monkeypatch.setitem(sys.modules, name, mod)
        for k, v in attrs.items():
            monkeypatch.setattr(mod, k, v, raising=False)

    def validate_profile(mode, device_index=None):
        if mode != expected_mode:
            raise ValueError(f"Expected {expected_mode}, got {mode}")

    _extend(
        "aiter.jit.utils.chip_info",
        get_gfx_runtime_for_device=lambda dev: "gfx1250",
    )
    _extend(
        "aiter.ops.flydsl.dep4",
        active=lambda: False,
        decode_scope=Mock(),
        dsv41_flash_profile=lambda: expected_mode,
        finish_capture=Mock(),
        partition_supported=lambda idx: True,
        reserve_bytes=lambda *a, **kw: 25 << 30,
        validate_dsv41_flash_profile=validate_profile,
    )
    _extend(
        "aiter.ops.flydsl.c16_phase2",
        RESERVE_BYTES=118 << 30,
        active=lambda: False,
        decode_scope=Mock(),
        on_stream_fork=Mock(),
        on_stream_join=Mock(),
    )
    _extend(
        "aiter.ops.flydsl.grouped_moe_gfx1250",
        shuffle_tp4_compact_weights=Mock(),
        tp4_compact_compatible=lambda: True,
        tp4_compact_moe=Mock(),
    )
    _extend(
        "aiter.ops.mla_sparse_prefill",
        try_mla_v41_h16_inv_rope=Mock(),
    )
    _extend(
        "aiter.dist.communication_op",
        tensor_model_parallel_all_reduce_gather_reduce_add=Mock(),
    )
    _extend(
        "aiter.ops.dsv41_post_w4",
        get_post_w4_ext=Mock(),
        try_rmsnorm_mxfp8_bf16=Mock(),
    )
    _extend(
        "aiter.ops.flydsl.kernels.dspark_rtk_gfx1250",
        preload_dspark_rtk_gfx1250=Mock(),
        try_dspark_rtk_gfx1250=Mock(),
    )
    _extend(
        "aiter.ops.dsv41_moe_pre_mono",
        end_moe_pre_mono_step=Mock(),
        finish_capture=Mock(),
        prepare_moe_pre_mono=Mock(),
        reset_moe_pre_mono_step=Mock(),
        try_moe_pre_mono=Mock(),
        try_rtk_mono=Mock(),
    )
    _extend(
        "aiter.ops.dsv41_attn_mono",
        BUCKET_SET=frozenset({6}),
        QKV_Q_BUCKET_SET=frozenset({144}),
        RING_CONST=133,
        enabled=lambda: True,
        end_attn_mono_step=Mock(),
        finish_capture=Mock(),
        prepare_attn_mono=Mock(),
        reset_attn_mono_step=Mock(),
        sandwich_iod_enabled=lambda: True,
        try_attn_mono=Mock(),
        try_qkv_q_iod_mono=Mock(),
    )
    _extend(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_dep4",
        arm_combine_mhc_epilogue=Mock(),
        clear_combine_mhc_epilogue=Mock(),
    )


def test_zero_flash_envs_in_atom_registry():
    """ATOM adds zero Flash-profile environment variables; AITER owns AITER_DSV41_PROFILE."""
    for removed in (
        "ATOM_DSV41_FLASH",
        "ATOM_DSV41_OPT",
        "ATOM_C16_COMPACT",
        "ATOM_DSV41_TP4_MODE",
        "ATOM_DSV41_MONO",
        "ATOM_DSV41_ATTN_WO_AB_IOD",
        "ATOM_DSV41_FUSED_A8W4_NORM_KV",
        "ATOM_DSV41_POST_W4",
        "ATOM_DSPARK_RTK_FUSED",
        "ATOM_COMBINE_MHC_EPILOGUE",
        "ATOM_DSV41_MOE_PRE_MONO",
        "ATOM_DSV41_ATTN_MONO",
        "ATOM_DSV41_ATTN_SANDWICH_IOD",
    ):
        assert removed not in envs.environment_variables


def test_default_path_has_zero_flash_attributes_or_imports(monkeypatch):
    """Non-admitted V4.1 classes carry no Flash profile attributes or subclass imports."""
    flash_submods = (
        "atom.models.deepseek_v41.flash_common",
        "atom.models.deepseek_v41.flash_tp4",
        "atom.models.deepseek_v41.flash_dep4",
        "atom.models.deepseek_v41.flash_attn_mono",
        "atom.models.deepseek_v41.flash_runner",
    )
    saved_mods = {
        name: sys.modules.pop(name) for name in flash_submods if name in sys.modules
    }
    try:
        with atom_under_stubs() as load, monkeypatch.context() as mp:
            _install_aiter_profile_stubs(mp, None)
            flash_profile = load("atom.models.deepseek_v41.flash_profile")
            attention = load("atom.models.deepseek_v41.attention")
            moe = load("atom.models.deepseek_v41.moe")
            model = load("atom.models.deepseek_v41.model")
            runtime = load("atom.models.deepseek_v41.runtime")
            mhc = load("atom.model_ops.deepseek_v41.mhc")

            cfg = _make_config("tp4_c16")
            assert flash_profile.admit(cfg) is None
            flash_profile.select_flash_runner(cfg)
            assert cfg.runner_qualname == flash_profile.DEFAULT_RUNNER
            assert not hasattr(cfg, "_v41_layout")

            for mod_name in (
                "atom.models.deepseek_v41.flash_tp4",
                "atom.models.deepseek_v41.flash_dep4",
                "atom.models.deepseek_v41.flash_attn_mono",
                "atom.models.deepseek_v41.flash_runner",
            ):
                assert mod_name not in sys.modules

            assert not hasattr(attention.Attention, "_flat_wo_b")
            assert not hasattr(attention.Attention, "_h16_inverse")
            assert not hasattr(moe.MoE, "_c16")
            assert not hasattr(moe.MoE, "_serving_layout")
            assert not hasattr(model.Block, "_fuse_combine_ep_mode")
            assert not hasattr(mhc.SinglePassHCState, "collapsed")
            assert not hasattr(runtime.DeepseekV41RuntimeModel, "_c16_decode")
            assert not hasattr(runtime.DeepseekV41RuntimeModel, "_dep4_phase2")
    finally:
        sys.modules.update(saved_mods)


@pytest.mark.parametrize("mode", ["tp4_c16", "dep4"])
def test_validate_runtime_config_selects_flash_runner_when_profile_enabled(
    monkeypatch, mode
):
    """Real Config construction on V4.1-Flash assigns FlashModelRunner; non-Flash skips aiter."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        mp.setenv("ATOM_MONO_ENABLE", "0")
        _install_aiter_profile_stubs(mp, mode)
        config_mod = load("atom.config")
        v41_config = load("atom.models.deepseek_v41.config")
        flash_profile = load("atom.models.deepseek_v41.flash_profile")

        mp.setattr(config_mod, "QuantizationConfig", lambda *a, **kw: None)
        fixture = ROOT / "tests/models/deepseek_v41/fixtures"
        is_dep4 = mode == "dep4"
        real_cfg = config_mod.Config(
            model=str(fixture),
            tensor_parallel_size=4,
            enable_expert_parallel=is_dep4,
            enable_dp_attention=is_dep4,
            kv_cache_dtype="fp4",
            index_cache_dtype="fp4",
            kv_cache_block_size=128,
            attn_prefill_chunk_size=16384,
            max_num_batched_tokens=16384,
            max_num_seqs=128 if is_dep4 else 64,
            compilation_config=config_mod.CompilationConfig(
                level=0, cudagraph_mode=config_mod.CUDAGraphMode.FULL
            ),
            speculative_config=config_mod.SpeculativeConfig(
                model=str(fixture),
                method="dspark",
                num_speculative_tokens=5,
            ),
        )
        assert real_cfg.runner_qualname == flash_profile.FLASH_RUNNER

        # Non-Flash V4.1 geometry must return before calling dsv41_flash_profile().
        dep4_stub = importlib.import_module("aiter.ops.flydsl.dep4")
        boom = Mock(side_effect=AssertionError("must not query aiter on non-Flash"))
        mp.setattr(dep4_stub, "dsv41_flash_profile", boom)
        non_flash_cfg = _make_config(
            mode,
            hf_config=NS(**_flash_hf_dict(hidden_size=4096), sliding_window=128),
            compilation_config=NS(
                level=0, cudagraph_mode=config_mod.CUDAGraphMode.FULL
            ),
        )
        mp.setattr(v41_config, "validate_speculative_config", lambda c: None)
        v41_config.validate_runtime_config(non_flash_cfg)
        assert non_flash_cfg.runner_qualname == flash_profile.DEFAULT_RUNNER
        boom.assert_not_called()

        # Custom runner_qualname or non-4-GPU launch must fail fast when profile is enabled.
        mp.setattr(dep4_stub, "dsv41_flash_profile", lambda: mode)
        full_cc = NS(level=0, cudagraph_mode=config_mod.CUDAGraphMode.FULL)
        with pytest.raises(ValueError, match="runner_qualname"):
            v41_config.validate_runtime_config(
                _make_config(
                    mode,
                    runner_qualname="custom.Runner",
                    compilation_config=full_cc,
                )
            )
        with pytest.raises(ValueError, match="4-GPU"):
            v41_config.validate_runtime_config(
                _make_config(
                    mode,
                    tensor_parallel_size=2,
                    compilation_config=full_cc,
                )
            )


def test_admit_pins_all_refusals(monkeypatch):
    """Single admit rejects unsupported capacities, attention/MoE modes, and env overrides."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_profile = load("atom.models.deepseek_v41.flash_profile")

        mp.setenv("ATOM_MONO_ENABLE", "0")
        _install_aiter_profile_stubs(mp, "tp4_c16")

        cfg = _make_config("tp4_c16")
        assert flash_profile.admit(cfg) == flash_profile.FlashProfile(mode="tp4_c16")

        # TP4 must refuse max_num_seqs == 128.
        with pytest.raises(ValueError, match="max-num-seqs 64"):
            flash_profile.admit(_make_config("tp4_c16", max_num_seqs=128))

        # Layout mismatch against dsv41_flash_profile() fails fast.
        with pytest.raises(ValueError, match="does not match launch layout"):
            flash_profile.admit(_make_config("dep4"))

        # Both pre-worker and worker admission must refuse ATOM_DSV41_A8W4_ATTN=off.
        with mp.context() as inner:
            inner.setenv("ATOM_DSV41_A8W4_ATTN", "off")
            with pytest.raises(ValueError, match="ATOM_DSV41_A8W4_ATTN"):
                flash_profile.admit(_make_config("tp4_c16"))
            with pytest.raises(ValueError, match="ATOM_DSV41_A8W4_ATTN"):
                flash_profile.admit(
                    _make_config("tp4_c16"),
                    arch="gfx1250",
                    device=torch.device("cuda", 0),
                )

        # ATOM_DSV41_MONO_HI=1 is rejected unconditionally, and ATOM_ENABLE_RELAXED_MTP=1
        # is rejected when lossless sampling is enabled.
        for lossless in ("0", "1"):
            with mp.context() as inner:
                inner.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", lossless)
                inner.setenv("ATOM_DSV41_MONO_HI", "1")
                with pytest.raises(ValueError, match="ATOM_DSV41_MONO_HI"):
                    flash_profile.admit(_make_config("tp4_c16"))
        with mp.context() as inner:
            inner.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
            inner.setenv("ATOM_ENABLE_RELAXED_MTP", "1")
            with pytest.raises(ValueError, match="ATOM_ENABLE_RELAXED_MTP"):
                flash_profile.admit(_make_config("tp4_c16"))

        # Non-standard moe_backend is rejected at admission.
        with pytest.raises(ValueError, match="moe_backend"):
            flash_profile.admit(_make_config("tp4_c16", moe_backend="mega"))

        # Both TP4 and DEP4 refuse ATOM_MONO_ENABLE=1.
        with mp.context() as inner:
            inner.setenv("ATOM_MONO_ENABLE", "1")
            with pytest.raises(ValueError, match="ATOM_MONO_ENABLE=0"):
                flash_profile.admit(_make_config("tp4_c16"))
            _install_aiter_profile_stubs(inner, "dep4")
            with pytest.raises(ValueError, match="ATOM_MONO_ENABLE=0"):
                flash_profile.admit(_make_config("dep4"))

        # Static weights checks via envs.* registry.
        for env_key, env_val in (
            ("ATOM_PRELOAD", "server"),
            ("ATOM_ENABLE_RECAPTURE", "1"),
            ("ATOM_KV_OFFLOAD", "mooncake_store"),
        ):
            with mp.context() as inner:
                inner.setenv(env_key, env_val)
                with pytest.raises(ValueError, match=env_key):
                    flash_profile.admit(_make_config("tp4_c16"))

        # Non-gfx1250 arch rejected on worker.
        with pytest.raises(ValueError, match="gfx1250"):
            flash_profile.admit(
                _make_config("tp4_c16"),
                arch="gfx950",
                device=torch.device("cuda", 0),
            )

        # DEP4 post-layout_engines expansion (tp=1, dp=4, local_tp=4 -> 1) admitted for 64 and 128.
        _install_aiter_profile_stubs(mp, "dep4")
        for seqs in (64, 128):
            dep4_cfg = _make_config(
                "dep4",
                tensor_parallel_size=1,
                max_num_seqs=seqs,
                parallel_config=NS(
                    data_parallel_size=4,
                    tensor_parallel_size_local=4,
                    data_parallel_size_local=4,
                    tensor_parallel_rank=0,
                    data_parallel_rank=1,
                    data_parallel_rank_local=1,
                ),
            )
            assert flash_profile.admit(
                dep4_cfg, arch="gfx1250", device=torch.device("cuda", 1)
            ) == flash_profile.FlashProfile(mode="dep4")

        # check_groups=True votes on world.cpu_group before raising a rank-local error.
        votes = []
        par_mod = importlib.import_module("aiter.dist.parallel_state")
        grp_mod = load("atom.distributed.group_agreement")
        pcp_mod = load("atom.distributed.pcp_utils")
        mp.setattr(flash_profile.torch.distributed, "is_initialized", lambda: True)
        mp.setattr(
            par_mod,
            "get_world_group",
            lambda: NS(world_size=4, cpu_group="world_cpu"),
            raising=False,
        )
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=1, cpu_group="tp_cpu"),
            raising=False,
        )
        mp.setattr(
            par_mod,
            "get_dp_group",
            lambda: NS(world_size=4, cpu_group="dp_cpu"),
            raising=False,
        )
        mp.setattr(pcp_mod, "get_pcp_group", lambda: NS(world_size=1))
        mp.setattr(
            grp_mod,
            "group_agree",
            lambda ok, grp: votes.append((ok, grp)) or False,
        )
        chip_mod = importlib.import_module("aiter.jit.utils.chip_info")
        mp.setattr(
            chip_mod,
            "get_gfx_runtime_for_device",
            Mock(side_effect=RuntimeError("chip query boom")),
            raising=False,
        )
        with pytest.raises(RuntimeError, match="chip query boom"):
            flash_profile.admit(
                dep4_cfg, device=torch.device("cuda", 1), check_groups=True
            )
        assert votes == [(False, "world_cpu")]


def test_flat_and_nested_hf_geometry_checks():
    with atom_under_stubs() as load:
        flash_geometry = load("atom.models.deepseek_v41.flash_profile").flash_geometry

        assert flash_geometry(_flash_hf_dict()) is True
        nested = {
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "quantization_config": _flash_hf_dict()["quantization_config"],
            "text_config": {
                k: v
                for k, v in _flash_hf_dict().items()
                if k not in ("architectures", "quantization_config")
            },
        }
        assert flash_geometry(nested) is True
        bad = _flash_hf_dict(hidden_size=4096)
        assert flash_geometry(bad) is False


@pytest.mark.parametrize("mode", ["tp4_c16", "dep4"])
def test_flash_runner_delegates_to_base_loader_and_extra_reserve(monkeypatch, mode):
    """FlashModelRunner builds model and drafter subclasses without mutating shared registries."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        mp.setenv("ATOM_MONO_ENABLE", "0")
        _install_aiter_profile_stubs(mp, mode)
        par_mod = importlib.import_module("aiter.dist.parallel_state")
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=4 if mode == "tp4_c16" else 1, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(
            par_mod,
            "get_dp_group",
            lambda: NS(world_size=4, cpu_group="dp"),
            raising=False,
        )

        drafter_mod = load("atom.spec_decode.drafter")
        orig_registry = dict(drafter_mod.support_draft_model_arch_dict)
        flash_runner = load("atom.models.deepseek_v41.flash_runner")
        assert drafter_mod.support_draft_model_arch_dict == orig_registry
        assert "FlashTp4DSparkModel" not in drafter_mod.support_draft_model_arch_dict
        assert "FlashDep4DSparkModel" not in drafter_mod.support_draft_model_arch_dict

        flash_common = load("atom.models.deepseek_v41.flash_common")
        assert not hasattr(flash_common.FlashRuntimeModel, "is_flash_profile")

        flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")
        runtime_mod = load("atom.models.deepseek_v41.runtime")
        backend_mod = load("atom.model_ops.attentions.deepseek_v41.backend")
        pcp_mod = load("atom.distributed.pcp_utils")
        mp.setattr(pcp_mod, "get_pcp_group", lambda: NS(world_size=1))
        mp.setattr(flash_runner.torch.distributed, "is_initialized", lambda: False)

        expected_cls = (
            flash_tp4.FlashTp4RuntimeModel
            if mode == "tp4_c16"
            else flash_dep4.FlashDep4RuntimeModel
        )
        expected_draft_cls = (
            flash_tp4.FlashTp4DSpark
            if mode == "tp4_c16"
            else flash_dep4.FlashDep4DSpark
        )
        built_classes = []

        def fake_super_load(self, cfg, model_cls, dev):
            built_classes.append(model_cls)
            inst = model_cls.__new__(model_cls)
            torch.nn.Module.__init__(inst)
            from atom.models.deepseek_v41.config import build_attention_topology

            inst.topology = build_attention_topology(NS(**_flash_hf_dict()))
            return inst

        mp.setattr(flash_runner.ModelRunner, "_build_and_load_model", fake_super_load)
        mp.setattr(
            flash_tp4,
            "get_tp_group",
            lambda: NS(world_size=4 if mode == "tp4_c16" else 1, cpu_group="tp"),
        )
        mp.setattr(flash_tp4, "group_max", lambda val, grp: val)

        runner = flash_runner.FlashModelRunner.__new__(flash_runner.FlashModelRunner)
        runner.rank = 0
        runner.rank_name = "rank0"
        runner.device = torch.device("cpu")
        runner.attn_backend = backend_mod.DeepseekV41Backend
        cfg = _make_config(mode, model="/models/DeepSeek-V4.1-Flash")
        runner.config = cfg

        loaded_model = runner._build_and_load_model(
            cfg, runtime_mod.DeepseekV41RuntimeModel, torch.device("cuda", 0)
        )
        runner.model = loaded_model
        assert built_classes == [expected_cls]
        assert not hasattr(cfg, "_v41_layout")
        assert "_sub_pool_specs" not in vars(flash_runner.FlashModelRunner)
        assert "get_num_blocks" not in vars(flash_runner.FlashModelRunner)

        if mode == "tp4_c16":
            assert runner.attn_backend is flash_runner.CompactBackend
            assert runner._kv_budget_extra_reserve(288 << 30) == (118 << 30)
        else:
            assert runner.attn_backend is backend_mod.DeepseekV41Backend
            captured_args = []
            mp.setattr(
                flash_dep4.dep4,
                "reserve_bytes",
                lambda max_tok, layers, *, index_layers: (
                    captured_args.append((max_tok, layers, index_layers)) or (25 << 30)
                ),
            )
            assert runner._kv_budget_extra_reserve(288 << 30) == (25 << 30)
            assert captured_args == [(768, 43, 8)]

            # REUSE layers do not own an indexer and must not inflate index_layers.
            from atom.models.deepseek_v41.config import (
                AttentionMode,
                LayerAttentionSpec,
            )

            captured_args.clear()
            loaded_model.topology = (
                LayerAttentionSpec(0, 1, AttentionMode.FULL, 0, 0),
                LayerAttentionSpec(1, 1, AttentionMode.REUSE, 0, 0),
                LayerAttentionSpec(2, 1, AttentionMode.REINDEX, 0, 2),
                LayerAttentionSpec(3, 0, AttentionMode.WINDOW),
            )
            runner._kv_budget_extra_reserve(288 << 30)
            assert captured_args == [(768, 43, 2)]

        # _build_and_load_drafter passes draft_model_cls at construction without mutating
        # support_draft_model_arch_dict or draft_hf.architectures.
        seen_draft_cls = []
        hooked_models = []
        loaded_targets = []

        class _ImmutableArchList(list):
            def __setitem__(self, *args):
                raise AssertionError("draft_hf.architectures must not be mutated")

        cfg.speculative_config.draft_model_hf_config = NS(
            architectures=_ImmutableArchList(["DeepseekV41DSparkModel"])
        )

        def fake_proposer_init(self, atom_cfg, dev, rnr):
            chosen = self._build_draft_model(object)
            self.model = chosen

        mp.setattr(
            flash_runner.DSparkProposer,
            "__init__",
            fake_proposer_init,
        )
        mp.setattr(
            flash_runner.DSparkProposer,
            "_build_draft_model",
            lambda self, cls: seen_draft_cls.append(cls) or NS(cls=cls),
        )
        mp.setattr(
            flash_runner.DSparkProposer,
            "load_model",
            lambda self, target: loaded_targets.append(target),
            raising=False,
        )
        mp.setattr(
            flash_runner,
            "run_post_load_hooks",
            lambda mdl: hooked_models.append(mdl),
        )

        drafter = runner._build_and_load_drafter()
        assert isinstance(drafter, flash_runner.DSparkProposer)
        assert seen_draft_cls == [expected_draft_cls]
        assert loaded_targets == [loaded_model]
        assert hooked_models == [drafter.model]
        assert drafter_mod.support_draft_model_arch_dict == orig_registry


def test_warmup_context_kv_gemm_raises_on_bad_shape_and_derives_buckets(monkeypatch):
    """_warmup_context_kv_gemm raises on unexpected shape and derives max_tokens from config."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_runner = load("atom.models.deepseek_v41.flash_runner")
        flash_profile = load("atom.models.deepseek_v41.flash_profile")

        calls = []
        mp.setattr(
            flash_runner,
            "native_quant_linear",
            lambda x, w, s, **kw: calls.append((x.shape, kw)),
        )
        mp.setattr(
            flash_runner.ModelRunner, "warmup_model", lambda self: calls.append("base")
        )

        runner = flash_runner.FlashModelRunner.__new__(flash_runner.FlashModelRunner)
        runner._flash_profile = flash_profile.FlashProfile(mode="dep4")
        runner.config = _make_config("dep4", max_num_seqs=64)
        runner.config.hf_config = NS(
            num_nextn_predict_layers=3, hidden_size=5120, head_dim=512
        )

        good_w = NS(shape=(1536, 5120), is_shuffled=True, device="cpu")
        runner.drafter = NS(
            model=NS(_context_kv_fusion=lambda: (good_w, "scl", 32, 512))
        )
        runner.warmup_model()
        assert [c[0][0] for c in calls[:-1]] == [384, 348, 192, 96]
        assert calls[-1] == "base"

        for bad_fusion in (
            None,
            (NS(shape=(1024, 5120), is_shuffled=True, device="cpu"), "scl", 32, 512),
            (NS(shape=(1536, 5120), is_shuffled=False, device="cpu"), "scl", 32, 512),
            (NS(shape=(1536, 5120), is_shuffled=True, device="cpu"), "scl", 64, 512),
        ):
            runner.drafter = NS(model=NS(_context_kv_fusion=lambda bf=bad_fusion: bf))
            with pytest.raises(RuntimeError):
                runner._warmup_context_kv_gemm()


def _parse_bash_command(block: str) -> tuple[dict[str, str], list[str]]:
    joined = re.sub(r"\\\n\s*", " ", block.strip())
    tokens = shlex.split(joined)
    env_vars: dict[str, str] = {}
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        k, v = tokens[idx].split("=", 1)
        env_vars[k] = v
        idx += 1
    return env_vars, tokens[idx:]


def test_recipe_doc_contains_tp4_and_dep4_flash_commands():
    """Parse both Flash bash blocks in recipes/DeepSeek-V4.1-Flash.md and verify env, flags, and buckets."""
    assert not (ROOT / "atom/models/deepseek_v41/serving_recipe.py").exists()
    assert not (ROOT / "atom/models/deepseek_v41/flash_env.py").exists()
    assert not (ROOT / "atom/models/deepseek_v41/shared_expert.py").exists()
    recipe_text = (ROOT / "recipes/DeepSeek-V4.1-Flash.md").read_text(encoding="utf-8")
    flash_sec = recipe_text.split("### Flash serving profile", 1)[1].split("\n## ", 1)[
        0
    ]
    assert "--block-size" not in flash_sec
    assert "ATOM_DSV41_FLASH" not in flash_sec
    blocks = re.findall(r"```bash\n(.*?)```", flash_sec, flags=re.DOTALL)
    assert len(blocks) == 2

    ladder_64 = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 40, 48, 56, 64]
    ladder_128 = [*ladder_64, 80, 96, 112, 128]

    tp4_env, tp4_argv = _parse_bash_command(blocks[0])
    assert "ATOM_DSV41_FLASH" not in tp4_env
    assert tp4_env["ATOM_MONO_ENABLE"] == "0"
    assert tp4_env["AITER_DSV41_PROFILE"] == "tp4_c16"
    assert tp4_env["ATOM_DECODER_GRAPH_SIZES"] == "1,2,3,4,5,6,7,8,12,16"
    assert tp4_env["AITER_PREFER_LAMPORT_PLAIN_AR"] == "1"
    assert "ATOM_DISABLE_MMAP" not in tp4_env
    assert "AITER_REUSE_IDENTICAL_COMM_GROUPS" not in tp4_env
    assert tp4_env["HSA_USERPTR_FOR_PAGED_MEM"] == "0"
    assert tp4_env["HSA_SVM_FOR_PAGED_MEM"] == "0"
    assert tp4_argv[:3] == ["python3", "-m", "atom.entrypoints.openai_server"]
    assert "--block-size" not in tp4_argv
    assert "--disable-uvicorn-access-log" in tp4_argv
    assert tp4_argv[tp4_argv.index("--gpu-memory-utilization") + 1] == "0.9"
    assert tp4_argv[tp4_argv.index("--max-num-seqs") + 1] == "64"
    assert (
        json.loads(tp4_argv[tp4_argv.index("--cudagraph-capture-sizes") + 1])
        == ladder_64
    )

    dep4_env, dep4_argv = _parse_bash_command(blocks[1])
    assert "ATOM_DSV41_FLASH" not in dep4_env
    assert dep4_env["ATOM_MONO_ENABLE"] == "0"
    assert dep4_env["AITER_DSV41_PROFILE"] == "dep4"
    assert dep4_env["ATOM_SPEC_LOSSLESS_SAMPLING"] == "1"
    assert dep4_env["ATOM_ENGRAM_DP_IPC"] == "1"
    assert dep4_env["ATOM_DP_SESSION_AFFINITY"] == "1"
    assert dep4_env["MEGA_DISPATCH_WIRE"] == "fp4"
    assert "ATOM_MEGA_COMBINE_WIRE" not in dep4_env
    assert "ATOM_MOE_GU_ITLV" not in dep4_env
    assert "AITER_MOE_LOC" not in dep4_env
    assert dep4_env["AITER_MEGAKERNEL"] == "0"
    assert "GSM8K" not in flash_sec
    assert dep4_env["AITER_EPS_DIRECT"] == "1"
    assert dep4_env["AITER_COMBINE_ADAPTIVE_BLOCK"] == "1"
    assert dep4_env["HSA_USERPTR_FOR_PAGED_MEM"] == "0"
    assert dep4_env["HSA_SVM_FOR_PAGED_MEM"] == "0"
    assert "--block-size" not in dep4_argv
    assert dep4_argv[dep4_argv.index("--gpu-memory-utilization") + 1] == "0.9"
    assert dep4_argv[dep4_argv.index("--all2all-backend") + 1] == "high-throughput"
    assert dep4_argv[dep4_argv.index("--api-server-count") + 1] == "4"
    assert "--disable-uvicorn-access-log" in dep4_argv
    assert (
        json.loads(dep4_argv[dep4_argv.index("--cudagraph-capture-sizes") + 1])
        == ladder_64
    )
    assert json.dumps(ladder_128, separators=(",", ":")) in flash_sec


def test_flash_models_and_drafts_real_constructor_wiring(monkeypatch):
    """Real __init__ of FlashTp4/Dep4 target & DSpark models wires every subclass, quant_method, and ep_mode."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        v41_config = load("atom.models.deepseek_v41.config")
        model_mod = load("atom.models.deepseek_v41.model")
        moe_mod = load("atom.models.deepseek_v41.moe")
        attn_mod = load("atom.models.deepseek_v41.attention")
        dspark_mod = load("atom.models.deepseek_v41.dspark")
        mm_mod = load("atom.models.deepseek_v41.multimodal")
        rt_mod = load("atom.models.deepseek_v41.runtime")
        atom_moe = load("atom.model_ops.moe")
        flash_common = load("atom.models.deepseek_v41.flash_common")
        flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")

        par_mod = importlib.import_module("aiter.dist.parallel_state")
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=4, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(model_mod.torch.cuda, "is_available", lambda: False)
        mp.setenv("ATOM_DSV41_FUSE_WEIGHTS_PROJ", "0")

        def make_mxfp4_method():
            qm = atom_moe.Mxfp4MoEMethod.__new__(atom_moe.Mxfp4MoEMethod)
            qm.is_gfx1250 = True
            qm.is_guinterleave = True
            qm.fp8_activations = True
            qm.use_triton = False
            qm.use_triton_decode = False
            qm.use_triton_ep = False
            qm.use_flydsl_herd = False
            qm.fused_experts = None
            qm.quant_type = flash_tp4.QuantType.per_1x32
            return qm

        def fake_attn_init(self, config, spec, **_kwargs):
            torch.nn.Module.__init__(self)
            self.spec = spec

        def fake_draft_attn_init(self, config, spec, **_kwargs):
            torch.nn.Module.__init__(self)
            self.spec = spec

        def fake_v4_moe_init(
            self, layer_id, args, prefix="", alt_stream=None, enable_eplb=True
        ):
            torch.nn.Module.__init__(self)
            self.layer_id = layer_id
            self.prefix = prefix
            self.alt_stream = alt_stream
            self._fuse_shared_into_routed = False
            self.routed_scaling_factor = 1.5
            self.gate = torch.nn.Module()
            self.gate.e_score_correction_bias = torch.nn.Parameter(
                torch.zeros(args.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            self.experts = torch.nn.Module()
            self.experts.use_ep = False
            self.experts.quant_method = make_mxfp4_method()

        mp.setattr(attn_mod.Attention, "__init__", fake_attn_init)
        mp.setattr(dspark_mod.DraftAttention, "__init__", fake_draft_attn_init)
        mp.setattr(moe_mod.V4MoE, "__init__", fake_v4_moe_init)
        mp.setattr(
            moe_mod,
            "get_current_atom_config",
            lambda: NS(fp4ptpc=False, eplb_enable=False),
        )
        mp.setattr(moe_mod.PlacedTopk, "for_layer", lambda *a, **kw: None)
        mp.setattr(moe_mod.FusedRoute, "for_layer", lambda *a, **kw: None)
        mp.setattr(dspark_mod, "draft_eplb_slots", lambda *a, **kw: False)
        mp.setattr(
            model_mod, "VocabParallelEmbedding", lambda *a, **kw: torch.nn.Identity()
        )
        mp.setattr(model_mod, "ParallelHead", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(model_mod, "RotaryEmbedding", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(model_mod, "EngramOp", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(mm_mod, "ViT", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(mm_mod, "Aligner", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(rt_mod, "_Backbone", lambda **kw: torch.nn.Identity())
        mp.setattr(dspark_mod, "DraftSrcBuffers", lambda *a, **kw: NS())
        mp.setattr(dspark_mod, "RotaryEmbedding", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(dspark_mod, "ReplicatedLinear", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(dspark_mod, "DSparkMarkovHead", lambda *a, **kw: torch.nn.Identity())
        mp.setattr(
            dspark_mod, "DSparkConfidenceHead", lambda *a, **kw: torch.nn.Identity()
        )

        fixture_path = ROOT / "tests/models/deepseek_v41/fixtures/config.json"
        raw_hf = json.loads(fixture_path.read_text(encoding="utf-8"))
        hf_cfg = v41_config.normalize_hf_config(raw_hf)
        hf_cfg.validate_parallelism = lambda tp, ep: None

        def make_atom_cfg():
            return NS(
                hf_config=hf_cfg,
                enable_tbo=False,
                enable_decoder_swa_bounded_replay=False,
                max_model_len=256,
                max_num_seqs=16,
                max_num_batched_tokens=256,
                online_quant_config=None,
                compilation_config=NS(static_forward_context={}),
                dspark=NS(draft_kv_dtype="fp4", confidence_schedule=False),
            )

        tp4_model = flash_tp4.FlashTp4RuntimeModel(make_atom_cfg())
        assert len(tp4_model.layers) == 40
        for blk in tp4_model.layers:
            assert type(blk) is flash_tp4.FlashTp4RuntimeBlock
            assert type(blk.attn) is flash_tp4.FlashTp4Attention
            assert type(blk.ffn) is flash_tp4.FlashTp4MoE
            assert (
                type(blk.ffn.experts.quant_method)
                is flash_tp4.FlashCompactMxfp4MoEMethod
            )

        tp4_draft = flash_tp4.FlashTp4DSpark(make_atom_cfg(), max_length=256)
        assert len(tp4_draft.mtp) == 3
        for stg in tp4_draft.mtp:
            assert type(stg) is flash_tp4.FlashTp4DraftBlock
            assert type(stg.attn) is flash_tp4.FlashTp4DraftAttention
            assert type(stg.ffn) is flash_tp4.FlashTp4DraftMoE
            assert (
                type(stg.ffn.experts.quant_method)
                is flash_common.FlashIodMxfp4MoEMethod
            )

        dep4_model = flash_dep4.FlashDep4RuntimeModel(make_atom_cfg())
        assert len(dep4_model.layers) == 40
        for blk in dep4_model.layers:
            assert type(blk) is flash_dep4.FlashDep4RuntimeBlock
            assert type(blk.attn) is flash_dep4.FlashDep4Attention
            assert type(blk.ffn) is flash_dep4.FlashDep4MoE
            assert (
                type(blk.ffn.experts.quant_method)
                is flash_common.FlashIodMxfp4MoEMethod
            )
        engram_ids = set(hf_cfg.engram_layer_ids)
        want_ep_modes = [
            2 if i == 39 else (1 if (i + 1) in engram_ids else 0) for i in range(40)
        ]
        assert [blk._fuse_combine_ep_mode for blk in dep4_model.layers] == want_ep_modes

        dep4_draft = flash_dep4.FlashDep4DSpark(make_atom_cfg(), max_length=256)
        assert len(dep4_draft.mtp) == 3
        for stg in dep4_draft.mtp:
            assert type(stg) is flash_dep4.FlashDep4DraftBlock
            assert type(stg.attn) is dspark_mod.DraftAttention
            assert type(stg.ffn) is flash_dep4.FlashDep4DraftMoE
            assert (
                type(stg.ffn.experts.quant_method)
                is flash_common.FlashIodMxfp4MoEMethod
            )
        assert [stg._fuse_combine_ep_mode for stg in dep4_draft.mtp] == [0, 0, 2]


def test_flash_dep4_begin_and_end_forward_mono_lifecycle(monkeypatch):
    """FlashDep4RuntimeModel.begin_forward/end_forward run real reset_mono and end_mono bodies."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")
        rt_mod = load("atom.models.deepseek_v41.runtime")

        events = []
        mp.setattr(
            flash_dep4,
            "reset_moe_pre_mono_step",
            lambda dev: events.append(("reset_moe", dev)),
        )
        mp.setattr(
            flash_dep4,
            "reset_attn_mono_step",
            lambda dev: events.append(("reset_attn", dev)),
        )
        mp.setattr(
            flash_dep4,
            "end_moe_pre_mono_step",
            lambda dev: events.append(("end_moe", dev)),
        )
        mp.setattr(
            flash_dep4,
            "end_attn_mono_step",
            lambda dev: events.append(("end_attn", dev)),
        )
        mp.setattr(
            rt_mod.DeepseekV41RuntimeModel,
            "begin_forward",
            lambda self, h, e: events.append(("base_begin", h, e)),
        )
        mp.setattr(
            rt_mod.DeepseekV41RuntimeModel,
            "end_forward",
            lambda self, h, e: events.append(("base_end", h, e)),
        )

        mdl = flash_dep4.FlashDep4RuntimeModel.__new__(flash_dep4.FlashDep4RuntimeModel)
        torch.nn.Module.__init__(mdl)
        hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
        mdl.begin_forward(hidden, "engram_rows")
        mdl.end_forward(hidden, "engram_rows")
        assert events == [
            ("reset_moe", hidden.device),
            ("reset_attn", hidden.device),
            ("base_begin", hidden, "engram_rows"),
            ("base_end", hidden, "engram_rows"),
            ("end_moe", hidden.device),
            ("end_attn", hidden.device),
        ]


def test_profile_off_imports_without_flash_aiter(monkeypatch):
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        mp.setattr(torch.version, "hip", "7.0", raising=False)
        mp.delenv("AITER_DSV41_PROFILE", raising=False)
        mp.setitem(sys.modules, "aiter.ops.flydsl.dep4", None)
        stock = NS(
            get_mla_sparse_prefill_v41_backend=Mock(),
            mla_sparse_prefill_v41=Mock(),
            mla_sparse_prefill_v41_fused=Mock(),
        )
        mp.setitem(sys.modules, "aiter.ops.mla_sparse_prefill", stock)
        name = "atom.model_ops.attentions.deepseek_v41.fp8_attention"
        mp.delitem(sys.modules, name, raising=False)
        assert load(name).mla_sparse_prefill_v41 is stock.mla_sparse_prefill_v41
        profile = load("atom.models.deepseek_v41.flash_profile")
        config_mod = load("atom.config")
        mp.setattr(config_mod, "QuantizationConfig", lambda *a, **kw: None)
        cfg = config_mod.Config(
            model=str(ROOT / "tests/models/deepseek_v41/fixtures"),
            tensor_parallel_size=4,
            compilation_config=config_mod.CompilationConfig(
                level=0, cudagraph_mode=config_mod.CUDAGraphMode.FULL
            ),
        )
        assert profile.flash_geometry(cfg.hf_config)
        assert cfg.runner_qualname == profile.DEFAULT_RUNNER


def test_select_flash_runner_platform_hip_gate(monkeypatch):
    """Only explicit Flash on ROCm requires the AITER extension."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_profile = load("atom.models.deepseek_v41.flash_profile")
        for key in (
            "aiter",
            "aiter.ops",
            "aiter.ops.flydsl",
            "aiter.ops.flydsl.dep4",
            *[k for k in list(sys.modules) if k == "aiter" or k.startswith("aiter.")],
        ):
            mp.setitem(sys.modules, key, None)

        mp.setattr(torch.version, "hip", None, raising=False)
        mp.setenv("AITER_DSV41_PROFILE", "tp4_c16")
        cpu_cfg = _make_config("tp4_c16")
        flash_profile.select_flash_runner(cpu_cfg)
        assert cpu_cfg.runner_qualname == flash_profile.DEFAULT_RUNNER

        mp.setattr(torch.version, "hip", "7.0", raising=False)
        rocm_cfg = _make_config("tp4_c16")
        for value in ("", " ", "0", " off ", "none"):
            mp.setenv("AITER_DSV41_PROFILE", value)
            flash_profile.select_flash_runner(rocm_cfg)
            assert flash_profile.admit(rocm_cfg) is None
            assert rocm_cfg.runner_qualname == flash_profile.DEFAULT_RUNNER
        for value in ("tp4_c16", "dep4", "DEP4", " offx "):
            mp.setenv("AITER_DSV41_PROFILE", value)
            with pytest.raises(ModuleNotFoundError):
                flash_profile.select_flash_runner(rocm_cfg)


@pytest.mark.parametrize(
    ("case_kind", "key", "val"),
    [
        ("plugin", "is_plugin_mode", True),
        ("cfg", "plugin_config", NS()),
        ("cfg", "weight_cache_session", "sess"),
        ("cfg", "weight_sync_runner", True),
        ("cfg", "sleep_keeps_memory_resident", True),
        ("env", "ATOM_PRELOAD", "server"),
        ("env", "ATOM_ENABLE_RECAPTURE", "1"),
        ("env", "ATOM_KV_OFFLOAD", "cpu"),
        ("cfg", "hf_overrides", {"foo": 1}),
        ("cfg", "load_dummy", True),
        ("cfg", "kv_cache_dtype", "bf16"),
        ("cfg", "index_cache_dtype", "fp8"),
        ("cfg", "kv_cache_block_size", 16),
        ("cfg", "attn_prefill_chunk_size", 8192),
        ("cfg", "max_num_batched_tokens", 8192),
        ("cfg", "speculative_config", None),
        ("spec", "method", "eagle"),
        ("spec", "num_speculative_tokens", 3),
        ("comp", "level", 3),
        ("cfg", "moe_backend", "mega"),
        ("cfg", "dp_logical_size", 2),
        ("cfg", "pipeline_parallel_size", 2),
        ("cfg", "sequence_parallel_size", 2),
        ("cfg", "prefill_context_parallel_size", 2),
        ("cfg", "decode_context_parallel_size", 2),
        ("cfg", "enable_tbo", True),
        ("cfg", "enable_tbo_decode", True),
        ("cfg", "enable_mixed_prefill_decode", True),
        ("cfg", "encoder_only", True),
        ("cfg", "enable_low_latency", True),
        ("cfg", "enable_rapidserve", True),
        ("cfg", "enforce_eager", True),
        ("cfg", "fake_eplb", True),
        ("cfg", "eplb_enable", True),
        ("cfg", "kv_transfer_config", {"mode": "p2p"}),
        ("cfg", "enable_dwdp", True),
        ("env", "ATOM_USE_TRITON_MOE", "1"),
        ("env", "ATOM_USE_TRITON_MOE_DECODE", "1"),
        ("env", "ATOM_USE_TRITON_MOE_A4W4", "1"),
        ("env", "ATOM_MONO_ENABLE", "1"),
    ],
)
def test_admit_every_individual_refusal_clause(monkeypatch, case_kind, key, val):
    """Every individual refusal clause in flash_profile._admit_local raises ValueError."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_profile = load("atom.models.deepseek_v41.flash_profile")
        mp.setenv("ATOM_MONO_ENABLE", "0")
        _install_aiter_profile_stubs(mp, "tp4_c16")
        cfg = _make_config("tp4_c16")
        if case_kind == "plugin":
            mp.setattr(flash_profile, "is_plugin_mode", lambda: val)
        elif case_kind == "env":
            mp.setenv(key, val)
        elif case_kind == "spec":
            setattr(cfg.speculative_config, key, val)
        elif case_kind == "comp":
            setattr(cfg.compilation_config, key, val)
        else:
            setattr(cfg, key, val)
        with pytest.raises(ValueError):
            flash_profile.admit(cfg)


def test_admit_group_checks_and_peer_refusal(monkeypatch):
    """admit(check_groups=True) enforces TP/DP/PCP world sizes and peer agreement."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_profile = load("atom.models.deepseek_v41.flash_profile")
        par_mod = importlib.import_module("aiter.dist.parallel_state")
        grp_mod = load("atom.distributed.group_agreement")
        pcp_mod = load("atom.distributed.pcp_utils")
        mp.setenv("ATOM_MONO_ENABLE", "0")
        mp.setattr(flash_profile.torch.distributed, "is_initialized", lambda: True)
        mp.setattr(
            par_mod,
            "get_world_group",
            lambda: NS(world_size=4, cpu_group="world"),
            raising=False,
        )

        # TP4 rejects tp_world_size != 4.
        _install_aiter_profile_stubs(mp, "tp4_c16")
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=2, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(grp_mod, "group_agree", lambda ok, grp: ok)
        with pytest.raises(ValueError, match="tp_world_size=4"):
            flash_profile.admit(_make_config("tp4_c16"), check_groups=True)

        # Healthy local rank fails when peer rank votes False.
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=4, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(grp_mod, "group_agree", lambda ok, grp: False)
        with pytest.raises(ValueError, match="Peer rank failed"):
            flash_profile.admit(_make_config("tp4_c16"), check_groups=True)

        # DEP4 rejects dp_world_size != 4 or pcp_world_size != 1.
        _install_aiter_profile_stubs(mp, "dep4")
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=1, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(grp_mod, "group_agree", lambda ok, grp: ok)
        mp.setattr(
            par_mod,
            "get_dp_group",
            lambda: NS(world_size=2, cpu_group="dp"),
            raising=False,
        )
        mp.setattr(pcp_mod, "get_pcp_group", lambda: NS(world_size=1))
        with pytest.raises(ValueError, match="dp_world_size=4"):
            flash_profile.admit(_make_config("dep4"), check_groups=True)

        mp.setattr(
            par_mod,
            "get_dp_group",
            lambda: NS(world_size=4, cpu_group="dp"),
            raising=False,
        )
        mp.setattr(pcp_mod, "get_pcp_group", lambda: NS(world_size=2))
        with pytest.raises(ValueError, match="pcp_world_size=1"):
            flash_profile.admit(_make_config("dep4"), check_groups=True)


def test_flash_common_tp4_and_runner_contracts(monkeypatch):
    """Pin allow_relayout=True, post_w4 compile, prefill RTK guard, immutability, group_max, and check_groups."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        mp.setenv("ATOM_MONO_ENABLE", "0")
        _install_aiter_profile_stubs(mp, "tp4_c16")
        flash_common = load("atom.models.deepseek_v41.flash_common")
        flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        flash_runner = load("atom.models.deepseek_v41.flash_runner")
        rt_mod = load("atom.models.deepseek_v41.runtime")
        atom_moe = load("atom.model_ops.moe")
        dspark_mod = load("atom.models.deepseek_v41.dspark")

        # 1. FlashDSparkMixin.__init__ calls get_post_w4_ext(allow_compile=True).
        post_w4_calls = []
        mp.setattr(
            flash_common,
            "get_post_w4_ext",
            lambda *, allow_compile=False: post_w4_calls.append(allow_compile),
        )
        mp.setattr(
            dspark_mod.DeepseekV41DSpark, "__init__", lambda self, *a, **kw: None
        )
        flash_tp4.FlashTp4DSpark("cfg")
        assert post_w4_calls == [True]

        # 2. FlashIodMxfp4MoEMethod._process_weight_layout_after_loading passes allow_relayout=True.
        base_qm = atom_moe.Mxfp4MoEMethod.__new__(atom_moe.Mxfp4MoEMethod)
        base_qm.num_experts = 8
        base_qm.is_gfx1250 = True
        base_qm.use_triton = False
        base_qm.use_triton_ep = False
        base_qm.use_triton_decode = False
        base_qm.is_guinterleave = False
        iod_qm = flash_common.FlashIodMxfp4MoEMethod.from_base(base_qm)
        mp.setattr(flash_common.loader, "MOE_PREPARE_FINALIZE", True, raising=False)
        relayout_flags = []

        def fake_shuffle(
            w, s, *, experts_cnt, is_guinterleave, gate_up, allow_relayout=False
        ):
            relayout_flags.append((gate_up, allow_relayout, experts_cnt))
            return w.clone(), s.clone()

        mp.setattr(flash_common.shuffle, "moe_shuffle_weight_scale", fake_shuffle)
        layer = NS(
            activation=flash_common.ActivationType.Silu,
            w13_weight=torch.nn.Parameter(
                torch.zeros((8, 4), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((8, 2), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((8, 4), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((8, 2), dtype=torch.uint8), requires_grad=False
            ),
            w13_bias=None,
            use_fused_silu_gugu=False,
        )
        iod_qm._process_weight_layout_after_loading(layer)
        assert relayout_flags == [(True, True, 8), (False, True, 8)]

        # 3. try_draft_rtk_routes refuses prefill and calls try_dspark_rtk_gfx1250 on decode.
        rtk_calls = []
        mp.setattr(flash_common, "_text_only_step", lambda: True)
        mp.setattr(flash_common, "tbo_active", lambda: False)
        mp.setattr(flash_common.torch.cuda, "is_current_stream_capturing", lambda: True)
        mp.setattr(flash_common, "pass_scheduled_tokens_gpu", lambda n: None)
        mp.setattr(
            flash_common,
            "try_dspark_rtk_gfx1250",
            lambda **kw: rtk_calls.append(kw["x"].shape[0]) or ("w", "ids"),
        )
        draft_layer = NS(
            n_routed_experts=4,
            dim=8,
            _use_comm_fused_dispatch=False,
            routed_scaling_factor=1.5,
            gate=NS(
                weight=torch.zeros((4, 8), dtype=torch.bfloat16),
                e_score_correction_bias=torch.zeros((4,), dtype=torch.float32),
            ),
            experts=NS(
                gathers_dp_rows=False,
                reduce_results=False,
                moe_parallel_config=NS(pcp_merge=False, dp_logical_ratio=1),
                sp_mega_moe=None,
                _shared_in_expert=None,
                balance_router_logits=None,
                top_k=3,
                renormalize=True,
                scoring_func="sqrtsoftplus",
                num_fused_shared_experts=0,
            ),
        )
        x = torch.zeros((6, 8), dtype=torch.bfloat16)
        mp.setattr(
            flash_common,
            "get_forward_context",
            lambda: NS(context=NS(is_prefill=True)),
        )
        assert flash_common.try_draft_rtk_routes(draft_layer, x) is None
        assert rtk_calls == []
        mp.setattr(
            flash_common,
            "get_forward_context",
            lambda: NS(context=NS(is_prefill=False)),
        )
        assert flash_common.try_draft_rtk_routes(draft_layer, x) == ("w", "ids")
        assert rtk_calls == [6]

        # 4. FlashRuntimeModel.load_weights enforces immutability after post_load;
        #    FlashTp4RuntimeModel.post_load enforces _compact_ready and placement_reserve_bytes uses group_max.
        mp.setattr(
            rt_mod.DeepseekV41RuntimeModel,
            "load_weights",
            lambda self, w: "loaded",
        )
        tp4_mdl = flash_tp4.FlashTp4RuntimeModel.__new__(flash_tp4.FlashTp4RuntimeModel)
        torch.nn.Module.__init__(tp4_mdl)
        tp4_mdl._atom_config = NS(compilation_config=NS(static_forward_context={}))
        assert tp4_mdl.load_weights([]) == "loaded"

        compact_qm = flash_tp4.FlashCompactMxfp4MoEMethod.__new__(
            flash_tp4.FlashCompactMxfp4MoEMethod
        )
        compact_qm._compact_ready = False
        blk = torch.nn.Module()
        blk.ffn = torch.nn.Module()
        blk.ffn.prefix = "model.layers.0.ffn"
        blk.ffn.takes_mxfp8_input = lambda: True
        blk.ffn.experts = NS(quant_method=compact_qm)
        blk.hc_ffn_fn_packed = None
        tp4_mdl.layers = torch.nn.ModuleList([blk])
        with pytest.raises(RuntimeError, match="TP4 compact layout was not prepared"):
            tp4_mdl.post_load()

        compact_qm._compact_ready = True
        mp.setattr(flash_tp4, "fuse_quant_supported", lambda: True)
        tp4_mdl.post_load()
        with pytest.raises(RuntimeError, match="immutable"):
            tp4_mdl.load_weights([])

        mp.setattr(
            flash_tp4,
            "get_tp_group",
            lambda: NS(world_size=4, cpu_group="tp_grp"),
        )
        gmax_calls = []
        mp.setattr(
            flash_tp4,
            "group_max",
            lambda val, grp: gmax_calls.append((val, grp)) or (120 << 30),
        )
        assert tp4_mdl.placement_reserve_bytes(None) == (120 << 30)
        assert gmax_calls == [(118 << 30, "tp_grp")]

        # 5. FlashModelRunner.other_weights_refusal and _build_and_load_model(check_groups=True).
        runner = flash_runner.FlashModelRunner.__new__(flash_runner.FlashModelRunner)
        assert "immutable" in runner.other_weights_refusal()
        par_mod = importlib.import_module("aiter.dist.parallel_state")
        mp.setattr(
            par_mod,
            "get_tp_group",
            lambda: NS(world_size=2, cpu_group="tp"),
            raising=False,
        )
        mp.setattr(flash_runner.torch.distributed, "is_initialized", lambda: False)
        with pytest.raises(ValueError, match="tp_world_size=4"):
            runner._build_and_load_model(
                _make_config("tp4_c16"),
                rt_mod.DeepseekV41RuntimeModel,
                torch.device("cuda", 0),
            )


def test_metadata_builder_side_stream_collective_contract(monkeypatch):
    """DeepseekV41MetadataBuilder rejects side_stream_collective=False under single-step and forwards override to Engram."""
    import json
    from pathlib import Path

    with atom_under_stubs() as load, monkeypatch.context() as mp:
        backends_mod = load("atom.model_ops.attentions.backends")
        backend = load("atom.model_ops.attentions.deepseek_v41.backend")
        cfg_mod = load("atom.models.deepseek_v41.config")
        helpers = load("tests.attentions.deepseek_v41.helpers")

        fixture = Path(__file__).parent / "models/deepseek_v41/fixtures/config.json"
        hf_cfg = cfg_mod.normalize_hf_config(json.loads(fixture.read_text()))

        def make_runner(load_dummy: bool):
            return NS(
                block_size=256,
                forward_vars=helpers.metadata_buffers(2, 16, 8, "cpu"),
                config=NS(
                    model="/tmp/fake_v41",
                    hf_config=hf_cfg,
                    speculative_config=None,
                    plugin_config=None,
                    disagg_is_decode=False,
                    enable_dp_attention=False,
                    enable_decoder_swa_bounded_replay=False,
                    kv_cache_dtype="fp4",
                    index_cache_dtype="fp8",
                    index_cache_layout="fp8",
                    enable_tbo=False,
                    load_dummy=load_dummy,
                    gpu_memory_utilization=0.75,
                ),
            )

        def init_base(self, model_runner):
            self.model_runner, self.device = model_runner, "cpu"
            self.max_bs, self.max_num_batched_tokens, self.block_table_cols = 2, 16, 8

        mp.setattr(backends_mod.CommonAttentionBuilder, "__init__", init_base)
        mp.setattr(backend.DeepseekV41MetadataBuilder, "_page_bound", lambda *_: 4)
        mp.setattr(backend, "_gfx_runtime", lambda: "gfx1250")
        mp.setattr(backend, "configured_a8w4_attention", lambda cfg, _: True)
        mp.setattr(backend, "local_model_dir", lambda path: path)

        mp.setattr(backend, "_single_step_planned", lambda mr: True)
        with pytest.raises(
            RuntimeError, match="Compact TP4 cannot run the single-launch step"
        ):
            backend.DeepseekV41MetadataBuilder(
                make_runner(True), side_stream_collective=False
            )

        engram_Flags = []
        mp.setattr(
            backend.EngramInputPreparer,
            "from_checkpoint",
            lambda *a, **kw: engram_Flags.append(kw["side_stream_collective"]) or "eng",
        )
        mp.setattr(backend, "_single_step_planned", lambda mr: False)
        b_false = backend.DeepseekV41MetadataBuilder(
            make_runner(False), side_stream_collective=False
        )
        assert b_false.engram == "eng"
        b_default = backend.DeepseekV41MetadataBuilder(make_runner(False))
        assert b_default.engram == "eng"
        assert engram_Flags == [False, True]


def test_admit_device_validation_and_runner_drafter_context(monkeypatch):
    """Pin validate_dsv41_flash_profile delegation, select_flash_runner parallel guards, runner backend/model guards, and drafter context."""
    from contextlib import contextmanager

    with atom_under_stubs() as load, monkeypatch.context() as mp:
        mp.setenv("ATOM_MONO_ENABLE", "0")
        mp.setattr(torch.version, "hip", "7.0", raising=False)
        _install_aiter_profile_stubs(mp, "tp4_c16")
        flash_profile = load("atom.models.deepseek_v41.flash_profile")
        flash_runner = load("atom.models.deepseek_v41.flash_runner")
        rt_mod = load("atom.models.deepseek_v41.runtime")
        backend_mod = load("atom.model_ops.attentions.deepseek_v41.backend")
        mr_mod = load("atom.model_engine.model_runner")
        dep4_mod = importlib.import_module("aiter.ops.flydsl.dep4")

        # 1. admit rejects non-CUDA or indexless device, and delegates (mode, device_index) to validate_dsv41_flash_profile.
        with pytest.raises(ValueError, match="CUDA device with index"):
            flash_profile.admit(_make_config("tp4_c16"), device=torch.device("cpu"))
        with pytest.raises(ValueError, match="CUDA device with index"):
            flash_profile.admit(_make_config("tp4_c16"), device=torch.device("cuda"))

        validated_calls = []

        def fake_validate(mode, dev_idx=None):
            validated_calls.append((mode, dev_idx))

        mp.setattr(dep4_mod, "validate_dsv41_flash_profile", fake_validate)
        prof = flash_profile.admit(
            _make_config("tp4_c16"),
            arch="gfx1250",
            device=torch.device("cuda", 2),
        )
        assert prof.mode == "tp4_c16"
        assert validated_calls == [("tp4_c16", 2)]

        def fail_validate(mode, dev_idx=None):
            raise ValueError("partition mismatch")

        mp.setattr(dep4_mod, "validate_dsv41_flash_profile", fail_validate)
        with pytest.raises(ValueError, match="partition mismatch"):
            flash_profile.admit(_make_config("tp4_c16"))
        mp.setattr(dep4_mod, "validate_dsv41_flash_profile", fake_validate)

        # 2. select_flash_runner rejects data_parallel_size != 1 and non-zero parallel ranks individually.
        for field, bad_val in (
            ("data_parallel_size", 2),
            ("tensor_parallel_rank", 1),
            ("data_parallel_rank", 1),
            ("data_parallel_rank_local", 1),
        ):
            bad_cfg = _make_config("tp4_c16")
            setattr(bad_cfg.parallel_config, field, bad_val)
            with pytest.raises(ValueError, match="single local 4-GPU launch"):
                flash_profile.select_flash_runner(bad_cfg)

        # 3. FlashModelRunner._build_and_load_model enforces native model_class, not load_dummy, and DeepseekV41Backend.
        runner = flash_runner.FlashModelRunner.__new__(flash_runner.FlashModelRunner)
        mp.setattr(
            flash_runner,
            "admit",
            lambda cfg, **kw: flash_profile.FlashProfile(mode="tp4_c16"),
        )
        with pytest.raises(ValueError, match="native V4.1 checkpoint"):
            runner._build_and_load_model(
                _make_config("tp4_c16"), object, torch.device("cuda", 0)
            )
        dummy_cfg = _make_config("tp4_c16")
        dummy_cfg.load_dummy = True
        with pytest.raises(ValueError, match="native V4.1 checkpoint"):
            runner._build_and_load_model(
                dummy_cfg, rt_mod.DeepseekV41RuntimeModel, torch.device("cuda", 0)
            )

        mp.setattr(
            mr_mod.ModelRunner,
            "_build_and_load_model",
            lambda self, cfg, cls, dev: "built_mdl",
        )
        runner.attn_backend = object()
        with pytest.raises(
            RuntimeError, match="Compact TP4 requires the native DeepseekV41Backend"
        ):
            runner._build_and_load_model(
                _make_config("tp4_c16"),
                rt_mod.DeepseekV41RuntimeModel,
                torch.device("cuda", 0),
            )
        runner.attn_backend = backend_mod.DeepseekV41Backend
        assert (
            runner._build_and_load_model(
                _make_config("tp4_c16"),
                rt_mod.DeepseekV41RuntimeModel,
                torch.device("cuda", 0),
            )
            == "built_mdl"
        )
        assert runner.attn_backend is flash_runner.CompactBackend

        # 4. _build_and_load_drafter sets default_device(self.device) and set_model_tag("drafter") around proposer construction.
        runner.device = torch.device("cuda", 3)
        runner.config = _make_config("tp4_c16")
        runner.model = "target_mdl"
        runner.rank_name = "R0"
        dev_history = []
        active_dev = {"cur": "unset"}
        active_tag = {"cur": None}
        seen_during_init = []

        def track_default_device(d):
            active_dev["cur"] = d
            dev_history.append(d)

        @contextmanager
        def track_model_tag(tag):
            prev = active_tag["cur"]
            active_tag["cur"] = tag
            try:
                yield
            finally:
                active_tag["cur"] = prev

        class FakeProposer:
            def __init__(self, cfg, dev, mr, *, draft_model_cls):
                seen_during_init.append(
                    (active_dev["cur"], active_tag["cur"], draft_model_cls.__name__)
                )
                self.model = "draft_mdl"

            def load_model(self, target):
                assert target == "target_mdl"

        mp.setattr(torch, "set_default_device", track_default_device)
        mp.setattr(flash_runner, "set_model_tag", track_model_tag)
        mp.setattr(flash_runner, "_FlashDSparkProposer", FakeProposer)
        mp.setattr(flash_runner, "run_post_load_hooks", lambda m: None)
        drafter = runner._build_and_load_drafter()
        assert isinstance(drafter, FakeProposer)
        assert seen_during_init == [
            (torch.device("cuda", 3), "drafter", "FlashTp4DSpark")
        ]
        assert dev_history == [torch.device("cuda", 3), None]
        assert active_dev["cur"] is None
        assert active_tag["cur"] is None


def test_dspark_write_context_kv_dispatches_to_subclass_hook(monkeypatch):
    """DeepseekV41DSpark.write_context_kv calls self._project_context_kv so Flash subclasses intercept it."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        dspark_mod = load("atom.models.deepseek_v41.dspark")
        fc_mod = load("atom.utils.forward_context")

        hook_calls = []

        class SubDSpark(dspark_mod.DeepseekV41DSpark):
            def _project_context_kv(
                self, taps, weight, weight_scale, group_rows, n_layers, width
            ):
                hook_calls.append((len(taps), group_rows, n_layers, width))
                return torch.zeros((4, n_layers, width), dtype=torch.bfloat16)

        mp.setattr(
            dspark_mod.DeepseekV41DSpark,
            "_project_context_kv",
            lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("base _project_context_kv called directly")
            ),
        )
        mp.setattr(
            dspark_mod,
            "fused_draft_kv_tail",
            lambda *a, **kw: "tail_written",
        )
        step = NS(
            scheduled_tokens=4,
            positions=torch.arange(6, dtype=torch.long),
        )
        cache = NS(
            window_fp8=True,
            window_target=lambda ids, st: "ring_target",
        )
        mp.setattr(
            fc_mod,
            "get_forward_context",
            lambda: NS(
                context=NS(is_dummy_run=False),
                attn_metadata=NS(cache=cache, step=NS(decoder_step=step)),
            ),
        )
        inst = SubDSpark.__new__(SubDSpark)
        torch.nn.Module.__init__(inst)
        inst.__dict__["mtp"] = [
            NS(attn=NS(spec=NS(layer_id=0))),
            NS(attn=NS(spec=NS(layer_id=1))),
        ]
        inst.__dict__["rope"] = NS(cos_cache="cos", sin_cache="sin")
        inst._context_kv_fusion = lambda: ("w", "s", 32, 512)
        inst._draft_kv_tail_fusion = lambda: ("nw", 1e-6)
        inst.write_context_kv(
            [torch.zeros((6, 8)), torch.zeros((6, 8))],
            positions=None,
        )
        assert hook_calls == [(2, 32, 2, 512)]
