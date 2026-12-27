# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The prebuilt Muse mono runtime's public dispatch gate: switched off by
``ATOM_MONO_ENABLE=0`` leaves the model untouched before anything else; a
non-x86_64 or Python < 3.10 interpreter leaves it untouched; the supported
platform delegates to the prebuilt ``_dispatch`` module."""

import sys
import types

import pytest

from atom.models.muse_mono import dispatch


@pytest.mark.parametrize(
    "version, machine",
    [
        ((3, 9, 18), "x86_64"),
        ((3, 12), "aarch64"),
    ],
)
def test_other_interpreter_or_arch_returns_the_model(monkeypatch, version, machine):
    model = object()
    monkeypatch.setattr(dispatch.sys, "version_info", version)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: machine)
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_atom_mono_enable_off_returns_the_model_before_the_platform_check(
    monkeypatch,
):
    model = object()
    fake = types.ModuleType("atom.models.muse_mono._dispatch")

    def install(*args, **kwargs):
        raise AssertionError("prebuilt dispatch imported while ATOM_MONO_ENABLE=0")

    fake.install_mono_decode = install
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono._dispatch", fake)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", False)
    monkeypatch.setattr(dispatch.sys, "version_info", (3, 12))
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "x86_64")
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


@pytest.mark.parametrize(
    "version, machine",
    [
        ((3, 10), "x86_64"),
        ((3, 12), "x86_64"),
    ],
)
def test_supported_platform_delegates_to_the_prebuilt_dispatch(
    monkeypatch, version, machine
):
    calls = {}
    sentinel = object()

    def install(model, atom_config, drafter, *, metadata_builder=None):
        calls["args"] = (model, atom_config, drafter, metadata_builder)
        return sentinel

    fake = types.ModuleType("atom.models.muse_mono._dispatch")
    fake.install_mono_decode = install
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono._dispatch", fake)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", True)
    monkeypatch.setattr(dispatch.sys, "version_info", version)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: machine)
    model, config, drafter, builder = object(), object(), object(), object()
    out = dispatch.install_mono_decode(model, config, drafter, metadata_builder=builder)
    assert out is sentinel
    assert calls["args"] == (model, config, drafter, builder)


def test_abi3_runtime_self_test_and_abi_mirrors():
    from atom.models.muse_mono import _muse_mono_rt as rt
    from atom.models.muse_mono import abi as v1_abi
    from atom.models.muse_mono.draft import abi as draft_abi
    from atom.models.muse_mono.v2 import abi as v2_abi

    for name in ("muse_v2", "muse_lm_head", "muse_draft"):
        assert rt.has_module(name) is True
    assert rt.has_module("nonexistent_module") is False

    report = rt.verify_self_test()
    assert set(report) == {"muse_v2", "muse_lm_head", "muse_draft"}
    for name, info in report.items():
        assert info["size"] > 0, name
        assert info["tag_ok"] is True, name
        assert info["sha_ok"] is True, name

    assert v1_abi.NTHR > 0
    assert v2_abi.NTHR > 0
    assert draft_abi.NTHR > 0


def test_config_refusal_guards(monkeypatch):
    from atom.models.muse_mono import config as muse_cfg

    monkeypatch.setattr(muse_cfg.envs, "ATOM_MONO_ENABLE", False)
    assert muse_cfg.config_refusal(object(), muse_cfg.PAGE) == "switched off"

    monkeypatch.setattr(muse_cfg.envs, "ATOM_MONO_ENABLE", True)
    hf = types.SimpleNamespace(
        hidden_size=muse_cfg.HIDDEN,
        num_hidden_layers=muse_cfg.LAYERS,
        num_attention_heads=muse_cfg.Q_HEADS,
        num_key_value_heads=muse_cfg.KV_HEADS,
        head_dim=muse_cfg.HEAD_DIM,
        vocab_size=muse_cfg.VOCAB,
        num_local_experts=muse_cfg.EXPERTS,
        num_experts_per_tok=muse_cfg.TOPK,
        moe_hidden_size=muse_cfg.MOE_HIDDEN,
        moe_intermediate_size=muse_cfg.MOE_INTER,
        num_shared_experts=0,
        sliding_window=muse_cfg.SLIDING_WINDOW,
        layer_types=muse_cfg.LAYER_TYPES,
        mlp_layer_types=("sparse",) * muse_cfg.LAYERS,
        layer_rope_theta=muse_cfg.LAYER_ROPE_THETA,
        rms_norm_eps=muse_cfg.RMS_NORM_EPS,
        post_norm_eps=muse_cfg.POST_NORM_EPS,
        qk_scale_factor=muse_cfg.QK_SCALE_FACTOR,
        residual_gate_temperature=muse_cfg.RESIDUAL_GATE_TEMPERATURE,
        routed_scaling_factor=muse_cfg.ROUTED_SCALING_FACTOR,
    )
    bad_cfg = types.SimpleNamespace(
        hf_config=hf,
        speculative_config=types.SimpleNamespace(
            method="dspark", num_speculative_tokens=muse_cfg.ROWS - 1
        ),
        max_model_len=muse_cfg.MAX_CONTEXT,
        kv_cache_dtype="bfloat16",
        tensor_parallel_size=8,
        enable_expert_parallel=False,
        enable_dp_attention=False,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        enable_tbo=False,
        cudagraph_mode="FULL",
        compilation_config=types.SimpleNamespace(level=0),
    )
    monkeypatch.setattr(muse_cfg, "common_refusals", lambda *a, **kw: [])
    monkeypatch.setattr(muse_cfg, "resident_grid_refusals", lambda *a, **kw: [])
    monkeypatch.setattr(muse_cfg, "swa_hybrid_reason", lambda *a, **kw: None)

    assert "KV cache dtype" in muse_cfg.config_refusal(bad_cfg, muse_cfg.PAGE)
    bad_cfg.kv_cache_dtype = muse_cfg.KV_CACHE_DTYPE
    assert "KV page" in muse_cfg.config_refusal(bad_cfg, muse_cfg.PAGE * 2)
    assert muse_cfg.config_refusal(bad_cfg, muse_cfg.PAGE) is None


def test_hipmod_resource_refusals():
    from atom.models.muse_mono import hipmod

    clean = hipmod.KernelMeta(
        name="k_ok",
        symbol="k_ok.kd",
        vgpr=128,
        agpr=0,
        sgpr=64,
        vgpr_spill=0,
        sgpr_spill=0,
        lds=65536,
        scratch=0,
        dynamic_stack=False,
        wavefront=hipmod.WAVE,
        max_threads=512,
        kernarg_size=192,
        args=(),
    )
    assert hipmod._resource_refusals(clean) == []

    spilled = hipmod.KernelMeta(**{**clean.__dict__, "vgpr_spill": 2, "scratch": 16})
    reasons = hipmod._resource_refusals(spilled)
    assert any("spills" in r for r in reasons)
    assert any("scratch" in r for r in reasons)
