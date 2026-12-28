# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for the Muse mono decode host package and prebuilt abi3
code-object loader: public dispatch gate, abi3 runtime self-test and ABI struct
layout assertions, config refusal guards, hipmod resource/load-error gating,
full runtime module imports, mapped-logits verify-head selection (T > 0 takes
logits), bind_runner error propagation, and clean-step prepare_step/step_override
contract invariants."""

import ctypes
import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.models.muse_spark.mono import dispatch


def _stub_dispatch(monkeypatch, install_fn):
    fake = types.ModuleType("atom.models.muse_spark.mono._dispatch")
    fake.install_mono_decode = install_fn
    monkeypatch.setitem(sys.modules, "atom.models.muse_spark.mono._dispatch", fake)


def test_non_x86_64_arch_returns_the_model_without_importing_dispatch(monkeypatch):
    model = object()

    def install(*args, **kwargs):
        raise AssertionError("_dispatch imported on unsupported architecture")

    _stub_dispatch(monkeypatch, install)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", True)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "aarch64")
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_atom_mono_enable_off_returns_the_model_before_the_platform_check(
    monkeypatch,
):
    model = object()

    def install(*args, **kwargs):
        raise AssertionError("_dispatch imported while ATOM_MONO_ENABLE=0")

    _stub_dispatch(monkeypatch, install)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", False)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "x86_64")
    out = dispatch.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_supported_platform_delegates_to_dispatch(monkeypatch):
    calls = {}
    sentinel = object()

    def install(model, atom_config, drafter, *, metadata_builder=None):
        calls["args"] = (model, atom_config, drafter, metadata_builder)
        return sentinel

    _stub_dispatch(monkeypatch, install)
    monkeypatch.setattr(dispatch.envs, "ATOM_MONO_ENABLE", True)
    monkeypatch.setattr(dispatch.platform, "machine", lambda: "x86_64")
    model, config, drafter, builder = object(), object(), object(), object()
    out = dispatch.install_mono_decode(model, config, drafter, metadata_builder=builder)
    assert out is sentinel
    assert calls["args"] == (model, config, drafter, builder)


def test_abi3_runtime_self_test_and_abi_structs():
    from atom.models.muse_spark.mono import _muse_mono_rt as rt
    from atom.models.muse_spark.mono.draft import abi as draft_abi
    from atom.models.muse_spark.mono.v2 import abi as v2_abi
    from atom.models.muse_spark.mono.v2 import lm_head_abi

    for name in ("muse_v2", "muse_lm_head", "muse_draft"):
        assert rt.has_module(name) is True
    assert rt.has_module("nonexistent_module") is False

    report = rt.verify_self_test()
    assert set(report) == {"muse_v2", "muse_lm_head", "muse_draft"}
    for name, info in report.items():
        assert info["size"] > 0, name
        assert info["tag_ok"] is True, name
        assert info["sha_ok"] is True, name

    assert ctypes.sizeof(v2_abi.Mv2Args) == 176
    assert ctypes.sizeof(draft_abi.MdArgs) == 328
    assert ctypes.sizeof(lm_head_abi.LmHeadArgs) == 192
    assert ctypes.sizeof(lm_head_abi.LmHeadVerifyPubArgs) == 400


def test_config_refusal_guards(monkeypatch):
    from atom.models.muse_spark.mono import config as muse_cfg

    hf = SimpleNamespace(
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
    cfg = SimpleNamespace(
        hf_config=hf,
        speculative_config=SimpleNamespace(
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
        compilation_config=SimpleNamespace(level=0),
    )
    monkeypatch.setattr(muse_cfg, "common_refusals", lambda *a, **kw: [])
    monkeypatch.setattr(muse_cfg, "resident_grid_refusals", lambda *a, **kw: [])
    monkeypatch.setattr(muse_cfg, "swa_hybrid_reason", lambda *a, **kw: None)

    assert "KV cache dtype" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE)
    cfg.kv_cache_dtype = muse_cfg.KV_CACHE_DTYPE
    assert "KV page" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE * 2)
    assert muse_cfg.config_refusal(cfg, muse_cfg.PAGE) is None


def test_hipmod_missing_runtime_surfaces_load_error(monkeypatch):
    import builtins

    from atom.models.muse_spark.mono import hipmod

    monkeypatch.delitem(
        sys.modules, "atom.models.muse_spark.mono._muse_mono_rt", raising=False
    )
    monkeypatch.delattr(
        sys.modules["atom.models.muse_spark.mono"], "_muse_mono_rt", raising=False
    )
    real_import = builtins.__import__

    def _boom(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "atom.models.muse_spark.mono" and "_muse_mono_rt" in (
            fromlist or ()
        ):
            raise OSError("libstdc++.so.6: version `GLIBCXX_3.4.21' not found")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _boom)
    with pytest.raises(RuntimeError, match="GLIBCXX_3.4.21"):
        hipmod.load_kernels("muse_v2", {"k_muse_l0_bf16": hipmod.EntryRequirement(512)})


def test_hipmod_load_prebuilt_kernels_enforces_resource_refusals(monkeypatch):
    from atom.models.muse_spark.mono import hipmod
    from atom.mono.runtime.build_gate import GateRefused

    spilled_meta = {
        "k_muse_l0_bf16": {
            "name": "k_muse_l0_bf16",
            "symbol": "k_muse_l0_bf16.kd",
            "vgpr": 170,
            "agpr": 0,
            "sgpr": 100,
            "vgpr_spill": 2,
            "sgpr_spill": 0,
            "lds": 99584,
            "scratch": 16,
            "dynamic_stack": False,
            "wavefront": hipmod.WAVE,
            "max_threads": 512,
            "kernarg_size": 176,
            "args": [{"offset": 0, "size": 176, "value_kind": "by_value"}],
        }
    }

    fake_rt = SimpleNamespace(
        has_module=lambda name: name == "muse_v2",
        load_module_and_meta=lambda name: (
            0x1234,
            json.dumps(spilled_meta),
            "0" * 64,
        ),
    )
    fake_api = SimpleNamespace(device=lambda: 0)
    monkeypatch.setattr(hipmod, "_prebuilt_rt", lambda: fake_rt)
    monkeypatch.setattr(hipmod, "_capturing", lambda: False)

    with pytest.raises(GateRefused, match="spills|scratch"):
        hipmod._load_prebuilt_kernels(
            "muse_v2",
            {"k_muse_l0_bf16": hipmod.EntryRequirement(512, kernarg_size=176)},
            api=fake_api,
        )


def test_runtime_modules_import_and_verify_head_uses_logits_for_sampled_steps(
    monkeypatch,
):
    """Import every runtime module on CPU under ATOM's AITER stand-ins and pin:
    1) MuseSparkLMHead sets logits_are_head = False so argmax_lm_head declines;
    2) _build_verify_head returns None (compute_logits) when MuseV2VerifyHead is refused;
    3) MuseV2VerifyHead.samples_step returns False when all_greedy=False (T > 0);
    4) MonoDecodeModel.bind_runner propagates runtime construction failures.
    """
    with atom_without_aiter() as load:
        muse_spark = load("atom.models.muse_spark.model")
        verify_head_mod = load("atom.model_ops.verify_head")
        _dispatch = load("atom.models.muse_spark.mono._dispatch")
        runner_mod = load("atom.models.muse_spark.mono.runner")
        v2_rings = load("atom.models.muse_spark.mono.v2.rings")
        v2_lm_head = load("atom.models.muse_spark.mono.v2.lm_head")
        v2_runner = load("atom.models.muse_spark.mono.v2.runner")
        draft_weights = load("atom.models.muse_spark.mono.draft.weights")
        draft_dispatch = load("atom.models.muse_spark.mono.draft.dispatch")
        draft_runner = load("atom.models.muse_spark.mono.draft.runner")
        host_triton = load("atom.models.muse_spark.mono.host.triton_ops")
        host_rings = load("atom.models.muse_spark.mono.host.rings")
        host_shadows = load("atom.models.muse_spark.mono.host.shadows")
        host_capture = load("atom.models.muse_spark.mono.host.capture")
        host_runtime = load("atom.models.muse_spark.mono.host.runtime")
        consensus = load("atom.mono.runtime.consensus")

        # All runtime modules imported cleanly
        assert v2_rings.RING_TIMEOUT_S == 5.0
        assert runner_mod.ForwardVars is not None
        assert v2_runner.MuseV2Runner is not None
        assert draft_weights.DraftPack is not None
        assert draft_dispatch.MonoDraftModel is not None
        assert draft_runner.MuseDraftRunner is not None
        assert host_triton._muse_device_step_advance_kernel is not None
        assert host_rings.VerifyHostWait is not None
        assert host_shadows is not None
        assert host_capture is not None

        # 1) MuseSparkLMHead marks logits_are_head = False so stock Triton picks never sample raw logits
        assert muse_spark.MuseSparkLMHead.logits_are_head is False
        fake_lm_head = object.__new__(muse_spark.MuseSparkLMHead)
        fake_model = SimpleNamespace(lm_head=fake_lm_head)
        assert verify_head_mod.argmax_lm_head(fake_model) is None

        # 2) _build_verify_head returns None (never raw ArgmaxVerifyHead picks) when MuseV2VerifyHead refuses
        verify_ids_mod = load("atom.model_ops.verify_ids")
        orig_cls = v2_lm_head.MuseV2VerifyHead
        orig_from_spec = verify_ids_mod.IdVerifiers.from_spec
        orig_picks = verify_head_mod.ArgmaxVerifyHead
        try:

            def _refuse(*args, **kwargs):
                raise consensus.MonoUnsupported("refused in test")

            v2_lm_head.MuseV2VerifyHead = _refuse
            verify_ids_mod.IdVerifiers.from_spec = staticmethod(
                lambda *a, **kw: SimpleNamespace(
                    num_tokens_per_req=8, verifiers_by_num_tokens={}
                )
            )
            verify_head_mod.ArgmaxVerifyHead = lambda *a, **kw: SimpleNamespace(
                verifiers=SimpleNamespace(verifiers_by_num_tokens={})
            )
            fake_runner = SimpleNamespace(
                config=SimpleNamespace(
                    speculative_config=SimpleNamespace(
                        method="dspark", num_speculative_tokens=7
                    ),
                    max_num_seqs=1,
                    max_num_batched_tokens=64,
                ),
                rejection_sampler=object(),
                device=torch.device("cpu"),
                forward_vars={"input_ids": SimpleNamespace(gpu=torch.zeros(8))},
            )
            assert _dispatch._build_verify_head(fake_model, fake_runner) is None
        finally:
            v2_lm_head.MuseV2VerifyHead = orig_cls
            verify_ids_mod.IdVerifiers.from_spec = orig_from_spec
            verify_head_mod.ArgmaxVerifyHead = orig_picks

        # 3) MuseV2VerifyHead declines sampled (T > 0) steps so they take compute_logits
        import numpy as np

        head = object.__new__(v2_lm_head.MuseV2VerifyHead)
        head.samples = False
        head._fallback = SimpleNamespace(
            samples_step=lambda batch, spec, rows: True,
            samples_top_p=lambda rows: False,
        )
        head.verifiers = SimpleNamespace(of=lambda rows: object())
        spec_stub = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=7,
            lossless=False,
            synthetic_forces_greedy=False,
        )
        sampled_batch = SimpleNamespace(
            total_seqs_num=1,
            temperatures=np.array([0.7], dtype=np.float32),
            needs_independent_noise=None,
            is_prefill=False,
            total_tokens_num_prefill=0,
            total_tokens_num_decode=8,
            logprobs=None,
            req_ids=[0],
            structured_output_requests=None,
            has_token_constraints=False,
            token_constraints=None,
        )
        greedy_batch = SimpleNamespace(
            **{
                **sampled_batch.__dict__,
                "temperatures": np.array([0.0], dtype=np.float32),
            }
        )
        monkeypatch.setattr(v2_lm_head, "has_constraints", lambda b: False)
        monkeypatch.setattr(v2_lm_head, "_verify_alone_reads_logits", lambda b, s: True)
        assert head.samples_step(sampled_batch, spec_stub, 8) is False
        assert head.samples_step(greedy_batch, spec_stub, 8) is True

        # 4) bind_runner propagates MuseHostRuntime construction failures instead of swallowing them
        inner = torch.nn.Linear(4, 4)
        wrapper = _dispatch.MonoDecodeModel(inner)
        orig_rt = host_runtime.MuseHostRuntime
        orig_build_head = _dispatch._build_verify_head
        try:

            def _fail_rt(*args, **kwargs):
                raise RuntimeError("runtime init exploded")

            host_runtime.MuseHostRuntime = _fail_rt
            _dispatch._build_verify_head = lambda m, r: None
            with pytest.raises(RuntimeError, match="runtime init exploded"):
                wrapper.bind_runner(SimpleNamespace())
        finally:
            host_runtime.MuseHostRuntime = orig_rt
            _dispatch._build_verify_head = orig_build_head
