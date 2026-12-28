# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for the Muse Spark mono decode host package and prebuilt abi3
code-object loader: public dispatch gate, abi3 runtime self-test and ABI struct
layout assertions, config refusal guards (including ATOM_ENABLE_RELAXED_MTP),
hipmod load-error and resource gating, full runtime module imports, T > 0 and
RELAXED_TOP_N verify-head selection, bind_runner error propagation, HostRingWait
timeout error propagation, MuseSparkDFlash2 / MonoDraftModel fused block
metadata delegation, and decode-step routing / prepare_step / step-advance
formula parity guards."""

import builtins
import ctypes
import json
import sys
import types
from types import SimpleNamespace

import numpy as np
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
    monkeypatch.setattr(muse_cfg.envs, "ATOM_ENABLE_RELAXED_MTP", False)

    assert "KV cache dtype" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE)
    cfg.kv_cache_dtype = muse_cfg.KV_CACHE_DTYPE
    assert "KV page" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE * 2)
    assert muse_cfg.config_refusal(cfg, muse_cfg.PAGE) is None

    monkeypatch.setattr(muse_cfg.envs, "ATOM_ENABLE_RELAXED_MTP", True)
    assert "ATOM_ENABLE_RELAXED_MTP" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE)


def test_hipmod_missing_runtime_surfaces_load_error(monkeypatch):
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


@pytest.fixture(scope="module")
def muse_mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            muse_spark=load("atom.models.muse_spark.model"),
            dflash2=load("atom.models.muse_spark.dflash2"),
            model_runner=load("atom.model_engine.model_runner"),
            verify_head=load("atom.model_ops.verify_head"),
            consensus=load("atom.mono.runtime.consensus"),
            _dispatch=load("atom.models.muse_spark.mono._dispatch"),
            runner=load("atom.models.muse_spark.mono.runner"),
            v2_rings=load("atom.models.muse_spark.mono.v2.rings"),
            v2_lm_head=load("atom.models.muse_spark.mono.v2.lm_head"),
            v2_runner=load("atom.models.muse_spark.mono.v2.runner"),
            draft_weights=load("atom.models.muse_spark.mono.draft.weights"),
            draft_dispatch=load("atom.models.muse_spark.mono.draft.dispatch"),
            draft_runner=load("atom.models.muse_spark.mono.draft.runner"),
            host_triton=load("atom.models.muse_spark.mono.host.triton_ops"),
            host_rings=load("atom.models.muse_spark.mono.host.rings"),
            host_shadows=load("atom.models.muse_spark.mono.host.shadows"),
            host_capture=load("atom.models.muse_spark.mono.host.capture"),
            host_runtime=load("atom.models.muse_spark.mono.host.runtime"),
        )


def test_runtime_modules_import_cleanly(muse_mods):
    assert muse_mods.v2_rings.RING_TIMEOUT_S > 0.0
    assert muse_mods.runner.ForwardVars is not None
    assert muse_mods.v2_runner.MuseV2Runner is not None
    assert muse_mods.draft_weights.DraftPack is not None
    assert muse_mods.draft_dispatch.MonoDraftModel is not None
    assert muse_mods.draft_runner.MuseDraftRunner is not None
    assert muse_mods.host_triton._muse_device_step_advance_kernel is not None
    assert muse_mods.host_triton.muse_next_id_kernel is not None
    assert muse_mods.host_rings.HostRingWait is not None
    assert muse_mods.host_shadows.ShadowGuard is not None
    assert muse_mods.host_capture.StepGraphRecorder is not None
    assert muse_mods.host_runtime.MuseHostRuntime.__bases__ == (object,)


def test_muse_spark_lm_head_declines_stock_argmax_picks(muse_mods):
    assert muse_mods.muse_spark.MuseSparkLMHead.logits_are_head is False
    fake_lm_head = object.__new__(muse_mods.muse_spark.MuseSparkLMHead)
    fake_model = SimpleNamespace(lm_head=fake_lm_head)
    assert muse_mods.verify_head.argmax_lm_head(fake_model) is None


def test_build_verify_head_returns_none_when_mono_head_refuses(monkeypatch, muse_mods):
    def _refuse(*args, **kwargs):
        raise muse_mods.consensus.MonoUnsupported("refused in test")

    monkeypatch.setattr(muse_mods.v2_lm_head, "MuseV2VerifyHead", _refuse)
    monkeypatch.setattr(
        muse_mods.model_runner,
        "build_argmax_verify_picks",
        lambda lm_head, runner: (
            SimpleNamespace(verifiers=SimpleNamespace(verifiers_by_num_tokens={})),
            8,
        ),
    )
    fake_model = SimpleNamespace(lm_head=object())
    assert muse_mods._dispatch._build_verify_head(fake_model, SimpleNamespace()) is None


def test_verify_head_samples_step_declines_sampled_and_relaxed_mtp(
    monkeypatch, muse_mods
):
    head = object.__new__(muse_mods.v2_lm_head.MuseV2VerifyHead)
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
    monkeypatch.setattr(muse_mods.verify_head, "has_constraints", lambda b: False)
    monkeypatch.setattr(
        muse_mods.verify_head, "_verify_alone_reads_logits", lambda b, s: True
    )
    monkeypatch.setattr(muse_mods.verify_head, "RELAXED_TOP_N", 1)
    assert head.samples_step(sampled_batch, spec_stub, 8) is False
    assert head.samples_step(greedy_batch, spec_stub, 8) is True

    monkeypatch.setattr(muse_mods.verify_head, "RELAXED_TOP_N", 10)
    assert head.samples_step(greedy_batch, spec_stub, 8) is False


def test_bind_runner_propagates_runtime_construction_error(monkeypatch, muse_mods):
    inner = torch.nn.Linear(4, 4)
    wrapper = muse_mods._dispatch.MonoDecodeModel(inner)

    def _fail_rt(*args, **kwargs):
        raise RuntimeError("runtime init exploded")

    monkeypatch.setattr(muse_mods.host_runtime, "MuseHostRuntime", _fail_rt)
    with pytest.raises(RuntimeError, match="runtime init exploded"):
        wrapper.bind_runner(SimpleNamespace())


def test_host_ring_wait_raises_on_timeout_and_closed_ring(muse_mods):
    HostRingWait = muse_mods.host_rings.HostRingWait

    timeout_rings = SimpleNamespace(
        closed=False,
        read_verify=lambda seq: None,
        read_draft=lambda seq: None,
    )
    wait_v = HostRingWait(timeout_rings, 7, timeout_rings.read_verify, "verify")
    with pytest.raises(TimeoutError, match="verify.*seq 7.*timeout"):
        wait_v.synchronize()

    wait_d = HostRingWait(timeout_rings, 9, timeout_rings.read_draft, "draft")
    with pytest.raises(TimeoutError, match="draft.*seq 9.*timeout"):
        wait_d.synchronize()

    closed_rings = SimpleNamespace(closed=True, read_verify=lambda seq: (0, 0))
    wait_c = HostRingWait(closed_rings, 3, closed_rings.read_verify, "verify")
    with pytest.raises(TimeoutError, match="seq 3.*ring closed"):
        wait_c.synchronize()

    ready_calls = []
    ok_rings = SimpleNamespace(
        closed=False,
        read_verify=lambda seq: (ready_calls.append(seq), (0, 0))[1],
    )
    wait_ok = HostRingWait(ok_rings, 11, ok_rings.read_verify, "verify")
    wait_ok.synchronize()
    wait_ok.synchronize()  # idempotent once done
    assert ready_calls == [11]


def test_mono_draft_build_block_metadata_records_buffers_and_arms_ctx_n(muse_mods):
    dflash = object.__new__(muse_mods.dflash2.MuseSparkDFlash2)
    assert dflash.fused_block_metadata_ok() is True

    calls = []
    flushed = []
    ctx_n_sentinel = torch.zeros(1, dtype=torch.int32)
    inner = SimpleNamespace(
        fused_block_metadata_ok=lambda: True,
        build_block_metadata=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    wrapper = object.__new__(muse_mods.draft_dispatch.MonoDraftModel)
    wrapper.model = inner
    wrapper._block_meta_buffers = None
    wrapper._pending = True
    wrapper._armed = False
    wrapper._ctx_n_armed = False
    wrapper._ctx_n_deferred_pending = True
    wrapper._pass_takes_context = lambda rows: rows == 1
    wrapper._runner = lambda: SimpleNamespace(ctx_n_tensor=lambda: ctx_n_sentinel)
    wrapper._flush = lambda: flushed.append(True)

    anchor_pos = torch.zeros(1, dtype=torch.int64)
    block_pos = torch.zeros((1, 8), dtype=torch.int64)
    slots = torch.zeros((1, 8), dtype=torch.int64)
    ctx_lens = torch.zeros(1, dtype=torch.int32)
    ids_out = torch.zeros(1, dtype=torch.int32)
    stage = (
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(8, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int32),
        ids_out,
    )
    wrapper.build_block_metadata(
        None,
        torch.zeros((1, 16), dtype=torch.int32),
        anchor_pos,
        block_pos,
        slots,
        ctx_lens,
        torch.ones(1, dtype=torch.int32),
        1,
        16,
        9,
        stage,
    )
    assert wrapper.fused_block_metadata_ok() is True
    assert flushed == []
    assert wrapper._pending is False
    assert wrapper._armed is True
    assert wrapper._ctx_n_armed is True
    assert len(calls) == 1
    assert calls[0][1]["ctx_n_tensor"] is ctx_n_sentinel
    saved = wrapper.block_meta_buffers
    assert saved["anchor_positions"] is anchor_pos
    assert saved["block_positions"] is block_pos
    assert saved["slots"] is slots
    assert saved["ctx_lens"] is ctx_lens
    assert saved["ids_out"] is ids_out
    assert saved["entry_tokens"] == 16
    assert saved["pad_ctx_len"] == 9


def test_decode_step_route_and_prepare_step_contract(muse_mods):
    assert (
        muse_mods._dispatch.is_supported_decode_step(
            8, 1, is_prefill=False, is_dummy=False
        )
        is True
    )
    assert (
        muse_mods._dispatch.is_supported_decode_step(
            8, 2, is_prefill=False, is_dummy=False
        )
        is False
    )
    assert (
        muse_mods._dispatch.is_supported_decode_step(
            8, 1, is_prefill=True, is_dummy=False
        )
        is False
    )

    wrapper = muse_mods._dispatch.MonoDecodeModel(torch.nn.Linear(4, 4))
    fc = SimpleNamespace(
        context=SimpleNamespace(
            is_draft=False, is_prefill=False, is_dummy_run=False, running_bs=1
        ),
        attn_metadata=SimpleNamespace(max_seqlen_q=8),
        ubatch_slices=None,
    )
    assert wrapper.route(fc, torch.zeros(8, dtype=torch.int32), None, None) is None
    assert (
        wrapper.route(fc, torch.zeros(8, dtype=torch.int32), object(), None)
        == "pipeline or embedding input"
    )

    rt = object.__new__(muse_mods.host_runtime.MuseHostRuntime)
    rt.active = False
    rt.recorder = SimpleNamespace(
        has_clean_graph=lambda: False,
        has_step_graph=lambda: False,
        disarm_clean=lambda: None,
        take_armed_clean=lambda: False,
    )
    assert rt.prepare_step(SimpleNamespace(), SimpleNamespace()) is None
    assert rt.step_override(torch.zeros(8), 1, SimpleNamespace()) is None


def test_step_advance_swa_and_ring_slot_formulas_match_owners():
    """Pin the SWA and DraftWindow ring-slot derivations in
    ``_muse_device_step_advance_kernel`` against ``AiterAttentionMetadataBuilder``'s
    expanded ``page_tables_swa`` layout and ``DraftWindow``'s ring-slot rule."""
    block_size, page_tokens = 64, 16
    ratio = block_size // page_tokens
    num_blocks = 128
    # Simulate AiterAttentionMetadataBuilder's expanded SWA page table:
    # page_tables_swa[col * ratio + j] = swa_map[block_tables[col]] * ratio + j
    block_tables = np.arange(10, 10 + num_blocks, dtype=np.int64)
    swa_map = (block_tables * 7 + 3) % 862
    page_tables_swa = np.empty(num_blocks * ratio, dtype=np.int64)
    for col in range(num_blocks):
        for j in range(ratio):
            page_tables_swa[col * ratio + j] = swa_map[col] * ratio + j

    for pos in (0, 1, 15, 16, 63, 64, 127, 128, 2047, 2048, num_blocks * 64 - 1):
        # Owner (AiterAttentionMetadataBuilder) formula
        owner_swa_slot = int(swa_map[pos // block_size] * block_size + pos % block_size)
        # _muse_device_step_advance_kernel formula from page_tables_swa
        swa_p = pos // page_tokens
        swa_r = pos - swa_p * page_tokens
        kernel_swa_slot = int(page_tables_swa[swa_p] * page_tokens + swa_r)
        assert kernel_swa_slot == owner_swa_slot

    # Simulate DraftWindow's ring-slot formula vs _muse_device_step_advance_kernel
    ring_blocks = 32
    ring_tokens = ring_blocks * block_size
    draft_bt = np.arange(100, 100 + ring_blocks, dtype=np.int64)
    for pos in (0, 1, 63, 64, 2047, 2048, 2049, 8191, 8192, 10000):
        # DraftWindow ring formula
        ring_pos = pos % ring_tokens
        owner_ring_slot = int(
            draft_bt[ring_pos // block_size] * block_size + ring_pos % block_size
        )
        # _muse_device_step_advance_kernel formula
        r_blk = (pos // block_size) % ring_blocks
        r_off = pos - (pos // block_size) * block_size
        kernel_ring_slot = int(draft_bt[r_blk] * block_size + r_off)
        assert kernel_ring_slot == owner_ring_slot
