# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU unit tests for the Muse Spark mono decode host package, prebuilt abi3
code-object loader, and shared ATOM step-contract helpers: public dispatch
gate, abi3 runtime self-test and ABI struct layout assertions, config refusal
guards, hipmod load-error and resource gating, full runtime module imports,
T > 0 and RELAXED_TOP_N verify-head selection, bind_runner error propagation,
host-mirrored D2HQueue.send, apply_carryover_status, mapped-ring timeout error
propagation, and decode-step routing / prepare_step guards."""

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

    assert "KV cache dtype" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE)
    cfg.kv_cache_dtype = muse_cfg.KV_CACHE_DTYPE
    assert "KV page" in muse_cfg.config_refusal(cfg, muse_cfg.PAGE * 2)
    assert muse_cfg.config_refusal(cfg, muse_cfg.PAGE) is None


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


def test_d2h_queue_send_returns_none_for_host_mirrored_tensor(monkeypatch):
    from atom.model_engine import output_transfer
    from atom.model_engine.output_transfer import D2HQueue, attach_host_mirror

    real_empty = torch.empty
    monkeypatch.setattr(
        output_transfer.torch,
        "empty",
        lambda *a, **kw: real_empty(*a, **{**kw, "pin_memory": False}),
    )
    monkeypatch.setattr(output_transfer.torch.cuda, "Event", lambda: object())

    waited = []

    class _HostWait:
        def synchronize(self) -> None:
            waited.append(True)

    gpu_stub = torch.zeros((1, 7), dtype=torch.int64)
    host_view = torch.tensor([[10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    attach_host_mirror(gpu_stub, host_view, _HostWait())

    queue = D2HQueue(capacity=16, stream=None)
    assert queue.send(gpu_stub) is None
    got = queue.receive()
    assert waited == [True]
    assert np.array_equal(got, host_view.numpy())


@pytest.fixture(scope="module")
def muse_mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            muse_spark=load("atom.models.muse_spark.model"),
            model_runner=load("atom.model_engine.model_runner"),
            dspark_proposer=load("atom.spec_decode.dspark_proposer"),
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
    assert muse_mods.v2_rings.RING_TIMEOUT_S == 20.0
    assert muse_mods.runner.ForwardVars is not None
    assert muse_mods.v2_runner.MuseV2Runner is not None
    assert muse_mods.draft_weights.DraftPack is not None
    assert muse_mods.draft_dispatch.MonoDraftModel is not None
    assert muse_mods.draft_runner.MuseDraftRunner is not None
    assert muse_mods.host_triton._muse_device_step_advance_kernel is not None
    assert muse_mods.host_rings.VerifyHostWait is not None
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
    head._fallback = SimpleNamespace(samples_top_p=lambda rows: False)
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


def test_ring_wait_timeout_raises_and_settle_outputs_reraises(muse_mods):
    fake_rings = SimpleNamespace(
        closed=False,
        read_verify=lambda seq: None,
        read_draft=lambda seq: None,
    )
    rt = object.__new__(muse_mods.host_runtime.MuseHostRuntime)
    rt._ring_failure = None

    wait_v = muse_mods.host_rings.VerifyHostWait(
        fake_rings, 7, on_failure=rt.note_ring_failure
    )
    with pytest.raises(TimeoutError, match="seq 7"):
        wait_v.synchronize()
    with pytest.raises(TimeoutError, match="the previous step's ids"):
        rt.settle_outputs(deferred=True)
    # Cleared after re-raising
    rt.settle_outputs(deferred=True)

    wait_d = muse_mods.host_rings.DraftHostWait(
        fake_rings, 9, on_failure=rt.note_ring_failure
    )
    with pytest.raises(TimeoutError, match="seq 9"):
        wait_d.synchronize()
    with pytest.raises(TimeoutError, match="this step's ids"):
        rt.settle_outputs(deferred=False)


def test_apply_carryover_status_maps_rejected_and_bonus_counts(muse_mods):
    mapped = []
    proc = SimpleNamespace(
        carries_over=False,
        prev_batch=SimpleNamespace(total_seqs_num=1),
        prev_rejected_num=None,
        prev_bonus_num=None,
        spec_status_owed=False,
        _status_locs=None,
        num_rejected=None,
        num_bonus=None,
        _map_spec_status=lambda: mapped.append(True),
        recv_spec_status=lambda: (np.array([2], np.int32), np.array([1], np.int32)),
    )
    batch = SimpleNamespace(
        produces_output=lambda: True,
        num_rejected=np.zeros(1, np.int32),
        num_bonus=np.zeros(1, np.int32),
    )
    locs = SimpleNamespace(deferred_curr=[0])
    muse_mods.model_runner.tokenIDProcessor.apply_carryover_status(
        proc, batch, locs, defer_spec_status=True
    )
    assert proc.carries_over is True
    assert proc.spec_status_owed is True
    assert proc._status_locs is locs
    assert mapped == [True]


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

    # prepare_step declines when inactive / clean graph not recorded
    rt = object.__new__(muse_mods.host_runtime.MuseHostRuntime)
    rt.active = False
    rt.recorder = SimpleNamespace(
        step_graph_clean=None, step_graph=None, clean_step_armed=False
    )
    assert rt.prepare_step(SimpleNamespace(), SimpleNamespace()) is None
    assert rt.step_override(torch.zeros(8), 1, SimpleNamespace()) is None


def test_served_step_eligibility_declines_when_relaxed_mtp_enabled(
    monkeypatch, muse_mods
):
    guard = object.__new__(muse_mods.host_shadows.ShadowGuard)
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_mixed=False,
        total_tokens_num_prefill=0,
        total_seqs_num_prefill=0,
        next_token_ids=None,
        num_scheduled_tokens=np.array([8], dtype=np.int32),
        total_seqs_num=1,
        total_tokens_num=8,
        total_seqs_num_decode=1,
        num_spec_step=7,
        any_logprobs=False,
        structured_requests=None,
        required_channel=None,
        state_maintenance_ops=None,
        temperatures=np.array([0.0], dtype=np.float32),
        needs_independent_noise=np.array([False], dtype=bool),
    )
    monkeypatch.setattr(muse_mods.host_shadows, "has_constraints", lambda b: False)
    monkeypatch.setattr(muse_mods.verify_head, "RELAXED_TOP_N", 1)
    assert guard.batch_rows_ok(batch) is True
    monkeypatch.setattr(muse_mods.verify_head, "RELAXED_TOP_N", 10)
    assert guard.batch_rows_ok(batch) is False


def test_dspark_fused_block_staging_plan_guards_and_launch(monkeypatch, muse_mods):
    dp = muse_mods.dspark_proposer
    DSparkProposer = dp.DSparkProposer

    anchor_ids = torch.zeros(1, dtype=torch.int32)
    anchor_pos = torch.zeros(1, dtype=torch.int64)
    block_tables = torch.zeros((2, 16), dtype=torch.int32)
    alloc_pages = torch.tensor([4], dtype=torch.int32)
    next_ids = torch.zeros(1, dtype=torch.int32)
    positions = torch.zeros(8, dtype=torch.int64)
    rows = torch.zeros(1, dtype=torch.int32)
    ctx_n = torch.zeros(1, dtype=torch.int32)

    def _make_proposer(
        *,
        with_draft: bool = True,
        dcp_world_size: int = 1,
        has_pool_spec: bool = False,
        **overrides,
    ):
        p = object.__new__(DSparkProposer)
        p.speculative_config = SimpleNamespace(use_dspark_with_draft=lambda: with_draft)
        p.dcp_world_size = dcp_world_size
        p.model = SimpleNamespace(
            kv_pool_spec=object() if has_pool_spec else None,
            draft_block_has_anchor=True,
        )
        p.mtp_k = 7
        p.runner = SimpleNamespace(
            block_size=16,
            draft_kv_builder=SimpleNamespace(kv_pool=SimpleNamespace(entry_tokens=16)),
        )
        p._write_context = p._write_window_state_context
        p._blk_positions = torch.zeros((2, 8), dtype=torch.int64)
        p._blk_slots = torch.zeros(16, dtype=torch.int64)
        p._blk_ctx_lens = torch.zeros(2, dtype=torch.int32)
        p.block = SimpleNamespace(
            capture_epilogue=True,
            is_captured=lambda bs: bs == 1,
            buffer=lambda name, bs: (
                anchor_ids if name == "anchor_ids" else anchor_pos
            ),
        )
        for k, v in overrides.items():
            setattr(p, k, v)
        return p

    call_kw = {
        "running_bs": 1,
        "next_ids": next_ids,
        "positions": positions,
        "rows": rows,
        "block_tables": block_tables,
        "alloc_pages": alloc_pages,
        "ctx_n_tensor": ctx_n,
        "vocab_max": 200000,
    }

    # Every refusal guard returns None
    assert _make_proposer(with_draft=False).fused_block_staging_plan(**call_kw) is None
    assert (
        _make_proposer(dcp_world_size=2, has_pool_spec=False).fused_block_staging_plan(
            **call_kw
        )
        is None
    )
    assert (
        _make_proposer(_write_context=object()).fused_block_staging_plan(**call_kw)
        is None
    )
    assert _make_proposer(block=None).fused_block_staging_plan(**call_kw) is None
    assert (
        _make_proposer(
            block=SimpleNamespace(capture_epilogue=False, is_captured=lambda bs: True)
        ).fused_block_staging_plan(**call_kw)
        is None
    )
    assert (
        _make_proposer(
            block=SimpleNamespace(capture_epilogue=True, is_captured=lambda bs: False)
        ).fused_block_staging_plan(**call_kw)
        is None
    )

    # Happy path populates all 20 plan entries with expected views and scalars
    proposer = _make_proposer()
    plan = proposer.fused_block_staging_plan(**call_kw)
    assert plan is not None
    assert plan["running_bs"] == 1
    assert plan["scheduled_bs"] == 1
    assert plan["T"] == 8
    assert plan["write_ctx_n"] == 1
    assert plan["entry_tokens"] == 16
    assert plan["pad_ctx_len"] == 9
    assert plan["vocab_max"] == 200000
    assert plan["block_tables_stride0"] == int(block_tables.stride(0))
    assert plan["block_tables_cols"] == 16
    assert plan["anchor_positions"] is anchor_pos
    assert plan["ids_out"] is anchor_ids
    assert plan["block_positions"].shape == (1, 8)
    assert plan["slots"].shape == (1, 8)
    assert plan["ctx_lens"].shape == (1,)

    # stage_block_fused dispatches _stage_block_fused_kernel with exact grid/args/kwargs
    launched = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            launched["grid"] = grid

            def _call(*args, **kwargs):
                launched["args"] = args
                launched["kwargs"] = kwargs

            return _call

    monkeypatch.setattr(dp, "_stage_block_fused_kernel", _FakeKernel())
    monkeypatch.setattr(dp.triton, "next_power_of_2", lambda n: 8, raising=False)
    DSparkProposer.stage_block_fused(plan)
    assert launched["grid"] == (1,)
    assert len(launched["args"]) == 18
    assert launched["args"][0] is anchor_pos
    assert launched["args"][8] is anchor_ids
    assert launched["args"][15] == 16
    assert launched["args"][16] == 9
    assert launched["args"][17] == 200000
    assert launched["kwargs"] == {"T": 8, "TP": 8, "num_warps": 1}
