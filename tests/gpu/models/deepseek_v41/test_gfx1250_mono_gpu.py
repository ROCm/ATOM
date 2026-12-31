# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch step's host side where its modules need a GPU: aiter's blockscale
GEMM, the mono dispatch and the step's sampling columns."""

import threading
from types import SimpleNamespace
from unittest import mock

import pytest


def atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "is_multinode_tp": False,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "compilation_config": SimpleNamespace(level=0),
        "kv_cache_dtype": "fp4",
        "index_cache_dtype": "fp4",
        "index_cache_layout": "natural",
        "speculative_config": SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            synthetic_acceptance_rates=None,
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def make_host(monkeypatch):
    """The gfx1250 host modules with the deployment probes pinned (the real aiter stack)."""
    import torch
    from torch import nn

    from atom.models.deepseek_v41.mono import gfx1250
    from atom.models.deepseek_v41.mono.gfx1250 import config, dispatch
    from atom.models.deepseek_v41.mono.gfx1250 import device_query as gate_query
    from atom.models.deepseek_v41.mono.kernels.dims import Dims
    from atom.mono.runtime import deployment

    real_device_refusal = config.device_refusal
    # the deployment tests must not depend on the GPU they run on: the device gate stands down
    monkeypatch.setattr(deployment, "_gfx", lambda: "gfx1250")
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setattr(deployment, "_takes_weight_updates", lambda c: False)
    monkeypatch.setattr(deployment, "_uses_tr_hybrid", lambda c: False)
    monkeypatch.setattr(deployment, "pcp_group_size_of", lambda c: 1)
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    monkeypatch.setattr(config, "device_refusal", lambda *args, **kwargs: None)
    return SimpleNamespace(
        torch=torch,
        nn=nn,
        gfx1250=gfx1250,
        config=config,
        dispatch=dispatch,
        gate_query=gate_query,
        Dims=Dims,
        real_device_refusal=real_device_refusal,
    )


@pytest.fixture
def host(monkeypatch):
    return make_host(monkeypatch)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(host, monkeypatch):
    from atom.models.deepseek_v41.mono import dispatch as mono_dispatch

    monkeypatch.setattr(host.gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter, metadata_builder=None):
        seen["args"] = (model, cfg, drafter, metadata_builder)
        return "single"

    monkeypatch.setattr(host.dispatch, "install_single_step", install)
    cfg, builder = atom_config(), object()
    assert (
        mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=builder)
        == "single"
    )
    assert seen["args"] == ("m", cfg, "d", builder)


def test_sampling_columns_take_the_runners_greedy_test_and_clamp(host):
    """A request's greedy flag is ``is_greedy``, a sampled one's inverse temperature the fp32 reciprocal of ModelRunner's clamp on
    both sides of ``SAMPLER_EPS``; greedy requests and rows past the batch read 1."""
    import numpy as np

    from atom.models.deepseek_v41.mono.gfx1250 import inputs
    from atom.sampling_params import SAMPLER_EPS, is_greedy

    eps = np.float32(SAMPLER_EPS)
    temps = np.array(
        [0.0, 1e-12, eps, np.nextafter(eps, np.float32(1)), 1e-7, 0.7], np.float32
    )
    top_ps = np.full(len(temps), 0.9, np.float32)
    sp = inputs.static_sampling_columns(temps, top_ps)
    rows = len(temps) * host.config.ROWS_PER_REQ
    clamped = np.maximum(temps, eps).astype(np.float32)
    greedy = is_greedy(temps)
    assert greedy.tolist() == [True, True, True, False, False, False]
    inv_t = np.where(greedy, np.float32(1), np.float32(1) / clamped)
    per_row = np.repeat(np.arange(len(temps)), host.config.ROWS_PER_REQ)
    assert np.array_equal(sp[:rows, 0], inv_t[per_row])
    assert np.array_equal(sp[:rows, 4], inv_t[per_row])
    assert np.array_equal(sp[:rows, 1], np.where(greedy, 1.0, top_ps)[per_row])
    assert np.array_equal(sp.view(np.int32)[:rows, 3], greedy[per_row])
    assert (sp[rows:, [0, 1, 4]] == 1).all() and (
        sp.view(np.int32)[rows:, 3] == 1
    ).all()


# The tests below import modules (the runner, the attention backend) whose import reaches triton's driver.


def test_launch_watch_follows_a_live_runner_and_ends_with_it(monkeypatch):
    """The launch watch thread checks the runner every period while it lives, holds no strong reference between checks and
    returns once the runner is gone."""
    import gc
    import weakref

    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    noted = []  # what each check was handed (no reference to the runner kept)

    class Fake:
        def _blocked_watch(self, was):
            noted.append(was)
            return was + 1.0

    held = [Fake()]
    ref = weakref.ref(held[0])
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:  # the runner is dropped while the watch sleeps
            held.clear()
            gc.collect()
            assert ref() is None

    # the module's name, not ``time.sleep`` itself: other threads of the process sleep too
    monkeypatch.setattr(runner_mod, "time", SimpleNamespace(sleep=sleep))
    runner_mod._launch_watch(ref)  # returns: the referent is dead
    assert sleeps == [5.0, 5.0, 5.0]
    assert noted == [0.0, 1.0]  # checked while alive, the result carried forward
    assert ref() is None


def build_runner(monkeypatch, prepare):
    """``SingleStepRunner(...)`` over stand-ins for the device, the manifest and the tables, TP4 with widths 6 and 12;
    returns the runner module and the threads it started."""
    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    kernels = {
        "attention": SimpleNamespace(KG_RING=1, CTAS=256),
        "step": SimpleNamespace(stop_off=lambda: 0, IXR_OFF=0),
        "sample": SimpleNamespace(
            OUT_SLOT_ROW=1 << 20, COM_T0=0, COM_EXIT=1, COM_NEXIT=256
        ),
    }
    device = mock.MagicMock()
    device.zeros.return_value.numel.return_value = 0
    peer = mock.MagicMock()
    peer.return_value.addresses.tolist.return_value = [0] * runner_mod.TP
    started = []

    def thread(**kwargs):
        return SimpleNamespace(start=lambda: started.append(kwargs))

    stand_ins = {
        "torch": device,
        "abi": mock.MagicMock(
            K=kernels, **{"format_widths.return_value": frozenset({6, 12})}
        ),
        "buffers": SimpleNamespace(
            T_MAX=12,
            check_catalog=lambda k: [],
            scratch_bytes=lambda layers: {"outh": 0},
        ),
        "prebuilt_co": mock.Mock(),
        "xnack": mock.Mock(),
        "get_tensor_model_parallel_world_size": lambda: runner_mod.TP,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tp_group": mock.Mock(),
        "forced_acceptance_words": lambda rates: None,
        "SymmetricPeerBuffer": peer,
        "OutputGuard": mock.Mock(),
        "StepTables": mock.MagicMock(),
        "_base_model": lambda model: model,
        "threading": SimpleNamespace(
            Thread=thread, Lock=threading.Lock, Event=threading.Event
        ),
    }
    for name, value in stand_ins.items():
        monkeypatch.setattr(runner_mod, name, value)
    monkeypatch.setattr(runner_mod.SingleStepRunner, "prepare", prepare)
    cache = mock.Mock()
    cache.geometry = SimpleNamespace(
        index_fp4=False, index_layout="fp8", kv_dtype="bf16"
    )
    cache.geometry.window = lambda layer, pages: SimpleNamespace(ring_slots=1)
    return (
        runner_mod,
        started,
        lambda: runner_mod.SingleStepRunner(None, None, atom_config(), cache),
    )


def test_the_launch_watch_starts_after_every_width_and_holds_the_runner_weakly(
    monkeypatch,
):
    import gc

    events = []
    runner_mod, started, build = build_runner(
        monkeypatch, lambda self, rows: events.append((rows, len(started)))
    )
    runner = build()
    assert runner.served_widths == frozenset(runner.loaded_object_names)
    assert events == [(6, 0), (12, 0)]  # no thread while a width is being prepared
    (watch,) = started
    assert watch["target"] is runner_mod._launch_watch and watch["daemon"]
    (ref,) = watch["args"]
    assert ref() is runner
    del runner
    gc.collect()
    assert ref() is None  # the thread's argument does not keep it alive


def test_a_width_refused_at_startup_starts_no_watch_and_keeps_no_runner(monkeypatch):
    import gc
    import weakref

    from atom.mono.runtime.consensus import MonoUnsupported

    refs = []

    def prepare(self, rows):
        refs.append(weakref.ref(self))
        if rows == 12:
            raise MonoUnsupported("no object")

    _, started, build = build_runner(monkeypatch, prepare)
    with pytest.raises(MonoUnsupported, match="no object"):
        build()
    gc.collect()
    assert not started and refs[0]() is None


@pytest.mark.parametrize(
    "compact_tp4,planned,dummy,layers",
    [
        (False, False, None, [1]),
        (False, True, None, [1]),
        (True, False, None, [1]),
        (True, False, "empty", [1]),
        (True, False, None, []),
        (True, True, None, [1]),
    ],
)
def test_engram_collective_at_builder_construction(
    monkeypatch, compact_tp4, planned, dummy, layers
):
    from atom.model_ops.attentions.deepseek_v41 import backend
    from atom.models.deepseek_v41.flash_runner import CompactBackend
    from atom.models.deepseek_v41.flash_tp4 import FlashTp4RuntimeModel

    preparer = mock.Mock()
    geometry = SimpleNamespace(
        index_fp4=False,
        compress_ratios=[],
        window_fp8=False,
        ring_slots=1,
        layer_ratios=[],
        kv_dtype="fp4",
    )
    model_stub = (
        object.__new__(FlashTp4RuntimeModel) if compact_tp4 else SimpleNamespace()
    )
    runner = SimpleNamespace(
        attn_backend=CompactBackend if compact_tp4 else backend.DeepseekV41Backend,
        model=model_stub,
        block_size=64,
        forward_vars={"positions": SimpleNamespace()},
        config=SimpleNamespace(
            hf_config=SimpleNamespace(engram_layer_ids=layers),
            speculative_config=None,
            kv_cache_dtype="fp4",
            index_cache_dtype="bf16",
            index_cache_layout="natural",
            enable_tbo=False,
            plugin_config=None,
            disagg_is_decode=True,  # (no prefill here: no window fusion to decide)
            load_dummy=dummy,
            gpu_memory_utilization=0.9,
            model="m",
        ),
    )

    def common_init(self, model_runner):
        self.model_runner = model_runner
        self.max_bs, self.max_num_batched_tokens = 2, 12
        self.device, self.block_table_cols = "cpu", 4

    builder_cls = backend.DeepseekV41MetadataBuilder
    monkeypatch.setattr(backend.CommonAttentionBuilder, "__init__", common_init)
    monkeypatch.setattr(
        backend.DeepseekV4AttentionMetadataBuilder,
        "_state_slot_buffers",
        lambda *a, **k: {},
    )
    monkeypatch.setattr(backend, "build_v41_pool_geometry", lambda *a, **k: geometry)
    for name in ("_compress_plan_buffers", "_visible_buffers", "_engram_rows_buffer"):
        monkeypatch.setattr(builder_cls, name, staticmethod(lambda *a, **k: {}))
    monkeypatch.setattr(builder_cls, "_page_bound", lambda self, u: 1)
    monkeypatch.setattr(
        backend,
        "ScoreWorkspace",
        lambda *a, **k: SimpleNamespace(packed=True, capacity=1),
    )
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0" if compact_tp4 else "1")
    monkeypatch.setattr(backend, "local_model_dir", lambda m: "dir")
    monkeypatch.setattr(backend, "EngramInputPreparer", preparer)
    planner = mock.Mock(return_value=planned)
    monkeypatch.setattr(backend, "_single_step_planned", planner)
    build = runner.attn_backend.get_builder_cls()
    assert backend.DeepseekV41Backend.get_builder_cls() is builder_cls
    if compact_tp4 and planned:
        with pytest.raises(RuntimeError, match="single-launch"):
            build(model_runner=runner)
        preparer.from_checkpoint.assert_not_called()
        return
    builder = build(model_runner=runner)
    planner.assert_called_once()
    assert builder.single_step_planned is planned
    assert builder.model_runner is runner
    assert builder.config is runner.config.hf_config
    assert runner.config.load_dummy == dummy
    assert builder.dummy_weights is bool(dummy)
    if dummy or not layers:
        preparer.from_checkpoint.assert_not_called()
        assert builder.engram is None
    else:
        preparer.from_checkpoint.assert_called_once_with(
            "dir",
            runner.config.hf_config,
            12,
            "cpu",
            side_stream_collective=not (planned or compact_tp4),
        )
        assert builder.engram is preparer.from_checkpoint.return_value


def _preparing_runner(monkeypatch):
    """A runner with only what ``prepare`` reads: two prebuilt objects, and ``why`` for the device's verdict."""
    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    def agreed(error, what):
        if error is not None:
            raise error

    monkeypatch.setattr(
        runner_mod.xnack,
        "find_object",
        lambda manifest, xnack_off, part, **key: {"name": part},
    )
    runner = object.__new__(runner_mod.SingleStepRunner)
    runner._widths, runner.loaded_object_names, runner._fast = frozenset({6}), {}, {}
    runner.index_fp4 = runner.kv_fp4 = runner._xnack_off = True
    runner.rank = 0
    runner._agreed_refuse = agreed
    runner._manifest = SimpleNamespace(
        gate=lambda ent: None,
        load=lambda ent: ent["name"],
    )
    return runner


def test_prepare_loads_both_launches(monkeypatch):
    runner = _preparing_runner(monkeypatch)
    assert runner.prepare(6) is True
    assert runner.loaded_object_names == {6: ("target", "draft")}


def test_prepare_lets_a_bug_raise(monkeypatch):
    runner = _preparing_runner(monkeypatch)

    def bug(ent):
        raise TypeError("a bug")

    runner._manifest.load = bug
    with pytest.raises(TypeError, match="a bug"):
        runner.prepare(6)
    assert runner.loaded_object_names == {}


def test_prepare_startup_lets_a_bug_raise(monkeypatch):
    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    class Bug:
        @property
        def step(self):
            raise TypeError("a bug")

    runner = object.__new__(runner_mod.SingleStepRunner)
    runner.tables = SimpleNamespace(idx=True, comp=True, engram=())
    with pytest.raises(TypeError, match="a bug"):
        runner.prepare_startup(None, Bug(), SimpleNamespace(engram=None))


def test_prepare_startup_checks_the_engram_tables(monkeypatch):
    """What the step's lookup cannot read stops the startup, on every rank, not the first decode."""
    from atom.models.deepseek_v41.mono.gfx1250 import runner as runner_mod

    runner = object.__new__(runner_mod.SingleStepRunner)
    runner.rank = 0
    runner.tables = SimpleNamespace(idx=(), comp=(), engram={1: 0})
    staging, agreed = object(), []

    def englook(given):
        assert given is staging
        raise runner_mod.MonoUnsupported("engram: staging geometry")

    def agreed_refuse(error, what):
        agreed.append(str(error))
        raise error

    monkeypatch.setattr(runner, "_englook", englook)
    monkeypatch.setattr(runner, "_agreed_refuse", agreed_refuse)
    builder = SimpleNamespace(
        engram=SimpleNamespace(host=SimpleNamespace(overlap=staging))
    )
    with pytest.raises(runner_mod.MonoUnsupported, match="staging geometry"):
        runner.prepare_startup(None, None, builder)
    assert agreed == ["engram: staging geometry"]


@pytest.mark.arch("gfx1250")
def test_a_whole_gfx1250_admits_every_shipped_step_object(host):
    """The HIP occupancy query on the real device: each shipped step object's CTAs are all resident."""
    import os

    import torch

    from atom.models.deepseek_v41.mono.gfx1250 import config
    from atom.mono.runtime import prebuilt_co

    here = os.path.join(os.path.dirname(config.__file__), "prebuilt")
    manifest = prebuilt_co.load_manifest(here)
    deployments = {
        (o["build_key"]["tp"], o["build_key"]["kv_fp4"])
        for o in manifest.objects
        if o["build_key"].get("part") in ("target", "draft")
    }
    assert deployments == {(4, True), (4, False), (8, False)}
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    refused = {d: config.step_objects_refusal(manifest, *d, props) for d in deployments}
    assert {d: why for d, why in refused.items() if why is not None} == {}


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("ep_mode", [1, 2])
def test_ffn_fused_combine_mhc_epilogue_matches_unfused_state(monkeypatch, ep_mode):
    """Numerical equivalence of Block._ffn_forward_fused_epilogue modes 1 and 2 against unfused mHC settle/collapse."""
    import flydsl.expr as fx
    import torch
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.combine_dep4 import (
        DIRECT_BLOCK_THREADS,
        _make_combine_direct_reduce,
        _make_combine_direct_reduce_t2a,
        combine_direct_reduce_blocks,
    )
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import combine_dep4
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from atom.models.deepseek_v41.flash_dep4 import (
        FlashDep4RuntimeBlock,
        _CollapsedHCState,
    )
    from atom.models.deepseek_v41.model import Block

    assert get_gfx_runtime() == "gfx1250"
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    torch.manual_seed(2026 + ep_mode)
    tokens, topk, hidden, slot_stride = 6, 6, 5120, 8192
    comb_inp = (
        torch.randn(tokens * topk, slot_stride, device="cuda", dtype=torch.bfloat16)
        * 0.25
    )
    shared_add = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    residual = (
        torch.randn(1, tokens, 4, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
    )
    post_mix = torch.randn(1, tokens, 4, device="cuda", dtype=torch.float32) * 0.5
    comb_mix = torch.softmax(
        torch.randn(1, tokens, 4, 4, device="cuda", dtype=torch.float32), dim=-1
    )
    next_pre = torch.randn(1, tokens, 4, device="cuda", dtype=torch.float32) * 0.5
    normed = torch.zeros(1, tokens, hidden, device="cuda", dtype=torch.bfloat16)

    bt = DIRECT_BLOCK_THREADS
    n_blks = combine_direct_reduce_blocks(hidden, tokens, bt)
    t2a_fn = _make_combine_direct_reduce_t2a(
        experts_per_token=topk,
        hidden_dim=hidden,
        slot_stride_nbytes=slot_stride * 2,
        add_shared=True,
        block_threads=bt,
        ep_mode=ep_mode,
    )
    dir_fn = _make_combine_direct_reduce(
        experts_per_token=topk,
        hidden_dim=hidden,
        slot_stride_nbytes=slot_stride * 2,
        add_shared=True,
        block_threads=bt,
    )

    class FakeMoE:
        tp_size = 1
        shared_experts = object()

        @staticmethod
        def decode_mono_eligible():
            return False

        def __call__(self, _x):
            stream = fx.Stream(torch.cuda.current_stream())
            slot = getattr(combine_dep4._T2A_TLS, "slot", None)
            if slot is not None:
                _run_compiled(
                    t2a_fn,
                    comb_inp.data_ptr(),
                    slot.out_ptr,
                    tokens,
                    shared_add.data_ptr(),
                    slot.res_ptr,
                    slot.pm_ptr,
                    slot.cm_ptr,
                    slot.pre_ptr,
                    n_blks,
                    stream,
                )
                slot.consumed = True
                return torch.zeros_like(normed)
            out = torch.empty(tokens, hidden, device="cuda", dtype=torch.bfloat16)
            _run_compiled(
                dir_fn,
                comb_inp.data_ptr(),
                out.data_ptr(),
                tokens,
                shared_add.data_ptr(),
                n_blks,
                stream,
            )
            return out.view(1, tokens, hidden)

    blk = object.__new__(FlashDep4RuntimeBlock)
    torch.nn.Module.__init__(blk)
    blk._fuse_combine_ep_mode = ep_mode
    blk.hc_ffn_fn_packed = None
    blk.ffn = FakeMoE()
    blk.prepare_ffn = lambda *a: (normed, residual, next_pre, post_mix, comb_mix)

    with torch.inference_mode():
        fused_state = blk.ffn_forward(normed, residual, next_pre, post_mix, comb_mix)
        ref_state = Block.ffn_forward(
            blk, normed, residual, next_pre, post_mix, comb_mix
        )

    assert getattr(combine_dep4._T2A_TLS, "slot", None) is None
    if ep_mode == 1:
        assert fused_state.pending is None
        torch.testing.assert_close(
            fused_state.residual, ref_state.settle().residual, rtol=1e-2, atol=1e-2
        )
    else:
        assert isinstance(fused_state, _CollapsedHCState)
        torch.testing.assert_close(
            fused_state.collapse(), ref_state.collapse(), rtol=1e-2, atol=1e-2
        )
