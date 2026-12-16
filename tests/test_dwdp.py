# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DWDP engines step alone: no DP collective may be reachable from a step.

CPU only. Each test names one place a pure-DP engine would otherwise meet its
peers, and fails if that place is still taken under `--enable-dwdp`.
"""

import dataclasses
import os
import types

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from conftest import atom_config_double

from atom.config import Config
from atom.model_engine.capabilities import dp_lockstep, forward_dp_size
from atom.utils.forward_context import (
    Context,
    get_forward_context,
    reset_forward_context,
    set_forward_context,
)

with stubbed_aiter():
    from atom.model_engine import engine_core as ec


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield (
            load("atom.model_engine.model_runner"),
            load("atom.model_engine.llm_engine"),
            load("atom.model_ops.moe"),
            load("atom.model_ops.embed_head"),
            load("atom.spec_decode.drafter"),
        )


@pytest.fixture(autouse=True)
def _gfx950(monkeypatch):
    """The only arch DWDP is validated on; CPU CI has no GPU to ask."""
    import atom.config as cfg

    monkeypatch.setattr(cfg, "_dwdp_gfx", lambda: "gfx950")


def _pc(dp=4, local=None):
    # `ParallelConfig.__post_init__` resolves an unset local size to the DP size.
    return types.SimpleNamespace(
        data_parallel_size=dp,
        data_parallel_size_local=dp if local is None else local,
        data_parallel_rank=0,
    )


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def _dwdp(**overrides):
    values = {
        "enable_dwdp": True,
        "enforce_eager": True,
        "tensor_parallel_size": 1,
        "parallel_config": _pc(),
        "kv_transfer_config": _PRODUCER,
        "max_num_batched_tokens": 65536,
    }
    values.update(overrides)
    return atom_config_double(**values)


@pytest.mark.parametrize(
    "dp,dwdp,size,lockstep",
    [(1, False, 1, False), (4, False, 4, True), (4, True, 1, False)],
)
def test_forward_dp_size(dp, dwdp, size, lockstep):
    config = atom_config_double(enable_dwdp=dwdp, parallel_config=_pc(dp))
    assert forward_dp_size(config) == size
    assert dp_lockstep(config) is lockstep


def test_a_pure_dp_tp1_prefill_instance_is_accepted():
    Config._init_dwdp(_dwdp())


def test_aggregated_serving_needs_its_opt_in(monkeypatch):
    """Aggregated, every decode step pulls every peer's experts."""
    with pytest.raises(ValueError, match="ATOM_DWDP_AGGREGATED"):
        Config._init_dwdp(_dwdp(kv_transfer_config=None))
    monkeypatch.setenv("ATOM_DWDP_AGGREGATED", "1")
    Config._init_dwdp(_dwdp(kv_transfer_config=None))


@pytest.mark.parametrize("env", ["ATOM_USE_TRITON_MOE", "ATOM_USE_TRITON_MOE_A4W4"])
def test_triton_moe_layouts_are_refused(monkeypatch, env):
    """They read prepared expert layouts the staged table does not replace."""
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match="ATOM_USE_TRITON_MOE"):
        Config._init_dwdp(_dwdp())


def test_a_small_token_budget_is_flagged(caplog):
    with caplog.at_level("WARNING", logger="atom"):
        Config._init_dwdp(_dwdp(max_num_batched_tokens=16384))
    assert "--max-num-batched-tokens 16384" in caplog.text


def test_a_producer_may_carry_a_dspark_drafter():
    """It only writes the draft's context KV for the decode side."""
    Config._init_dwdp(
        _dwdp(
            kv_transfer_config=_PRODUCER,
            speculative_config=types.SimpleNamespace(use_dspark=lambda: True),
        )
    )


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"parallel_config": _pc(dp=1)}, "at least 2"),
        ({"tensor_parallel_size": 2}, "tensor-parallel-size"),
        ({"enable_dp_attention": True}, "dp-attention"),
        ({"enable_expert_parallel": True}, "expert parallelism"),
        ({"pipeline_parallel_size": 2}, "pipeline"),
        ({"prefill_context_parallel_size": 2}, "PCP"),
        ({"decode_context_parallel_size": 2}, "DCP"),
        ({"sequence_parallel_size": 2}, "SP"),
        (
            {"speculative_config": types.SimpleNamespace(use_dspark=lambda: False)},
            "speculative",
        ),
        (
            {
                "speculative_config": types.SimpleNamespace(use_dspark=lambda: True),
                "kv_transfer_config": None,
            },
            "kv_producer",
        ),
        (
            {
                "speculative_config": types.SimpleNamespace(use_dspark=lambda: False),
                "kv_transfer_config": _PRODUCER,
            },
            "DSpark",
        ),
        (
            {
                "speculative_config": types.SimpleNamespace(use_dspark=lambda: True),
                "kv_transfer_config": _PRODUCER,
                "dspark": types.SimpleNamespace(draft_window_state=True),
            },
            "draft_window_state",
        ),
        ({"eplb_enable": True}, "EPLB"),
        ({"enable_tbo": True}, "TBO"),
        ({"enable_tbo_decode": True}, "TBO"),
        ({"enable_rapidserve": True}, "RapidServe"),
        ({"enforce_eager": False}, "enforce-eager"),
        ({"dp_logical_size": 8}, "simulated DP"),
        ({"weight_sync_runner": True}, "weight-sync"),
        ({"moe_backend": "mega"}, "mega"),
        ({"enable_mixed_prefill_decode": True}, "mixed"),
        ({"parallel_config": _pc(dp=4, local=2)}, "one node"),
        ({"dp_share_cache_lockstep": True}, "share-cache-lockstep"),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "mooncake",
                    "kv_role": "kv_consumer",
                }
            },
            "decode instance",
        ),
    ],
)
def test_unsupported_combinations_are_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        Config._init_dwdp(_dwdp(**overrides))


@pytest.mark.parametrize("dwdp,reports", [(False, False), (True, True)])
def test_a_dwdp_engine_reports_its_backlog_for_share_cache(dwdp, reports):
    """`share_cache` balances on each engine's reported prefill backlog; a
    lockstep DP engine reports from `DPEngineCoreProc`, a DWDP engine from
    the plain loop."""
    Config._init_dwdp(_dwdp(dp_load_balance="share_cache"))
    config = atom_config_double(
        enable_dwdp=dwdp, dp_load_balance="share_cache", parallel_config=_pc(4)
    )
    assert ec.reports_prefill_backlog(config) is reports


def test_a_lockstep_dispatch_depth_is_flagged(monkeypatch, caplog):
    """`ATOM_DP_DISPATCH_DEPTH` paces lockstep engines; DWDP warns, not refuses."""
    monkeypatch.setenv("ATOM_DP_DISPATCH_DEPTH", "2")
    with caplog.at_level("WARNING", logger="atom"):
        Config._init_dwdp(_dwdp())
    assert "ATOM_DP_DISPATCH_DEPTH" in caplog.text


def test_an_unvalidated_arch_is_refused(monkeypatch):
    import atom.config as cfg

    monkeypatch.setattr(cfg, "_dwdp_gfx", lambda: "gfx942")
    with pytest.raises(ValueError, match="gfx950 only, not gfx942"):
        Config._init_dwdp(_dwdp())


def test_only_mxfp4_experts_are_staged(monkeypatch, modules):
    """Another format's kernels may read tensors the staged table does not
    hold, or index them otherwise: refused before anything is shared."""
    import sys

    from atom.model_ops.fused_moe import dwdp

    moe = modules[2]
    monkeypatch.setitem(sys.modules, "atom.model_ops.moe", moe)

    def layer(cls, prefix):
        return types.SimpleNamespace(prefix=prefix, quant_method=object.__new__(cls))

    mxfp4 = [layer(moe.Mxfp4MoEMethod, f"layers.{i}.experts") for i in range(2)]
    dwdp.check_validated(mxfp4)
    # A subclass may read other tensors (the mega kernel frees the staged ones).
    mega = type("MegaMxfp4MoEMethod", (moe.Mxfp4MoEMethod,), {})
    for cls in (moe.Fp8MoEMethod, moe.UnquantizedFusedMoEMethod, mega):
        with pytest.raises(TypeError, match=f"layers.1.experts uses {cls.__name__}"):
            dwdp.check_validated([mxfp4[0], layer(cls, "layers.1.experts")])
    bare = types.SimpleNamespace(prefix="layers.1.experts")
    with pytest.raises(TypeError, match="uses no quant method"):
        dwdp.check_validated([mxfp4[0], bare])
    # The runtime checks before it shares anything with its peers.
    with pytest.raises(TypeError, match="uses Fp8MoEMethod"):
        dwdp.DWDPRuntime(
            [layer(moe.Fp8MoEMethod, "layers.0.experts")], 0, 2, None, None
        )


def test_plugin_mode_is_refused(monkeypatch):
    import atom.config as cfg

    monkeypatch.setattr(cfg, "is_plugin_mode", lambda: True)
    with pytest.raises(ValueError, match="plugin"):
        Config._init_dwdp(_dwdp())


@pytest.mark.parametrize(
    "name", ["PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"]
)
def test_expandable_segments_are_refused(monkeypatch, name):
    """Under any of the names torch reads it by, including the newer one."""
    for other in (
        "PYTORCH_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_CUDA_ALLOC_CONF",
    ):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable"):
        Config._init_dwdp(_dwdp())


@pytest.mark.parametrize(
    "conf,expandable",
    [
        ("expandable_segments:True", True),
        ("max_split_size_mb:512, expandable_segments : true", True),
        ("expandable_segments:False", False),
        ("max_split_size_mb:512", False),
        ("", False),
    ],
)
def test_the_allocator_setting_is_read_as_torch_parses_it(
    monkeypatch, conf, expandable
):
    """One reader for DWDP and Engram: the option among others, spaces around
    it, and an explicit False."""
    from atom.process_env import ALLOC_CONF_ENVS, expandable_segments

    for name in ALLOC_CONF_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", conf)
    assert expandable_segments() is expandable


@pytest.mark.parametrize(
    "value,said",
    [(None, "mono stays off"), ("0", None), ("1", "ATOM_MONO_ENABLE=1 has no effect")],
)
def test_mono_is_off_under_dwdp_and_said_so(monkeypatch, caplog, value, said):
    """Mono's own check needs DP = 1, so it is off here whatever the flag says:
    the default is noted, an explicit 1 warned about (P/D recipes set it for
    the whole container), an explicit 0 needs no word. Never refused."""
    monkeypatch.delenv("ATOM_MONO_ENABLE", raising=False)
    if value is not None:
        monkeypatch.setenv("ATOM_MONO_ENABLE", value)
    with caplog.at_level("INFO", logger="atom"):
        Config._init_dwdp(_dwdp())
    if said is None:
        assert "mono" not in caplog.text
    else:
        assert said in caplog.text


def test_a_dp_sharded_argmax_head_is_refused(monkeypatch):
    monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", "argmax")
    with pytest.raises(ValueError, match="argmax"):
        Config._init_dwdp(_dwdp())


@pytest.mark.parametrize("preset,value", [(None, "0"), ("1", "1")])
def test_peer_pulls_use_rocr_engine_round_robin(monkeypatch, caplog, preset, value):
    """The workers start with it; an explicit setting wins, with a warning.
    Neither validation nor the worker env writes this process's environment."""
    from atom.process_env import gpu_worker_env

    var = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
    # setenv first so the variable is restored after the test either way
    monkeypatch.setenv(var, preset or "")
    if preset is None:
        monkeypatch.delenv(var)
    with caplog.at_level("WARNING", logger="atom"):
        Config._init_dwdp(_dwdp())
    assert (var in caplog.text) is (preset is not None)
    assert gpu_worker_env(dwdp=True)[var] == value
    assert var not in gpu_worker_env()
    assert os.environ.get(var) == preset


@pytest.mark.parametrize("dwdp,deferred", [(False, True), (True, False)])
def test_a_dwdp_engine_reads_sampled_ids_back_each_step(dwdp, deferred):
    """A deferred prefill token needs one more forward to reach the host."""
    from atom.model_engine.scheduler import defers_output

    config = atom_config_double(
        enable_dwdp=dwdp, pipeline_parallel_size=1, kv_transfer_config=None
    )
    assert defers_output(config) is deferred


@pytest.mark.parametrize("legacy", [False, True])
def test_prepare_config_validates_the_final_topology(monkeypatch, modules, legacy):
    """The legacy DP kwargs land after `Config.__init__`: validating there
    would see one engine and refuse every legacy DWDP launch. The real
    `ParallelConfig` resolved its local size from DP 1 by then."""
    from atom.config import ParallelConfig

    le = modules[1]
    checked = []
    monkeypatch.setenv("HSA_ENABLE_SDMA_RECOMMENDED_ENG", "0")

    class _Config(Config):
        def __new__(cls, model, **kwargs):
            pc = kwargs.get("parallel_config", ParallelConfig())
            double = _dwdp(parallel_config=pc, stop_token_ids=[])

            def validate():
                checked.append(double.parallel_config.data_parallel_size)
                Config._init_dwdp(double)

            double._init_dwdp = validate
            return double

    monkeypatch.setattr(le, "Config", _Config)
    tokenizer = types.SimpleNamespace(bos_token_id=1, eos_token_id=2)
    kwargs = {"enable_dwdp": True}
    if legacy:
        kwargs["data_parallel_size"] = 4
    else:
        kwargs["parallel_config"] = ParallelConfig(data_parallel_size=4)
    le.prepare_config("m", tokenizer, **kwargs)
    assert checked == [4]


@pytest.mark.parametrize("dwdp,tokens", [(False, 8192), (True, 32768)])
def test_warmup_profiles_a_whole_batch_per_dwdp_engine(
    monkeypatch, modules, dwdp, tokens
):
    """A DWDP engine schedules up to the full token budget on its own."""
    mr = modules[0]
    monkeypatch.setattr(mr, "get_dp_group", lambda: types.SimpleNamespace(world_size=4))
    runner = object.__new__(mr.ModelRunner)
    runner.config = atom_config_double(
        enable_dwdp=dwdp, max_num_batched_tokens=32768, parallel_config=_pc(4)
    )
    assert runner.warmup_max_tokens() == tokens


@pytest.mark.parametrize("dwdp,size", [(False, 4), (True, 1)])
def test_a_dwdp_prefill_delayer_runs_alone(monkeypatch, dwdp, size):
    monkeypatch.setenv("ATOM_ENABLE_PREFILL_DELAYER", "1")
    got = []
    engine = types.SimpleNamespace(
        scheduler=types.SimpleNamespace(
            cost_balance=False, set_prefill_delayer=got.append
        )
    )
    config = atom_config_double(enable_dwdp=dwdp, parallel_config=_pc(4))
    ec.EngineCore._init_prefill_delayer(engine, config, cpu_group=None if dwdp else "g")
    assert got[0].dp_size == size


@pytest.mark.parametrize("dwdp,engine", [(False, "dp"), (True, "single")])
def test_a_dwdp_engine_runs_without_the_dp_loop(monkeypatch, dwdp, engine):
    """`DPEngineCoreProc` is the loop that meets the peers every round."""
    built = []

    class _Fake:
        _setup_engine_process = staticmethod(lambda name: None)

        def __init__(self, kind):
            self.kind = kind

        def __call__(self, *args):
            built.append(self.kind)
            return types.SimpleNamespace(busy_loop=lambda: None, exit=lambda: None)

    run_engine = ec.EngineCore.run_engine
    monkeypatch.setattr(ec, "engine_process_name", lambda config: "test")
    monkeypatch.setattr(ec, "DPEngineCoreProc", _Fake("dp"))
    monkeypatch.setattr(ec, "EngineCore", _Fake("single"))
    config = atom_config_double(
        enable_dwdp=dwdp, pipeline_parallel_size=1, parallel_config=_pc(4)
    )
    run_engine(config, "in", "out")
    assert built == [engine]


@pytest.mark.parametrize("dwdp", [False, True])
def test_a_dwdp_forward_builds_no_dp_metadata(dwdp):
    """`DPMetadata` is what the DP-sharded LM head and the MoE gathers key on."""
    config = types.SimpleNamespace(
        enable_dwdp=dwdp,
        parallel_config=_pc(4),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    context = Context(positions=torch.zeros(3, dtype=torch.long))
    width = forward_dp_size(config)
    try:
        set_forward_context(
            attn_metadata=None,
            atom_config=config,
            context=context,
            running_tokens_per_dp_rank=np.full(width, 3, dtype=np.int32),
        )
        assert (get_forward_context().dp_metadata is None) is dwdp
    finally:
        reset_forward_context()


class _Decided(Exception):
    """Raised by the stand-in `ForwardMode.decide`: the step stops there."""


@pytest.mark.parametrize("dwdp,size", [(False, 4), (True, 1)])
def test_a_dwdp_step_decides_its_shape_without_the_dp_group(
    monkeypatch, modules, dwdp, size
):
    """Given a DP group, `ForwardMode.decide` joins its collective every step:
    a DWDP engine would wait there on a peer that idles."""
    mr = modules[0]
    cpu_group = object()
    monkeypatch.setattr(
        mr, "get_dp_group", lambda: types.SimpleNamespace(cpu_group=cpu_group)
    )
    seen = {}

    def decide(**kwargs):
        seen.update(kwargs)
        raise _Decided

    monkeypatch.setattr(mr, "ForwardMode", types.SimpleNamespace(decide=decide))
    runner = object.__new__(mr.ModelRunner)
    runner.config = atom_config_double(enable_dwdp=dwdp, parallel_config=_pc(4))
    runner.enforce_eager = True
    runner.capture_sizes_np = np.zeros(1, dtype=np.int32)
    runner.running_tokens_per_dp_rank = np.zeros(size, dtype=np.int32)
    runner.tbo_decode_graphs = False
    runner.attn_metadata_builder = types.SimpleNamespace(
        step_needs_eager=lambda batch: False
    )
    runner._dspark_apply_q_bucket = lambda batch: None
    runner._local_tbo_eligibility = lambda batch: None
    runner._producer_graph_shapes = lambda: None
    with pytest.raises(_Decided):
        mr.ModelRunner.prepare_model(runner, types.SimpleNamespace(num_spec_step=0))
    assert seen["dp_size"] == size
    assert seen["dp_group"] is (None if dwdp else cpu_group)


@pytest.mark.parametrize("dwdp,shards", [(False, True), (True, False)])
def test_a_dwdp_lm_head_is_not_marked_dp_sharded(monkeypatch, modules, dwdp, shards):
    """Pins the flag only: a DWDP forward also has no `dp_metadata` to shard
    on. Every other condition for sharding the vocab over DP holds here."""
    eh = modules[3]
    monkeypatch.setattr(
        eh,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "dp_shards_vocab", lambda tp_size, num_embeddings: True)
    config = atom_config_double(enable_dwdp=dwdp, parallel_config=_pc(4))
    monkeypatch.setattr(eh, "get_current_atom_config", lambda: config)
    head = eh.ParallelLMHead(16, 8)
    assert head.dp_shards_vocab is shards


@pytest.mark.parametrize("dwdp", [False, True])
def test_a_dwdp_draft_pass_asks_no_peer_for_its_height(monkeypatch, modules, dwdp):
    """A height this rank alone knows is gathered over the DP group; a DWDP
    engine has no peer to answer, and builds no DP table."""
    drafter = modules[4]
    asked = []

    def gather(parallel_config, running_tokens):
        asked.append(running_tokens)
        return np.full(4, running_tokens, dtype=np.int32)

    monkeypatch.setattr(
        drafter.DPMetadata, "gather_running_tokens", staticmethod(gather)
    )
    me = types.SimpleNamespace(
        config=atom_config_double(enable_dwdp=dwdp, parallel_config=_pc(4)),
        runner=types.SimpleNamespace(
            running_tokens_per_dp_rank=np.zeros(1 if dwdp else 4, dtype=np.int32)
        ),
    )
    fc = types.SimpleNamespace(context=types.SimpleNamespace(), dp_metadata=None)
    drafter.Drafter._publish_draft_shape(
        me,
        fc,
        6,
        8,
        running_tokens_are_unified=False,
        scheduled_tokens_gpu=torch.zeros(1, dtype=torch.int32),
    )
    assert fc.context.running_tokens == 8
    assert asked == ([] if dwdp else [8])
    assert (fc.dp_metadata is None) is dwdp


@pytest.mark.parametrize("dwdp,reports", [(False, False), (True, True)])
def test_a_dwdp_engine_loop_reports_its_backlog_each_pass(monkeypatch, dwdp, reports):
    """Through the real `EngineCore.busy_loop`: one idle pass, then shutdown."""
    monkeypatch.setattr(ec, "yield_gil", lambda: None)
    config = atom_config_double(
        enable_dwdp=dwdp, dp_load_balance="share_cache", parallel_config=_pc(4)
    )
    reported = []
    passes = iter([False, True])
    engine = types.SimpleNamespace(
        utility_queue=None,
        utility_handler=types.SimpleNamespace(
            process_queue=lambda *args: None, push_metrics=lambda **kw: None
        ),
        pull_and_process_input_queue=lambda: next(passes),
        _report_backlog=ec.reports_prefill_backlog(config),
        _report_prefill_backlog=reported.append,
        _is_engine_held=lambda: False,
        has_pending_kv_work=lambda: False,
        _wait_for_input=lambda: None,
        _drain_kv_work_at_exit=lambda: None,
        scheduler=types.SimpleNamespace(
            heartbeat_throughput=lambda now: None,
            is_finished=lambda: True,
            engine_stats=types.SimpleNamespace(note_idle=lambda now: None),
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
        ),
    )
    ec.EngineCore.busy_loop(engine)
    assert len(reported) == (1 if reports else 0)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_the_staging_slot_is_the_whole_table_in_global_order(world):
    from atom.model_ops.fused_moe.dwdp import table_rows

    per_rank = 128 // world
    rows = table_rows(per_rank, world, shared=1)
    # every routed expert once, at its own id, then the fused shared expert
    covered = [e for _, first, n in rows for e in range(first, first + n)]
    assert covered == list(range(129))
    assert rows[-1][0] == -1
    assert [src for src, _, _ in rows[:-1]] == list(range(world))


def _replay(schedule, layers):
    """Run `layers` in order; per run, (slot, loads issued before, load after)."""
    out = []
    for i in layers:
        s, loads = schedule.before(i)
        out.append((s, loads, schedule.after(i, s)))
    return out


def test_steady_forwards_never_load_on_the_critical_path():
    """After the first forward's first run, every layer was loaded by an
    earlier run: the run itself issues nothing for its own slot."""
    from atom.model_ops.fused_moe.dwdp import SlotSchedule

    n = 5
    trace = _replay(SlotSchedule(n), list(range(n)) * 3)
    assert trace[0][1] == [(0, 0), (1, 1)]  # cold start loads both slots
    for k, (s, loads, after) in enumerate(trace):
        i = k % n
        assert s == k % 2
        if k:
            assert loads == []
        # the slot just freed takes the layer two runs on, next forward included
        assert after == ((i + 2) % n, s)


def test_a_forward_cut_short_loads_in_place():
    """A forward that stops after layer 1 leaves the slots holding 2 and 3;
    the next forward's layer 0 must load there and then, not run stale."""
    from atom.model_ops.fused_moe.dwdp import SlotSchedule

    schedule = SlotSchedule(5)
    _replay(schedule, [0, 1])
    s, loads, _ = _replay(schedule, [0])[0]
    assert (s, loads) == (0, [(0, 0), (1, 1)])


def test_a_moe_layer_built_after_the_target_is_refused(monkeypatch):
    """A drafter's MoE layer would hold one slice with nothing staging the
    rest: refused at load time, not at its first forward."""
    from atom.model_ops.fused_moe import dwdp

    monkeypatch.setattr(dwdp, "_LAYERS", [])
    monkeypatch.setattr(dwdp, "_SEALED", False)
    target = object()
    dwdp.register_dwdp_layer(target)
    dwdp.seal_dwdp_layers()
    with pytest.raises(ValueError, match="after the target model"):
        dwdp.register_dwdp_layer(object())
    assert dwdp._LAYERS == [target]


@pytest.mark.parametrize(
    "routed,world,local,shared",
    [(128, 4, 33, 1), (128, 8, 16, 0), (256, 4, 65, 1)],
)
def test_every_engine_owns_an_equal_routed_slice(routed, world, local, shared):
    from atom.model_ops.fused_moe.dwdp import routed_slice

    assert routed_slice(routed, world, local, shared) == routed // world


@pytest.mark.parametrize(
    "routed,world,local,shared",
    [
        (60, 8, 8, 1),  # 60 = 7 * 8 + 4: ranks 0-6 hold 7, the last 11
        (60, 8, 12, 1),  # the last rank of the same split
        (8, 3, 3, 0),
        (128, 4, 32, 1),  # a fused shared expert the layer does not hold
    ],
)
def test_an_uneven_expert_split_is_refused(routed, world, local, shared):
    """Peer p's slice sits at block p of the staged table only if every engine
    owns routed // world experts; FusedMoE's divisibility assert is stripped
    under `python -O`."""
    from atom.model_ops.fused_moe.dwdp import routed_slice

    with pytest.raises(ValueError, match="do not split evenly"):
        routed_slice(routed, world, local, shared)


def test_the_dwdp_moe_config_shards_as_ep_without_exchanging_tokens(
    monkeypatch, modules
):
    moe = modules[2]
    monkeypatch.setattr(
        moe, "get_dp_group", lambda: types.SimpleNamespace(rank_in_group=2)
    )
    config = atom_config_double(enable_dwdp=True, parallel_config=_pc(4))
    pc = moe.FusedMoEParallelConfig.make(1, 4, config)
    assert (pc.dwdp, pc.use_ep, pc.ep_size, pc.ep_rank, pc.tp_size) == (
        True,
        True,
        4,
        2,
        1,
    )
    # A DWDP rank keeps its rows and runs a legacy-fused shared expert on all
    # of them; the same EP layout without DWDP exchanges tokens and splits it.
    assert (pc.exchanges_tokens, pc.splits_shared_rows) == (False, False)
    ep = dataclasses.replace(pc, dwdp=False)
    assert (ep.exchanges_tokens, ep.splits_shared_rows) == (True, True)


def _moe_layer_on_rank_1_of_4(monkeypatch, moe, dwdp, n_shared=0):
    """A FusedMoE of 8 routed experts on DP rank 1 of 4, under the real DWDP
    layout (off: the same layout with the flag cleared). `n_shared` fuses that
    many shared experts; with no all2all kernels that is the legacy path."""
    dp = types.SimpleNamespace(world_size=4, rank_in_group=1)
    monkeypatch.setattr(moe, "get_dp_group", lambda: dp)
    monkeypatch.setattr(
        moe,
        "get_tp_group",
        lambda: types.SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(
        moe,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda *a, **k: n_shared > 0,
    )
    config = atom_config_double(
        enable_dwdp=dwdp,
        parallel_config=_pc(4),
        torch_dtype=torch.float32,
        max_num_batched_tokens=16,
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    staged = moe.FusedMoEParallelConfig.make(1, 4, atom_config_double(enable_dwdp=True))
    pc = staged if dwdp else dataclasses.replace(staged, dwdp=False)
    monkeypatch.setattr(moe.FusedMoEParallelConfig, "make", lambda *a: pc)
    return moe.FusedMoE(
        num_experts=8,
        top_k=2,
        hidden_size=8,
        intermediate_size=8,
        tp_size=1,
        dp_size=4,
        prefix="layers.0.experts",
        config=types.SimpleNamespace(n_shared_experts=n_shared),
    )


@pytest.mark.parametrize("dwdp", [False, True])
def test_a_dwdp_moe_layer_registers_as_it_is_built(monkeypatch, modules, dwdp):
    """Construction is the only registration: the runtime stages the layers
    `register_dwdp_layer` saw, each holding its own EP slice."""
    moe = modules[2]
    registered = []
    monkeypatch.setattr(moe, "register_dwdp_layer", registered.append)
    layer = _moe_layer_on_rank_1_of_4(monkeypatch, moe, dwdp)
    assert registered == ([layer] if dwdp else [])
    if dwdp:
        assert layer.local_num_experts == 2


@pytest.mark.parametrize(
    "dwdp,is_ep,rank,size", [(False, True, 1, 4), (True, False, 0, 1)]
)
def test_a_dwdp_rank_sizes_its_legacy_shared_expert_for_all_its_rows(
    monkeypatch, modules, dwdp, is_ep, rank, size
):
    """EP ranks split a legacy-fused shared expert's rows, so its topK metadata
    is sized by EP; a DWDP rank runs it alone on every row, sized by its TP."""
    moe = modules[2]
    seen = []
    monkeypatch.setattr(moe, "register_dwdp_layer", lambda layer: None)
    monkeypatch.setattr(moe, "init_aiter_topK_meta_data", lambda **kw: seen.append(kw))
    monkeypatch.setattr(moe, "is_rocm_aiter_fuse_routed_scaling_factor", lambda: True)
    layer = _moe_layer_on_rank_1_of_4(monkeypatch, moe, dwdp, n_shared=1)
    assert layer.expert_layout.mode is moe.SharedExpertMode.LEGACY_AITER
    (kwargs,) = seen
    assert kwargs["n_shared_experts"] == 1
    got = kwargs["is_EP"], kwargs["tp_rank"], kwargs["tp_size"]
    assert got == (is_ep, rank, size)


def _gpu_runtime():
    """A one-layer runtime on one GPU: same-device tensors stand in for the
    peers' IPC slices. Returns it, the layer, the whole table and the layer's
    own tensor."""
    from atom.model_ops.fused_moe import dwdp

    world, per, shared, rank, rows = 4, 2, 1, 1, 3
    full = torch.arange(world * per + shared, device="cuda").repeat_interleave(rows)
    full = full.view(-1, 1).float()
    local = torch.cat(
        [full[rank * per * rows : (rank + 1) * per * rows], full[world * per * rows :]]
    )

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(local.clone(), requires_grad=False)
            self.register_buffer("expert_mask", torch.ones(1))
            self.register_buffer("expert_map", torch.zeros(1))

    layer = Layer()
    rt = object.__new__(dwdp.DWDPRuntime)
    rt.layers, rt.rank, rt.world, rt.device = [layer], rank, world, full.device
    rt.per_rank, rt.local_experts, rt.shared = per, per + shared, shared
    rt.names = ["w13_weight"]
    rt.rows = dwdp.table_rows(per, world, shared)
    layer._dwdp_index = 0
    rt.peers = {
        p: [[full[p * per * rows : (p + 1) * per * rows]]]
        for p in range(world)
        if p != rank
    }
    rt.slots = [
        {"w13_weight": torch.nn.Parameter(torch.empty_like(full), requires_grad=False)}
        for _ in range(2)
    ]
    rt.order = [p for p in range(world) if p != rank]
    rt.streams = {p: torch.cuda.Stream() for p in rt.order}
    rt.ready = [{p: torch.cuda.Event() for p in rt.order} for _ in range(2)]
    rt.local_ready = [torch.cuda.Event() for _ in range(2)]
    rt.consumed = [torch.cuda.Event() for _ in range(2)]
    rt.schedule = dwdp.SlotSchedule(1)
    rt.stats, rt.waits = False, []
    return rt, layer, full, local


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_run_sees_the_whole_table_and_no_ep_map():
    """The expert pass sees every rank's slice in global order plus the shared
    tail, with no EP mask or map, and the layer gets its own tensors back
    afterwards."""
    rt, layer, full, local = _gpu_runtime()
    seen = {}

    def expert_pass(*args, **kwargs):
        seen["table"] = layer.w13_weight.clone()
        seen["mask"], seen["map"] = layer.expert_mask, layer.expert_map
        seen["args"] = args, kwargs
        return 0

    for _ in range(3):
        rt.run(layer, expert_pass, 1, shared_add=2)
        torch.cuda.synchronize()
        assert torch.equal(seen["table"], full)
        assert seen["mask"] is None and seen["map"] is None
        assert seen["args"] == ((1,), {"shared_add": 2})
    assert torch.equal(layer.w13_weight, local)
    assert layer.expert_mask is not None and layer.expert_map is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_load_issued_on_another_stream_is_waited_for():
    """A forward's last layers issue the next forward's first loads on their
    stream, and the next forward may run on another: it must wait for this
    rank's slice and shared tail, copied on the issuing stream."""
    rt, layer, full, _ = _gpu_runtime()
    for slot in rt.slots:
        slot["w13_weight"].data.fill_(-1)
    issuing, running = torch.cuda.Stream(), torch.cuda.Stream()
    rt.schedule.claim(0, 0)
    with torch.cuda.stream(issuing):
        # Holds the local copy back well past the peers' copies.
        torch.cuda._sleep(200_000_000)
        rt.issue(0, 0)
    seen = {}
    with torch.cuda.stream(running):
        rt.run(layer, lambda: seen.setdefault("table", layer.w13_weight.clone()))
    torch.cuda.synchronize()
    assert torch.equal(seen["table"], full)


def test_static_input_scales_become_the_max_over_all_ranks(monkeypatch):
    """Each EP slice's scale is the max over its own experts; the staged
    table runs every expert on one scale, so all ranks take the max of all."""
    from atom.model_ops.fused_moe import dwdp

    def layer(w13, w2):
        return types.SimpleNamespace(
            w13_input_scale=torch.nn.Parameter(torch.tensor(w13), requires_grad=False),
            w2_input_scale=torch.nn.Parameter(torch.tensor(w2), requires_grad=False),
        )

    mine = [layer(1.0, 4.0), layer(2.0, 0.5)]
    peer = [[3.0, 2.0], [1.0, 6.0]]

    def gather(out, local, group=None):
        out[0], out[1] = local, peer

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    rt = object.__new__(dwdp.DWDPRuntime)
    rt.layers, rt.world, rt.local_experts = mine, 2, 3
    rt._share_input_scales(group=None, table=5)
    assert [(float(x.w13_input_scale), float(x.w2_input_scale)) for x in mine] == [
        (3.0, 4.0),
        (2.0, 6.0),
    ]


def test_a_per_expert_input_scale_covers_the_whole_staged_table(monkeypatch):
    """A per-expert scale ([E_local], CompressedTensors FP8 static) gets one
    entry per staged expert, so a kernel indexing it by global id stays in
    range; a per-tensor scale keeps its shape."""
    from atom.model_ops.fused_moe import dwdp

    local, table = 3, 9

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_input_scale = torch.nn.Parameter(
                torch.tensor([1.0, 5.0, 2.0]), requires_grad=False
            )
            self.w2_input_scale = torch.nn.Parameter(
                torch.tensor(0.5), requires_grad=False
            )

    layer = Layer()
    # A quant config built before the runtime keeps the objects it was given.
    held = layer.w13_input_scale, layer.w2_input_scale

    def gather(out, mine, group=None):
        out[0], out[1] = mine, [[7.0, 0.25]]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    rt = object.__new__(dwdp.DWDPRuntime)
    rt.layers, rt.world, rt.local_experts = [layer], 2, local
    rt._share_input_scales(group=None, table=table)
    assert layer.w13_input_scale is held[0] and layer.w2_input_scale is held[1]
    assert torch.equal(held[0], torch.full((table,), 7.0))
    assert held[1].shape == () and float(held[1]) == 0.5
    assert dict(layer.named_parameters()).keys() == {
        "w13_input_scale",
        "w2_input_scale",
    }


def _moe_layer(**tensors):
    return types.SimpleNamespace(
        **{n: torch.empty(*s, dtype=d) for n, (s, d) in tensors.items()}
    )


def test_every_layer_stages_the_same_expert_tensors():
    from atom.model_ops.fused_moe import dwdp

    same = {
        "w13_weight": ((8, 4), torch.uint8),
        "w13_weight_scale": ((8, 1), torch.uint8),
    }
    layers = [_moe_layer(**same), _moe_layer(**same)]
    assert dwdp.staged_names(layers) == ["w13_weight", "w13_weight_scale"]


@pytest.mark.parametrize(
    "later",
    [
        # A tensor layer 0 does not have: it would not be staged.
        {
            "w13_weight": ((8, 4), torch.uint8),
            "w13_weight_scale": ((8, 1), torch.uint8),
            "w2_weight_scale": ((8, 1), torch.uint8),
        },
        # A tensor layer 0 has, missing.
        {"w13_weight": ((8, 4), torch.uint8)},
        # Same names and shapes, another dtype (another quantization).
        {
            "w13_weight": ((8, 4), torch.bfloat16),
            "w13_weight_scale": ((8, 1), torch.uint8),
        },
        # Another shape.
        {
            "w13_weight": ((8, 8), torch.uint8),
            "w13_weight_scale": ((8, 1), torch.uint8),
        },
    ],
)
def test_a_layer_with_other_expert_tensors_is_refused(later):
    """The names, shapes and dtypes come from every layer, not from layer 0
    alone: one staging layout serves them all."""
    from atom.model_ops.fused_moe import dwdp

    first = _moe_layer(
        w13_weight=((8, 4), torch.uint8), w13_weight_scale=((8, 1), torch.uint8)
    )
    with pytest.raises(ValueError, match="stages one layout"):
        dwdp.staged_names([first, _moe_layer(**later)])
