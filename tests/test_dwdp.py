# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DWDP engines step alone: no DP collective may be reachable from a step.

CPU only. Each test names one place a pure-DP engine would otherwise meet its
peers, and fails if that place is still taken under `--enable-dwdp`.
"""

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
        )


def _pc(dp=4, local=None):
    return types.SimpleNamespace(
        data_parallel_size=dp, data_parallel_size_local=local, data_parallel_rank=0
    )


def _dwdp(**overrides):
    values = dict(
        enable_dwdp=True,
        enforce_eager=True,
        tensor_parallel_size=1,
        parallel_config=_pc(),
        kv_transfer_config=None,
    )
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


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


def test_pure_dp_tp1_is_accepted():
    Config._init_dwdp(_dwdp())
    Config._init_dwdp(_dwdp(kv_transfer_config=_PRODUCER))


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
        ({"speculative_config": object()}, "speculative"),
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


def test_plugin_mode_is_refused(monkeypatch):
    import atom.config as cfg

    monkeypatch.setattr(cfg, "is_plugin_mode", lambda: True)
    with pytest.raises(ValueError, match="plugin"):
        Config._init_dwdp(_dwdp())


def test_expandable_segments_are_refused(monkeypatch):
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable"):
        Config._init_dwdp(_dwdp())


def test_a_dp_sharded_argmax_head_is_refused(monkeypatch):
    monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", "argmax")
    with pytest.raises(ValueError, match="argmax"):
        Config._init_dwdp(_dwdp())


@pytest.mark.parametrize("preset,value", [(None, "0"), ("1", "1")])
def test_peer_pulls_use_rocr_engine_round_robin(monkeypatch, preset, value):
    """Set before the engines start; an explicit setting wins."""
    # setenv first so the variable is restored after the test either way
    monkeypatch.setenv("HSA_ENABLE_SDMA_RECOMMENDED_ENG", preset or "")
    if preset is None:
        monkeypatch.delenv("HSA_ENABLE_SDMA_RECOMMENDED_ENG")
    Config._init_dwdp(_dwdp())
    assert os.environ["HSA_ENABLE_SDMA_RECOMMENDED_ENG"] == value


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
    would see one engine and refuse every legacy DWDP launch."""
    le = modules[1]
    checked = []

    class _Config(Config):
        def __new__(cls, model, **kwargs):
            pc = kwargs.get("parallel_config", _pc(dp=1))
            double = _dwdp(parallel_config=pc, stop_token_ids=[])
            double._init_dwdp = lambda: checked.append(
                double.parallel_config.data_parallel_size
            )
            return double

    monkeypatch.setattr(le, "Config", _Config)
    tokenizer = types.SimpleNamespace(bos_token_id=1, eos_token_id=2)
    kwargs = {"enable_dwdp": True}
    if legacy:
        kwargs["data_parallel_size"] = 4
    else:
        kwargs["parallel_config"] = _pc(dp=4)
    le.prepare_config("m", tokenizer, **kwargs)
    assert checked == [4]


@pytest.mark.parametrize("dwdp,tokens", [(False, 8192), (True, 32768)])
def test_warmup_profiles_a_whole_batch_per_dwdp_engine(modules, dwdp, tokens):
    """A DWDP engine schedules up to the full token budget on its own."""
    runner = types.SimpleNamespace(
        config=atom_config_double(
            enable_dwdp=dwdp,
            max_num_batched_tokens=32768,
            parallel_config=_pc(4),
        )
    )
    assert modules[0].ModelRunner.warmup_max_tokens(runner) == tokens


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
