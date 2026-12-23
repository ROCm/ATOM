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
from conftest import MockConfig, atom_config_double

from atom.config import Config
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.model_engine.capabilities import (
    dp_lockstep,
    forward_dp_size,
    forward_shares_cus,
)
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


def _spec(dspark=True, draft="DSparkMiniMaxDraftModel"):
    """A speculative config whose draft has the normalized architecture
    `draft` (M3.1's dense DSpark draft by default)."""
    return types.SimpleNamespace(
        use_dspark=lambda: dspark,
        draft_model_hf_config=types.SimpleNamespace(architectures=[draft]),
    )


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


def test_a_store_offload_gets_the_dwdp_load_region():
    """Bound at config load, before any process reads the transfer config."""
    store = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": {"mooncake_store.chunk_tokens": 256},
    }
    config = _dwdp(
        kv_transfer_config={"kv_connector": "multi", "connectors": [_PRODUCER, store]}
    )
    Config._resolve_transfer_defaults(config)
    extra = config.kv_transfer_config["connectors"][1]["kv_connector_extra_config"]
    assert extra["mooncake_store.load_pool_mib"] == 8192
    # The Store's own sub config, all its worker sees, has no P/D connector:
    # it still reads the role bound from the whole config.
    leaves = dict(KVConnectorFactory.leaf_connectors(config))
    assert config.pd_kv_role == "kv_producer"
    assert forward_shares_cus(leaves["mooncake_store"])


def test_only_a_dwdp_prefill_instance_shares_its_cus():
    """Side-stream copies (`forward_shares_cus`) are validated on a DWDP P/D
    prefill instance only; aggregated DWDP also decodes."""
    prefill = _dwdp()
    Config._resolve_transfer_defaults(prefill)
    assert forward_shares_cus(prefill)
    aggregated = _dwdp(kv_transfer_config=None)
    Config._resolve_transfer_defaults(aggregated)
    assert aggregated.pd_kv_role is None and not forward_shares_cus(aggregated)
    not_dwdp = atom_config_double(kv_transfer_config=_PRODUCER)
    Config._resolve_transfer_defaults(not_dwdp)
    assert not forward_shares_cus(not_dwdp)


@pytest.mark.parametrize("producer", [True, False])
def test_config_load_records_the_role_and_binds_the_store_region(monkeypatch, producer):
    """Through a real `Config`: the CLI's JSON string, the role read off the
    whole `multi`, the Store's region bound, and both kept across the pickle to
    the engine and worker processes."""
    import json
    import pickle

    from transformers import PretrainedConfig

    import atom.config as config_module

    hf = PretrainedConfig(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2)
    hf.model_type = "qwen3"
    monkeypatch.setattr(config_module, "get_hf_config", lambda *a, **kw: hf)
    # No checkpoint and no AITER here (as tests/test_kv_cache_dtype_config.py).
    monkeypatch.setattr(config_module, "get_generation_config", lambda _: None)
    monkeypatch.setattr(config_module, "QuantizationConfig", lambda *a, **kw: None)
    store = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": {"mooncake_store.chunk_tokens": 256},
    }
    kvc = {"kv_connector": "multi", "connectors": [_PRODUCER, store]}
    config = Config(
        model="unused-local-config",
        enable_dwdp=True,
        enforce_eager=True,
        kv_transfer_config=json.dumps(kvc if producer else store),
    )
    config = pickle.loads(pickle.dumps(config))
    leaves = dict(KVConnectorFactory.leaf_connectors(config))
    extra = leaves["mooncake_store"].kv_transfer_config["kv_connector_extra_config"]
    if producer:
        assert config.pd_kv_role == "kv_producer"
        assert extra["mooncake_store.load_pool_mib"] == 8192
    else:  # aggregated: main's region
        assert config.pd_kv_role is None
        assert "mooncake_store.load_pool_mib" not in extra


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


@pytest.mark.parametrize(
    "draft",
    [
        "DSparkMiniMaxDraftModel",
        "K3DSparkModel",
        "K3DSparkGQAModel",
        "K3DSparkGQASWAModel",
    ],
)
def test_a_producer_may_carry_a_dense_dspark_drafter(draft):
    """It only writes the draft's context KV for the decode side."""
    Config._init_dwdp(
        _dwdp(kv_transfer_config=_PRODUCER, speculative_config=_spec(draft=draft))
    )


@pytest.mark.parametrize("draft", ["DeepseekV4DSparkModel", "DeepseekV41DSparkModel"])
def test_a_dspark_drafter_with_moe_layers_is_refused(draft):
    """A draft MoE layer would hold one EP slice with nothing staging the
    rest: refused before anything is loaded."""
    with pytest.raises(ValueError, match=f"DSpark draft {draft} has MoE layers"):
        Config._init_dwdp(_dwdp(speculative_config=_spec(draft=draft)))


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
        ({"speculative_config": _spec(dspark=False)}, "speculative"),
        (
            {"speculative_config": _spec(), "kv_transfer_config": None},
            "kv_producer",
        ),
        (
            {
                "speculative_config": _spec(dspark=False),
                "kv_transfer_config": _PRODUCER,
            },
            "DSpark",
        ),
        (
            {
                "speculative_config": _spec(),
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
    # The runtime checks before it shares anything with its peers.
    with pytest.raises(TypeError, match="uses Fp8MoEMethod"):
        dwdp.DWDPRuntime(
            [layer(moe.Fp8MoEMethod, "layers.0.experts")], 0, 2, None, None
        )


def test_a_peer_slice_is_opened_on_this_gpu():
    """`reduce_tensor` hands back torch's `rebuild_cuda_tensor` and its
    arguments; the peer's storage is opened on this engine's GPU by replacing
    the 7th, `storage_device`, and every other argument passes through. If the
    rebuild still lands elsewhere (torch moved that argument), it fails."""
    from atom.model_ops.fused_moe import dwdp

    here = torch.device("cuda", 3)
    args = ("cls", (4, 2), (2, 1), 0, "storage", torch.uint8, 6, "handle", 64, 0)
    calls = []

    def rebuild(*a):
        calls.append(a)
        return types.SimpleNamespace(device=torch.device("cuda", a[6]))

    assert dwdp._open_here(rebuild, args, here).device == here
    assert calls == [args[:6] + (3,) + args[7:]]

    def ignores_device(*a):
        return types.SimpleNamespace(device=torch.device("cuda", 6))

    with pytest.raises(RuntimeError, match="opened on cuda:6, not cuda:3"):
        dwdp._open_here(ignores_device, args, here)


def test_a_table_that_is_not_expert_major_is_refused(monkeypatch, modules):
    """The staged copies cut each tensor into `rows` per expert along dim 0;
    one whose dim 0 is not a multiple of the layer's experts is refused before
    anything is shared with the peers."""
    import sys

    from atom.model_ops.fused_moe import dwdp

    moe = modules[2]
    monkeypatch.setitem(sys.modules, "atom.model_ops.moe", moe)
    layer = types.SimpleNamespace(
        prefix="layers.0.experts",
        quant_method=object.__new__(moe.Mxfp4MoEMethod),
        local_num_experts=3,
        num_fused_shared_experts=1,
        expert_layout=types.SimpleNamespace(num_routed_physical=4),
        w13_weight=torch.zeros(7, 2),
    )
    with pytest.raises(ValueError, match="w13_weight is not expert-major"):
        dwdp.DWDPRuntime([layer], 0, 2, None, None)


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
        # ATOM's own leniency: torch takes the spaces but fails on "true".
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
    "env,expandable",
    [
        # torch parses only the first name set: CUDA, then HIP, then the
        # generic one, on ROCm too.
        (
            {
                "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
            False,
        ),
        (
            {
                "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
                "PYTORCH_ALLOC_CONF": "expandable_segments:False",
            },
            True,
        ),
        (
            {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
            },
            False,
        ),
        # A name set to nothing is still the first one set.
        (
            {
                "PYTORCH_CUDA_ALLOC_CONF": "",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
            False,
        ),
        # In it, the last option wins.
        (
            {
                "PYTORCH_ALLOC_CONF": "expandable_segments:True,expandable_segments:False"
            },
            False,
        ),
        (
            {
                "PYTORCH_ALLOC_CONF": "expandable_segments:False,expandable_segments:True"
            },
            True,
        ),
    ],
)
def test_only_the_setting_torch_parses_counts(monkeypatch, env, expandable):
    from atom.process_env import ALLOC_CONF_ENVS, expandable_segments

    for name in ALLOC_CONF_ENVS:
        monkeypatch.delenv(name, raising=False)
    for name, conf in env.items():
        monkeypatch.setenv(name, conf)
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


class _Moe(torch.nn.Module):
    """A MoE layer as `staged_layers` sees it: the `expert_pass` every
    FusedMoE binds, and its prefix."""

    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix
        self.expert_pass = None


def _model(*prefixes):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(_Moe(p) for p in prefixes)
    return model


def _runner(model, *drafter):
    """A runner as `staged_layers` reads it; with a drafter, a speculative
    config and the drafter built, as `ModelRunner.__init__` leaves them."""
    runner = types.SimpleNamespace(
        model=model,
        config=types.SimpleNamespace(speculative_config=object() if drafter else None),
    )
    if drafter:
        (runner.drafter,) = drafter
    return runner


def test_the_target_layers_are_staged_in_the_order_they_run():
    """By the decoder layer each prefix names, not by module order (layers.10
    runs after layers.9); modules without an expert pass are not staged."""
    from atom.model_ops.fused_moe import dwdp

    model = _model(
        "model.layers.10.mlp.experts",
        "model.layers.2.mlp.experts",
        "model.layers.9.block_sparse_moe.experts",
    )
    model.norm = torch.nn.LayerNorm(4)
    staged = dwdp.staged_layers(_runner(model))
    assert [m.prefix.split(".")[2] for m in staged] == ["2", "9", "10"]
    with pytest.raises(ValueError, match="names no decoder layer"):
        dwdp.staged_layers(_runner(_model("model.mlp.experts")))
    with pytest.raises(ValueError, match="no MoE layer"):
        dwdp.staged_layers(_runner(torch.nn.Linear(2, 2)))


def test_a_drafter_moe_layer_is_refused_and_a_shared_one_is_not():
    """A drafter's own MoE layer would hold one EP slice with nothing staging
    the rest (the config-time refusal's backstop); a module the draft shares
    with the target is the target's, staged once."""
    from atom.model_ops.fused_moe import dwdp

    target = _model("model.layers.0.mlp.experts", "model.layers.1.mlp.experts")
    dense = types.SimpleNamespace(model=torch.nn.Linear(2, 2))
    shares = types.SimpleNamespace(model=torch.nn.ModuleList([target.layers[1]]))
    for drafter in ((), (dense,), (shares,)):
        assert dwdp.staged_layers(_runner(target, *drafter)) == list(target.layers)
    moe = types.SimpleNamespace(model=_model("mtp.layers.0.ffn.experts"))
    with pytest.raises(ValueError, match="drafter's MoE layer mtp.layers.0"):
        dwdp.staged_layers(_runner(target, moe))


def test_staging_before_the_drafter_is_built_fails_loudly():
    """With a speculative config the runner must have built its drafter
    first: the drafter check is never skipped for want of one."""
    from atom.model_ops.fused_moe import dwdp

    runner = _runner(_model("model.layers.0.mlp.experts"))
    runner.config.speculative_config = object()
    with pytest.raises(AttributeError, match="drafter"):
        dwdp.staged_layers(runner)


@pytest.mark.parametrize("enabled", [False, True])
def test_the_runner_starts_the_runtime_on_its_built_model_before_warmup(
    monkeypatch, modules, enabled
):
    """`ModelRunner.__init__` hands itself to `init_dwdp_runtime` (which walks
    `runner.model` and `runner.drafter`) once the model is built and before
    the warmup's memory profile, and only under `--enable-dwdp`."""
    from unittest.mock import Mock

    from atom.model_engine import model_setup
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder as Builder,
    )
    from atom.model_ops.fused_moe import dwdp, sp_mega_moe
    from atom.utils import debug_helper

    mr = modules[0]
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    events = []
    model = torch.nn.Identity()

    class WarmupReached(Exception):
        pass

    def builder(runner=None, *, model_runner=None):
        obj = Builder.__new__(Builder)
        obj.model_runner = model_runner
        return obj

    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            model_type="deepseek_v4", architectures=["test"]
        ),
        kv_cache_block_size=4,
        kv_cache_dtype="bf16",
        enforce_eager=True,
        tensor_parallel_size=1,
        tp_world_size=1,
        torch_dtype=torch.bfloat16,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank_local=0, data_parallel_size=1
        ),
        torch_profiler_dir=None,
        speculative_config=None,
        max_num_batched_tokens=8,
        max_num_seqs=4,
        max_model_len=16,
        quant_config=Mock(),
        enable_tbo=False,
        enable_dwdp=enabled,
        enable_mixed_prefill_decode=False,
    )

    def init_runtime(runner):
        events.append("dwdp")
        assert runner.model is model

    monkeypatch.setattr(dwdp, "init_dwdp_runtime", init_runtime)
    monkeypatch.setattr(mr, "set_current_atom_config", lambda _: None)
    monkeypatch.setattr(mr, "DynamicChunkingWorker", lambda _: None)
    monkeypatch.setattr(mr, "attn_family", lambda _: None)
    monkeypatch.setattr(mr, "has_mla_indexer", lambda _: False)
    monkeypatch.setattr(
        mr,
        "get_attn_backend",
        lambda _: types.SimpleNamespace(get_builder_cls=lambda: builder),
    )
    monkeypatch.setattr(mr, "init_exit_handler", lambda _: None)
    monkeypatch.setattr(mr, "tokenIDProcessor", lambda *a: None)
    monkeypatch.setattr(mr, "sampler_from_config", lambda _: None)
    monkeypatch.setattr(model_setup, "support_model_arch_dict", {"test": "test"})
    monkeypatch.setattr(model_setup, "resolve_obj_by_qualname", lambda _: object)
    monkeypatch.setattr(mr, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(mr, "mono_decode_installers", {})
    monkeypatch.setattr(mr.PPAuxRelay, "build", lambda *a: None)
    monkeypatch.setattr(mr, "initialize_eplb_runtime", lambda _: None)
    monkeypatch.setattr(sp_mega_moe, "initialize_sp_mega_moe", lambda *a: None)
    monkeypatch.setattr(debug_helper, "install_block_forward_hooks", lambda _: 0)
    monkeypatch.setattr(debug_helper, "maybe_dump_weights_and_exit", lambda _: None)
    monkeypatch.setattr(torch, "set_default_dtype", lambda _: None)
    monkeypatch.setattr(torch, "set_default_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a: None)

    class Runner(mr.ModelRunner):
        def _setup_device_and_distributed(self, *args):
            self.device = torch.device("cpu")

        def _build_and_load_model(self, config, model_class, device):
            events.append("model")
            return model

        def allocate_forward_vars(self):
            self.forward_vars = {"mtp_k": 0}

        def _arm_lossless(self, _):
            pass

        def _state_pool_names(self):
            return []

        def _refuse_unrelayed_pp_taps(self, _):
            pass

        def _init_forward_vars_ring(self):
            self._fv_ring = [self.forward_vars]
            self._fv_idx = 0

        def _init_h2d_publication(self):
            self.h2d_groups = {}
            self.h2d_owner = object()

        def _maybe_warmup(self):
            events.append("warmup")
            raise WarmupReached

    with pytest.raises(WarmupReached):
        Runner(0, cfg)
    assert events == ["model", *(["dwdp"] if enabled else []), "warmup"]


class _Stop(Exception):
    """Raised by a stand-in the constructor calls: it ran that far."""


@pytest.mark.parametrize("dwdp,width", [(False, 4), (True, 1)])
def test_a_dwdp_runner_sizes_its_running_tokens_for_itself(
    monkeypatch, modules, dwdp, width
):
    """Through the real `ModelRunner.__init__`: the per-DP-rank running-token
    table every forward settles is one entry wide on an engine that steps
    alone."""
    mr = modules[0]
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    cfg = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            model_type="deepseek_v4", architectures=["test"]
        ),
        kv_cache_block_size=4,
        kv_cache_dtype="bf16",
        enforce_eager=True,
        tensor_parallel_size=1,
        tp_world_size=1,
        parallel_config=types.SimpleNamespace(
            data_parallel_rank_local=0, data_parallel_size=4
        ),
        torch_profiler_dir=None,
        enable_dwdp=dwdp,
    )

    def sized(runner):
        raise _Stop(runner.running_tokens_per_dp_rank.shape)

    monkeypatch.setattr(mr, "set_current_atom_config", lambda _: None)
    monkeypatch.setattr(mr, "DynamicChunkingWorker", lambda _: None)
    monkeypatch.setattr(mr, "attn_family", lambda _: None)
    monkeypatch.setattr(mr, "has_mla_indexer", lambda _: False)
    monkeypatch.setattr(mr, "get_attn_backend", lambda _: None)
    # The first call after the table is sized.
    monkeypatch.setattr(mr, "init_exit_handler", sized)

    class Runner(mr.ModelRunner):
        def _setup_device_and_distributed(self, *args):
            self.device = torch.device("cpu")

    with pytest.raises(_Stop) as stopped:
        Runner(0, cfg)
    assert stopped.value.args[0] == (width,)


def _engine_core(monkeypatch, **overrides):
    """The real `EngineCore.__init__` on a DP-4 config, its runners, threads
    and DP group stubbed. Returns the engine and whether it built a prefill
    delayer."""
    cls = ec.EngineCore
    delayers = []
    monkeypatch.setattr(
        ec.threading, "Thread", lambda **k: types.SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(
        ec, "init_exit_handler", lambda core: setattr(core, "_finalizer", lambda: None)
    )
    monkeypatch.setattr(cls, "_init_data_parallel", lambda *a: None)
    monkeypatch.setattr(cls, "_post_model_load_hook", lambda *a: None)
    monkeypatch.setattr(ec.StateRuntime, "from_wire", lambda wire: None)

    def call(name, *a, **k):
        if name == "get_num_blocks":
            return {"num_kvcache_blocks": 10, "state_runtime": None}
        return True

    monkeypatch.setattr(
        ec, "AsyncIOProcManager", lambda *a, **k: types.SimpleNamespace(call_func=call)
    )
    monkeypatch.setattr(ec, "Scheduler", lambda *a, **k: None)
    monkeypatch.setattr(ec, "EngineUtilityHandler", lambda *a, **k: None)
    monkeypatch.setattr(ec.tracing, "initialize", lambda: None)
    monkeypatch.setattr(cls, "_freeze_after_startup", lambda *a: None)
    monkeypatch.setattr(cls, "_send_ready_signal", lambda *a: None)

    def delayer(self, config, cpu_group=None):
        delayers.append(config)

    monkeypatch.setattr(cls, "_init_prefill_delayer", delayer)
    values = {
        "parallel_config": types.SimpleNamespace(
            control_address="unused", data_parallel_size=4
        ),
        "tp_world_size": 1,
        "is_multinode_tp": False,
        "pcp_group_size": 1,
        "runner_qualname": "unused",
        "weight_sync_runner": False,
        "enforce_eager": True,
        "disagg_is_decode": False,
        "kv_transfer_config": None,
        "dp_load_balance": "round_robin",
    }
    values.update(overrides)
    return cls(MockConfig(**values), "unused", "unused"), bool(delayers)


@pytest.mark.parametrize("dwdp", [False, True])
def test_a_dwdp_engine_core_reports_its_backlog(monkeypatch, dwdp):
    """Through the real `EngineCore.__init__`: under `share_cache` routing a
    DP engine that steps alone reports its prefill backlog from the plain
    loop; a lockstep one leaves it to `DPEngineCoreProc`."""
    core, _ = _engine_core(monkeypatch, enable_dwdp=dwdp, dp_load_balance="share_cache")
    assert core._report_backlog is dwdp


@pytest.mark.parametrize("dwdp", [False, True])
def test_a_dwdp_engine_core_paces_its_own_prefills(monkeypatch, dwdp):
    """Through the real `EngineCore.__init__`: the plain engine's prefill
    interval gate is for engines that step alone, which a DWDP engine is
    whatever its DP size; a lockstep DP engine's delayer is
    `DPEngineCoreProc`'s."""
    monkeypatch.setenv("ATOM_PREFILL_DECODE_INTERVAL", "1")
    _, paced = _engine_core(monkeypatch, enable_dwdp=dwdp)
    assert paced is dwdp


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
def test_a_moe_layer_is_built_with_its_own_expert_pass(monkeypatch, modules, dwdp):
    """Construction binds the layer's own pass, DWDP or not: only the runtime
    rebinds it (`init_dwdp_runtime`), to the target's layers. A DWDP layer
    holds its own EP slice."""
    moe = modules[2]
    layer = _moe_layer_on_rank_1_of_4(monkeypatch, moe, dwdp)
    assert layer.expert_pass == layer._run_experts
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
    monkeypatch.setattr(moe, "init_aiter_topK_meta_data", lambda **kw: seen.append(kw))
    monkeypatch.setattr(moe, "is_rocm_aiter_fuse_routed_scaling_factor", lambda: True)
    layer = _moe_layer_on_rank_1_of_4(monkeypatch, moe, dwdp, n_shared=1)
    assert layer.expert_layout.mode is moe.SharedExpertMode.LEGACY_AITER
    (kwargs,) = seen
    assert kwargs["n_shared_experts"] == 1
    got = kwargs["is_EP"], kwargs["tp_rank"], kwargs["tp_size"]
    assert got == (is_ep, rank, size)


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
        prefix="layers.0.experts",
        **{n: torch.empty(*s, dtype=d) for n, (s, d) in tensors.items()},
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
