# SPDX-License-Identifier: MIT
"""A runner's device index under DP4 x TP1 (dp attention): `ModelRunner.__init__`
must hand `_setup_device_and_distributed` the worker's own local rank, on
every path: D alone (no KV transfer), a P/D fabric consumer (decode) and a
producer. Round 5's first D start died with "local_device_rank=6 exceeds
available GPUs (4)" when a log-only line in `__init__`, on the consumer path
only, rebound `rank` to the DP rank; D alone never took that branch. The
device setup now also refuses a worker rank outside its engine's GPUs."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs

DP, TP = 4, 1
FABRIC = {"kv_connector": "moriio", "moriio_backend": "fabric", "moriio_mode": "write"}
PATHS = {
    "d_alone": None,
    "pd_consumer": {"kv_role": "kv_consumer", **FABRIC},
    "pd_producer": {"kv_role": "kv_producer", **FABRIC},
}


def _config(dp_rank, kv=PATHS["pd_consumer"]):
    return SimpleNamespace(
        kv_transfer_config=kv,
        parallel_config=SimpleNamespace(
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank,
            data_parallel_size=DP,
            pipeline_parallel_rank=0,
        ),
        pipeline_parallel_size=1,
        tensor_parallel_size=TP,
        tp_world_size=TP,
        pcp_group_size=1,
        enable_dp_attention=True,
        hf_config=SimpleNamespace(model_type="minimax_m3"),
        kv_cache_block_size=128,
        kv_cache_dtype="fp8",
        enforce_eager=False,
        torch_dtype=None,
        torch_profiler_dir=None,
        mark_trace=False,
    )


@pytest.fixture(scope="module")
def runner_mod():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner"), load("atom.config")


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("verify", ["1", None])
@pytest.mark.parametrize("dp_rank", range(DP))
def test_each_dp4_tp1_runner_gets_its_own_gpu(
    runner_mod, monkeypatch, dp_rank, verify, path
):
    mod, config_mod = runner_mod
    if verify is None:
        monkeypatch.delenv("ATOM_MORIIO_VERIFY", raising=False)
    else:
        monkeypatch.setenv("ATOM_MORIIO_VERIFY", verify)
    seen = {}

    class Stop(Exception):
        pass

    def setup(self, rank, config):
        seen["rank"] = rank
        seen["device"] = config_mod.local_device_index(config, rank)
        raise Stop

    # Only what `__init__` runs before it sets up the device.
    monkeypatch.setattr(mod.ModelRunner, "_setup_device_and_distributed", setup)
    monkeypatch.setattr(mod, "DynamicChunkingWorker", lambda runner: None)
    monkeypatch.setattr(mod, "get_hf_text_config", lambda hf: hf)
    monkeypatch.setattr(mod, "attn_family", lambda hf: "mha")
    monkeypatch.setattr(mod, "has_mla_indexer", lambda hf: False)
    monkeypatch.setattr(mod, "get_attn_backend", lambda family: None)
    worker_rank = 0  # TP1: the one worker of this DP rank's engine
    with pytest.raises(Stop):
        mod.ModelRunner(worker_rank, _config(dp_rank, PATHS[path]))
    assert seen["rank"] == worker_rank
    assert seen["device"] == dp_rank and 0 <= seen["device"] < DP * TP


def test_the_device_index_covers_dp4_tp1_once(runner_mod):
    _, config_mod = runner_mod
    devices = [config_mod.local_device_index(_config(r), 0) for r in range(DP)]
    assert devices == [0, 1, 2, 3]


@pytest.mark.parametrize("dp_rank, worker_rank", [(1, 1), (3, 3), (0, 4), (2, -1)])
def test_the_device_setup_refuses_a_worker_rank_outside_its_gpus(
    runner_mod, monkeypatch, dp_rank, worker_rank
):
    mod, _ = runner_mod
    monkeypatch.setattr(mod, "sp_is_enabled", lambda: False)
    with pytest.raises(ValueError, match="outside its engine's GPUs"):
        mod.ModelRunner._setup_device_and_distributed(
            SimpleNamespace(), worker_rank, _config(dp_rank)
        )
