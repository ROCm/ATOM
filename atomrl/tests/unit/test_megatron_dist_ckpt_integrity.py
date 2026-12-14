# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron dist-checkpoint optimizer state: gloo gather on save, integrity check on load.

RCCL 2.27.7 (torch 2.10 ROCm) torch.distributed.gather at world size 7 delivers
only the first half of each non-root rank's tensor once it is >= ~256 MiB.
Megatron's dp_zero_gather_scatter save gathers each rank's fp32 main params and
Adam moments that way (use_gloo_comm=False, ~4.4 GiB/rank for Qwen3-8B), so the
checkpoint held zeros and the first step after a resume wrote them into the model.

Both Megatron engines save that way, so both helpers live in megatron_base_engine
and both engines call them.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from atomrl.engine.training.megatron_base_engine import (
    check_main_params_match_model,
    force_gloo_dp_zero_gather,
)


class _Opt:
    def __init__(self):
        self.calls = []

    def get_parameter_state_dp_zero(
        self, use_gloo_comm=True, return_on_all_ranks=False
    ):
        self.calls.append(use_gloo_comm)
        return {"ok": True}


def test_dp_zero_gather_is_forced_onto_gloo() -> None:
    o = _Opt()
    force_gloo_dp_zero_gather(SimpleNamespace(chained_optimizers=[o]))
    assert o.get_parameter_state_dp_zero(use_gloo_comm=False) == {"ok": True}
    assert o.get_parameter_state_dp_zero() == {"ok": True}
    assert o.calls == [True, True]


def test_forcing_gloo_is_idempotent() -> None:
    o = _Opt()
    force_gloo_dp_zero_gather(o)
    force_gloo_dp_zero_gather(o)
    o.get_parameter_state_dp_zero(use_gloo_comm=False)
    assert o.calls == [True]


def test_forcing_gloo_skips_optimizers_without_dp_zero_state() -> None:
    """use_distributed_optimizer=false builds no dp_zero state and has no such
    method, so patching it must not crash the save."""
    plain, dist_opt = SimpleNamespace(), _Opt()
    force_gloo_dp_zero_gather(SimpleNamespace(chained_optimizers=[plain, dist_opt]))
    assert not hasattr(plain, "get_parameter_state_dp_zero")
    dist_opt.get_parameter_state_dp_zero(use_gloo_comm=False)
    assert dist_opt.calls == [True]  # the real one is still patched


class _DistOpt:
    """A Megatron DistributedOptimizer stand-in for one save/load round.

    ``sharded_state_dict`` gathers the dp_zero state with RCCL, as Megatron
    hard-codes it; ``load_state_dict`` restores the masters the checkpoint held.
    """

    def __init__(self, w: torch.Tensor):
        self.w = w
        self.gathers: list[bool] = []
        self.model_float16_groups = [[w.to(torch.bfloat16)]]
        self.shard_fp32_from_float16_groups = [[w.clone()]]

    def _get_model_param_range_map(self, p):
        return {"param": SimpleNamespace(start=0, end=p.numel())}

    def _get_main_param_and_optimizer_states(self, p):
        return {}

    def get_parameter_state_dp_zero(self, use_gloo_comm=True):
        self.gathers.append(use_gloo_comm)
        return {"main": self.shard_fp32_from_float16_groups[0][0]}

    def sharded_state_dict(self, model_sd, is_loading=False, metadata=None):
        return self.get_parameter_state_dp_zero(use_gloo_comm=False)

    def load_state_dict(self, sd):
        self.shard_fp32_from_float16_groups = [[sd["main"].clone()]]


def _engines():
    from atomrl.engine.training.megatron_engine import MegatronEngine
    from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

    return [MegatronEngine, MegatronNativeEngine]


def _engine(cls, w: torch.Tensor):
    e = object.__new__(cls)
    e.engine_config = {}
    e.module = SimpleNamespace(sharded_state_dict=dict, load_state_dict=lambda sd: None)
    e.optimizer = _DistOpt(w)
    e.lr_scheduler = None
    e._patch_hybrid_optimizer_checkpoint_load = lambda: None
    return e


@pytest.fixture
def store(monkeypatch):
    """dist_checkpointing.save / load against a dict instead of disk."""
    dc = pytest.importorskip("megatron.core.dist_checkpointing")
    saved: dict = {}
    monkeypatch.setattr(dc, "save", lambda sd, path: saved.update(sd))
    monkeypatch.setattr(dc, "load", lambda sd, path: dict(saved))
    return saved


@pytest.mark.parametrize("engine_index", [0, 1], ids=["megatron", "megatron_native"])
def test_save_gathers_on_gloo_and_load_verifies_the_masters(
    engine_index, store, tmp_path
) -> None:
    """Both engines save dp_zero optimizer state (#3980 first fixed only the native
    one): the save must not take RCCL's gather, and the load must refuse the zeroed
    masters a half-gather leaves."""
    cls = _engines()[engine_index]
    w = torch.randn(64)
    e = _engine(cls, w)

    e.save_dist_checkpoint(str(tmp_path), global_step=5)
    assert e.optimizer.gathers == [True]
    assert _engine(cls, w).load_dist_checkpoint(str(tmp_path)) == 5

    store["optimizer"]["main"] = store["optimizer"]["main"].clone()
    store["optimizer"]["main"][32:] = 0  # what the RCCL half-gather saved
    with pytest.raises(RuntimeError, match="main params do not match"):
        _engine(cls, w).load_dist_checkpoint(str(tmp_path))


def _opt_with(main: torch.Tensor | None, model: torch.Tensor, *, offloaded=None):
    """A Megatron-distributed-optimizer stand-in holding one param shard.

    ``main=None`` with ``offloaded`` set is the use_precision_aware_optimizer /
    optimizer_cpu_offload layout: the master weights live in the optimizer (in
    pinned host memory), not in shard_fp32_from_float16_groups.
    """
    mp_ = model.to(torch.bfloat16)
    rng = SimpleNamespace(start=0, end=model.numel())
    o = SimpleNamespace(
        model_float16_groups=[[mp_]],
        shard_fp32_from_float16_groups=[[main]],
        _get_model_param_range_map=lambda p: {"param": rng},
    )
    # Megatron's DistributedOptimizer always has this; it holds the masters only
    # in the offload layout.
    o._get_main_param_and_optimizer_states = lambda p: (
        {} if offloaded is None else {"param": offloaded}
    )
    return SimpleNamespace(chained_optimizers=[o])


def test_load_check_passes_when_main_params_match_the_model() -> None:
    w = torch.randn(64)
    check_main_params_match_model(_opt_with(w.clone(), w), 0, "after load")


def test_load_check_rejects_zeroed_main_params() -> None:
    w = torch.randn(64)
    main = w.clone()
    main[32:] = 0  # the RCCL half-gather signature
    with pytest.raises(RuntimeError, match="main params"):
        check_main_params_match_model(_opt_with(main, w), 0, "after load")


def test_load_check_rejects_nan_main_params() -> None:
    """NaN is corruption, but max() drops it (nan > x is False) and so does the
    rtol test, so an unguarded check reports a NaN shard as matching."""
    w = torch.randn(64)
    main = w.clone()
    main[7] = float("nan")
    with pytest.raises(RuntimeError, match="main params"):
        check_main_params_match_model(_opt_with(main, w), 0, "after load")


def test_load_check_reads_cpu_offloaded_master_params() -> None:
    """The offload path stores None in the shard list; reading it must not crash."""
    w = torch.randn(64)
    check_main_params_match_model(
        _opt_with(None, w, offloaded=w.clone()), 0, "after load"
    )

    corrupt = w.clone()
    corrupt[32:] = 0
    with pytest.raises(RuntimeError, match="main params"):
        check_main_params_match_model(
            _opt_with(None, w, offloaded=corrupt), 0, "after load"
        )


def test_load_check_stays_quiet_without_any_optimizer_state() -> None:
    """A non-Megatron optimizer has no main params at all; nothing to verify."""
    check_main_params_match_model(SimpleNamespace(), 0, "after load")


def test_load_check_raises_when_no_shard_could_be_compared() -> None:
    """Shards existed but none was readable, so nothing was verified. Reporting a
    match here would defeat the check -- which is what it used to do."""
    o = SimpleNamespace(
        model_float16_groups=[[torch.randn(8).to(torch.bfloat16)]],
        shard_fp32_from_float16_groups=[[None]],
        _get_model_param_range_map=lambda p: {"param": SimpleNamespace(start=0, end=8)},
        _get_main_param_and_optimizer_states=lambda p: {},
    )
    with pytest.raises(RuntimeError, match="could not compare"):
        check_main_params_match_model(
            SimpleNamespace(chained_optimizers=[o]), 0, "no state"
        )


def test_load_check_raises_when_one_of_several_shards_is_unreadable() -> None:
    """One matching shard must not vouch for another the check could not read: the
    unread one is exactly where a half-gather or a wrong layout would show."""
    w, v = torch.randn(64), torch.randn(16)
    o = SimpleNamespace(
        model_float16_groups=[[w.to(torch.bfloat16), v.to(torch.bfloat16)]],
        shard_fp32_from_float16_groups=[[w.clone(), torch.zeros(8)]],  # wrong shape
        _get_model_param_range_map=lambda p: {
            "param": SimpleNamespace(start=0, end=p.numel())
        },
        _get_main_param_and_optimizer_states=lambda p: {},
    )
    with pytest.raises(RuntimeError, match="could not compare 1 of 2"):
        check_main_params_match_model(
            SimpleNamespace(chained_optimizers=[o]), 0, "after load"
        )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank_worker(rank, world, port, out_q, fault):
    """Only rank 1 is bad: its shard is zeroed, as the half-gather leaves it, or
    unreadable, so it has nothing it could compare."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    # Short timeout: a rank that raises before the collective must fail this test
    # rather than leave its peer waiting out gloo's 30-minute default.
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, timeout=timedelta(seconds=20)
    )
    try:
        w = torch.randn(64, generator=torch.Generator().manual_seed(0))
        main = w.clone()
        if rank == 1 and fault == "zeroed":
            main[32:] = 0
        if rank == 1 and fault == "unreadable":
            main = None
        try:
            check_main_params_match_model(_opt_with(main, w), rank, "after load")
            out_q.put((rank, "no-raise"))
        except RuntimeError as exc:
            out_q.put((rank, "raise-other" if "another rank" in str(exc) else "raise"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fault", ["zeroed", "unreadable"])
def test_a_bad_shard_on_one_rank_fails_every_rank(fault) -> None:
    """A local raise would leave the healthy ranks in the caller's barrier until the
    collective watchdog fires, hiding the bad checkpoint behind a timeout."""
    world = 2
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_rank_worker, args=(r, world, port, q, fault))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    try:
        results = dict(q.get(timeout=120) for _ in range(world))
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
    assert all(p.exitcode == 0 for p in procs)

    assert results == {0: "raise-other", 1: "raise"}
