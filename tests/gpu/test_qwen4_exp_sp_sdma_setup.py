# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""SDMA setup over a 2-rank gloo group with a stand-in aiter `SdmaComm`: every
rank that set up zeroes its signal counters; a failure on one rank makes every
rank fall back to RCCL, in step (no rank left in a collective the others
skipped), with mori's queues freed where they were set up."""

import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2


def _fake_mori(fail: str) -> types.ModuleType:
    class Communicator:
        @staticmethod
        def get_unique_id():
            if fail == "uid":
                raise RuntimeError("no bootstrap interface")
            return b"uid"

    cco = types.ModuleType("mori.cco")
    cco.Communicator = Communicator
    return cco


def _fake_comm_module(fail: str, events: list) -> types.ModuleType:
    class SdmaComm:
        def __init__(self, *, group, num_queues, device):
            self.rank = dist.get_rank(group)
            self.world = dist.get_world_size(group)
            self._group = group
            if fail == "init" and self.rank == 1:
                raise RuntimeError("no SDMA bitcode")

        def reserve(self, name, nbytes):
            pass

        def commit(self):
            # As aiter's: rank 0 gets the uid, then broadcasts it.
            events.append("commit")
            from mori.cco import Communicator

            uid = [Communicator.get_unique_id() if self.rank == 0 else None]
            dist.broadcast_object_list(uid, src=0, group=self._group)
            queues = 0 if fail == "queues" and self.rank == 1 else 1
            self.dev_comm = types.SimpleNamespace(sdma_num_queue=queues)
            return self

        # The ranks that did get a queue lay out their buffers before agreeing.
        def offset(self, name):
            return 0

        @property
        def arena(self):
            return types.SimpleNamespace(base_ptrs=(0,) * self.world)

        def view(self, name, shape, dtype):
            return torch.zeros(shape, dtype=dtype)

        def close(self):
            events.append("close")
            dist.barrier(group=self._group)

    module = types.ModuleType("aiter.ops.communication")
    module.SdmaComm = SdmaComm
    return module


def _rank(rank, init_file, fail, results):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
    )
    events = []
    sys.modules["aiter.ops.communication"] = _fake_comm_module(fail, events)
    sys.modules["mori"] = types.ModuleType("mori")
    sys.modules["mori.cco"] = _fake_mori(fail)
    from atom.model_ops.qwen4_exp import sp_sdma

    sp_sdma._local_unavailable_reason = lambda: None
    # (fx, push_all, push_one, wait_all, reset_all)
    sp_sdma._build_kernels = lambda rank, world: (None,) * 5
    # A rank with a queue zeroes its signal counters before the agreement.
    sp_sdma._MoriSdma.reset = lambda self: events.append("reset")
    reasons = []
    sp_sdma.logger.warning = lambda msg, *args: reasons.append(msg % args)
    torch.cuda.current_device = lambda: 0
    collectives = sp_sdma.get_sdma_collectives(64, 8, torch.bfloat16, dist.group.WORLD)
    # Every rank is still in step: the next collective completes.
    flag = [None] * WORLD
    dist.all_gather_object(flag, collectives is None)
    results[rank] = (flag, events, reasons)
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "fail,events,reasons",
    [
        # Every rank sets up, zeroes its counters and keeps SDMA.
        ("", [["commit", "reset"], ["commit", "reset"]], None),
        # Rank 1 cannot construct it: nobody enters the collective commit.
        (
            "init",
            [[], []],
            ("another TP rank cannot set up SDMA", "setup failed: no SDMA bitcode"),
        ),
        # Rank 1 got no SDMA queue: rank 0 sets up and zeroes its counters,
        # then every rank frees its committed setup.
        (
            "queues",
            [["commit", "reset", "close"], ["commit", "close"]],
            ("another TP rank cannot use SDMA", "mori set up no SDMA queue"),
        ),
        # Rank 0 cannot get mori's uid: nobody enters the uid broadcast.
        (
            "uid",
            [[], []],
            ("no bootstrap interface", "another TP rank cannot set up SDMA"),
        ),
    ],
)
def test_one_rank_failing_falls_back_on_all(
    monkeypatch, tmp_path, fail, events, reasons
):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    results = mp.Manager().dict()
    init_file = tmp_path / "init"
    ctx = mp.spawn(_rank, args=(init_file, fail, results), nprocs=WORLD, join=False)
    for _ in range(60):  # a hang shows up as a timeout, not a stuck run
        if ctx.join(timeout=1):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("a rank is stuck in a setup collective")
    got = dict(results)
    fell_back = [fail != ""] * WORLD
    assert {r: got[r][:2] for r in got} == {
        r: (fell_back, events[r]) for r in range(WORLD)
    }
    if reasons is None:
        assert all(not got[r][2] for r in range(WORLD)), got
        return
    # Each rank falls back for the failure it was given, not another error.
    for r in range(WORLD):
        assert len(got[r][2]) == 1 and reasons[r] in got[r][2][0], (r, got[r][2])
