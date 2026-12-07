# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The RDMA weight stream between real processes, over a real process group.

The rest of the receiver's suite stubs the group and replaces dist.broadcast,
so it would not notice a rendezvous that never completes, or a rank layout
that leaves a broadcast one participant short -- each of which hangs every
rank rather than failing. Here the trainer and the receivers are separate
processes: over gloo on any machine, and over RCCL, in a group built by
``stateless_init_torch_distributed_process_group``, wherever there are GPUs for
it. The trainer's side is the framing the receiver states; holding a trainer's
own sender to it is that trainer's test.

The receivers stand for the TP ranks of one engine, so they also vote on each
stream together, over a CPU group of their own.
"""

import multiprocessing
import os
import queue
import socket
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter

# Every rank finishes in seconds once started; past this a stream has hung.
_DEADLINE_S = 180

# (name, rank whose first bucket is rejected, rank that refuses the stream,
# rank that cannot allocate for the second frame). Streamed one after another
# over the same groups, so each later one also shows the groups are still in
# step after a rank failed and drained.
_CLEAN = ("clean", None, None, None)
_ONE_RANK_FAILS = ("one rank fails", 2, None, None)
_ONE_RANK_REFUSES = ("one rank refuses", None, 2, None)
_CLEAN_AGAIN = ("clean again", None, None, None)
# Breaks the stream off, which leaves its groups unusable: streamed alone.
_ONE_RANK_STARVED = ("one rank cannot take a frame", None, None, 2)
# The trainer sends its first bucket and exits; also streamed alone.
_SENDER_DIES = ("the sender dies mid-stream", None, None, None)


def _checkpoint() -> dict[str, torch.Tensor]:
    return {
        "a": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "b": torch.full((8,), 7.0),
    }


def _expected() -> dict[str, list]:
    return {name: tensor.tolist() for name, tensor in _checkpoint().items()}


def _receiving_runner(device: torch.device, rejects_buckets: bool, refuses: bool):
    """The real updater, over a model holding exactly the checkpoint."""
    from conftest import atom_config_double
    from torch import nn

    from atom.rollout.weight_updater import WeightUpdaterMixin
    from atom.utils.selector import Family

    class _Runner(WeightUpdaterMixin):
        label = "smoke"
        rank = 0
        world_size = 1
        config = atom_config_double()
        attn_family = Family.MHA

        def __init__(self):
            self._init_weight_updater()
            self.device = device
            self.model = nn.Module()
            for name, tensor in _checkpoint().items():
                zeros = torch.zeros_like(tensor, device=device)
                self.model.register_parameter(
                    name, nn.Parameter(zeros, requires_grad=False)
                )

        def clear_kv_cache(self):
            pass

        def _sync_target_model(self):
            return self.model

        def _reload_refusal(self):
            return "this rank refuses" if refuses else None

        def _apply_named_tensors(self, named_tensors, prepare=None):
            if rejects_buckets:
                raise RuntimeError("this rank rejects its first bucket")
            return super()._apply_named_tensors(named_tensors, prepare)

        def weights(self) -> dict[str, list]:
            return {n: p.cpu().tolist() for n, p in self.model.named_parameters()}

    return _Runner()


def _starve_second_frame(receiver) -> None:
    """As if this rank's GPU had too little free memory for the second frame."""
    real = receiver._unreceivable
    frames = []

    def unreceivable(device, metadata_bytes, payload_bytes):
        frames.append(None)
        if len(frames) == 2:
            return "no memory for the second frame on this rank"
        return real(device, metadata_bytes, payload_bytes)

    receiver._unreceivable = unreceivable


def _send(group, device: torch.device, version: int) -> None:
    """The trainer's side of the framing the receiver's docstring states:
    one bucket per tensor, then END."""
    import json

    import torch.distributed as dist

    def header(command, metadata_bytes, payload_bytes):
        frame = [command, metadata_bytes, payload_bytes, version]
        dist.broadcast(
            torch.tensor(frame, dtype=torch.int64, device=device), src=0, group=group
        )

    for name, tensor in _checkpoint().items():
        payload = tensor.to(device).contiguous().view(torch.uint8).reshape(-1)
        entry = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "offset": 0,
            "nbytes": payload.numel(),
        }
        raw = json.dumps([entry], separators=(",", ":")).encode("utf-8")
        metadata = torch.tensor(list(raw), dtype=torch.uint8, device=device)
        header(1, metadata.numel(), payload.numel())
        dist.broadcast(metadata, src=0, group=group)
        dist.broadcast(payload, src=0, group=group)
    header(0, 0, 0)


def _send_first_bucket(group, device: torch.device, version: int) -> None:
    import json

    import torch.distributed as dist

    name, tensor = next(iter(_checkpoint().items()))
    payload = tensor.to(device).contiguous().view(torch.uint8).reshape(-1)
    entry = {
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "offset": 0,
        "nbytes": payload.numel(),
    }
    raw = json.dumps([entry], separators=(",", ":")).encode("utf-8")
    metadata = torch.tensor(list(raw), dtype=torch.uint8, device=device)
    frame = [1, metadata.numel(), payload.numel(), version]
    header = torch.tensor(frame, dtype=torch.int64, device=device)
    for part in (header, metadata, payload):
        dist.broadcast(part, src=0, group=group)
    torch.cuda.synchronize(device)


def _rank_main(
    rank, world_size, world_init, stream_port, backend, scenarios, results, timeout_s
):
    """One process: rank 0 is the trainer, the rest are one engine's ranks."""
    import torch.distributed as dist

    with stubbed_aiter():
        import atom.rollout.rdma_weight_receiver as receiver
    from atom.distributed.group_agreement import group_min
    from atom.utils.distributed.utils import (
        stateless_init_torch_distributed_process_group,
    )

    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
        # A CPU rank has nothing to synchronize, and a CPU-only torch raises.
        torch.cuda.synchronize = lambda *args, **kwargs: None
    try:
        dist.init_process_group(
            "gloo",
            init_method=world_init,
            world_size=world_size,
            rank=rank,
            timeout=timedelta(seconds=60),
        )
        votes = dist.new_group(ranks=list(range(1, world_size)), backend="gloo")
        if backend == "nccl":
            # As init_rdma_weight_group builds it.
            with receiver._aborted_not_ended_on_timeout():
                group = stateless_init_torch_distributed_process_group(
                    "127.0.0.1",
                    stream_port,
                    rank,
                    world_size,
                    "nccl",
                    group_name="rdma-smoke",
                    timeout=timedelta(seconds=timeout_s),
                )
        else:
            group = dist.group.WORLD
    except Exception as exc:  # noqa: BLE001 - the parent reports it
        for scenario, *_ in scenarios:
            results.put((scenario, rank, "raised", f"{type(exc).__name__}: {exc}"))
        return
    if backend == "nccl":
        # As destroy_rdma_weight_group does; the gloo stream rides WORLD.
        def leave():
            dist.destroy_process_group(group)

    else:

        def leave():
            pass

    try:
        for version, (scenario, failing, refusing, starved) in enumerate(
            scenarios, start=1
        ):
            if rank == 0 and scenario == _SENDER_DIES[0]:
                _send_first_bucket(group, device, version)
                results.put((scenario, rank, "died", None))
                results.close()
                results.join_thread()
                os._exit(0)
            if rank == 0:
                try:
                    _send(group, device, version)
                    results.put((scenario, rank, "sent", None))
                except Exception as exc:  # noqa: BLE001 - the parent reports it
                    results.put((scenario, rank, "raised", f"{exc!r}"))
                continue
            runner = _receiving_runner(device, rank == failing, rank == refusing)
            if rank == starved:
                _starve_second_frame(receiver)
            try:
                receiver.receive_weight_stream(
                    group,
                    runner,
                    device=device,
                    version=version,
                    require_full=True,
                    timeout=timedelta(seconds=timeout_s),
                    agree=lambda ballot: group_min(ballot, votes),
                    leave=leave,
                )
                state, detail = "written", runner.weights()
            except Exception as exc:  # noqa: BLE001 - the parent reports it
                state, detail = "raised", f"{type(exc).__name__}: {exc}"
            if scenario == _SENDER_DIES[0]:
                # Past the second or so in which a watchdog that ends the
                # process does so: a rank it ended reports nothing.
                time.sleep(10)
            results.put((scenario, rank, state, detail))
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    """A port for the RCCL stream group: `init_rdma_weight_group`'s own
    rendezvous (`stateless_init_torch_distributed_process_group`) takes a host
    and a port, so this one is probed; the world group meets in a file."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _streams(world_size: int, backend: str, scenarios, timeout_s: int = 60) -> dict:
    """Run *scenarios* as streams across *world_size* processes, in order;
    what each rank reported for each. *timeout_s* is the stream group's."""
    with tempfile.TemporaryDirectory() as rendezvous:
        stream_port = _free_port() if backend == "nccl" else None
        args = (f"file://{rendezvous}/world", stream_port, backend, scenarios)
        return _run_streams(world_size, *args, timeout_s)


def _run_streams(world_size, world_init, stream_port, backend, scenarios, timeout_s):
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    args = (world_size, world_init, stream_port, backend, scenarios, results)
    procs = [
        ctx.Process(target=_rank_main, args=(rank, *args, timeout_s), daemon=True)
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    reports = {scenario: {} for scenario, *_ in scenarios}
    owed = world_size * len(scenarios)
    deadline = time.monotonic() + _DEADLINE_S
    try:
        while owed and time.monotonic() < deadline:
            try:
                scenario, rank, state, detail = results.get(timeout=1.0)
            except queue.Empty:
                if not any(proc.is_alive() for proc in procs):
                    break  # every process gone; any report still owed never comes
                continue
            reports[scenario][rank] = (state, detail)
            owed -= 1
    finally:
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    for scenario, by_rank in reports.items():
        silent = sorted(set(range(world_size)) - set(by_rank))
        assert not silent, (
            f"{scenario}: rank(s) {silent} never finished, so the stream hung: "
            f"{reports}"
        )
    return reports


@pytest.fixture(scope="module")
def gloo_reports():
    scenarios = (_CLEAN, _ONE_RANK_FAILS, _ONE_RANK_REFUSES, _CLEAN_AGAIN)
    return _streams(world_size=3, backend="gloo", scenarios=scenarios)


def test_a_stream_lands_on_every_receiver_over_a_real_group(gloo_reports):
    reports = gloo_reports[_CLEAN[0]]

    assert reports[0][0] == "sent", reports
    for rank in (1, 2):
        assert reports[rank] == ("written", _expected()), reports


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [(_ONE_RANK_FAILS, "rejects its first bucket"), (_ONE_RANK_REFUSES, "refuses")],
    ids=["fails", "refuses"],
)
def test_a_rank_that_fails_or_refuses_strands_nobody(gloo_reports, scenario, reason):
    """It drains the stream, so the trainer and its peer finish; each rank
    answers for itself, and the engine fences on the one that failed."""
    reports = gloo_reports[scenario[0]]

    assert reports[0][0] == "sent", reports
    assert reports[1] == ("written", _expected()), reports
    state, detail = reports[2]
    assert state == "raised" and reason in detail, reports


def test_the_groups_stay_in_step_after_a_rank_drained(gloo_reports):
    reports = gloo_reports[_CLEAN_AGAIN[0]]
    for rank in (1, 2):
        assert reports[rank] == ("written", _expected()), reports


def test_a_frame_one_rank_cannot_take_is_broken_off_by_every_rank():
    """The rank that could not allocate broke off alone and waited for its
    peer in the vote, while the peer went on into the frame's broadcasts --
    over RCCL, held there until the group timed out."""
    scenarios = (_ONE_RANK_STARVED,)
    reports = _streams(world_size=3, backend="gloo", scenarios=scenarios)
    reports = reports[_ONE_RANK_STARVED[0]]

    state, detail = reports[2]
    assert state == "raised" and "no memory for the second frame" in detail, reports
    state, detail = reports[1]
    assert state == "raised", reports
    assert "not by every rank taking the stream" in detail, reports


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two GPUs: one for the sender, one for a receiver",
)
def test_a_stream_lands_over_rccl():
    world_size = min(3, torch.cuda.device_count())
    reports = _streams(world_size, "nccl", scenarios=(_CLEAN,))[_CLEAN[0]]

    assert reports[0][0] == "sent", reports
    for rank in range(1, world_size):
        assert reports[rank] == ("written", _expected()), reports


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two GPUs: one for the sender, one for a receiver",
)
def test_a_sender_that_dies_mid_stream_fails_it_on_every_receiver_over_rccl():
    """RCCL does not raise when the sender is gone: each receiver sat in the
    next header's broadcast until the group's timeout, when the NCCL watchdog
    ended the process -- in ATOM the runner, and with it the engine. Each now
    fails the stream, and is still there to say so."""
    world_size = min(3, torch.cuda.device_count())
    reports = _streams(world_size, "nccl", (_SENDER_DIES,), timeout_s=15)
    reports = reports[_SENDER_DIES[0]]

    assert reports[0][0] == "died", reports
    for rank in range(1, world_size):
        state, detail = reports[rank]
        assert state == "raised" and "RDMAStreamOutOfStep" in detail, reports
