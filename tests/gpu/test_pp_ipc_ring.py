# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The IPC PP boundary (`atom.distributed.pp_ipc`) between two processes on one
or two GPUs: bit-exact transfers, with either side's GPU busy."""

import importlib
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import torch

H, AUX = 256, 3 * 256
# A short-row stress: PP_IPC_RING_TRANSFERS=1000000 PP_IPC_RING_ROWS=16 PP_IPC_RING_BUSY=0
MAX_ROWS = int(os.environ.get("PP_IPC_RING_ROWS", "512"))
BUSY = os.environ.get("PP_IPC_RING_BUSY", "1") == "1"
# Slow mode: the real shapes (MiniMax-M3 prefill at MNBT 8192), the outputs written
# only after a long kernel on the producer's stream, and a receiver that stalls while
# the sender runs more than SLOTS transfers ahead. The metadata then reaches the
# receiver long before the data lands, so a missing or early ready / aux_ready / a
# dropped wait on the producer's stream reads stale ring contents.
SLOW = os.environ.get("PP_IPC_RING_MODE") == "slow"
if SLOW:
    H, AUX, MAX_ROWS = 6144, 3 * 6144, 8192


def _make(n: int, rows: int, has_aux: bool):
    g = torch.Generator(device="cuda")
    g.manual_seed(1000 + n)

    def rand(cols):
        x = torch.randn(rows, cols, generator=g, device="cuda")
        return x.to(torch.bfloat16)

    return rand(H), rand(H), rand(AUX) if has_aux else None


def _plan(n: int):
    return 1 + (n * 37) % MAX_ROWS, n % 7 != 3


def _slow_loop(rank, end, busy, n_transfers, slots, IntermediateTensors):
    """See SLOW. Each transfer's payload is a fixed random base rolled by n, so every
    transfer differs from the one that used the slot before it."""
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    base_h = torch.randn(MAX_ROWS, H, generator=g, device="cuda").to(torch.bfloat16)
    base_r = torch.randn(MAX_ROWS, H, generator=g, device="cuda").to(torch.bfloat16)
    base_a = torch.randn(MAX_ROWS, AUX, generator=g, device="cuda").to(torch.bfloat16)

    def payload(n):
        rows = MAX_ROWS - (n * 997) % (MAX_ROWS // 2)
        has_aux = n % 5 != 2
        hidden = base_h[:rows].roll(n, dims=1)
        residual = base_r[:rows].roll(n + 1, dims=1)
        aux = base_a[:rows].roll(n + 2, dims=1) if has_aux else None
        return hidden, residual, aux

    bad = torch.zeros((), dtype=torch.long, device="cuda")
    for n in range(n_transfers):
        stall = n % 40 >= 30  # 10 transfers in a row with the receiver held up
        if rank == 0:
            for _ in range(6):
                busy @ busy  # the producer's forward: the outputs come after it
            hidden, residual, aux = payload(n)
            end.send(
                IntermediateTensors({"hidden_states": hidden, "residual": residual}),
                aux,
            )
            del hidden, residual, aux
            if n % (2 * slots) == 2 * slots - 1:
                torch.cuda.synchronize()  # bounds the CPU lead at 2 x SLOTS
        else:
            if stall:
                time.sleep(0.05)
                for _ in range(8):
                    busy @ busy
            hidden, residual, aux = payload(n)
            torch.cuda.synchronize()  # the expected values exist before recv
            it, got = end.recv()
            end.finish_aux()
            bad += (it.tensors["hidden_states"] != hidden).sum()
            bad += (it.tensors["residual"] != residual).sum()
            if aux is None:
                bad += int(got is not None)
            else:
                bad += (got != aux).sum()
    return bad


def _worker(rank: int, store: str, n_transfers: int, result: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2
    )
    torch.cuda.set_device(rank % torch.cuda.device_count())
    # `aiter.dist` the attribute is torch.distributed; import the module.
    ps = importlib.import_module("aiter.dist.parallel_state")

    group = SimpleNamespace(
        rank_in_group=rank, world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD
    )
    ps.get_pp_group = lambda: group
    from atom.distributed import pp_ipc
    from atom.models.utils import IntermediateTensors

    busy = torch.randn(2048, 2048, device="cuda")
    dist.barrier()
    if rank == 1:
        row_shapes = {"hidden_states": (H,), "residual": (H,)}
        end = pp_ipc.PPIpcReceiver(MAX_ROWS, row_shapes, torch.bfloat16, AUX)
    else:
        end = pp_ipc.PPIpcSender()
    bad = torch.zeros((), dtype=torch.long, device="cuda")
    t0 = time.time()
    if SLOW:
        bad += _slow_loop(
            rank, end, busy, n_transfers, pp_ipc.SLOTS, IntermediateTensors
        )
    for n in range(0 if SLOW else n_transfers):
        rows, has_aux = _plan(n)
        hidden, residual, aux = _make(n, rows, has_aux)
        if rank == 0:
            if BUSY and n % 3 == 0:
                busy @ busy
            end.send(
                IntermediateTensors({"hidden_states": hidden, "residual": residual}),
                aux,
            )
            del hidden, residual, aux  # the copy stream keeps them alive
        else:
            it, got = end.recv()
            for _ in range((1 + n % 3) * BUSY):
                busy @ busy  # the "forward", under the aux transfer
            end.finish_aux()
            bad += (it.tensors["hidden_states"] != hidden).sum()
            bad += (it.tensors["residual"] != residual).sum()
            if aux is None:
                bad += int(got is not None)
            else:
                bad += (got != aux).sum()
        if n % 8 == 7:
            # The runner's staging ring bounds the CPU lead the same way.
            torch.cuda.synchronize()
        if n % 200 == 199 and rank == 0 and BUSY:
            time.sleep(0.05)  # let the receiver drain, then refill the ring
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    end.close()
    line = (
        f"rank={rank} transfers={n_transfers} bad={int(bad)} elapsed={elapsed:.2f}s\n"
    )
    with open(result, "a") as f:
        f.write(line)
    dist.barrier()
    dist.destroy_process_group()


def test_ring_transfers_bit_exact(tmp_path):
    n = int(os.environ.get("PP_IPC_RING_TRANSFERS", "1500"))
    result = tmp_path / "result.txt"
    proc = subprocess.run(
        [sys.executable, __file__, str(tmp_path / "store"), str(n), str(result)],
        capture_output=True,
        text=True,
        timeout=600 + n // 500,
        check=False,
        env=dict(os.environ, ROCPROFILER_REGISTER_ENABLED="0"),
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    lines = result.read_text().splitlines()
    print("\n".join(lines))
    assert len(lines) == 2, lines
    for line in lines:
        fields = dict(kv.split("=", 1) for kv in line.split())
        assert fields["bad"] == "0", line


def test_ring_orders_slow_copies(tmp_path):
    """See SLOW: the ordering half the default sizes cannot see."""
    n = int(os.environ.get("PP_IPC_RING_SLOW_TRANSFERS", "120"))
    result = tmp_path / "result.txt"
    env = dict(os.environ, PP_IPC_RING_MODE="slow", ROCPROFILER_REGISTER_ENABLED="0")
    proc = subprocess.run(
        [sys.executable, __file__, str(tmp_path / "store"), str(n), str(result)],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    lines = result.read_text().splitlines()
    print("\n".join(lines))
    assert len(lines) == 2, lines
    for line in lines:
        fields = dict(kv.split("=", 1) for kv in line.split())
        assert fields["bad"] == "0", line


if __name__ == "__main__":
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(sys.argv[1], int(sys.argv[2]), sys.argv[3]), nprocs=2)
