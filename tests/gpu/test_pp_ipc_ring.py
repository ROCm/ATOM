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


def _make(n: int, rows: int, has_aux: bool):
    g = torch.Generator(device="cuda")
    g.manual_seed(1000 + n)

    def rand(cols):
        x = torch.randn(rows, cols, generator=g, device="cuda")
        return x.to(torch.bfloat16)

    return rand(H), rand(H), rand(AUX) if has_aux else None


def _plan(n: int):
    return 1 + (n * 37) % MAX_ROWS, n % 7 != 3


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
        end = pp_ipc.PPIpcReceiver(MAX_ROWS, H, torch.bfloat16, AUX)
    else:
        end = pp_ipc.PPIpcSender()
    bad = torch.zeros((), dtype=torch.long, device="cuda")
    t0 = time.time()
    for n in range(n_transfers):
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
