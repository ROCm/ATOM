# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A trainer rank's same-GPU sync handles (``ipc_tensor_handles_local``), opened by another
process as ATOM's runner does: views of one buffer come out at their offsets, nothing copied.
"""

import pytest
import torch
import torch.multiprocessing as mp
from atomrl.workers.actor_worker import AtomActorWorker

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA IPC needs a GPU"
)


def _open_and_write(handles, out):
    torch.cuda.set_device(0)
    got = {}
    for name, (rebuild, args) in handles:
        t = rebuild(*args)
        got[name] = t.float().sum().item()
        t.add_(1)  # the trainer's own memory
    torch.cuda.synchronize()
    out.put(got)


def test_views_go_out_as_handles_of_the_live_memory():
    fc1 = torch.arange(12, dtype=torch.bfloat16, device="cuda").view(6, 2)
    gate, up = fc1.chunk(2)
    worker = object.__new__(AtomActorWorker)
    worker._engine = type(
        "Engine",
        (),
        {"get_local_sync_tensors": lambda self: [("w1", gate), ("w3", up)]},
    )()

    reply = worker.ipc_tensor_handles_local()
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    p = ctx.Process(target=_open_and_write, args=(reply["handles"], out))
    p.start()
    got = out.get(timeout=120)
    p.join(120)

    assert reply["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert reply["bytes"] == 12 * 2
    assert got == {"w1": float(sum(range(6))), "w3": float(sum(range(6, 12)))}
    assert torch.equal(
        fc1, torch.arange(1, 13, dtype=torch.bfloat16, device="cuda").view(6, 2)
    )
    assert worker.release_ipc_round() and worker._ipc_kept is None
