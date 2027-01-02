# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The real SDMA reduce-scatter / all-gather (mori + FlyDSL) on 2 and 4 GPUs.

Each rank builds every rank's inputs from one seed, so it checks its own
result against a reference: the all-gather bit for bit, the reduce-scatter
against the fp32 sum. Token counts not divisible by the TP size, several
chunk / push counts and a slow producer (`torch.cuda._sleep`) cover the
padding, the chunk offsets and the waits. Like a decoder, the steps
alternate all-gather and reduce-scatter so both receive slots get reused;
every other step defers the all-gather wait and produces the reduce-scatter
rows chunk by chunk, which must be called for the peers' rows first.

The signal counters are left holding garbage before setup, as their
uninitialized allocation can: setup must zero them, or the first waits pass
before the rows have landed."""

import itertools
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HIDDEN = 2560
CAPACITY = 16384
# A counter value a wait would take as long since reached.
GARBAGE = 0x40000000
# (tokens, reduce-scatter chunks, all-gather pushes)
STEPS = [
    (12000, 4, 4),
    (11998, 2, 3),
    (4097, 3, 1),
    (CAPACITY, 1, 2),
    (1025, 2, 4),
    (3, 1, 1),
    (12000, 4, 2),
]
_LIBDRM = "/opt/rocm/lib/rocm_sysdeps/lib"


def _rank(rank, world, init_file, failures):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    from atom.model_ops.qwen4_exp import sp_sdma

    init = sp_sdma._MoriSdma.__init__

    def init_with_garbage(self, comm):
        init(self, comm)
        self.reset(GARBAGE)
        torch.cuda.synchronize()

    sp_sdma._MoriSdma.__init__ = init_with_garbage
    group = dist.group.WORLD
    col = sp_sdma.get_sdma_collectives(CAPACITY, HIDDEN, torch.bfloat16, group)
    errors = []
    if col is None:
        errors.append("SDMA unavailable (see the warning)")
    else:
        for step, (tokens, chunks, pushes) in enumerate(STEPS):
            local = -(-tokens // world)
            chunks, pushes = min(chunks, local), min(pushes, local)
            gen = torch.Generator(device="cuda").manual_seed(step)
            # All-gather, written and pushed range by range.
            full = torch.randn(
                world * local, HIDDEN, generator=gen, device="cuda"
            ).bfloat16()
            writer = col.all_gather(local, tokens, pushes)
            cuts = [local * k // pushes for k in range(pushes + 1)]
            for a, b in itertools.pairwise(cuts):
                torch.cuda._sleep(1_000_000)
                writer.rows(a, b).copy_(full[rank * local + a : rank * local + b])
                writer.push(a, b)
            gathered = writer.finish(wait=step % 2 == 0)
            own = slice(rank * local, min((rank + 1) * local, tokens))
            if not torch.equal(gathered[own], full[own]):
                errors.append(f"all-gather step {step}: own rows before the wait")
            writer.wait()
            if not torch.equal(gathered, full[:tokens]):
                errors.append(f"all-gather step {step} ({tokens} tokens)")
            # Reduce-scatter of every rank's partial sums.
            parts = torch.randn(
                world, tokens, HIDDEN, generator=gen, device="cuda"
            ).bfloat16()
            torch.cuda._sleep(3_000_000)
            if step % 2:
                mine, calls = parts[rank], []

                def produce(r0, r1, mine=mine, calls=calls):
                    calls.append((r0, r1))
                    torch.cuda._sleep(300_000)
                    return mine[r0:r1] * 1

                pending = col.reduce_scatter(produce, local, chunks, num_tokens=tokens)
                mine_rows = [c for c in calls if own.start <= c[0] < own.stop]
                if own.start < tokens and calls[-1:] != [(own.start, own.stop)]:
                    errors.append(f"step {step}: own rows not produced last: {calls}")
                if len(mine_rows) > 1:
                    errors.append(f"step {step}: own rows produced twice: {calls}")
            else:
                pending = col.reduce_scatter(parts[rank] * 1, local, chunks)
            got = pending.result()
            ref = torch.zeros(world * local, HIDDEN, device="cuda")
            ref[:tokens] = parts.float().sum(0)
            ref = ref[rank * local : (rank + 1) * local]
            # A padding-only rank has a zero reference: its rows must be 0.
            scale = ref.abs().max().clamp_min(1.0)
            err = ((got.float() - ref).abs().max() / scale).item()
            # One bf16 rounding of a sum taken in another order (NaN fails).
            if not err <= 8e-3:
                errors.append(f"reduce-scatter step {step}: rel err {err:.3g}")
        torch.cuda.synchronize()
        col.close()
    failures[rank] = errors
    dist.destroy_process_group()


@pytest.mark.arch("gfx942")  # SDMA collectives are gfx942 only
@pytest.mark.parametrize(
    "world",
    [
        pytest.param(2, marks=pytest.mark.multi_gpu(2)),
        pytest.param(4, marks=pytest.mark.multi_gpu(4)),
    ],
)
def test_sdma_collectives_match_reference(monkeypatch, tmp_path, world):
    from aiter.ops.communication import SdmaComm  # noqa: F401

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("MORI_SOCKET_IFNAME", "lo")
    # mori must load the libdrm copy HIP uses (see sp_sdma).
    drm = [
        f"{_LIBDRM}/librocm_sysdeps_drm.so.2",
        f"{_LIBDRM}/librocm_sysdeps_drm_amdgpu.so.1",
    ]
    if all(os.path.exists(p) for p in drm):
        preload = os.environ.get("LD_PRELOAD", "")
        monkeypatch.setenv("LD_PRELOAD", ":".join(drm + ([preload] if preload else [])))
    failures = mp.Manager().dict()
    init_file = tmp_path / "init"
    ctx = mp.spawn(_rank, args=(world, init_file, failures), nprocs=world, join=False)
    for _ in range(600):  # a missed signal shows up as a timeout
        if ctx.join(timeout=1):
            break
    else:
        for p in ctx.processes:
            p.kill()
        pytest.fail("a rank is stuck waiting for an SDMA transfer")
    assert dict(failures) == {r: [] for r in range(world)}
