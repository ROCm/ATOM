# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The EP combine tail with the next layer's input norm on 4 ranks, both launches behind their cross-device
barrier, as production builds them (gfx1250, mori cco).

Every rank holds a real symmetric arena (the ``cross_device_barrier`` and ``comb_inp`` regions a MegaMoE lays out)
and, per round, runs the plain tail (barrier, top-k reduce, ``* scale``, ``+ addend``), the TP 1 input norm on its
output (aiter's fused_qk_rmsnorm_group_quant: the reference), then the fused launch on the same slots. The rounds go
through the barrier protocol many times (the phase word advances per launch) with a different token count on
every rank (DP attention: one rank may have none):

* the plain tail matches its torch emulation bit for bit;
* the fused launch's residual output is byte-exact, and its E8M0 / E4M3 bytes equal the reference's but for the
  rare group whose reciprocal root rounds differently (one step), as on one GPU;
* the launches return (no rank hangs in the barrier).
"""

import os
import socket
import traceback
import types

import pytest
import torch

WORLD = 4

# the EP combine tail kernels are gfx1250's; one process sees the 4 GPUs
pytestmark = [pytest.mark.arch("gfx1250"), pytest.mark.multi_gpu(WORLD)]

H, TOPK, EPS = 6144, 4, 1e-6
SLOT = H * 2 + 512
BOUND = 256
# (rows on each rank, routed scale) per round; every rank runs every round (each launch is a barrier round)
ROUNDS = [
    ((8, 8, 8, 8), 2.0),
    ((1, 16, 0, 33), 2.0),
    ((96, 80, 112, 128), 1.0),
    ((0, 0, 0, 0), 2.0),
    ((200, 1, 64, 7), 2.5),
]


def _emulate_tail(slots, add, scale):
    """The plain tail's rounding steps: fp32 sum from +0 in k order, bf16, scale, bf16, add, bf16."""
    acc = torch.zeros(slots.shape[0], H, device=slots.device)
    for k in range(TOPK):
        acc = acc + slots[:, k].float()
    out = acc.bfloat16()
    if scale != 1.0:
        out = (out.float() * scale).bfloat16()
    return (out.float() + add.float()).bfloat16()


def tp1_gemma_rms_norm_mxfp8(x, res, w, eps):
    """The TP 1 input norm the fused launch mirrors: aiter's fused_qk_rmsnorm_group_quant (residual add + Gemma
    RMSNorm + group-32 MXFP8): (E4M3, E8M0, residual)."""
    from aiter.ops.fused_qk_rmsnorm_group_quant import fused_qk_rmsnorm_group_quant

    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    qs = torch.empty(
        (x.shape[0], x.shape[1] // 32), dtype=torch.float8_e8m0fnu, device=x.device
    )
    ro = torch.empty_like(x)
    fused_qk_rmsnorm_group_quant(
        q, qs, x, w, eps, q_res_out=ro, q_residual=res, group_size=32, gemma_norm=True
    )
    return q, qs, ro


def _round(rank, comm_arena, flag, rows, scale, seed, failures):
    from atom.models.minimax_m3.mono.gfx1250 import ep_combine_tail as T

    arena = comm_arena
    n = rows[rank]
    g = torch.Generator(device="cuda").manual_seed(seed * 16 + rank)
    comb = torch.as_tensor(
        types.SimpleNamespace(
            __cuda_array_interface__={
                "data": (arena.local_ptr("comb_inp"), False),
                "shape": (arena.size("comb_inp") // 2,),
                "typestr": "<i2",
                "version": 3,
            }
        ),
        device="cuda",
    ).view(torch.bfloat16)
    slots = comb[: BOUND * TOPK * SLOT // 2].view(BOUND * TOPK, SLOT // 2)
    slots[: max(n, 1) * TOPK].copy_(
        (
            torch.randn(max(n, 1) * TOPK, SLOT // 2, generator=g, device="cuda") * 0.5
        ).bfloat16()
    )
    add = (torch.randn(n, H, generator=g, device="cuda") * 0.5).bfloat16()
    res = (torch.randn(n, H, generator=g, device="cuda") * 2.0).bfloat16()
    w = (torch.randn(H, generator=g, device="cuda") * 0.1).bfloat16()
    args = types.SimpleNamespace(
        arena=arena.handle,
        xdb_offset=arena.offset("cross_device_barrier"),
        phase_flag=flag,
        comb_inp=arena.local_ptr("comb_inp"),
        comb_inp_nbytes=arena.size("comb_inp"),
        slot_stride=SLOT,
        topk=TOPK,
        hidden=H,
        rank=rank,
        world_size=WORLD,
        max_tokens=BOUND,
        token_count=n,
        addend=add,
        scale=scale,
        before=None,
    )

    # both launches first, on every rank (each is a barrier round the peers wait in), then the reference
    out = torch.empty(n, H, dtype=torch.bfloat16, device="cuda")
    T._plain_launch(
        T._Call(args=args, out=out, n=n, hidden=H, bound=BOUND, scale=scale)
    )
    q = torch.full((n + 3, H), 0x7F, dtype=torch.uint8, device="cuda")
    qs = torch.full((n + 3, H // 32), 0x7F, dtype=torch.uint8, device="cuda")
    ro = torch.full((n + 3, H), -3.0, dtype=torch.bfloat16, device="cuda")
    T._norm_launch(
        T._Call(args=args, out=None, n=n, hidden=H, bound=BOUND, scale=scale),
        res,
        w,
        EPS,
        q,
        qs,
        ro,
    )
    torch.cuda.synchronize()

    tag = f"rank {rank} rows {n} scale {scale}"
    if not (
        (q[n:] == 0x7F).all() and (qs[n:] == 0x7F).all() and (ro[n:] == -3.0).all()
    ):
        failures.append(f"{tag}: rows past n written")
    if n:  # a rank with no rows only takes part in the barriers
        want = _emulate_tail(
            slots[: n * TOPK].view(n, TOPK, SLOT // 2)[..., :H], add, scale
        )
        if not torch.equal(out.view(torch.int16), want.view(torch.int16)):
            failures.append(f"{tag}: plain tail != emulation")
        rq, rqs, rres = tp1_gemma_rms_norm_mxfp8(out, res, w, EPS)
        if not torch.equal(ro[:n].view(torch.int16), rres.view(torch.int16)):
            failures.append(f"{tag}: residual not byte-exact")
        d_scale = (qs[:n].int() - rqs.view(torch.uint8).int()).abs()
        if d_scale.max().item() > 1 or (d_scale > 0).double().mean().item() >= 1e-3:
            failures.append(
                f"{tag}: E8M0 max diff {d_scale.max().item()}, frac {(d_scale > 0).double().mean():.2e}"
            )
        same = (q[:n] == rq.view(torch.uint8)).double().mean().item()
        if same <= 0.995:
            failures.append(f"{tag}: E4M3 same {same:.4f}")


def _worker(rank, port, result):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(WORLD),
        LOCAL_RANK=str(rank),
    )
    torch.cuda.set_device(rank)
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    failures = []
    try:
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import SymmetricArena
        from mori.cco import Communicator

        uid = [Communicator.get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        comm = Communicator.init(WORLD, rank, uid[0], per_rank_vmm=1024**3)
        comm.barrier()
        arena = SymmetricArena(
            comm,
            [("cross_device_barrier", WORLD * 8), ("comb_inp", BOUND * TOPK * SLOT)],
        )
        arena.zero()
        torch.cuda.synchronize()
        dist.barrier()
        flag = torch.ones(
            1, dtype=torch.int64, device="cuda"
        )  # MegaMoE's phase word starts at 1
        for i, (rows, scale) in enumerate(ROUNDS):
            _round(rank, arena, flag, rows, scale, i, failures)
            dist.barrier()
        if int(flag.item()) != 1 + 2 * len(ROUNDS):
            failures.append(
                f"rank {rank}: phase {int(flag.item())} after {2 * len(ROUNDS)} launches"
            )
        arena.close()
        comm.destroy()
    except Exception:  # noqa: BLE001
        failures.append(f"rank {rank}: " + traceback.format_exc())
    result[rank] = failures
    dist.destroy_process_group()


@pytest.mark.parametrize("early_push", ["0", "1"])
def test_fused_matches_plain_tail_and_norm_on_four_ranks(monkeypatch, early_push):
    import torch.multiprocessing as mp

    # the spawned ranks inherit it (ATOM_M3_EP_TAIL_EARLY_PUSH: the barrier's push first)
    monkeypatch.setenv("ATOM_M3_EP_TAIL_EARLY_PUSH", early_push)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    result = ctx.Manager().dict()
    mp.start_processes(
        _worker, args=(port, result), nprocs=WORLD, join=True, start_method="spawn"
    )
    failures = [
        f for r in range(WORLD) for f in result.get(r, [f"rank {r}: no result"])
    ]
    assert not failures, "\n".join(failures)
