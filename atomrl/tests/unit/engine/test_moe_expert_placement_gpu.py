# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GPU: a placed MoE matches the contiguous one bit for bit."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = HERE / "_expert_placement_worker.py"


def _visible_gpus() -> int:
    try:
        import torch

        return torch.cuda.device_count()
    except (AssertionError, ImportError, RuntimeError):
        return 0


def _run(nproc: int, port: str) -> None:
    env = dict(os.environ)
    env["ATOMRL_ROOT"] = str(REPO_ROOT)
    env["HIP_VISIBLE_DEVICES"] = os.environ.get(
        "HIP_VISIBLE_DEVICES", ",".join(str(i) for i in range(nproc))
    )
    env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            f"--master_port={port}",
            str(WORKER),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=1800,
        env=env,
        cwd=str(REPO_ROOT),
    )
    assert "PLACEMENT_OK" in proc.stdout, (
        f"{WORKER.name} failed (rc={proc.returncode}) nproc={nproc}\n"
        f"--- stdout tail ---\n{proc.stdout[-3000:]}\n"
        f"--- stderr tail ---\n{proc.stderr[-3000:]}"
    )


@pytest.mark.gpu
@pytest.mark.skipif(_visible_gpus() < 1, reason="needs a GPU")
def test_resorted_row_id_map_sums_in_expert_order() -> None:
    import torch

    te_perm = pytest.importorskip(
        "transformer_engine.pytorch.permutation", exc_type=ImportError
    )
    from atomrl.engine.training import moe_expert_placement as mep

    e, k, t, h = 16, 4, 512, 64
    gen = torch.Generator(device="cuda").manual_seed(0)
    scores = torch.rand(t, e, device="cuda", generator=gen)
    routing_map = torch.zeros(t, e, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, scores.topk(k, dim=1).indices, True)
    inp = torch.randn(t, h, device="cuda", generator=gen).to(torch.bfloat16)
    w = torch.randn(t, h, device="cuda", generator=gen)
    # Experts scale by +2**12, -2**12, 2**-12, 3 * 2**-13: a small term added
    # between a cancelling pair is rounded away, after it survives, so a token's
    # sum depends on its order even once rounded to bf16.
    scale = torch.tensor(
        [4096.0, -4096.0, 2.0**-12, 3 * 2.0**-13] * (e // 4), device="cuda"
    )
    perm = torch.randperm(e, generator=torch.Generator().manual_seed(1)).cuda()
    mep._patch_make_row_id_map()

    def combine(rmap, expert_of_col, pending):
        x = inp.clone().requires_grad_(True)
        mep._PENDING[0] = pending
        out, row_id_map = te_perm.moe_permute(x, rmap, num_out_tokens=t * k)
        col = torch.repeat_interleave(torch.arange(e, device="cuda"), rmap.sum(0))
        y = out * scale[expert_of_col[col]][:, None].to(out.dtype)
        res = te_perm.moe_unpermute(y, row_id_map, restore_shape=x.shape)
        (grad,) = torch.autograd.grad((res.float() * w).sum(), x)
        return res, grad

    ref = combine(routing_map, torch.arange(e, device="cuda"), None)
    placed = routing_map[:, perm]
    unsorted = combine(placed, perm, None)
    resorted = combine(placed, perm, (perm, k))
    assert not torch.equal(ref[0], unsorted[0]) and not torch.equal(ref[1], unsorted[1])
    assert torch.equal(ref[0], resorted[0]) and torch.equal(ref[1], resorted[1])


@pytest.mark.multigpu
@pytest.mark.skipif(_visible_gpus() < 4, reason="needs 4 GPUs for MoE EP=4")
def test_placed_moe_matches_contiguous_ep4() -> None:
    _run(4, "29711")


@pytest.mark.multigpu
@pytest.mark.skipif(_visible_gpus() < 8, reason="needs 8 GPUs for MoE EP=8")
def test_placed_moe_matches_contiguous_ep8() -> None:
    _run(8, "29712")
