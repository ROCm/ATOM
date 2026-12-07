# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the SimWAM NAVSIM example's manual data parallel optimizer."""

import copy
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from examples.SimWAM_NAVSIM import manual_dp, options
from examples.SimWAM_NAVSIM.manual_dp import MasterAdamW

HP = {"lr": 1e-2, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
SHAPES = ((3, 5), (7,), (2, 2, 2))


def _params(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).bfloat16()) for s in SHAPES]


def _grads(seed):
    g = torch.Generator().manual_seed(1000 + seed)
    return [torch.randn(s, generator=g).bfloat16() for s in SHAPES]


def _set_grads(params, grads):
    for p, g in zip(params, grads):
        p.grad = g


def _equal(a, b):
    return all(torch.equal(x.detach(), y.detach()) for x, y in zip(a, b))


def _reference_step(params, grads):
    """fp32 master + torch AdamW on the flat buffer, rounded back to bf16."""
    master = torch.nn.Parameter(
        torch.cat([p.detach().reshape(-1).float() for p in params])
    )
    master.grad = torch.cat([g.reshape(-1).float() for g in grads])
    opt = torch.optim.AdamW([master], **HP)
    opt.step()
    out = master.detach().bfloat16().split([p.numel() for p in params])
    return [o.view_as(p) for o, p in zip(out, params)]


def test_step_matches_fp32_master_adamw():
    params = _params(0)
    grads = _grads(0)
    expected = _reference_step(params, grads)
    _set_grads(params, grads)
    opt = MasterAdamW(torch.optim.AdamW(params, **HP), clip=None)
    norm = opt.step()
    assert _equal(params, expected)
    flat = torch.cat([g.reshape(-1).float() for g in grads])
    torch.testing.assert_close(norm, torch.linalg.vector_norm(flat))


def test_missing_gradient_counts_as_zero():
    params = _params(1)
    grads = _grads(1)
    grads[1] = torch.zeros_like(grads[1])
    expected = _reference_step(params, grads)
    params[0].grad, params[2].grad = grads[0], grads[2]
    MasterAdamW(torch.optim.AdamW(params, **HP), clip=None).step()
    assert _equal(params, expected)


def test_clip_scales_the_update():
    params = _params(2)
    _set_grads(params, [g * 100 for g in _grads(2)])
    before = [p.detach().clone() for p in params]
    opt = MasterAdamW(torch.optim.AdamW(params, **HP), clip=1e-3)
    assert float(opt.step()) > 1e-3
    assert not _equal(params, before)


def test_lr_follows_the_shell_optimizer():
    params = _params(3)
    shell = torch.optim.AdamW(params, **HP)
    opt = MasterAdamW(shell, clip=None)
    shell.param_groups[0]["lr"] = 0.0
    _set_grads(params, _grads(3))
    before = [p.detach().clone() for p in params]
    opt.step()
    # weight decay is lr-scaled too, so lr 0 leaves the weights unchanged
    assert _equal(params, before)


def test_state_dict_round_trip():
    params = _params(4)
    opt = MasterAdamW(torch.optim.AdamW(params, **HP), clip=None)
    _set_grads(params, _grads(4))
    opt.step()
    # a checkpoint is serialized; the live state_dict shares the AdamW moments
    state = copy.deepcopy(opt.state_dict())
    saved = [p.detach().clone() for p in params]

    fresh = _params(5)
    other = MasterAdamW(torch.optim.AdamW(fresh, **HP), clip=None)
    assert not other.loaded
    other.load_state_dict(state)
    assert other.loaded
    assert _equal(fresh, saved)
    _set_grads(params, _grads(6))
    _set_grads(fresh, _grads(6))
    opt.step()
    other.step()
    assert _equal(params, fresh)


def test_one_param_group_only():
    params = _params(7)
    shell = torch.optim.AdamW([{"params": params[:1]}, {"params": params[1:]}], **HP)
    with pytest.raises(ValueError, match="one optimizer param group"):
        MasterAdamW(shell, clip=None)


def _worker(rank, world, port, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        params = _params(rank)
        opt = MasterAdamW(torch.optim.AdamW(params, **HP), clip=None)
        initial = [p.detach().clone() for p in params]
        _set_grads(params, _grads(rank))
        norm = opt.step()
        results[rank] = (
            initial,
            [p.detach().clone() for p in params],
            norm,
            opt.norm_slices,
        )
    finally:
        dist.destroy_process_group()


def test_two_ranks_broadcast_and_average():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    world = 2
    results = mp.Manager().dict()
    mp.spawn(_worker, args=(world, port, results), nprocs=world, join=True)

    start = _params(0)
    for rank in range(world):
        assert _equal(results[rank][0], start)
    mean = [
        (torch.stack([g.float() for g in gs]).sum(0) / world).bfloat16()
        for gs in zip(*(_grads(r) for r in range(world)))
    ]
    expected = _reference_step(start, mean)
    for rank in range(world):
        assert _equal(results[rank][1], expected)
    assert torch.equal(results[0][2], results[1][2])
    flat = torch.cat([m.reshape(-1).float() for m in mean])
    torch.testing.assert_close(results[0][2], torch.linalg.vector_norm(flat))
    covered = sorted(i for part in results[0][3] for a, b in part for i in range(a, b))
    assert covered == list(range(flat.numel()))


def test_gradients_written_into_the_flat_buffer(monkeypatch):
    # train_grad_flat: the training graphs write .grad as views of flat_grad
    monkeypatch.setattr(options, "_RESOLVED", {})
    monkeypatch.setenv("SIMWAM_GRPO_TRAIN_GRAD_FLAT", "1")
    params = _params(8)
    grads = _grads(8)
    expected = _reference_step(params, grads)
    opt = MasterAdamW(torch.optim.AdamW(params, **HP), clip=None)
    off = 0
    for p, g in zip(params, grads):
        view = opt.flat_grad[off : off + p.numel()].view_as(p)
        view.copy_(g)
        p.grad = view
        off += p.numel()
    assert opt._grads_are_flat([p.grad for p in params])
    opt.step()
    assert _equal(params, expected)


@pytest.mark.parametrize("checks", [0, 1, 2])
def test_deepspeed_check_must_be_found_once(checks):
    import ast

    lines = ["def __init__(self):", "    self.a = 1"]
    lines += [
        '    if os.environ.get("ACCELERATE_USE_DEEPSPEED"):',
        "        raise X",
    ] * checks
    lines += ["    self.b = 2"]
    fn = ast.parse("\n".join(lines)).body[0]
    if checks != 1:
        with pytest.raises(RuntimeError, match=f"found {checks}"):
            manual_dp._drop_deepspeed_check(fn)
        return
    manual_dp._drop_deepspeed_check(fn)
    assert [ast.unparse(n) for n in fn.body] == ["self.a = 1", "self.b = 2"]
