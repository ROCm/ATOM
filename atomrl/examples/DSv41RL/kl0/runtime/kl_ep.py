# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Frozen layer-0 EP8 dispatch. Preserve slot order through two all-to-all exchanges."""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
import torch.distributed as dist
from frozen.slots import fused_moe_deterministic as per_slot, moe_kernels


def exchange(x, send, recv, group):
    y = x.new_empty((sum(recv), *x.shape[1:]))
    assert len(x) == sum(send)
    dist.all_to_all_single(
        y, x.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=group
    )
    return y


def return_slots(model, data, group=None):
    x, v, i = data
    if x.requires_grad or v.requires_grad:
        raise ValueError("EP8 implementation is restricted to a frozen prefix")
    rank = dist.get_rank(group)
    assert dist.get_world_size(group) == 8
    m, mask = model
    assert (
        m.w13_weight.shape[0] == 48
        and (
            mask.nonzero().flatten()
            == torch.arange(rank * 48, rank * 48 + 48, device=x.device)
        ).all()
    )
    assert (
        x.ndim == 2
        and len(x) > 0
        and len(x) == len(i)
        and i.shape == v.shape
        and i.shape[1] == 6
    )
    assert (
        i.min() >= 0 and i.max() < 384 and (i.sort(-1).values.diff(dim=-1) != 0).all()
    )
    dest = i // 48
    hit = torch.zeros(8, len(i), device=x.device, dtype=torch.bool)
    hit.scatter_(0, dest.t().long(), True)
    owners, rows = hit.nonzero(as_tuple=True)
    send_n = hit.sum(1)
    recv_n = torch.empty_like(send_n)
    dist.all_to_all_single(recv_n, send_n, group=group)
    sn, rn = send_n.tolist(), recv_n.tolist()
    a = exchange(x[rows], sn, rn, group)
    b = exchange(v[rows], sn, rn, group)
    c = exchange(i[rows], sn, rn, group)
    active = c // 48 == rank
    # Source already knows both the owner and the original token/slot of each row.
    take = dest[rows] == owners[:, None]
    tr, ti = take.nonzero(as_tuple=True)
    recv = torch.bincount(owners[tr], minlength=8)
    send = torch.empty_like(recv)
    dist.all_to_all_single(send, recv, group=group)
    assert send.sum() == active.sum() and recv.sum() == i.numel()
    if len(a):
        partial = per_slot(
            m,
            a,
            b,
            c,
            expert_mask=mask,
            num_local_tokens=None,
            swiglu_limit=10.0,
            interleaved=True,
        )
        valid = partial[active]
    else:
        valid = x.new_empty((0, x.size(-1)))
    returned = exchange(valid, send.tolist(), recv.tolist(), group)
    z = x.new_full((*i.shape, x.shape[-1]), float("nan"))
    z[rows[tr], ti] = returned
    assert torch.isfinite(z).all()
    return z, {
        "sent": len(rows),
        "received": len(a),
        "sent_slots": len(valid),
        "returned_slots": len(returned),
        "dispatch_bytes": len(rows)
        * (x.shape[-1] * x.element_size() + 6 * (v.element_size() + i.element_size())),
        "return_bytes": returned.numel() * returned.element_size(),
    }


def group_slots(z, i):
    n, topk, d = z.shape
    grouped = []
    for shard in range(4):
        mask = (torch.arange(385, device=z.device) // 96 == shard).int()
        out = z.new_empty(n, d)
        moe_kernels()._run_moe_reduction(z.view(-1), out, n, topk, d, mask, i.int())
        grouped.append(out)
    return grouped
