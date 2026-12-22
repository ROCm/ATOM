# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Experimental EP8 forward: return one value per selected slot, not rounded EP8 partial sums."""

# import order kept as in the measured runs (I001)
from types import SimpleNamespace  # noqa: I001
import torch
import torch.distributed as dist
from frozen.slots import fused_moe_deterministic as plain
from frozen.active_slots import fused_moe_with_adapters as active
from kl_fixed_bf import fixed
from kl_ep import exchange, group_slots

# import kept as in the measured runs (F401)
from atom.model_ops.blockscale import quantize_fp8  # noqa: F401

from intwire import encode, decode


class AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send, recv, group):
        ctx.options = recv, send, group
        # All ranks in this exchange use the same packet kind, including ranks with zero rows.
        ctx.response = x.size(1) == 5152
        if x.size(1) == 5120:
            assert x.dtype == torch.bfloat16
            return exchange(x, send, recv, group)
        return decode(exchange(encode(x), send, recv, group))

    @staticmethod
    def backward(ctx, dy):
        if ctx.response:
            # Merge.backward widened the BF16 slot derivative directly. The side gradient is FP32.
            return decode(exchange(encode(dy), *ctx.options)), None, None, None
        # Owner-side sums are truly FP32, keep all bits.
        return exchange(dy, *ctx.options), None, None, None


class Slot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, model, mask, rank, experts, a, b, c):
        x = raw[:, :5120].bfloat16().contiguous()
        v = raw[:, 5120:5126].contiguous()
        i = raw[:, 5126:].int().contiguous()
        take = i // 48 == rank
        if not len(x):
            ctx.empty = True
            ctx.save_for_backward(raw, a, b, c)
            return raw.new_empty((0, 5152))
        ctx.empty = False
        ctx.experts, ctx.rank = experts, rank
        model.lora_gate_up_A = SimpleNamespace(weight=a)
        model.lora_gate_up_B = SimpleNamespace(
            weight=b.reshape(48, 2, 144, 16, 32)
            .transpose(1, 2)
            .contiguous()
            .view(48, 4608, 32)
        )
        model.lora_down_A = SimpleNamespace(weight=c)
        model.lora_scale = 1.0
        # Each worker evaluates every owned (row, slot), in the original order.
        # Each received row was sent once for the union of its local hits.
        tr, sl = torch.where(take)
        slot, u, h, t = active(
            model,
            x[tr],
            v[tr, sl, None],
            i[tr, sl, None],
            expert_mask=mask,
            num_local_tokens=None,
            swiglu_limit=10.0,
            interleaved=True,
        )
        counts = take.sum(1)
        first = counts.cumsum(0) - counts
        ctx.save_for_backward(x, v, i, a, b, c, h[:, 0], t[first])
        assert slot.dtype == torch.bfloat16 and u.dtype == torch.float32
        return torch.cat((slot[:, 0].float(), u[:, 0]), -1)

    import slot_vjp

    backward = staticmethod(slot_vjp.backward)


class Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slots, i, d):
        active = d is not None
        y = slots[..., :5120].bfloat16().contiguous()
        result = group_slots(y, i)
        if active:
            u = slots[..., 5120:]
            routes = []
            for j, r in enumerate(result):
                t = (u * (i // 96 == j).unsqueeze(-1)).sum(1).bfloat16()
                r.add_(fixed(t, d, torch.bfloat16))
                routes.append(t)
            ctx.save_for_backward(i, d, torch.stack(routes))
        return torch.stack(result)

    @staticmethod
    def backward(ctx, g):
        assert g.dtype == torch.bfloat16
        i, d, routes = ctx.saved_tensors
        ids = i // 96
        token = torch.arange(len(i), device=i.device)[:, None]
        dd = g.reshape(-1, 5120).float().T @ routes.reshape(-1, 32).float()
        du = g.float() @ d.float()
        return torch.cat((g[ids, token].float(), du[ids, token]), -1), None, dd.to(d)


def route8(m, slot, x, v, i, group):
    rank = m.ep_rank
    assert dist.get_world_size(group) == 8 and dist.get_rank(group) == rank
    assert not m.hosted and m.n_local == 48
    model, mask = slot
    targets = i // 48
    # Exchange unique-row and slot counts together, in rank-major order.
    counts = torch.zeros(8, len(x), device=x.device, dtype=torch.int32)
    counts.scatter_add_(
        0, targets.T.long(), torch.ones_like(targets.T, dtype=torch.int32)
    )
    hits = counts > 0
    nsent = torch.stack((hits.sum(1), counts.sum(1)), 1)
    nreceived = torch.empty_like(nsent)
    dist.all_to_all_single(nreceived, nsent, group=group)
    rows = hits.nonzero(as_tuple=True)[1]
    # Stable order is (destination, token, slot), including two hits on one worker.
    route = targets.flatten().argsort(stable=True)
    assert x.dtype == torch.bfloat16 and v.dtype == torch.float32
    from direct_send import Direct

    send, nr = nsent.T.tolist()
    recv, ns = nreceived.T.tolist()
    raw = Direct.apply(x, v, i, rows, send, recv, group)
    ex = m.layer.experts
    adapter = getattr(ex, "lora", None)
    if adapter is not None:
        assert adapter.scale == 1.0
        parts = [
            Slot.apply(
                part,
                model,
                mask,
                rank,
                ex,
                adapter.fc1_lora_a,
                adapter.fc1_lora_b,
                adapter.fc2_lora_a,
            )
            for part in raw.split(24576)
        ]
        response = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
        d = adapter.fc2_lora_b
    else:
        if raw.requires_grad:
            raise RuntimeError("Frozen experts encountered in a differentiable block")

        def frozen_piece(part):
            a = part[:, :5120].bfloat16().contiguous()
            b = part[:, 5120:5126].contiguous()
            ids = part[:, 5126:].int().contiguous()
            if not len(a):
                return a
            tr, sl = torch.where(ids // 48 == rank)
            return plain(
                model,
                a[tr],
                b[tr, sl, None],
                ids[tr, sl, None],
                expert_mask=mask,
                num_local_tokens=None,
                swiglu_limit=10.0,
                interleaved=True,
            )[:, 0]

        parts = [frozen_piece(part) for part in raw.split(24576)]
        response = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
        d = None
    from slot_return import Return

    return Return.apply(response, ns, nr, group, route, i, d)


# KL_C1_DEFER=1: flush kl_dual's deferred side kernel (C1) right before the FFN's expert exchange,
# so the recompute's side GEMM overlaps the exchange. Rebinds the module's route8 before
# stage_packed imports it; the exchange itself is unchanged.
if __import__("os").environ.get("KL_C1_DEFER") == "1":
    _route8_exchange = route8

    def route8(*a, **k):
        flush = getattr(__import__("sys").modules.get("kl_dual"), "c1_flush", None)
        if flush is not None:
            flush()
        return _route8_exchange(*a, **k)

    route8.c37_wrapped = _route8_exchange
