# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Scatter EP8 replies into canonical six-slot order while unpacking the original bit patterns."""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
import triton
import triton.language as tl
from intwire import encode, decode


@triton.jit
def _route(P, ORDER, Y, U, BAD, AUX: tl.constexpr):
    j = tl.program_id(0)
    k = tl.program_id(1)
    dst = tl.load(ORDER + j).to(tl.int64)
    offset = j.to(tl.int64) * (2560 + AUX)
    if k < 5:
        col = k * 512 + tl.arange(0, 512)
        bits = tl.load(P + offset + col)
        tl.store(Y + dst * 2560 + col, bits)
        # Both BF16 exponents must be finite. Check BEFORE returning the canonical row.
        invalid = (bits & 0x7F80) == 0x7F80
        invalid = invalid | ((bits & 0x7F800000) == 0x7F800000)
        tl.store(BAD + dst * (5 + AUX // 32) + k, tl.max(invalid.to(tl.int32), 0))
    else:
        if AUX == 32:
            s = tl.arange(0, 32)
            sidebits = tl.load(P + offset + 2560 + s)
            tl.store(U + dst * 32 + s, sidebits)
            side_invalid = (sidebits & 0x7F800000) == 0x7F800000
            tl.store(BAD + dst * 6 + 5, tl.max(side_invalid.to(tl.int32), 0))


def restore(packet, route):
    assert packet.is_contiguous() and packet.dtype == torch.int32 and packet.ndim == 2
    m, w = packet.shape
    assert w in (2560, 2592) and m == route.numel() and m > 0 and m % 6 == 0
    assert route.is_contiguous() and route.ndim == 1 and route.dtype == torch.long
    aux = w - 2560
    y = packet.new_empty((m // 6, 6, 2560))
    u = packet.new_empty((m // 6, 6, aux))
    # Route is a stable argsort permutation. Any missing destination leaves a set flag.
    tiles = 5 + aux // 32
    bad = packet.new_ones((m, tiles), dtype=torch.uint8)
    _route[(m, tiles)](packet, route, y, u if aux else y, bad, aux)
    if bad.any():
        raise RuntimeError("A selected route is missing or non-finite")
    return y.view(torch.bfloat16), u.view(torch.float32)


from slot_wire3 import gather_grad


class Return(torch.autograd.Function):
    @staticmethod
    def forward(ctx, response, send, recv, group, route, i, d):
        from kl_ep import exchange, group_slots
        from kl_fixed_bf import fixed

        active = d is not None
        assert response.shape[-1] == (5152 if active else 5120)
        assert response.dtype == (torch.float32 if active else torch.bfloat16)
        pkt = encode(response) if active else response
        ret = exchange(pkt, send, recv, group)
        assert len(ret) == i.numel()
        y, u = restore(ret.view(torch.int32), route)
        result = group_slots(y, i)
        if active:
            routes = []
            for j, r in enumerate(result):
                t = (u * (i // 96 == j).unsqueeze(-1)).sum(1).bfloat16()
                r.add_(fixed(t, d, torch.bfloat16))
                routes.append(t)
            ctx.options = recv, send, group
            ctx.save_for_backward(i, d, torch.stack(routes), route)
        return torch.stack(result)

    @staticmethod
    def backward(ctx, g):
        from kl_ep import exchange

        i, d, routes, route = ctx.saved_tensors
        assert g.dtype == torch.bfloat16
        dd = g.reshape(-1, 5120).float().T @ routes.reshape(-1, 32).float()
        du = g.float() @ d.float()
        msg = gather_grad(g, du, i, route)
        return (
            decode(exchange(msg, *ctx.options)),
            None,
            None,
            None,
            None,
            None,
            dd.to(d),
        )
