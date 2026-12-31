# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the one-launch EP MoE combine tail (``kernels/ep_combine_tail.py``).

aiter's MegaMoE fused-scatter combine asks a registered launcher to run its barrier + reduce together with a
pending ``moe_output_epilogue``: the routed scale and the shared expert's output, which ATOM's MiniMax-M3 MoE
hands over as its glue epilogue. This module is that launcher.

It declines anything it was not written for. aiter then keeps its own sync + reduce, and the caller applies the
epilogue as separate ops. Declined cases:
- a non-bf16 or misshapen addend;
- a slot pitch that does not hold a bf16 row;
- more peers than a wave.
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger("atom")

#: Poll bound of the barrier spin (traps past it): ~seconds of a missing peer, never a normal skew.
_MAX_POLLS = 1 << 24
#: The launch serves decode / verify steps: at most this many tokens a rank. The kernel's buffer resources are
#: sized to it (32-bit offsets: 2048 x top-4 x a 16 KiB slot = 128 MiB), not to the arena's capacity, which a
#: prefill-sized arena can take past 2 GiB. Larger calls (prefill, the warm-up's dummy batch) decline, and aiter's
#: own sync + reduce runs them.
TAIL_MAX_TOKENS = 2048

_RUNS: dict = {}
_COUNTERS: dict = {}
_logged: set = set()


def _counter(device: torch.device) -> torch.Tensor:
    """The launch's arrival counter (one int32 a device; the last workgroup re-arms it to 0)."""
    c = _COUNTERS.get(device)
    if c is None:
        c = torch.zeros(1, dtype=torch.int32, device=device)
        _COUNTERS[device] = c
    return c


def _decline(reason: str) -> None:
    if reason not in _logged:
        _logged.add(reason)
        logger.info("EP combine tail declined (aiter's sync + reduce run): %s", reason)
    return None


def launch_ep_combine_tail(a) -> torch.Tensor | None:
    """Run barrier + reduce + ``* scale`` + ``+ addend`` as one launch; None declines (nothing launched)."""
    from .kernels.ep_combine_tail import BLOCK, MAX_BLOCKS, PACK, WAVE, make_ep_combine_tail

    add = a.addend
    n = int(a.token_count)
    hidden = int(a.hidden)
    if add is None or add.dtype != torch.bfloat16 or not add.is_contiguous():
        return _decline("addend is not a contiguous bf16 tensor")
    if tuple(add.shape) != (n, hidden):
        return _decline(f"addend shape {tuple(add.shape)} != ({n}, {hidden})")
    if int(a.world_size) > WAVE:
        return _decline(f"{a.world_size} peers > {WAVE}")
    if hidden * 2 % PACK or int(a.slot_stride) % PACK or int(a.slot_stride) < hidden * 2:
        return _decline(f"slot stride {a.slot_stride} / hidden {hidden}")
    if n > TAIL_MAX_TOKENS:
        return _decline(f"more than {TAIL_MAX_TOKENS} tokens a rank (prefill / warm-up batches)")
    # the bound the kernel's buffer resources are sized to: the decode bound, or the arena if smaller
    bound = min(TAIL_MAX_TOKENS, int(a.max_tokens))
    # pointer guards: the host's view of every region the launch touches
    if not 0 <= n <= bound:
        raise ValueError(f"EP combine tail: {n} tokens outside [0, {bound}]")
    if int(a.comb_inp_nbytes) < bound * int(a.topk) * int(a.slot_stride):
        raise ValueError("EP combine tail: comb_inp region smaller than bound * topk slots")
    flag = a.phase_flag
    if flag.dtype != torch.int64 or flag.numel() != 1 or flag.device != add.device:
        raise ValueError("EP combine tail: the phase word must be one int64 on the addend's device")
    if not int(a.arena) or not int(a.comb_inp):
        raise ValueError("EP combine tail: null arena / comb_inp")

    scale = float(a.scale)
    # aiter's tail contract scales before it rounds; this kernel rounds the top-k sum to
    # bf16 first. The two agree byte for byte only when the scale is a power of two.
    if math.frexp(scale)[0] != 0.5:
        return _decline(f"scale {scale} is not a power of two")
    key = (
        add.device.index,
        int(a.rank),
        int(a.world_size),
        int(a.topk),
        hidden,
        int(a.slot_stride),
        int(a.xdb_offset),
        bound,
        scale != 1.0,
    )
    run = _RUNS.get(key)
    if run is None:
        run = make_ep_combine_tail(
            rank=key[1],
            npes=key[2],
            topk=key[3],
            hidden=hidden,
            slot_stride=key[5],
            off_xdb=key[6],
            max_tokens=key[7],
            has_scale=key[8],
            max_polls=_MAX_POLLS,
        )
        _RUNS[key] = run

    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    out = torch.empty((n, hidden), dtype=torch.bfloat16, device=add.device)
    blocks = min(MAX_BLOCKS, max(1, -(-n * (hidden * 2 // PACK) // BLOCK)))
    stream = torch.cuda.current_stream()
    _run_compiled(
        run,
        int(a.arena),
        flag.data_ptr(),
        _counter(add.device).data_ptr(),
        int(a.comb_inp),
        out.data_ptr() if n else add.data_ptr(),
        add.data_ptr(),
        n,
        blocks,
        int(a.rank),
        scale,
        fx.Stream(stream),
    )
    return out


def register_ep_combine_tail() -> None:
    """Hand the launcher to aiter's MegaMoE combine (model-free hook)."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_fused import (
        register_combine_tail,
    )

    register_combine_tail(launch_ep_combine_tail)
