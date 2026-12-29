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

With the next decoder layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM, TP1 under DP attention): inside the MoE's
``defer_to_next_norm()`` scope a call is recorded instead of launched and its (unwritten) output returned; the next
layer's input norm then runs it as one launch with the residual add, the Gemma RMSNorm and the MXFP8 quant
(``ep_tail_input_norm``), with ATOM_MINIMAX_M3_FLY_NORM byte for byte what the two launches write. A pending call must
be taken by that norm before any other MoE layer runs (checked), and anything else that finds one runs it plainly first
(``materialize``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging

import torch

from atom.model_ops import ext_kernels

from . import gemma_norm

logger = logging.getLogger("atom")

#: Poll bound of the barrier spin (traps past it): ~seconds of a missing peer, never a normal skew.
_MAX_POLLS = 1 << 24
#: The launch serves decode / verify steps: at most this many tokens a rank, unless ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS
#: says otherwise (``tail_max_tokens``). The kernel's buffer resources are sized to it (32-bit offsets: 2048 x top-4
#: x a 16 KiB slot = 128 MiB; 16384 tokens: 1 GiB), not to the arena's capacity, which a prefill-sized arena can take
#: past 2 GiB. Larger calls (prefill, the warm-up's dummy batch) decline, and aiter's own sync + reduce runs them.
TAIL_MAX_TOKENS = 2048
#: The fewest rows a call defers its tail into the next layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM). The fused
#: launch takes one workgroup a row, so few rows leave the GPU mostly idle where the plain tail (three workgroups a
#: row) plus the separate norm keep it busy: on MI455X D-single (DP4 / EP4, DSpark verify 8 rows a request) the
#: fused launch was 1.8% slower a step at 32 rows a rank and 1.1-1.2% faster at 96-128 (fork B's S3 ABBA,
#: 2026-12-03). Below this the tail runs plainly.
TAIL_NORM_MIN_ROWS = 64

_RUNS: dict = {}
_COUNTERS: dict = {}
_logged: set = set()


def tail_max_tokens() -> int:
    """The most tokens a rank a call may have: ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS, or TAIL_MAX_TOKENS."""
    from atom.utils import envs

    return envs.ATOM_MINIMAX_M3_EP_TAIL_MAX_ROWS or TAIL_MAX_TOKENS


def _workgroups(rows: int, most: int) -> int:
    """Workgroups of a launch that takes ``rows`` of its units: ``most``, twice that on a prefill-sized step."""
    return min(most if rows <= 8 * most else 2 * most, max(1, rows))


def _early_push() -> bool:
    """ATOM_M3_EP_TAIL_EARLY_PUSH: the barrier pushes before its arrival (kernels/ep_combine_tail.py)."""
    from atom.utils import envs

    return bool(envs.ATOM_M3_EP_TAIL_EARLY_PUSH)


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


def launch_ep_combine_tail(a) -> torch.Tensor | None:
    """Run barrier + reduce + ``* scale`` + ``+ addend`` as one launch; None declines (nothing launched). Inside
    ``defer_to_next_norm()`` the call is recorded and its unwritten output returned."""
    from .kernels.ep_combine_tail import PACK, WAVE

    add = a.addend
    n = int(a.token_count)
    hidden = int(a.hidden)
    if add is None or add.dtype != torch.bfloat16 or not add.is_contiguous():
        return _decline("addend is not a contiguous bf16 tensor")
    if tuple(add.shape) != (n, hidden):
        return _decline(f"addend shape {tuple(add.shape)} != ({n}, {hidden})")
    if int(a.world_size) > WAVE:
        return _decline(f"{a.world_size} peers > {WAVE}")
    if (
        hidden * 2 % PACK
        or int(a.slot_stride) % PACK
        or int(a.slot_stride) < hidden * 2
    ):
        return _decline(f"slot stride {a.slot_stride} / hidden {hidden}")
    most = tail_max_tokens()
    if n > most:
        return _decline(f"more than {most} tokens a rank (prefill / warm-up batches)")
    # the bound the kernel's buffer resources are sized to: the largest call, or the arena if smaller
    bound = min(most, int(a.max_tokens))
    if bound * int(a.topk) * int(a.slot_stride) >= 1 << 31:
        return _decline(f"{bound} tokens a rank take the slots past 2 GiB")
    # pointer guards: the host's view of every region the launch touches
    if not 0 <= n <= bound:
        raise ValueError(f"EP combine tail: {n} tokens outside [0, {bound}]")
    if int(a.comb_inp_nbytes) < bound * int(a.topk) * int(a.slot_stride):
        raise ValueError(
            "EP combine tail: comb_inp region smaller than bound * topk slots"
        )
    flag = a.phase_flag
    if flag.dtype != torch.int64 or flag.numel() != 1 or flag.device != add.device:
        raise ValueError(
            "EP combine tail: the phase word must be one int64 on the addend's device"
        )
    if not int(a.arena) or not int(a.comb_inp):
        raise ValueError("EP combine tail: null arena / comb_inp")

    out = torch.empty((n, hidden), dtype=torch.bfloat16, device=add.device)
    call = _Call(args=a, out=out, n=n, hidden=hidden, bound=bound, scale=float(a.scale))
    if _DEFER["on"]:
        _PENDING[out.data_ptr()] = call
        return out
    _plain_launch(call)
    return out


@dataclasses.dataclass
class _Call:
    """One validated combine-tail call: aiter's arguments (their tensors kept alive) and its output."""

    args: object
    out: torch.Tensor
    n: int
    hidden: int
    bound: int
    scale: float

    def key(self, *extra) -> tuple:
        a = self.args
        return (
            _early_push(),
            a.addend.device.index,
            int(a.rank),
            int(a.world_size),
            int(a.topk),
            self.hidden,
            int(a.slot_stride),
            int(a.xdb_offset),
            self.bound,
            self.scale != 1.0,
        ) + extra

    def build_kwargs(self) -> dict:
        a = self.args
        return {
            "rank": int(a.rank),
            "npes": int(a.world_size),
            "topk": int(a.topk),
            "hidden": self.hidden,
            "slot_stride": int(a.slot_stride),
            "off_xdb": int(a.xdb_offset),
            "max_tokens": self.bound,
            "has_scale": self.scale != 1.0,
            "max_polls": _MAX_POLLS,
            "early_push": _early_push(),
        }


def _plain_launch(call: _Call) -> None:
    """The four-step tail into ``call.out`` (barrier, top-k reduce, ``* scale``, ``+ addend``)."""
    from .kernels.ep_combine_tail import BLOCK, MAX_BLOCKS, PACK, make_ep_combine_tail

    key = call.key()
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make_ep_combine_tail(**call.build_kwargs())

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    a, n, add = call.args, call.n, call.args.addend
    blocks = min(MAX_BLOCKS, max(1, -(-n * (call.hidden * 2 // PACK) // BLOCK)))
    if a.before is not None:
        a.before()
    stream = torch.cuda.current_stream()
    _run_compiled(
        run,
        int(a.arena),
        a.phase_flag.data_ptr(),
        _counter(add.device).data_ptr(),
        int(a.comb_inp),
        call.out.data_ptr() if n else add.data_ptr(),
        add.data_ptr(),
        n,
        blocks,
        int(a.rank),
        call.scale,
        fx.Stream(stream),
    )


# ---- the combine tail with the next layer's input norm (ATOM_MINIMAX_M3_EP_TAIL_NORM) ----

_DEFER = {"on": False}
#: out.data_ptr() -> the call recorded for it; empty whenever a MoE layer starts
_PENDING: dict[int, _Call] = {}


@contextlib.contextmanager
def defer_to_next_norm():
    """Record this scope's combine-tail calls for the next layer's input norm instead of launching them. The
    caller guarantees that norm is the output's first reader (no hook, not the last layer).
    """
    if _PENDING:
        raise RuntimeError(
            f"EP combine tail: {len(_PENDING)} deferred call(s) of an earlier MoE layer were never taken by "
            "an input norm"
        )
    prev = _DEFER["on"]
    _DEFER["on"] = True
    try:
        yield
    finally:
        _DEFER["on"] = prev


def materialize(t: torch.Tensor) -> None:
    """If ``t`` is a deferred combine output, write it now (the plain launch), for a reader other than the norm."""
    call = _PENDING.pop(t.data_ptr(), None)
    if call is not None:
        _plain_launch(call)


def ep_tail_input_norm(
    hidden: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """The next layer's input norm on a deferred combine output ``hidden``: one launch of the combine tail with
    ``residual_out = hidden + residual``, its Gemma RMSNorm (``weight``, ``eps``) and group-32 MXFP8. Returns
    (E4M3 [n, H], E8M0 [n, H / 32], residual_out bf16 [n, H]), or None when ``hidden`` is not deferred (the
    caller's norm runs; a deferred one it cannot serve has then been written plainly).
    """
    call = _PENDING.get(hidden.data_ptr())
    if call is None:
        if _PENDING:
            # the deferred output reached this norm through a copy: that copy read unwritten rows
            raise RuntimeError(
                "EP combine tail: a deferred combine output is pending but the input norm got another "
                "tensor (a copy of the MoE output was made before the norm)"
            )
        return None
    n, h = call.n, call.hidden
    if (
        tuple(hidden.shape) != (n, h)
        or residual.dtype != torch.bfloat16
        or tuple(residual.shape) != (n, h)
        or not residual.is_contiguous()
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (h,)
        or not weight.is_contiguous()
    ):
        _decline(
            "norm operands (residual / weight) of another shape or dtype: the plain tail runs"
        )
        materialize(hidden)
        return None
    del _PENDING[hidden.data_ptr()]
    dev = hidden.device
    q = torch.empty((n, h), dtype=torch.float8_e4m3fn, device=dev)
    qs = torch.empty((n, h // 32), dtype=torch.float8_e8m0fnu, device=dev)
    res_out = torch.empty((n, h), dtype=torch.bfloat16, device=dev)
    exact = gemma_norm.served(weight)
    _norm_launch(call, residual, weight, float(eps), q, qs, res_out, exact=exact)
    return q, qs, res_out


def _norm_launch(
    call: _Call,
    residual,
    weight,
    eps,
    q,
    qs,
    res_out,
    *,
    barrier: bool = True,
    exact: bool = False,
) -> None:
    """``exact``: with the bytes of the plain tail and the model's own input norm (``kernels/ep_tail_norm.py``)."""
    # a workgroup a row; one at 0 rows (the barrier still runs)
    if exact:
        from .kernels.ep_tail_norm import MAX_BLOCKS
        from .kernels.ep_tail_norm import make_ep_tail_norm as make

        blocks = min(MAX_BLOCKS, max(1, call.n))
    else:
        from .kernels.ep_combine_tail import MAX_BLOCKS
        from .kernels.ep_combine_tail import make_ep_combine_tail_norm as make

        blocks = _workgroups(call.n, MAX_BLOCKS)

    key = call.key("norm", barrier, exact)
    run = _RUNS.get(key)
    if run is None:
        run = _RUNS[key] = make(**call.build_kwargs(), barrier=barrier)

    import flydsl.expr as fx

    _run_compiled = ext_kernels.aiter("ops.flydsl.kernels.tensor_shim")._run_compiled

    a, n = call.args, call.n
    if a.before is not None:
        a.before()
    _run_compiled(
        run,
        int(a.arena),
        a.phase_flag.data_ptr() if barrier else 0,
        _counter(a.addend.device).data_ptr() if barrier else 0,
        int(a.comb_inp),
        a.addend.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        res_out.data_ptr(),
        q.data_ptr(),
        qs.data_ptr(),
        n,
        blocks,
        int(a.rank),
        call.scale,
        eps,
        fx.Stream(torch.cuda.current_stream()),
    )


def register_ep_combine_tail() -> None:
    """Hand the launcher to aiter's MegaMoE combine (model-free hook)."""
    register_combine_tail = ext_kernels.aiter(
        "ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_fused"
    ).register_combine_tail

    register_combine_tail(launch_ep_combine_tail)
