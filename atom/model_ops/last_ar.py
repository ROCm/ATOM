# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The forward's last all-reduce + final norm writing its results where they are read (``ATOM_M3_LAST_AR``, gfx1250,
TP4): the normed rows into the runner's ``outputs`` and the residual rows into the last DSpark tap's buffer, instead
of into tensors two copy launches then move. The launch is aiter's k5 one-shot (``kernels/last_ar_gfx1250.hip``: its
kernel body and protocol, so a rank may take it while a peer runs aiter's). `destination` arms it for one forward;
a call it does not take runs aiter's launch and the copies as before."""

import contextlib
import ctypes
import logging
import os

import torch

from atom.model_ops import ext_kernels

logger = logging.getLogger("atom")
_SRC = os.path.join(os.path.dirname(__file__), "kernels", "last_ar_gfx1250.hip")
HIDDEN = 6144
P, I, L, F, D = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_long,
    ctypes.c_float,
    ctypes.c_double,
)
# launches with both results in place / with the residual left to a copy / final norms that ran aiter's launch
STATS = {"direct": 0, "direct_no_tap": 0, "aiter": 0}
_lib = None
_LOGGED: set = set()
_dest = None  # [outputs rows, final norm weight address, tap (buffer, rows) or None] of the forward running now
_hooked = None


class _Tail(ctypes.Structure):
    _fields_ = [("g", P), ("rows", P), ("w", P), ("add", P), ("scale", F), ("flags", I)]


class _Args(ctypes.Structure):
    _fields_ = [
        ("x", P), ("res", P), ("w", P), ("res_out", P), ("out", P), ("scale", P), ("inbox", P * 4),
        ("send_ctr", P), ("recv_ctr", P), ("err", P), ("slot", L), ("eps", D), ("hidden", I), ("rows", I),
        ("rank", I), ("maxit", I), ("gemma", I), ("tail", _Tail), ("res_stride", L),
    ]  # fmt: skip


def _log_once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def load():
    global _lib
    if _lib is None:
        from atom.model_ops import lm_head_stream as lhs

        lib = lhs._build(_SRC, "last_ar", "lar", "last_ar_launch")
        lib.last_ar_launch.restype = I
        lib.last_ar_launch.argtypes = [ctypes.POINTER(_Args), P]
        assert lib.last_ar_args_bytes() == ctypes.sizeof(_Args), "last_ar: Args layout"
        _lib = lib
    return _lib


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0


def make_args(
    k5, maxit, out, res_out, res_inp, w, eps, gemma, x=None, tail=None
) -> _Args:
    """The launch's arguments: ``x`` the summands, or ``tail`` (grouped rows, routes, weights, addend, scale)."""
    rows = res_inp.shape[0]
    a = _Args(
        x=None if x is None else x.data_ptr(), res=res_inp.data_ptr(), w=w.data_ptr(), res_out=res_out.data_ptr(),
        out=out.data_ptr(), inbox=(P * 4)(*k5.inbox), send_ctr=k5.ctr, recv_ctr=k5.ctr + 4 * 8 * k5.max_rows,
        err=k5.ctr + 2 * 4 * 8 * k5.max_rows, slot=k5.slot, eps=eps, hidden=HIDDEN, rows=rows, rank=k5.rank,
        maxit=maxit, gemma=int(gemma), res_stride=res_out.stride(0) // 8,
    )  # fmt: skip
    if tail is not None:
        g, routes, rw, add, scale = tail
        # aiter's kTailAdd | kTailScale
        flags = (
            0 if add is None else 1 | (2 if ctypes.c_float(scale).value != 1.0 else 0)
        )
        a.tail = _Tail(g.data_ptr(), routes.data_ptr(), rw.data_ptr(), None if add is None else add.data_ptr(), scale,
                       flags)  # fmt: skip
    return a


def launch(args: _Args, device) -> None:
    rc = load().last_ar_launch(
        ctypes.byref(args), P(torch.cuda.current_stream(device).cuda_stream)
    )
    if rc != 0:
        raise RuntimeError(f"last all-reduce launch failed ({rc})")


def _tap_view(tap):
    """The tap's rows as a tensor the launch can write, or None (the copy writes them)."""
    if tap is None:
        return None
    buf, rows = tap
    if not (
        isinstance(rows, slice)
        and rows.step in (None, 1)
        and buf.dtype == torch.bfloat16
        and buf.dim() == 2
    ):
        return None
    v = buf[rows]
    return v if v.stride(1) == 1 and v.stride(0) % 8 == 0 and _aligned(v) else None


def _direct(
    orig, res_inp, w, eps, gemma_norm, lamport_order, fp8_out, x=None, tail=None
):
    """One k5 call: into the armed destination when it is the final norm's, else None."""
    from atom.models.minimax_m3 import launch_a

    if _dest is None or _dest[1] != w.data_ptr() or lamport_order or fp8_out:
        return None
    dst = _dest[0]
    k5 = launch_a._k5()
    if (
        k5 is None
        or dst.shape != res_inp.shape
        or not all(
            t.is_contiguous() and _aligned(t) and t.dtype == torch.bfloat16
            for t in (dst, res_inp, w, *(() if x is None else (x,)))
        )
    ):
        return None
    operands = None
    if tail is not None:
        fused_tail = ext_kernels.aiter("ops.flydsl.moe_deferred_tail").fused_tail

        operands = tail.k5_operands()
        if operands is None:
            return None
        if (
            tail.gemm2 is not None
        ):  # aiter's order: GEMM2 inside the all-reduce's launch if one takes it
            got = fused_tail(
                orig.__self__,
                tail,
                operands,
                res_inp,
                w,
                eps,
                gemma_norm,
                lamport_order,
                fp8_out,
            )
            if got is not None:
                return got
            tail.run_gemm2()
        tail.run_before()
        operands = (*operands, tail.scale)
    res_out = _tap_view(_dest[2])
    tapped = res_out is not None
    STATS["direct" if tapped else "direct_no_tap"] += 1
    if tapped:
        _dest[2] = None  # written by the launch
        _tap_written = ext_kernels.aiter(
            "dist.device_communicators.communicator_cuda"
        )._tap_written

        _tap_written()
    else:
        res_out = torch.empty_like(res_inp)
    launch(
        make_args(
            k5,
            launch_a.k5_maxit(),
            dst,
            res_out,
            res_inp,
            w,
            eps,
            gemma_norm,
            x,
            operands,
        ),
        res_inp.device,
    )
    _log_once("on", "MiniMax-M3: the last all-reduce writes the runner's outputs%s in place (%d rows)",
              " and the DSpark tap" if tapped else "", res_inp.shape[0])  # fmt: skip
    return dst, res_out


def _install() -> bool:
    """Wrap the TP group's k5 launches (they are asked only once aiter routed a call to k5) and its all-reduce + norm
    entry (which owns the residual tap's copy)."""
    global _hooked
    if _hooked is not None:
        return _hooked
    get_tp_group = ext_kernels.aiter("dist.parallel_state").get_tp_group

    comm = getattr(get_tp_group(), "device_communicator", None)
    ca = getattr(comm, "ca_comm", None)
    _hooked = bool(
        ca is not None
        and getattr(ca, "_k5_ctx", 0)
        and hasattr(comm, "fused_allreduce_rmsnorm")
    )
    if not _hooked:
        _log_once(
            "off", "MiniMax-M3: no k5 all-reduce; the last all-reduce keeps its copies"
        )
        return False
    take_residual_tap = ext_kernels.aiter(
        "ops.flydsl.moe_deferred_tail"
    ).take_residual_tap

    plain, tailed, entry = (
        ca.k5_fused_ar_rms,
        ca.k5_fused_ar_rms_tail,
        comm.fused_allreduce_rmsnorm,
    )

    def k5_fused_ar_rms(
        inp, res_inp, w, eps, gemma_norm=False, lamport_order=False, fp8_out=False
    ):
        got = _direct(plain, res_inp, w, eps, gemma_norm, lamport_order, fp8_out, x=inp)
        return (
            got
            if got is not None
            else plain(inp, res_inp, w, eps, gemma_norm, lamport_order, fp8_out)
        )

    def k5_fused_ar_rms_tail(
        tail, res_inp, w, eps, gemma_norm=False, lamport_order=False, fp8_out=False
    ):
        got = _direct(
            tailed, res_inp, w, eps, gemma_norm, lamport_order, fp8_out, tail=tail
        )
        return (
            got
            if got is not None
            else tailed(tail, res_inp, w, eps, gemma_norm, lamport_order, fp8_out)
        )

    def fused_allreduce_rmsnorm(input_, res_inp_, weight_, *args, **kwargs):
        if _dest is None or _dest[1] != weight_.data_ptr():
            return entry(input_, res_inp_, weight_, *args, **kwargs)
        _dest[2] = take_residual_tap(input_)
        got = entry(input_, res_inp_, weight_, *args, **kwargs)
        if got[0].data_ptr() != _dest[0].data_ptr():
            STATS["aiter"] += 1
        if _dest[2] is not None:  # not written in place: aiter's copy
            _tap_written = ext_kernels.aiter(
                "dist.device_communicators.communicator_cuda"
            )._tap_written

            (buf, rows), _dest[2] = _dest[2], None
            buf[rows] = got[1]
            _tap_written()
        return got

    ca.k5_fused_ar_rms, ca.k5_fused_ar_rms_tail = k5_fused_ar_rms, k5_fused_ar_rms_tail
    comm.fused_allreduce_rmsnorm = fused_allreduce_rmsnorm
    return True


def _final_norm(model):
    """The final norm of ``model`` (through its ``.model`` wrappers), or None."""
    for _ in range(8):
        if model is None or hasattr(model, "norm"):
            break
        model = getattr(model, "model", None)
    w = getattr(getattr(model, "norm", None), "weight", None)
    return w if isinstance(w, torch.Tensor) and w.numel() == HIDDEN else None


@contextlib.contextmanager
def destination(model, outputs: torch.Tensor):
    """Inside: ``model``'s forward may write its final rows into ``outputs`` itself."""
    global _dest
    w = _final_norm(model)
    if w is None or not _install():
        yield
        return
    load()
    _dest = [outputs, w.data_ptr(), None]
    try:
        yield
    finally:
        _dest = None


def store(outputs: torch.Tensor, hidden: torch.Tensor) -> None:
    """``outputs[:] = hidden``, unless ``hidden`` is those rows already."""
    if (
        hidden.data_ptr() == outputs.data_ptr()
        and hidden.shape == outputs.shape
        and hidden.stride() == outputs.stride()
        and hidden.dtype == outputs.dtype
    ):
        return
    outputs[:] = hidden


def forward_into(model, outputs: torch.Tensor, input_ids, positions) -> None:
    """``outputs[:] = model(input_ids, positions)``, the last all-reduce writing them where it can."""
    from atom.utils import envs

    if not envs.ATOM_M3_LAST_AR:
        outputs[:] = model(input_ids, positions)
        return
    with destination(model, outputs):
        hidden = model(input_ids, positions)
    store(outputs, hidden)
