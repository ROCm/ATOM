# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""KL=0 routed-expert ("Slot") backward used by ep_packed: per-expert GEMMs spread over KL_SLOT34_STREAMS side
streams, issued from native threads (slot34c_v4.py + build/slot34c_v2_ext.so), with every GEMM whose row count
selects hipBLASLt solution 438570 run alone among the side streams (that solution can return wrong bytes when other
kernels run concurrently). Bytes equal the single-stream backward. Refuses to import unless the startup self-check
(kl0/selfcheck) passed on this image (KL_X74_FP).

Fan modes (set once at import): fan1 and fan3 isolate, fan_sum runs concurrently. In fan1 / fan3, each item (one
expert's segment) whose row count is in HZ runs alone among the fan's side streams: before it, its stream waits on an
event recorded on every other side stream; after it, every other side stream waits on an event recorded on its stream.
The rest of the fan then runs as one concurrent issue. This only orders the fan's own side streams (not the
communication streams, not other threads), and every item writes its own slices with the same kernels on the same
operands, so the bytes equal the single-stream backward.
Startup self-check (README.md, "Startup self-check"): at import, fp74.check(KL_X74_FP) must pass (the self-check
mapped the solutions on all 8 cards of this image and they equal HZ; the hipBLASLt files and BLAS environment here
equal that run's), else the import raises RuntimeError and the training does not start.
STATS (cumulative per process; the trainer calls flush() after every optimizer step, and the optional evidence hook
(kl0/repro/evid) copies STATS into params-stepNN-rankRR.json as "x74"): calls (non-empty Slot backward calls with side streams), x_calls (calls with at
least one X item), x_items_fan1 / _fan3 (items run alone), x_fans_fan1 / _fan3 (fans with >= 1 such item),
gpu_ms / timed (GPU time of the whole Slot backward between two CUDA events on the current stream; resolved in
flush(), after the step, so no host sync inside the backward), fp_ok. Report only; the 25- and 100-step judges
require x_items > 0 in every step on at least one rank.
Env: KL_X74_V4 (default: slot34c_v4.py beside this file), KL_X74_FP (self-check JSON), KL_SLOT34_STREAMS,
KL_SLOT34C_SO / _WARM / _SERIAL (=0) / _HOSTSERIAL (=0) as read by v4."""

import importlib.util
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
X74 = True
V4_PY = os.environ.get("KL_X74_V4", os.path.join(_HERE, "slot34c_v4.py"))
# Row counts (n 1-32768, mapped on MI355X) whose GEMM selects hipBLASLt solution 438570
# (fan3 = ordered_dx n x 4608 @ 4608 x 5120, fan1 = main n x 5120 @ 5120 x 2304); selfcheck/ re-checks them.
HZ = {
    "fan1": set(range(2497, 2561)) | set(range(4993, 5121)) | set(range(16321, 16385)),
    "fan_sum": set(),
    "fan3": set(range(673, 716)),
}
FMODE = {"fan1": "X", "fan_sum": "W", "fan3": "X"}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FP = _load("fp74_x74", os.path.join(_HERE, "fp74.py"))
FP_OK, FP_WHY = FP.check(os.environ.get("KL_X74_FP", ""))
print(
    f"X74 pid={os.getpid()} selfcheck fp_ok={int(FP_OK)} {FP_WHY} hipblaslt_loaded={FP.loaded_hipblaslt()}",
    file=sys.stderr,
    flush=True,
)
if not FP_OK:
    raise RuntimeError(f"X74_SELFCHECK_REFUSED: {FP_WHY}")

V4 = _load("slot34c_v4_x74", V4_PY)
assert (
    not V4.HOSTSERIAL and not V4.A43_SYNC and not V4._FM
), "x74 runs v4 with HOSTSERIAL=0, no KL_A43_SYNC/FANMODE"
assert (
    os.environ.get("KL_SLOT34C_SERIAL") == "0"
), "x74 needs the v2 .so in concurrent mode (KL_SLOT34C_SERIAL=0)"
# what the evidence hook and the probe read from the training's slot_vjp module
STREAMS, SO, HOSTSERIAL, A43_SYNC, _ext = (
    V4.STREAMS,
    V4.SO,
    V4.HOSTSERIAL,
    V4.A43_SYNC,
    V4._ext,
)
_Fan = None  # CPU test: a stand-in fan class handed to v4
_Event = torch.cuda.Event  # CPU test: a stand-in event class for _x_issue
STATS = {
    "calls": 0,
    "x_calls": 0,
    "x_items_fan1": 0,
    "x_items_fan3": 0,
    "x_fans_fan1": 0,
    "x_fans_fan3": 0,
    "gpu_ms": 0.0,
    "timed": 0,
    "fp_ok": bool(FP_OK),
}
_XN = {}  # per call: {fan: dict(items, fans, rows)}
_TEV = []
_orig_issue = V4._issue_c
V4._FM.update(FMODE)


def _x_issue(fan, plan, name, weights, *tensors):
    """Issue one fan with every HZ item run alone among the side streams (see the module docstring)."""
    hz = [(k, j, p) for k, j, p in plan if (p.stop - p.start) in HZ[name]]
    rest = [(k, j, p) for k, j, p in plan if (p.stop - p.start) not in HZ[name]]
    try:
        if hz and fan.side:
            xn = _XN.setdefault(name, {"items": 0, "fans": 0, "rows": []})
            xn["fans"] += 1
            for k, j, p in hz:
                for s in fan.side:
                    if s is not fan.side[k]:
                        ev = _Event()
                        ev.record(s)
                        fan.side[k].wait_event(ev)
                V4._FM[name] = "C"
                _orig_issue(fan, [(k, j, p)], name, weights, *tensors)
                xn["items"] += 1
                xn["rows"].append(p.stop - p.start)
                ev = _Event()
                ev.record(fan.side[k])
                for s in fan.side:
                    if s is not fan.side[k]:
                        s.wait_event(ev)
        else:
            rest = list(plan)
        V4._FM[name] = "W"
        if rest:
            _orig_issue(fan, rest, name, weights, *tensors)
    finally:
        V4._FM[name] = "X"


def _issue_hook(fan, plan, name, weights, *tensors):
    if V4._FM.get(name) == "X":
        return _x_issue(fan, plan, name, weights, *tensors)
    return _orig_issue(fan, plan, name, weights, *tensors)


V4._issue_c = _issue_hook


def flush():
    """Resolve the pending CUDA timing events (the trainer calls this once a step after the optimizer step)."""
    while _TEV:
        a, b = _TEV.pop(0)
        b.synchronize()
        STATS["gpu_ms"] += a.elapsed_time(b)
        STATS["timed"] += 1


def backward(ctx, grad, streams=None):
    n = V4.STREAMS if streams is None else streams
    if ctx.empty or n <= 0:
        return V4.backward(ctx, grad, streams=n)
    if _Fan is not None:
        V4._Fan = _Fan
    assert V4._FM == FMODE, V4._FM
    STATS["calls"] += 1
    _XN.clear()
    ev = None
    if grad.is_cuda:
        ev = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        ev[0].record()
    try:
        out = V4.backward(ctx, grad, streams=n)
    finally:
        if ev is not None:
            ev[1].record()
            _TEV.append(ev)
        xn = {f: dict(d) for f, d in _XN.items()}
        _XN.clear()
        V4._FM.update(FMODE)
    items = {f: xn.get(f, {}).get("items", 0) for f in ("fan1", "fan3")}
    STATS["x_calls"] += any(items.values())
    for f in ("fan1", "fan3"):
        STATS["x_items_" + f] += items[f]
        STATS["x_fans_" + f] += xn.get(f, {}).get("fans", 0)
    if STATS["calls"] == 1:
        print(
            f'X74 pid={os.getpid()} first call streams={n} fanmode={V4._FM} hz fan1={len(HZ["fan1"])} '
            f'fan3={len(HZ["fan3"])} fan_sum={len(HZ["fan_sum"])} x_items={items}',
            file=sys.stderr,
            flush=True,
        )
    return out
