# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from activation15 import fused

"""Routed-expert ("Slot") backward with the per-expert matrix products spread over side streams.

Each side stream's per-expert products (f1's three torch.mm, the per-expert torch.sum, f3's three torch.mm) are
issued by the C++ extension slot34c_v2_ext (native/slot34c_v2.cpp, prebuilt .so loaded from KL_SLOT34C_SO): one
persistent native std::thread per side stream (so each has its own torch BLAS / hipBLASLt handle), c10::StreamGuard
to that stream, the same ATen ops (at::mm_out, at::sum_out, w.to(bfloat16) for .bfloat16()) on the same slices,
shapes and out= views, in the same per-stream plan order; the GIL is released while the threads issue. The extension
warms each worker's BLAS handle and workspace when the pool is created. With no side streams (n = 0) everything runs
on the current stream from Python (no C++).

Diagnostic switches (all off in the KL=0 configuration): KL_SLOT34C_HOSTSERIAL=1 calls the extension once per side
stream, so only one native thread issues GPU work at a time (the GPU may still run the streams concurrently);
KL_SLOT34C_SERIAL=1 makes the extension itself serial; KL_A43_SYNC (pre | post | both) adds torch.cuda.synchronize()
before each side fan-out / after each join; KL_A43_FANMODE (fan1=X,fan_sum=X,fan3=X; X = W concurrent | G
host-serial | C host-serial plus an event chain) picks the mode per fan-out. One stderr line per process on first
use of a diagnostic mode.

Why the bytes cannot change (each item was checked byte for byte against the single-stream backward):
  * Every matrix product is the same torch.mm with the same shapes, strides and dtypes as in
    the single-stream backward, so the same BLAS solution runs on the same values. Only the stream it is
    queued on differs. No product is merged across experts or across shards, so no K reduction and
    no M dimension changes.
  * Casts that the baseline repeats per expert (c[j].float(), b[j].float(), hidden[pos].float()) are
    done once for the whole tensor (an elementwise widening, exact). The per-expert FP32->BF16 casts
    and copies of dc[j], db[j] become one cast of an FP32 buffer whose untouched experts are +0,
    which is what zeros_like gave before (round-to-nearest-even per element either way).
  * The per-expert row sums keep their per-expert shapes (the baseline's comment: keep reduction
    shapes identical even for nearly empty experts).
  * Each expert writes disjoint slices (rows of one expert, or one expert's [32,2304]/[4608,32]
    gradient). All side streams start after an event on the current stream and the current stream
    waits on all of them before anything reads the results, so no read sees a partial write.
  * Every tensor a side stream touches is allocated on the current stream before the fan-out and
    stays referenced until after the join, so the caching allocator cannot hand its memory to other
    work while a side stream still uses it.
Mode: KL_SLOT34_STREAMS = number of side streams (0 = launch reduction only, everything on the
current stream). Experts are queued largest first onto the least loaded stream (LPT); this only
decides where a product runs, not what it computes.
"""
# import order kept as in the measured runs (I001)
import os  # noqa: I001
from concurrent.futures import ThreadPoolExecutor
import torch
from ordered_sum import restore
from atom.model_ops.blockscale import quantize_fp8

STREAMS = int(os.environ.get("KL_SLOT34_STREAMS", "4"))
HOSTSERIAL = os.environ.get("KL_SLOT34C_HOSTSERIAL", "0") == "1"
_HS = [0]
A43_SYNC = os.environ.get("KL_A43_SYNC", "")
assert A43_SYNC in ("", "pre", "post", "both"), A43_SYNC
_FM = dict(
    x.split("=", 1) for x in os.environ.get("KL_A43_FANMODE", "").split(",") if x
)
assert set(_FM) <= {"fan1", "fan_sum", "fan3"} and set(_FM.values()) <= {
    "W",
    "G",
    "C",
}, _FM
_A43 = {"pre": 0, "post": 0, "W": 0, "G": 0, "C": 0, "chain": 0}


def _a43_note(key):
    if not _A43[key]:
        import sys

        print(
            f'SLOT34C_V4 first={key} pid={os.getpid()} sync={A43_SYNC or "-"} fanmode={_FM or "-"} '
            f'hostserial={int(HOSTSERIAL)} hwq={os.environ.get("GPU_MAX_HW_QUEUES")} '
            f'kernarg={os.environ.get("HIP_FORCE_DEV_KERNARG")}',
            file=sys.stderr,
            flush=True,
        )
    _A43[key] += 1


def _pre(t, n):
    if n > 0 and A43_SYNC in ("pre", "both") and t.is_cuda:
        torch.cuda.synchronize(t.device)
        _a43_note("pre")


def _post(fan):
    if (
        fan.side
        and A43_SYNC in ("post", "both")
        and isinstance(fan.side[0], torch.cuda.Stream)
    ):
        torch.cuda.synchronize(fan.side[0].device)
        _a43_note("post")


SO = os.environ.get(
    "KL_SLOT34C_SO",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "build", "slot34c_v2_ext.so"
    ),
)
_POOL = {}
_EXEC = {}
_EXT = []


def _ext():
    """The prebuilt C++ extension (native/build_native.sh), loaded once from the fixed path SO; never compiled here."""
    if not _EXT:
        import importlib.util

        spec = importlib.util.spec_from_file_location("slot34c_v2_ext", SO)
        if spec is None or not os.path.isfile(SO):
            raise RuntimeError(
                f"slot34c: prebuilt extension {SO} not found (run native/build_native.sh)"
            )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT.append(mod)
    return _EXT[0]


def _issue_c(fan, plan, name, weights, *tensors):
    """C++ twin of _issue for n > 0: stream k's items (plan order filtered by k) on native thread k under side[k].
    weights: {j: tensor} passed per item (w2 / w13), or None. Host waits until every thread has issued.
    """
    n = len(fan.side)
    items = [
        [(j, pos.start, pos.stop) for kk, j, pos in plan if kk == k] for k in range(n)
    ]
    streams = [(s.stream_id, s.device_index, s.device_type) for s in fan.side]
    fn = getattr(_ext(), name)
    ws = (
        None
        if weights is None
        else [[weights[j] for kk, j, _ in plan if kk == k] for k in range(n)]
    )
    mode = _FM.get(name, "G" if HOSTSERIAL else "W")
    _a43_note(mode)
    if mode == "W":
        if ws is None:
            fn(streams, items, *tensors)
        else:
            fn(streams, items, ws, *tensors)
        return
    if not _HS[0]:
        import sys

        print(
            f"SLOT34C_V3 hostserial=1 pid={os.getpid()} n={n}",
            file=sys.stderr,
            flush=True,
        )
    prev = None
    for k in range(n):
        if not items[k]:
            continue
        if mode == "C" and prev is not None:
            fan.side[k].wait_event(prev)
            _A43["chain"] += 1
        one = [items[k] if kk == k else [] for kk in range(n)]
        if ws is None:
            fn(streams, one, *tensors)
        else:
            fn(streams, one, [ws[k] if kk == k else [] for kk in range(n)], *tensors)
        _HS[0] += 1
        if mode == "C" and isinstance(fan.side[k], torch.cuda.Stream):
            prev = torch.cuda.Event()
            prev.record(fan.side[k])


def _issue(fan, plan, fn):
    """Run fn(j, pos) for every (k, j, pos) in plan; with side streams, stream k's items run in plan order on
    persistent thread k (its own BLAS handle) under torch.cuda.stream(side[k]). Host waits for all issues.
    """
    if not fan.side:
        for _, j, pos in plan:
            fn(j, pos)
        return
    n = len(fan.side)
    if n not in _EXEC:
        _EXEC[n] = [ThreadPoolExecutor(max_workers=1) for _ in range(n)]
    dev = torch.cuda.current_device()

    def work(k, items):
        torch.cuda.set_device(dev)
        with torch.cuda.stream(fan.side[k]):
            for j, pos in items:
                fn(j, pos)

    futs = [
        _EXEC[n][k].submit(work, k, [(j, pos) for kk, j, pos in plan if kk == k])
        for k in range(n)
    ]
    for f in futs:
        f.result()


def _side(device, n):
    key = (device, n)
    if key not in _POOL:
        _POOL[key] = [torch.cuda.Stream(device=device) for _ in range(n)]
    return _POOL[key]


def _schedule(spans, n):
    """Largest expert first onto the least loaded stream. Returns [(stream index, j, slice)]."""
    if n <= 0:
        return [(None, j, pos) for j, pos in spans]
    load = [0] * n
    out = []
    for j, pos in sorted(spans, key=lambda s: -(s[1].stop - s[1].start)):
        k = min(range(n), key=load.__getitem__)
        load[k] += pos.stop - pos.start
        out.append((k, j, pos))
    return out


class _Fan:
    def __init__(self, device, n):
        self.cur, self.side = None, []
        if n > 0:
            self.cur = torch.cuda.current_stream(device)
            self.side = _side(device, n)
            ready = torch.cuda.Event()
            ready.record(self.cur)
            for s in self.side:
                s.wait_event(ready)

    def use(self, k):
        if k is not None:
            torch.cuda.set_stream(self.side[k])

    def join(self):
        if not self.side:
            return
        torch.cuda.set_stream(self.cur)
        for s in self.side:
            done = torch.cuda.Event()
            done.record(s)
            self.cur.wait_event(done)


def backward(ctx, grad, streams=None):
    n_side = STREAMS if streams is None else streams
    if ctx.empty:
        raw, a, b, c = ctx.saved_tensors
        return (
            torch.zeros_like(raw),
            None,
            None,
            None,
            None,
            torch.zeros_like(a),
            torch.zeros_like(b),
            torch.zeros_like(c),
        )
    x, v, ids, a, b, c, h, t = ctx.saved_tensors
    e = ctx.experts
    tr, sl = torch.where(ids // 48 == ctx.rank)
    owner = ids[tr, sl].long() % 48
    order = torch.argsort(owner, stable=True)
    count = torch.zeros(48, device=owner.device, dtype=torch.int32)
    count.scatter_add_(0, owner, torch.ones_like(owner, dtype=torch.int32))
    spans = []
    start = 0
    for j, size in enumerate(count.tolist()):
        if size:
            spans.append((j, slice(start, start + size)))
            start += size
    assert start == len(order)
    tr, sl = tr[order], sl[order]
    weight = v[tr, sl, None]
    act = h[order].reshape(-1, 144, 2, 16).transpose(1, 2).reshape(-1, 4608).float()
    gate, up = act.chunk(2, -1)
    g = gate.clamp_max(10.0)
    u = up.clamp(-10.0, 10.0)
    sigmoid = torch.sigmoid(g)
    silu = g * sigmoid
    hidden = (silu * u).bfloat16()
    quant = quantize_fp8(hidden, dequantize=True)
    go = grad[order, :5120].bfloat16()
    dr = grad[order, 5120:]
    main = torch.empty_like(hidden)
    extra = torch.empty_like(hidden, dtype=torch.float32)
    weighted = dr * weight
    wide = (
        hidden.float()
    )  # baseline: hidden[pos].float() per expert, hidden.float() in dot
    wide_c = c.float()  # baseline: c[j].float() per expert
    dc_f = torch.zeros(c.shape, device=c.device, dtype=torch.float32)
    plan = _schedule(spans, n_side)
    w2 = {}
    w13 = {}
    for _, j, _ in plan:
        w2[j] = getattr(e.linear_fc2, "weight" + str(j))
        w13[j] = getattr(e.linear_fc1, "weight" + str(j))
        assert not w2[j].requires_grad and not w13[j].requires_grad
    _pre(go, n_side)
    fan = _Fan(go.device, n_side)

    def f1(j, pos):
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(go[pos], w2[j].bfloat16(), out=main[pos])  # noqa: F821
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(dr[pos], wide_c[j], out=extra[pos])  # noqa: F821
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(weighted[pos].T, wide[pos], out=dc_f[j])  # noqa: F821

    try:
        if fan.side:
            _issue_c(
                fan, plan, "fan1", w2, go, dr, wide_c, weighted, wide, main, extra, dc_f
            )
        else:
            _issue(fan, plan, f1)
    finally:
        fan.join()
        _post(fan)
    dc = dc_f.to(c.dtype)
    dv = torch.zeros_like(v)
    dot = main.float() * quant.float() + extra * wide
    # Keep reduction shapes identical even for nearly empty experts.
    sums = dot.new_empty(len(order))
    _pre(go, n_side)
    fan = _Fan(go.device, n_side)
    try:
        if fan.side:
            _issue_c(fan, plan, "fan_sum", None, dot, sums)
        else:
            # backward()'s local, deleted only after this closure ran (F821)
            _issue(
                fan,
                plan,
                lambda j, pos: torch.sum(dot[pos], -1, out=sums[pos]),  # noqa: F821
            )
    finally:
        fan.join()
        _post(fan)
    dv[tr, sl] = sums
    dh = (main.float() + extra) * weight
    del main, extra, go, dr, hidden, quant, dot, wide, wide_c, dc_f
    dz = fused(dh, u, sigmoid, g, gate, silu, up)
    del dh, u, sigmoid, g, gate, up, act, silu
    left = t[tr].float()
    packed = dz.bfloat16()
    ordered_dt = dz.new_empty((len(order), 32))
    ordered_dx = x.new_empty((len(order), 5120))
    wide_b = b.float()  # baseline: b[j].float() per expert
    db_f = torch.zeros(b.shape, device=b.device, dtype=torch.float32)
    _pre(dz, n_side)
    fan = _Fan(dz.device, n_side)

    def f3(j, pos):
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(dz[pos].T, left[pos], out=db_f[j])  # noqa: F821
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(dz[pos], wide_b[j], out=ordered_dt[pos])  # noqa: F821
        # backward()'s local, deleted only after this closure ran (F821)
        torch.mm(packed[pos], w13[j].bfloat16(), out=ordered_dx[pos])  # noqa: F821

    try:
        if fan.side:
            _issue_c(
                fan,
                plan,
                "fan3",
                w13,
                dz,
                left,
                wide_b,
                packed,
                db_f,
                ordered_dt,
                ordered_dx,
            )
        else:
            _issue(fan, plan, f3)
    finally:
        fan.join()
        _post(fan)
    db = db_f.to(b.dtype)
    del packed, dz, wide_b, db_f
    dt = v.new_zeros((len(x), 6, 32))
    dt[tr, sl] = ordered_dt
    summed = dt.sum(1)
    da = summed.T @ x.float()
    gx = restore(x, tr, sl, ordered_dx) + summed @ a.float()
    return (
        torch.cat((gx, dv, torch.zeros_like(dv)), -1),
        None,
        None,
        None,
        None,
        da.to(a),
        db,
        dc,
    )
