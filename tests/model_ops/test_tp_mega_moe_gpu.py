# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""TP MegaMoE on gfx950 (4 GPUs, relaunched under torchrun) on synthetic
MiniMax-M3.1 TP4 shapes: `TPMegaMoE` (routing, MXFP8 shared expert, in-kernel
all-reduce, pad rows) against an fp32 reference and the standard path at 1 to
8192 rows (small-M, LB from 6144, big-M at 8192); equal outputs on every rank,
no watchdog bit; no memory kept per row count; CUDA-graph replay against eager,
graphs of several row counts interleaved with eager steps. With aiter's small-M
entries (`MegaMoeTP.small_weights` / `forward_small`, the decode-size chain a
paired block runs): its TP-partial output, all-reduced as the next input norm
does, against an fp32 reference at its precision (MXFP4 routed, MXFP8 shared
activations) at 8 / 64 / 128 rows, NaN pad rows masked to
zero, and graph replay against eager. The chain is A4W4 by design (MXFP4 input
and hidden activations, MXFP8 for the shared expert's), so it is gated on a
reference at that precision; its gap to the fp32 truth (~0.17) is printed only.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROWS = (1, 3, 4, 13, 16, 64, 100, 256, 257, 512, 1024, 4096, 7168, 8192)
SMALL_ROWS = (8, 64, 128)
GRAPH_ROWS = (3, 16, 256, 512)
HIDDEN, INTER_GLOBAL, ROUTED, TOP_K, LIMIT, SCALE = 6144, 3072, 128, 4, 7.0, 2.0
# Relative L2: MegaMoE vs the standard path below 256 rows (both bf16
# activations, ~0.003 from the fp32 truth); replay vs eager (rounding only).
MEGA_VS_STD_BF16 = 0.01
GRAPH_REPLAY_BOUND = 1e-3


def _skip_reason():
    import torch

    if torch.cuda.device_count() < 4:
        return "needs 4 GPUs"
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if torch.version.hip is None or "gfx950" not in arch:
        return "needs gfx950 (ROCm)"
    return None


def test_tp_mega_moe_matches_the_standard_path_on_gfx950():
    reason = _skip_reason()
    if reason:
        pytest.skip(reason)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        os.path.abspath(__file__),
    ]
    env = {**os.environ, "HSA_ENABLE_IPC_MODE_LEGACY": "1"}
    done = subprocess.run(
        cmd, check=False, env=env, capture_output=True, text=True, timeout=3600
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    print(done.stdout[-4000:])  # the per-check lines, under pytest -s


# -- worker (one process per GPU) ----------------------------------------------


def _quant_experts(experts, rows, cols, magnitude, seed, device):
    import aiter
    import torch
    from aiter import dtypes

    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    q = torch.empty((experts, rows, cols // 2), dtype=torch.uint8, device=device)
    scale = None
    gen = torch.Generator(device=device)
    step = 16
    for start in range(0, experts, step):
        n = min(step, experts - start)
        gen.manual_seed(seed + start)
        w = torch.randn(
            (n, rows, cols), dtype=torch.bfloat16, device=device, generator=gen
        )
        qq, ss = quant(w.mul_(magnitude), quant_dtype=dtypes.fp4x2)
        q[start : start + n] = qq.view(n, rows, cols // 2).view(torch.uint8)
        if scale is None:
            scale = torch.empty(
                (experts * rows, ss.shape[-1]), dtype=ss.dtype, device=device
            )
        scale[start * rows : (start + n) * rows] = ss.view(n * rows, -1)
    return q.view(dtypes.fp4x2), scale


def _quant_mxfp8(rows, cols, magnitude, seed, device):
    """A row-major MXFP8 weight (e4m3) and its e8m0 scale per 32."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((rows, cols), device=device, generator=gen) * magnitude
    blk = w.view(rows, cols // 32, 32)
    e = torch.ceil(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 448.0))
    e = e.clamp(-127, 127)
    q = (blk / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(rows, cols), (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def _dequant8(q, scale):
    import torch

    s = torch.exp2(scale.view(torch.uint8).float() - 127.0)
    return q.float() * s.repeat_interleave(32, dim=1)


def _dequant4(q, scale, rows, cols):
    import torch
    from aiter.utility import fp4_utils

    f = fp4_utils.mxfp4_to_f32(q.view(torch.uint8).reshape(-1, cols // 2))
    s = fp4_utils.e8m0_to_f32(scale.view(torch.uint8).reshape(-1, cols // 32))
    return (f.view(-1, cols // 32, 32) * s.view(-1, cols // 32, 1)).view(-1, rows, cols)


def _fp4_round(x):
    """x through MXFP4 (per 32, as the kernels quantize activations)."""
    import aiter
    import torch
    from aiter import dtypes

    rows, cols = x.shape
    q, scale = aiter.get_torch_quant(aiter.QuantType.per_1x32)(
        x.to(torch.bfloat16).contiguous(), quant_dtype=dtypes.fp4x2
    )
    return _dequant4(q, scale, rows, cols)[0]


def _fp4_round_even(x):
    """x through MXFP4 the way the small-M chain quantizes (aiter's
    `_fp4_quant_dequant`): the Quark even E8M0 per 32, then round-to-nearest-
    even onto the e2m1 grid, saturating at 6."""
    import torch

    g = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).contiguous()
    e = ((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1)
    s = torch.ldexp(torch.ones_like(amax), e.long() - 127)
    q = (g / s).abs().clamp(max=6.0).contiguous()
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    ties_up = torch.tensor([0, 1, 0, 1, 0, 1, 0], device=x.device, dtype=torch.bool)
    idx = torch.searchsorted(edges, q)
    at = idx.clamp(max=6)
    idx = idx + ((idx < 7) & (q == edges[at]) & ties_up[at]).long()
    grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=x.device)
    return (grid[idx] * torch.sign(g) * s).view(x.shape)


def _fp8_round(x):
    """x through MXFP8 (e4m3 per 32, as the small-M chain quantizes the shared
    expert's activations)."""
    import torch

    rows, cols = x.shape
    blk = x.float().view(rows, cols // 32, 32)
    e = torch.ceil(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 448.0))
    s = torch.exp2(e.clamp(-127, 127))[..., None]
    q = (blk / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).view(rows, cols)


def _swiglu_oai(h, inter):
    import torch

    g, u = h[:, :inter].clamp(max=LIMIT), h[:, inter:].clamp(-LIMIT, LIMIT)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


def _truth(w, inter, x, weights, ids, a4=False, shared_rnd=None, routed_rnd=None):
    """fp32 partial sum of this rank's slice, routed + shared expert; ``a4``:
    every GEMM's activations through MXFP4, as the a4w4 tiers run them;
    ``shared_rnd``: the shared expert's activations through that instead."""
    import torch

    rnd = routed_rnd or (_fp4_round if a4 else (lambda t: t.float()))
    x_in = x
    x = rnd(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(ROUTED):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        a = _dequant4(
            w.w1[e : e + 1],
            w.w1s[e * 2 * inter : (e + 1) * 2 * inter],
            2 * inter,
            HIDDEN,
        )[0]
        b = _dequant4(
            w.w2[e : e + 1], w.w2s[e * HIDDEN : (e + 1) * HIDDEN], HIDDEN, inter
        )[0]
        act = rnd(_swiglu_oai(x[tok] @ a.t(), inter))
        out.index_add_(0, tok, (act @ b.t()) * weights[tok, slot, None])
    return out + _shared(w, inter, x_in, shared_rnd or rnd)


def _shared(w, inter, x, rnd=lambda t: t.float()):
    act = rnd(_swiglu_oai(rnd(x) @ _dequant8(w.sh1, w.sh1s).t(), inter))
    return act @ _dequant8(w.sh2, w.sh2s).t()


def _worker():
    import torch
    import torch.distributed as dist
    from aiter import ActivationType, QuantType, topk_gating
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP, MegaMoeTPConfig
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility import fp4_utils

    from atom.model_ops.fused_moe.sp_mega_moe import (
        TP_CONFIG,
        TPMegaMoE,
        _weights,
        local_token_tile,
        tp_shared_expert_weights,
    )

    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    inter = INTER_GLOBAL // tp

    def rel_l2(a, b):
        d = (a.float() - b.float()).pow(2).sum()
        n = b.float().pow(2).sum()
        t = torch.stack([d, n])
        dist.all_reduce(t)
        return float((t[0] / t[1]).sqrt())

    base = 1000 * rank
    w = SimpleNamespace()
    w.w1, w.w1s = _quant_experts(ROUTED, 2 * inter, HIDDEN, HIDDEN**-0.25, base, device)
    w.w2, w.w2s = _quant_experts(ROUTED, HIDDEN, inter, inter**-0.25, base + 7, device)
    w.sh1, w.sh1s = _quant_mxfp8(2 * inter, HIDDEN, HIDDEN**-0.25, base + 31, device)
    w.sh2, w.sh2s = _quant_mxfp8(HIDDEN, inter, inter**-0.25, base + 37, device)
    bias = torch.randn(ROUTED, device=device) * 0.1
    dist.broadcast(bias, src=0)
    layer = SimpleNamespace(
        hidden_size=HIDDEN,
        top_k=TOP_K,
        intermediate_size_per_partition=inter,
        local_num_experts=ROUTED,
        activation=ActivationType.Swiglu,
        swiglu_limit=LIMIT,
        e_score_correction_bias=bias,
        renormalize=True,
        routed_scaling_factor=SCALE,
        scoring_func="sigmoid",
        w13_weight=shuffle_weight(w.w1, layout=(16, 16)),
        w13_weight_scale=fp4_utils.e8m0_shuffle(w.w1s),
        w2_weight=shuffle_weight(w.w2, layout=(16, 16)),
        w2_weight_scale=fp4_utils.e8m0_shuffle(w.w2s),
    )
    shared = tp_shared_expert_weights(w.sh1, w.sh1s, w.sh2, w.sh2s)
    # As initialize_sp_mega_moe builds it.
    runtime = MegaMoeTP(
        MegaMoeTPConfig(
            rank=rank,
            world_size=tp,
            model_dim=HIDDEN,
            inter_dim=inter,
            experts=ROUTED + 1,
            topk=TOP_K + 1,
            max_local_tokens=local_token_tile(max(ROWS), tp),
            activation=ActivationType.Swiglu,
            swiglu_limit=LIMIT,
            fit_max_local=True,
            **TP_CONFIG,
        ),
        **_weights(layer, shared),
        group=cpu_group,
        device=device,
    )
    small = runtime.bigm_m - 1 if runtime.bigm_m else runtime.max_local_tokens
    runtime.prepare(range(1, min(small, runtime.max_local_tokens) + 1))
    backend = TPMegaMoE(runtime, layer, 1, cpu_group)
    assert not backend._big(7168) and backend._big(8192), backend.bigm_rows
    failures = []

    def inputs(rows, gen):
        """Rank 0's random activations and router logits."""
        out = []
        for cols in (HIDDEN, ROUTED):
            t = torch.randn(
                (rows, cols), dtype=torch.bfloat16, device=device, generator=gen
            )
            dist.broadcast(t, src=0)
            out.append(t)
        return out

    def watchdog():
        flags = torch.tensor([backend.runtime.poll_errors()], device=device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        return int(flags[0])

    def standard(x, logits):
        """fused_moe * routed scale + the shared expert (fp32), all-reduced."""
        rows = x.shape[0]
        weights = torch.empty((rows, TOP_K), dtype=torch.float32, device=device)
        ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
        topk_gating(weights, ids, logits, bias, True, 1.0, score_func="sigmoid")
        out = fused_moe(
            x,
            layer.w13_weight,
            layer.w2_weight,
            weights,
            ids,
            expert_mask=None,
            activation=ActivationType.Swiglu,
            quant_type=QuantType.per_1x32,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a1_scale=None,
            a2_scale=None,
            doweight_stage1=False,
            gate_mode=GateMode.SEPARATED.value,
            swiglu_limit=LIMIT,
        )
        out = out.float() * SCALE + _shared(w, inter, x)
        dist.all_reduce(out)
        return out, weights, ids

    for rows in ROWS:
        x, logits = inputs(rows, torch.Generator(device=device).manual_seed(77 + rows))
        backend.runtime.clear_errors()
        out = backend.forward(layer, x, logits, shared)
        torch.cuda.synchronize()
        ref, weights, ids = standard(x, logits)
        # The routing the kernel took: the standard one, scaled, + the shared.
        mw, mi = backend._route_pair(rows)
        routes_ok = (
            torch.equal(mi[:, :TOP_K], ids)
            and bool((mi[:, TOP_K] == ROUTED).all())
            and torch.allclose(mw[:, :TOP_K], weights * SCALE)
            and bool((mw[:, TOP_K] == 1.0).all())
        )
        # From 256 rows the kernel quantizes every activation to MXFP4, the
        # shared expert's too (the standard path the routed experts' only).
        a4 = rows >= 256
        truth = _truth(w, inter, x, weights * SCALE, ids, a4=a4)
        dist.all_reduce(truth)
        err_mega = rel_l2(out, truth)
        err_std = rel_l2(ref, truth)
        bound = 0.10 if a4 else 0.02
        # From 256 rows the two differ by the shared expert's MXFP4 rounding,
        # the standard path's distance to the a4 truth (0.19 measured); a
        # gross error (routing, shared expert, all-reduce) is O(1).
        err_vs_std = rel_l2(out, ref)
        bound_vs_std = err_std + bound if a4 else MEGA_VS_STD_BF16
        gathered = [torch.empty_like(out) for _ in range(tp)]
        dist.all_gather(gathered, out)
        same = all(torch.equal(gathered[0], g) for g in gathered)
        bits = watchdog()
        ok = (
            err_mega <= bound
            and err_vs_std <= bound_vs_std
            and routes_ok
            and same
            and not bits
            and out.shape == x.shape
        )
        if rank == 0:
            print(
                f"rows={rows:4d} truth={'a4' if a4 else 'fp32'} "
                f"mega-vs-truth={err_mega:.4f} standard-vs-truth={err_std:.4f} "
                f"bound={bound:.4f} mega-vs-standard={err_vs_std:.4f} "
                f"bound={bound_vs_std:.4f} "
                f"routes={routes_ok} ranks-equal={same} watchdog={bits} "
                f"{'ok' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            failures.append(rows)

    # Eager steps of 32 new row counts keep no memory per row count (AITER's
    # own padding would keep ~38 MB a count).
    gen = torch.Generator(device=device).manual_seed(3)
    sweep = range(3073, 3105)

    def settle():
        # AITER keeps the last launch's input: measure both ends after the
        # same 4-row step.
        backend.forward(layer, *inputs(4, gen), shared)
        torch.cuda.synchronize()

    del x, logits, out, ref, truth, gathered
    settle()
    mem0 = torch.cuda.memory_allocated()
    for rows in sweep:
        backend.forward(layer, *inputs(rows, gen), shared)
    settle()
    grown = torch.cuda.memory_allocated() - mem0
    if rank == 0:
        print(
            f"eager rows {sweep[0]}..{sweep[-1]}: memory grew "
            f"{grown / 2**20:.1f} MiB {'ok' if grown < 8 * 2**20 else 'FAIL'}",
            flush=True,
        )
    if grown >= 8 * 2**20:
        failures.append("memory")

    # Graph replay on new inputs == eager. Every graph and eager step routes
    # into one scratch: replay them interleaved with eager steps.
    graphs = {}
    for rows in GRAPH_ROWS:
        gen = torch.Generator(device=device).manual_seed(5 + rows)
        cases = [inputs(rows, gen) for _ in range(3)]
        static = [t.clone() for t in cases[0]]
        eager = []
        for case in cases:
            for dst, src in zip(static, case):
                dst.copy_(src)
            eager.append(backend.forward(layer, *static, shared).clone())
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                backend.forward(layer, *static, shared)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = backend.forward(layer, *static, shared)
        graphs[rows] = (graph, static, captured, cases, eager)
    # Not bitwise reproducible from 16 rows, eager reruns included: the
    # rerun error is logged for scale; wrong routing rows would be O(1).
    rerun_err = 0.0
    for rows in GRAPH_ROWS:
        graph, static, captured, cases, eager = graphs[rows]
        for dst, src in zip(static, cases[0]):
            dst.copy_(src)
        rerun = backend.forward(layer, *static, shared)
        rerun_err = max(rerun_err, rel_l2(rerun, eager[0]))
    replay_err = {}
    gen = torch.Generator(device=device).manual_seed(11)
    for k in (0, 1, 2, 1, 0, 2):
        for rows in GRAPH_ROWS[::-1] if k % 2 else GRAPH_ROWS:
            graph, static, captured, cases, eager = graphs[rows]
            for dst, src in zip(static, cases[k]):
                dst.copy_(src)
            graph.replay()
            err = rel_l2(captured, eager[k])
            replay_err[rows] = max(replay_err.get(rows, 0.0), err)
            # An eager step of another row count writes the same scratch.
            backend.forward(layer, *inputs(3 * rows + 1, gen), shared)
    torch.cuda.synchronize()
    bound = GRAPH_REPLAY_BOUND
    bits = watchdog()
    graphs_ok = not bits and max(replay_err.values()) <= bound
    if rank == 0:
        worst = ", ".join(f"{r}: {e:.2e}" for r, e in sorted(replay_err.items()))
        print(
            f"graphs interleaved with eager steps: replay-vs-eager {worst} "
            f"(eager rerun {rerun_err:.2e}, bound {bound:.0e}) "
            f"watchdog={bits} {'ok' if graphs_ok else 'FAIL'}",
            flush=True,
        )
    if not graphs_ok:
        failures.append("graphs")

    # The decode-size chain (`MiniMaxM3MoE._tp_small_forward`): router GEMM
    # from the activations, TP-partial output the next input norm all-reduces.
    if all(
        hasattr(MegaMoeTP, n) for n in ("small_weights", "small_ok", "forward_small")
    ):
        gate = (
            torch.randn((ROUTED, HIDDEN), dtype=torch.bfloat16, device=device)
            * HIDDEN**-0.5
        )
        dist.broadcast(gate, src=0)
        # A bias that picks the same 4 experts on every row: the selection
        # cannot flip on rounding, so a gross error stands out; the top-k
        # weights still follow each row's logits. (aiter's kernel tests cover
        # the router's selection.)
        pick = torch.zeros(ROUTED, device=device)
        pick[torch.tensor([3, 40, 77, 120], device=device)] = 2.0
        small = MegaMoeTP.small_weights(w.sh1, w.sh1s, w.sh2, w.sh2s, gate, pick)

        def chain(x, valid=None):
            return MegaMoeTP.forward_small(
                x, layer.w13_weight, layer.w13_weight_scale, layer.w2_weight,
                layer.w2_weight_scale, small, SCALE, num_valid_rows=valid,
            )  # fmt: skip

        for rows in SMALL_ROWS:
            assert MegaMoeTP.small_ok(rows), rows
            x = inputs(rows, torch.Generator(device=device).manual_seed(91 + rows))[0]
            out = chain(x).float()
            dist.all_reduce(out)
            weights = torch.empty((rows, TOP_K), dtype=torch.float32, device=device)
            ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
            logits = (x.float() @ gate.float().t()).to(torch.bfloat16)
            topk_gating(weights, ids, logits, pick, True, 1.0, score_func="sigmoid")
            # The chain's precision (aiter's own logical reference): routed
            # activations through MXFP4, the shared expert's through MXFP8.
            truth = _truth(
                w, inter, x, weights * SCALE, ids,
                routed_rnd=_fp4_round_even, shared_rnd=_fp8_round,
            )  # fmt: skip
            dist.all_reduce(truth)
            err = rel_l2(out, truth)
            plain = _truth(w, inter, x, weights * SCALE, ids)  # (logged for scale)
            dist.all_reduce(plain)
            err_plain = rel_l2(out, plain)
            # Pad rows past the step's real count: NaN in, exact zeros out, and
            # the real rows unchanged.
            valid = rows // 2
            xp = x.clone()
            xp[valid:] = float("nan")
            n = torch.tensor([valid], dtype=torch.int32, device=device)
            padded = chain(xp, n).float()
            dist.all_reduce(padded)
            pad_ok = bool((padded[valid:] == 0).all()) and bool(
                torch.isfinite(padded[:valid]).all()
            )
            pad_err = rel_l2(padded[:valid], truth[:valid])
            ok = err <= 0.02 and pad_ok and pad_err <= 0.02
            if rank == 0:
                print(
                    f"small-M rows={rows:3d} chain-vs-truth={err:.4f} "
                    f"chain-vs-fp32={err_plain:.4f} "
                    f"pad rows zero={pad_ok} real-rows-vs-truth={pad_err:.4f} "
                    f"bound=0.02 {'ok' if ok else 'FAIL'}",
                    flush=True,
                )
            if not ok:
                failures.append(f"small{rows}")

        # Graph replay of the chain (with the pad mask) == eager.
        rows = SMALL_ROWS[1]
        gen = torch.Generator(device=device).manual_seed(13)
        cases = [inputs(rows, gen)[0] for _ in range(2)]
        static = cases[0].clone()
        n = torch.tensor([rows - 3], dtype=torch.int32, device=device)
        eager = [chain(c, n).clone() for c in cases]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            chain(static, n)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = chain(static, n)
        replay = 0.0
        for k in (1, 0, 1):
            static.copy_(cases[k])
            graph.replay()
            replay = max(replay, rel_l2(captured, eager[k]))
        torch.cuda.synchronize()
        ok = replay <= GRAPH_REPLAY_BOUND
        if rank == 0:
            print(
                f"small-M graph replay-vs-eager {replay:.2e} "
                f"(bound {GRAPH_REPLAY_BOUND:.0e}) {'ok' if ok else 'FAIL'}",
                flush=True,
            )
        if not ok:
            failures.append("small-graph")
    elif rank == 0:
        print("small-M: aiter without MegaMoeTP's small-M entries, skipped", flush=True)

    fail = torch.tensor([len(failures)], device=device)
    dist.all_reduce(fail, op=dist.ReduceOp.MAX)
    backend.close()
    dist.destroy_process_group()
    sys.exit(1 if int(fail[0]) else 0)


if __name__ == "__main__":
    _worker()
