# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU simulation (4 gloo ranks, no GPU) of the Muse row-sharded prefill.

The sharded forward (muse_sp_prefill.forward) is run on tiny shapes against a
reference that does what the TP path does: every rank holds all M rows, ``o_proj``
and the expert sum end in an all-reduce, and the router / pre_expert / post_expert
run on all rows. Checks: row padding and end ranks with no real rows, the
all-to-all column order, gather order, expert-parallel routing, and that nothing reads an unwritten buffer (collective outputs are
NaN-filled before they are written). Mutants of the glue must turn it red.
"""

import os
import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
H, A, E, NEXP, K = (
    64,
    16,
    32,
    8,
    2,
)  # hidden, heads width per rank, expert dim, experts, top-k
LAYERS = 3
HOOKED = (0, LAYERS - 1)  # layers that carry a forward hook in the simulation


def _load():
    """``muse_sp_prefill`` and ``muse_spark_math``."""
    from atom.models import muse_sp_prefill, muse_spark_math

    return muse_sp_prefill, muse_spark_math


# ── a gloo "TP group" whose outputs start as NaN ────────────────────────────


class GlooComm:
    def __init__(self, rank, world, mutant=None):
        self.rank, self.world, self.mutant = rank, world, mutant

    def _nan(self, shape, dtype):
        return (
            torch.full(shape, float("nan"), dtype=torch.float32).to(dtype)
            if dtype.is_floating_point
            else torch.full(shape, -1, dtype=dtype)
        )

    def _gather_list(self, x):
        parts = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(parts, x.contiguous())
        return parts

    def all_to_all(self, x):
        assert x.shape[0] % self.world == 0
        rows = x.shape[0] // self.world
        parts = self._gather_list(x)  # parts[j] = rank j's [padded, C]
        out = self._nan((rows, self.world * x.shape[1]), x.dtype)
        order = (
            range(self.world)
            if self.mutant != "a2a_order"
            else reversed(range(self.world))
        )
        for slot, j in enumerate(order):
            out[:, slot * x.shape[1] : (slot + 1) * x.shape[1]] = parts[j][
                self.rank * rows : (self.rank + 1) * rows
            ]
        return out

    def all_gather(self, x):
        parts = self._gather_list(x)
        if self.mutant == "gather_order":
            parts = parts[::-1]
        out = self._nan((self.world * x.shape[0], *x.shape[1:]), x.dtype)
        for j, p in enumerate(parts):
            out[j * x.shape[0] : (j + 1) * x.shape[0]] = p
        return out

    def reduce_scatter(self, x):
        assert x.shape[0] % self.world == 0
        rows = x.shape[0] // self.world
        s = x.clone()
        dist.all_reduce(s)
        r = self.rank if self.mutant != "rs_rank" else (self.rank + 1) % self.world
        out = self._nan((rows, *x.shape[1:]), x.dtype)
        out[:] = s[r * rows : (r + 1) * rows]
        return out


# ── a tiny model with the attribute surface muse_sp_prefill reads ───────────


class Norm:
    def __init__(self, g, dim, eps):
        self.effective_weight = (1 + 0.1 * torch.randn(dim, generator=g)).to(
            torch.bfloat16
        )
        self.eps = eps


class Gate:
    def __init__(self, g, dim):
        self.alpha = 0.5 + 0.3 * torch.rand(dim, generator=g)
        self.beta = 0.4 + 0.3 * torch.rand(dim, generator=g)


def lin(g, n_out, n_in):
    w = (torch.randn(n_out, n_in, generator=g) / n_in**0.5).to(torch.bfloat16)
    return w


class Attn:
    def __init__(self, g, rank):
        # each rank's attention heads read the replicated input and write A columns
        self.wh = [lin(g, A, H) for _ in range(WORLD)]
        self.rank = rank
        self.wo_full = lin(g, H, WORLD * A)  # whole o_proj, [hidden, heads * dim]
        self.o_proj_full = self.wo_full
        self.o_proj_shard = self.wo_full[:, rank * A : (rank + 1) * A]

    def forward_heads(self, positions, x, fuse=None):
        o = torch.tanh((x @ self.wh[self.rank].T).float()) * (
            1 + 0.01 * positions.float()
        ).unsqueeze(1)
        return o.to(torch.bfloat16).contiguous()


class Experts:
    def __init__(self, g, rank):
        self.w = (torch.randn(NEXP, E, E, generator=g) / E**0.5).to(torch.bfloat16)
        self.rank = rank
        self.tp_size, self.ep_size, self.dp_size = 1, WORLD, 1

    def __call__(self, slots, ids):
        idl = ids.reshape(-1).long()
        y = torch.einsum("ne,nef->nf", slots.float(), self.w[idl].float()).to(
            slots.dtype
        )
        mine = (idl % WORLD == self.rank).unsqueeze(
            1
        )  # EP: other ranks' slots come back zero
        return torch.where(mine, y, torch.zeros_like(y))


class Mlp:
    def __init__(self, g, rank, math):
        self.math = math
        self.top_k, self.expert_dim, self.post_norm_eps = K, E, 1e-6
        self.gate_w = (torch.randn(NEXP, H, generator=g) / H**0.5).float()
        self.bias = 0.1 * torch.randn(NEXP, generator=g)
        self.pre_w, self.post_w = lin(g, E, H), lin(g, H, E)
        self.pre_expert_norm = Norm(g, E, 1e-5)
        self.post_expert_norm = Norm(g, E, 1e-6)
        self.experts = Experts(g, rank)
        self.use_native_slots = False

    def _route(self, x):
        return self.math.muse_route(x.float() @ self.gate_w.T, self.bias, K, 1.0, 1.5)

    def pre_expert_proj(self, x):
        return x @ self.pre_w.T

    def post_expert_proj(self, x):
        return x @ self.post_w.T


class Layer:
    def __init__(self, g, rank, math):
        self.input_layernorm = Norm(g, H, 1e-5)
        self.self_attn = Attn(g, rank)
        self.post_attn_eps = 1e-6
        self.post_attention_residual_gate = Gate(g, H)
        self.pre_feedforward_layernorm = Norm(g, H, 1e-5)
        self.mlp = Mlp(g, rank, math)
        self.post_feedforward_layernorm = Norm(g, H, 1e-6)
        self.post_feedforward_residual_gate = Gate(g, H)


class Model:
    def __init__(self, rank, math, seed=7):
        g = torch.Generator().manual_seed(seed)  # same weights on every rank
        self.config = types.SimpleNamespace(rms_norm_eps=1e-5)
        self.layers = [Layer(g, rank, math) for _ in range(LAYERS)]
        self.start_layer, self.end_layer = 0, LAYERS
        self.norm = Norm(g, H, 1e-5)
        self.embed = (torch.randn(100, H, generator=g)).to(torch.bfloat16)

    def get_input_embeddings(self, ids):
        return self.embed[ids]


# ── the TP-path reference (what DecoderLayer.forward does, all rows per rank) ─


def allreduce(x):
    y = x.clone()
    dist.all_reduce(y)
    return y


def reference(model, math, ids, positions, streams=None):
    """``streams`` (a list) collects the fp32 stream after each layer: what a forward hook on
    that layer sees as its output on the TP path."""
    rms = math.muse_rms
    h = model.get_input_embeddings(ids)
    h = rms(h, None, model.config.rms_norm_eps).to(h.dtype)
    stream = h.float()
    for i, layer in enumerate(model.layers):
        x = rms(
            stream, layer.input_layernorm.effective_weight, layer.input_layernorm.eps
        ).to(torch.bfloat16)
        o = layer.self_attn.forward_heads(positions, x)
        # TP path: bf16 partial sums + all-reduce. The sharded path sums K = 4 * A once, so
        # the two differ by bf16 rounding of the partial sums (a router near-tie then
        # flips rows). Here the reference makes the same single-sum GEMM so that this
        # test isolates the glue; the rounding difference is measured on the GPU.
        parts = [torch.empty_like(o) for _ in range(WORLD)]
        dist.all_gather(parts, o.contiguous())
        attn_out = torch.cat(parts, dim=1) @ layer.self_attn.o_proj_full.T
        attn_out = rms(attn_out, None, layer.post_attn_eps).to(attn_out.dtype)
        g1 = layer.post_attention_residual_gate
        stream = g1.alpha * stream + g1.beta * attn_out.float()
        pf = layer.pre_feedforward_layernorm
        ffn_in = rms(stream, pf.effective_weight, pf.eps).to(torch.bfloat16)
        mlp = layer.mlp
        scores, idx = mlp._route(ffn_in)
        hx = rms(
            mlp.pre_expert_proj(ffn_in),
            mlp.pre_expert_norm.effective_weight,
            mlp.pre_expert_norm.eps,
        ).to(ffn_in.dtype)
        slots = hx.repeat_interleave(K, dim=0)
        y = mlp.experts(slots, idx.reshape(-1, 1).float())
        out = math.post_expert_combine(
            y.view(ffn_in.shape[0], K, E),
            scores,
            mlp.post_expert_norm.effective_weight,
            mlp.post_norm_eps,
        )
        out = allreduce(out)
        ffn_out = mlp.post_expert_proj(out)
        po = layer.post_feedforward_layernorm
        f = rms(
            po.effective_weight * ffn_out.to(po.effective_weight.dtype), None, po.eps
        ).to(ffn_out.dtype)
        g2 = layer.post_feedforward_residual_gate
        stream = g2.alpha * stream + g2.beta * f.float()
        if streams is not None:
            streams.append(stream)
    return rms(
        stream.to(torch.bfloat16), model.norm.effective_weight, model.norm.eps
    ).to(torch.bfloat16)


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _recorder(calls):
    """A forward hook that records ``(inputs, output)``."""

    def hook(_module, inputs, output):
        calls.append((inputs, output))

    return hook


def _worker(rank, world, port, cases, mutant, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    sp_mod, math = _load()
    sp_mod._COMPILE = False
    sp_mod._linear = lambda x, w: x @ w.T  # the GEMM backend is not under test here
    results = []
    for t in cases:
        model = Model(rank, math)
        ids = torch.randint(0, 100, (t,), generator=torch.Generator().manual_seed(t))
        positions = torch.arange(t)
        ref_streams = []
        ref = reference(model, math, ids, positions, ref_streams)
        # forward hooks on the first and last layer (a drafter's aux taps)
        seen = {li: [] for li in HOOKED}
        for li in HOOKED:
            model.layers[li]._forward_hooks = {0: _recorder(seen[li])}
        sp = sp_mod.make_shard(t, world, rank)
        out = sp_mod.forward(
            model, ids, positions, None, sp, comm=GlooComm(rank, world, mutant)
        )
        ok_shape = tuple(out.shape) == (t, H)
        hook_rel, hook_ok = 0.0, True
        for li, calls in seen.items():
            # each hook fires once, with the whole [t, hidden] fp32 stream of its layer
            hook_ok &= (
                len(calls) == 1
                and calls[0][0][0] is positions
                and calls[0][1].dtype == torch.float32
                and tuple(calls[0][1].shape) == (t, H)
            )
            if hook_ok:
                hook_rel = max(hook_rel, rel_l2(calls[0][1], ref_streams[li]))
        results.append(
            {
                "t": t,
                "rows": sp.rows,
                "shape_ok": ok_shape,
                "finite": (
                    bool(torch.isfinite(out.float()).all()) if ok_shape else False
                ),
                "rel": rel_l2(out, ref) if ok_shape else 9.9,
                "hook_ok": bool(hook_ok),
                "hook_rel": hook_rel,
            }
        )
    q.put((rank, results))
    dist.barrier()
    dist.destroy_process_group()


def run_sim(cases, mutant=None):
    port = 29500 + (os.getpid() % 400)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(r, WORLD, port, cases, mutant, q))
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    out = {}
    for _ in range(WORLD):
        r, res = q.get(timeout=300)
        out[r] = res
    for p in procs:
        p.join(timeout=60)
    return out


CASES = [
    128,
    133,
    70,
    31,
    1000,
    257,
]  # exact blocks, odd, ranks without real rows (31, 70), larger
TOL = 5e-3  # same math, summed in a different order only in the all-reduce / reduce-scatter; any layout / order bug is O(1)


def test_shard_helpers():
    sp_mod, _ = _load()
    for t in (1, 31, 32, 33, 128, 129, 4096, 24534, 24576):
        for rank in range(4):
            sp = sp_mod.make_shard(t, 4, rank)
            assert sp.rows % 32 == 0 and sp.padded >= t and sp.padded - t < 4 * 32
            x = torch.arange(t * 3, dtype=torch.float32).view(t, 3)
            parts = [sp_mod.make_shard(t, 4, r).shard(x) for r in range(4)]
            assert torch.equal(torch.cat(parts)[:t], x)
            assert torch.equal(sp.pad(x)[:t], x) and not sp.pad(x)[t:].any()


def test_sp_forward_matches_tp_reference():
    out = run_sim(CASES)
    for rank, results in out.items():
        for r in results:
            assert r["shape_ok"] and r["finite"], (rank, r)
            assert r["rel"] < TOL, (rank, r)
            # every rank's hooks saw the whole [t, hidden] fp32 stream of their layer, once
            assert r["hook_ok"] and r["hook_rel"] < TOL, (rank, r)
    worst = max(r["rel"] for res in out.values() for r in res)
    print("worst rel-L2 vs TP reference:", worst)


@pytest.mark.parametrize("mutant", ["a2a_order", "gather_order", "rs_rank"])
def test_mutants_are_caught(mutant):
    out = run_sim([133, 1000], mutant)
    bad = [
        r for res in out.values() for r in res if (not r["finite"]) or r["rel"] >= TOL
    ]
    assert bad, f"mutant {mutant} went unnoticed"


# ── build_all: all-or-nothing o_proj_full, one rank-0 log line ──────────────


@pytest.fixture(autouse=True)
def _aiter_quant_type(monkeypatch):
    """``aiter.QuantType`` for the ``o_proj`` check: the real one where AITER is installed, else a stand-in."""
    try:
        import aiter  # noqa: F401
    except ImportError:
        import enum

        stand_in = types.ModuleType("aiter")
        stand_in.QuantType = enum.Enum("QuantType", "No per_Token per_1x32")
        monkeypatch.setitem(sys.modules, "aiter", stand_in)


class _FakeGroup:
    world_size = 4
    rank_in_group = 0

    def all_gather(self, x, use_custom=False, dim=0):
        return torch.cat([x] * self.world_size, dim=dim)


def _model(native=False, dtype=torch.bfloat16, ep=4, layers=3):
    import types as _t

    from aiter import QuantType

    def layer():
        o = _t.SimpleNamespace(
            weight=torch.zeros(8, 2, dtype=dtype), bias=None, quant_type=QuantType.No
        )
        ex = _t.SimpleNamespace(tp_size=1, ep_size=ep, dp_size=1)
        return _t.SimpleNamespace(
            self_attn=_t.SimpleNamespace(o_proj=o, o_proj_full=None),
            mlp=_t.SimpleNamespace(use_native_slots=native, experts=ex),
        )

    return _t.SimpleNamespace(
        start_layer=0, end_layer=layers, layers=[layer() for _ in range(layers)]
    )


def test_build_all_enabled(caplog, monkeypatch):
    sp_mod, _ = _load()
    monkeypatch.setattr(sp_mod, "_tp", lambda: _FakeGroup())
    m = _model()
    with caplog.at_level("INFO", logger="atom"):
        sp_mod.build_all(m, None)
    out = caplog.text
    assert "ENABLED" in out and "o_proj_full built on 3 layers" in out
    assert m._sp_ready is True and all(
        l.self_attn.o_proj_full.shape == (8, 8) for l in m.layers
    )


@pytest.mark.parametrize(
    "kw,cfg,why",
    [
        ({"native": True}, None, "native slots"),
        ({"dtype": torch.float32}, None, "o_proj weight dtype"),
        ({"ep": 2}, None, "ep_size=2"),
        ({}, "expert parallel is off", "expert parallel is off"),
    ],
)
def test_build_all_disabled_builds_nothing(caplog, monkeypatch, kw, cfg, why):
    sp_mod, _ = _load()
    monkeypatch.setattr(sp_mod, "_tp", lambda: _FakeGroup())
    m = _model(**kw)
    with caplog.at_level("INFO", logger="atom"):
        sp_mod.build_all(m, cfg)
    out = caplog.text
    assert "DISABLED" in out and why in out and "no extra HBM" in out
    assert m._sp_ready is False and all(
        l.self_attn.o_proj_full is None for l in m.layers
    )
    assert sp_mod.sp_ready(m) is False and sp_mod.plan(m, 10**6) is None


def _as_modules(model):
    """The stub layers as ``nn.Module`` s, which can carry hooks."""
    layers = []
    for src in model.layers:
        layer = torch.nn.Module()
        layer.self_attn, layer.mlp = src.self_attn, src.mlp
        layers.append(layer)
    model.layers = layers
    return model


def test_plan_serves_forward_hooks_and_steps_aside_for_pre_hooks(monkeypatch):
    sp_mod, _ = _load()
    monkeypatch.setattr(sp_mod, "_tp", lambda: _FakeGroup())
    monkeypatch.setattr(sp_mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    model = _as_modules(_model())
    sp_mod.build_all(model, None)
    model._sp_warm = True  # the warm-up needs a GPU
    assert sp_mod.plan(model, 10**6) is not None
    # a drafter's aux capture (speculative decoding): served by fire_hooks
    handle = model.layers[1].register_forward_hook(lambda m, i, o: None)
    assert sp_mod.plan(model, 10**6) is not None
    handle.remove()
    # hooks that need the layer's replicated input: the tensor-parallel path
    handle = model.layers[1].register_forward_pre_hook(lambda m, i: None)
    assert sp_mod.plan(model, 10**6) is None
    handle.remove()
    handle = model.layers[1].register_forward_hook(
        lambda m, a, k, o: None, with_kwargs=True
    )
    assert sp_mod.plan(model, 10**6) is None
    handle.remove()
    assert sp_mod.plan(model, 10**6) is not None


class _OneBlock:
    """A comm whose all-gather returns this rank's block only (world 1)."""

    def all_gather(self, x):
        return x


def test_fire_hooks_gathers_once_and_refuses_a_replaced_output():
    sp_mod, _ = _load()
    layer = torch.nn.Module()
    sp = sp_mod.make_shard(40, 1, 0)  # 64 padded rows
    stream = torch.randn(sp.rows, 8)
    positions = torch.arange(40)
    sp_mod.fire_hooks(layer, positions, stream, sp, comm=None)  # no hook: no gather
    seen = []
    layer.register_forward_hook(lambda m, i, o: seen.append((m, i, o)))
    layer.register_forward_hook(lambda m, i, o: seen.append((m, i, o)))
    sp_mod.fire_hooks(layer, positions, stream, sp, _OneBlock())
    assert len(seen) == 2
    for m, inputs, out in seen:
        assert m is layer and inputs == (positions,)
        assert torch.equal(out, stream[:40])  # the pad rows are dropped
    layer.register_forward_hook(lambda m, i, o: o * 2)
    with pytest.raises(RuntimeError, match="replaced the layer output"):
        sp_mod.fire_hooks(layer, positions, stream, sp, _OneBlock())
