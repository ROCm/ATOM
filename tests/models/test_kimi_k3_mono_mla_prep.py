# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_MONO_MLA_PREP``: an MLA layer's prep -- its attention seam, q_a /
kv_a, q_b, absorb, rope and KV-cache write -- as the tail of the preceding
layer's K2 (``kernels.stages.mla_prep``), host side.

GPU-free: the bind-time refusals, which K2 builds carry the stages, that a
folded layer takes the stages' outputs while replaying the production seam's
allocations, and the stages' buffers, arguments and decode entry. Whether the
stages are right needs a GPU (``test_kimi_k3_mono_mla_prep_gpu.py``).
"""

from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.models.kimi_k3.mono.config import Dims

ROWS, HIDDEN = 4, 8
FP8 = torch.float8_e4m3fn


@pytest.fixture
def runner_module():
    pytest.importorskip("flydsl", reason="importing the K3 mono runner needs FlyDSL")
    pytest.importorskip("aiter", reason="the K3 mono runner imports aiter.dist")
    from atom.models.kimi_k3.mono import runner

    return runner


def _runner(runner_module, prep=None):
    r = object.__new__(runner_module.K3MonoDecodeRunner)
    r.rank = 0
    if prep is not None:
        r.mla_prep = {3: prep}
        r.mla_prep_prev = {2: 3}
    return r


def _prep(blocks=1, q_heads=16):
    t = torch.zeros(4)
    seam = SimpleNamespace(eps=1e-5, out_eps=2e-5, nw=t, qk=t, out_nw=t)
    prep = SimpleNamespace(
        blocks=blocks, seam=seam, qa_eps=1e-6, kva_eps=2e-6, rope_neox=False,
        cos=torch.zeros(4096, 32), sin=torch.zeros(4096, 32), q_heads=q_heads,
        k_scale=torch.ones(1), q_scale=torch.ones(1),
    )  # fmt: skip
    for name in ("w_qa", "w_qa_s", "qa_nw", "kva_nw", "w_qb", "w_qb_s", "w_k"):
        setattr(prep, name, torch.zeros(4))
    prep.w_k_s = torch.ones(1)
    return prep


def _prep_fields(r, layer_id: int, rows: int) -> dict:
    """K2(``layer_id``)'s prep fields at ``rows``, as ``K3Plan.k2_keys`` names
    them from the runner's fold constants (``_fold_constants``)."""
    from atom.models.kimi_k3.mono.build_plan import K2Constants, _fold_fields

    plain = K2Constants(
        layer_id=layer_id, nblocks=8, eps=1e-5, out_eps=1e-5, ln_eps=1e-5, w8=False
    )
    (c,) = r._fold_constants((plain,))
    fields = _fold_fields(c, rows)
    assert fields.pop("mla_post") is False
    return fields


def test_unbound_runner_builds_no_prep(runner_module):
    r = _runner(runner_module)
    assert _prep_fields(r, 2, 1) == {}


def test_prep_fields_only_on_the_preceding_layer_and_inside_the_width(
    runner_module,
):
    from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr

    r = _runner(runner_module, _prep(blocks=1))
    assert _prep_fields(r, 2, 1) == {
        "mla_prep": True,
        "prep_nblocks": 1,
        "prep_eps": 1e-5,
        "prep_out_eps": 2e-5,
        "qa_eps": 1e-6,
        "kva_eps": 2e-6,
        "rope_neox": False,
        "rope_maxpos": 4096,
    }
    assert _prep_fields(r, 2, k2pr.MAX_ROWS)["mla_prep"] is True
    assert _prep_fields(r, 2, k2pr.MAX_ROWS + 1) == {}
    assert _prep_fields(r, 3, 1) == {}


def test_no_prep_fields_where_p0s_sums_do_not_fit_red(runner_module):
    """16 rows on 7+ blocks overflow K2's ``red`` (``build`` asserts, which
    would refuse the whole step): that layer keeps its own seam there."""
    from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr

    r = _runner(runner_module, _prep(blocks=7))
    assert not k2pr.red_fits(16, 8) and k2pr.red_fits(12, 8)
    assert _prep_fields(r, 2, 16) == {}
    assert _prep_fields(r, 2, 12)["prep_nblocks"] == 7


def test_the_flag_off_binds_no_prep(runner_module, monkeypatch):
    r = _runner(runner_module)
    r.plans = []
    monkeypatch.setenv("ATOM_MONO_MLA_PREP", "0")
    r._bind_mla_prep()
    assert r.mla_prep == {} and r.mla_prep_prev == {}


def test_a_folded_layer_takes_the_stage_outputs(runner_module):
    """With K2(M-1)'s outputs pending, the layer skips its seam, takes ``x8`` /
    ``xs`` as ``normed``, ``pref`` as its prefix and the decode's ``q_out``,
    and replays the seam's allocations (its ``pref`` held for the forward
    loop)."""
    r = _runner(runner_module, _prep())
    layer = SimpleNamespace(
        self_attention_attn_res=lambda *a: pytest.fail("the seam ran")
    )
    r.inner = SimpleNamespace(layers={3: layer})
    pend = {
        "pref": torch.zeros(ROWS, HIDDEN),
        "x8": torch.zeros(ROWS, HIDDEN),
        "xs": torch.ones(ROWS, 1),
        "q_out": torch.zeros(ROWS, 16, 576),
    }
    r._prep_pending = {3: pend}
    plan = SimpleNamespace(layer_id=3)
    prefix = torch.ones(ROWS, HIDDEN)
    blocks = torch.zeros(ROWS, 4, HIDDEN)
    add = torch.full((ROWS, HIDDEN), 2.0)
    got, normed, new_prefix, mirror, q_out = r._prepped_seam(
        plan, prefix, blocks, add, None
    )
    assert q_out is pend["q_out"]
    assert got is layer and new_prefix is pend["pref"]
    assert normed[0] is pend["x8"] and normed[1] is pend["xs"]
    y, y_scale = mirror
    assert y.shape == (ROWS, HIDDEN) and y.dtype == FP8
    assert y_scale.shape == (ROWS, 1)
    assert r._pref_hold_next.shape == prefix.shape
    assert r._prep_pending == {}


def test_an_unfolded_layer_runs_its_seam(runner_module):
    r = _runner(runner_module)
    calls = {}

    def seam(plan, prefix, blocks, add, add2):
        calls["seam"] = True
        return "layer", "normed", "prefix", 1, -1

    r._seam = seam
    plan = SimpleNamespace(layer_id=3)
    out = r._prepped_seam(plan, None, None, None, None)
    assert out == ("layer", "normed", "prefix", None, None) and calls["seam"]


class _NoKernel:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


def _pool_trace(monkeypatch):
    """Every explicit allocation from here on, as ``(bytes, weakref)`` in
    order (``torch.empty`` & co, and a ``contiguous`` that copies)."""
    import weakref

    trace = []

    def note(t):
        trace.append((t.numel() * t.element_size(), weakref.ref(t)))
        return t

    def wrap(fn):
        return lambda *a, **k: note(fn(*a, **k))

    for name in ("empty", "empty_like", "zeros"):
        monkeypatch.setattr(torch, name, wrap(getattr(torch, name)))
    new_empty, contiguous = torch.Tensor.new_empty, torch.Tensor.contiguous
    monkeypatch.setattr(torch.Tensor, "new_empty", wrap(new_empty))
    monkeypatch.setattr(
        torch.Tensor,
        "contiguous",
        lambda t, *a, **k: t if t.is_contiguous() else note(contiguous(t, *a, **k)),
    )
    return trace


def _alive(trace):
    import gc

    gc.collect()
    return [(n, ref() is not None) for n, ref in trace]


@pytest.mark.parametrize("bank", ["slice", "strided"])
@pytest.mark.parametrize("add2", [False, True])
def test_seam_mirror_allocates_as_the_production_seam(
    runner_module, monkeypatch, bank, add2
):
    """``_seam_mirror`` replays ``_apply_attn_res_impl``'s allocations (its
    kernel stubbed): the same sizes in the same order, the same ones held
    while the caller keeps the seam's outputs. A change to either side fails
    here before it moves a CUDA graph's pool layout."""
    from atom.model_ops.kimi_k3 import attention_residual as ar

    monkeypatch.setattr(ar, "_attn_res_fused_kernel", _NoKernel())
    monkeypatch.setattr(
        ar,
        "triton",
        SimpleNamespace(next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length()),
        raising=False,
    )
    prefix = torch.ones(ROWS, HIDDEN, dtype=torch.bfloat16)
    if bank == "slice":
        # ``_prepped_seam``'s ``blocks[:, :before]``: H unit-stride
        br = torch.zeros(ROWS, 4, HIDDEN, dtype=torch.bfloat16)[:, :2]
    else:
        br = torch.zeros(ROWS, HIDDEN, 2, dtype=torch.bfloat16).transpose(1, 2)
    add = torch.ones(ROWS, HIDDEN, dtype=torch.bfloat16)
    second = add.clone() if add2 else None
    w = torch.ones(HIDDEN, dtype=torch.bfloat16)

    if bank == "strided":
        # production refuses a bank strided along H; so does the mirror
        with pytest.raises(ValueError, match="unit stride"):
            ar._apply_attn_res_impl(prefix, br, w, 1e-6, add)
        with pytest.raises(ValueError, match="unit stride"):
            _runner(runner_module)._seam_mirror(prefix, br, add, second)
        return
    trace = _pool_trace(monkeypatch)
    held = ar._apply_attn_res_impl(
        prefix, br, w, 1e-6, add, out_norm_weight=w, add_hidden2=second,
        quant_dtype=FP8,
    )  # fmt: skip
    production = _alive(trace)
    del held
    trace.clear()
    r = _runner(runner_module)
    held = (r._seam_mirror(prefix, br, add, second), r._pref_hold_next)
    assert _alive(trace) == production
    del held
    # y, y_scale, pref (and the strided bank's copy)
    assert len(production) == 3 + (bank == "strided")


def test_bind_refuses_before_reading_the_seam():
    from atom.models.kimi_k3.mono import weights
    from atom.mono.runtime.consensus import MonoUnsupported

    sa = SimpleNamespace(fuse_input_norm_quant=True)
    off = SimpleNamespace(enabled=False, out_norm=None)
    layer = SimpleNamespace(self_attn=sa, self_attention_attn_res=off)
    with pytest.raises(MonoUnsupported, match="attention residuals off"):
        weights.bind_mla_prep(layer, 3, Dims(8))


def _runner_bufs(runner_module, prep, rows=ROWS, max_rows=8):
    r = _runner(runner_module, prep)
    r.max_rows, r.device = max_rows, "cpu"
    r.inner = SimpleNamespace(config=SimpleNamespace(hidden_size=HIDDEN))
    r._alloc_prep_buffers()
    r._positions = torch.arange(rows, dtype=torch.int64) + 100
    r._prep_pending = {}
    return r


def test_prep_buffers(runner_module):
    """q_out at the decode's head stride, zeroed (the padded heads stay 0);
    a dummy run's slots all negative."""
    from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr

    r = _runner_bufs(runner_module, _prep(q_heads=16))
    b = r._prep_bufs
    assert b["qb"].shape == (8, k2pr.QB) and b["qb"].dtype == torch.bfloat16
    assert b["q_out"].shape == (8, 16, k2pr.ENTRY) and b["q_out"].dtype == FP8
    assert not b["q_out"].float().any()
    assert r._neg_slots.shape == (8,) and (r._neg_slots == -1).all()


def test_prep_needs_one_q_out_head_stride(runner_module):
    from atom.mono.runtime.consensus import MonoUnsupported

    r = _runner(runner_module, _prep(q_heads=16))
    r.mla_prep[7] = _prep(q_heads=12)
    r.max_rows, r.device = 8, "cpu"
    r.inner = SimpleNamespace(config=SimpleNamespace(hidden_size=HIDDEN))
    with pytest.raises(MonoUnsupported, match="q_out heads"):
        r._alloc_prep_buffers()


def _fc(slots, dtype_q=FP8, cache=None, dummy=False):
    if cache is None:
        # 4 blocks of 4 slots: the stages address slot * 576 B
        cache = torch.zeros(4, 4, 1, 576, dtype=FP8)
    return SimpleNamespace(
        attn_metadata=SimpleNamespace(dtype_q=dtype_q, slot_mapping=slots),
        kv_cache_data={"layer_3": SimpleNamespace(k_cache=cache)},
        context=SimpleNamespace(is_dummy_run=dummy),
    )


def test_prep_args(runner_module, monkeypatch):
    from atom.models.kimi_k3.mono import folds
    from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr

    prep = _prep()
    r = _runner_bufs(runner_module, prep)
    prefix = torch.zeros(ROWS, HIDDEN)
    # a slot mapping longer than the step (the tokens' own are read)
    slots = torch.tensor([5, -1, 9, 2, 7, 7], dtype=torch.int64)
    fc = _fc(slots)
    monkeypatch.setattr(folds, "get_forward_context", lambda: fc)
    args = r._prep_args(2, prefix)
    assert set(args) == set(k2pr.ARGS)
    cache = fc.kv_cache_data["layer_3"].k_cache
    assert args["kvc"] == cache.data_ptr() and args["kvc_sr"] == k2pr.ENTRY
    assert args["slots"] == slots.data_ptr()
    assert args["pos"] == r._positions.data_ptr()
    assert args["qout"] == r._prep_bufs["q_out"].data_ptr()
    assert args["qout_sr"] == 16 * k2pr.ENTRY
    assert args["k_sc"] == prep.k_scale.data_ptr()
    assert args["p_qk"] == prep.seam.qk.data_ptr()
    # what layer 3 reads: ``[:rows]`` of the buffers, nothing else
    pend = r._prep_pending[3]
    assert set(pend) == {"pref", "x8", "xs", "q_out"}
    assert pend["q_out"].shape == (ROWS, 16, k2pr.ENTRY)
    assert pend["x8"].shape == (ROWS, HIDDEN) and pend["x8"].dtype == FP8
    assert args["pref"] == pend["pref"].data_ptr()

    # a dummy run writes no KV-cache row
    monkeypatch.setattr(folds, "get_forward_context", lambda: _fc(slots, dummy=True))
    args = r._prep_args(2, prefix)
    assert args["slots"] == r._neg_slots.data_ptr()


@pytest.mark.parametrize(
    "fc, why",
    [
        (lambda s: _fc(s, dtype_q=torch.bfloat16), "q_out dtype"),
        (
            lambda s: _fc(s, cache=torch.zeros(4, 4, 1, 576, dtype=torch.bfloat16)),
            "KV cache",
        ),
        (
            lambda s: _fc(s, cache=torch.zeros(4, 1, 2, 576, dtype=FP8)[:, :, :1]),
            "KV cache",
        ),
        (lambda s: _fc(s[:2]), "slot mapping"),
        (lambda s: _fc(s.to(torch.int32)), "slot mapping"),
    ],
)
def test_prep_args_refusals(runner_module, monkeypatch, fc, why):
    from atom.models.kimi_k3.mono import folds
    from atom.mono.runtime.consensus import MonoUnsupported

    r = _runner_bufs(runner_module, _prep())
    slots = torch.arange(ROWS, dtype=torch.int64)
    ctx = fc(slots)
    monkeypatch.setattr(folds, "get_forward_context", lambda: ctx)
    with pytest.raises(MonoUnsupported, match=why):
        r._prep_args(2, torch.zeros(ROWS, HIDDEN))


@pytest.fixture
def model():
    with atom_without_aiter() as load:
        yield load("atom.models.kimi_k3.model")


def _prepped_context(model, monkeypatch, dummy=False):
    cache = torch.zeros(4, 576, dtype=torch.uint8)
    ctx = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=dummy),
        kv_cache_data={"layer_7": SimpleNamespace(k_cache=cache)},
        attn_metadata=SimpleNamespace(),
    )
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    return ctx, cache


def _no(*a, **k):
    pytest.fail("the production q prep / attention ran")


def _recorder(calls, out):
    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return out

    return record


def _attention(model, impl, **fields):
    """A `KimiFullAttention` stand-in over `impl` with the methods under test
    bound to it."""
    sa = SimpleNamespace(attn=SimpleNamespace(impl=impl), **fields)
    for name in ("forward_latent", "forward_prepped", "_dummy_attn_out"):
        setattr(sa, name, MethodType(getattr(model.KimiFullAttention, name), sa))
    return sa


def _dims(sa, monkeypatch, model):
    sa.num_local_heads, sa.kv_lora_rank, sa.v_head_dim = 12, 512, 8
    cfg = SimpleNamespace(torch_dtype=torch.bfloat16)
    monkeypatch.setattr(model, "get_current_atom_config", lambda: cfg)


def test_forward_latent_preps_and_decodes_through_the_mla_layer(model, monkeypatch):
    """The MLA layer's own decode q prep, from ``_mla_inputs``' q, q scale,
    kv (k_nope) and k_rope in that order, then its latent decode of that q_out
    against the same KV cache and metadata; g_proj's input passes through."""
    ctx, cache = _prepped_context(model, monkeypatch)
    hs, hs_scale, q, q_scale, kv, k_rope = (torch.zeros(1) for _ in range(6))
    positions, q_out, lat = torch.zeros(1), torch.zeros(1), torch.zeros(1)
    preps, decodes = [], []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode=_no,
        decode_q_out=_recorder(preps, q_out),
        decode_latent=_recorder(decodes, lat),
    )
    sa = _attention(
        model,
        impl,
        _mla_inputs=lambda p, x: (hs, hs_scale, q, q_scale, kv, k_rope),
        g_proj=_no,
    )
    got = sa.forward_latent(positions, "hidden")
    assert len(got) == 3 and all(a is b for a, b in zip(got, (lat, hs, hs_scale)))
    assert len(preps) == 1 and len(decodes) == 1
    args, kwargs = preps[0]
    want = (q, q_scale, kv, k_rope, positions, cache, ctx.attn_metadata)
    assert not kwargs and len(args) == 7
    assert all(a is b for a, b in zip(args, want))
    args, kwargs = decodes[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_forward_latent_dummy_run_returns_the_latent_shape(model, monkeypatch):
    _prepped_context(model, monkeypatch, dummy=True)
    hs, hs_scale = torch.zeros(1), torch.zeros(1)
    q = torch.zeros(ROWS, 3)
    impl = SimpleNamespace(
        layer_num=7, forward_impl=_no, decode_q_out=_no, decode_latent=_no
    )
    sa = _attention(
        model, impl, _mla_inputs=lambda p, x: (hs, hs_scale, q, None, None, None)
    )
    _dims(sa, monkeypatch, model)
    lat, x, xs = sa.forward_latent(torch.zeros(ROWS), "hidden")
    assert lat.shape == (ROWS, 12, 512) and lat.dtype == torch.bfloat16
    assert x is hs and xs is hs_scale


def test_forward_prepped_from_q_out(model, monkeypatch):
    """The decode starts from the stage's q_out (no q_proj, absorb or rope)
    against the layer's KV cache; the latent is returned as is."""
    ctx, cache = _prepped_context(model, monkeypatch)
    q_out = torch.zeros(ROWS, 16, 576, dtype=FP8)
    lat = torch.ones(ROWS, 12, 512)
    calls = []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode_q_out=_no,
        decode=_no,
        decode_latent=_recorder(calls, lat),
    )
    sa = _attention(model, impl, g_proj=_no)
    got = sa.forward_prepped(None, None, q_out, latent_out=True)
    assert got is lat and len(calls) == 1
    args, kwargs = calls[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_forward_prepped_gates_the_production_decode(model, monkeypatch):
    """Without ``latent_out``: the layer's own decode (v-up included) from the
    stage's q_out, then the output gate, unquantized (K2 reads a bf16 core
    against a bf16 or FP8 o_proj)."""
    ctx, cache = _prepped_context(model, monkeypatch)
    q_out = torch.zeros(ROWS, 16, 576, dtype=FP8)
    vup = torch.ones(ROWS, 64)
    calls = []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode_q_out=_no,
        decode_latent=_no,
        decode=_recorder(calls, vup),
    )
    gated = torch.full((ROWS, 64), 2.0)
    gates = []

    def gate(a, x, xs, fuse_o_quant=True):
        gates.append((a, x, xs, fuse_o_quant))
        return gated, torch.ones(ROWS)

    sa = _attention(model, impl, _gate=gate)
    got = sa.forward_prepped("x8", "xs", q_out)
    assert got is gated and len(calls) == 1
    assert len(gates) == 1 and gates[0][0] is vup
    assert gates[0][1:] == ("x8", "xs", False)
    args, kwargs = calls[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_dummy_run_attention_shapes(model, monkeypatch):
    sa = _attention(model, SimpleNamespace())
    _dims(sa, monkeypatch, model)
    assert sa._dummy_attn_out(ROWS, "cpu", latent=False).shape == (ROWS, 96)
    assert sa._dummy_attn_out(ROWS, "cpu", latent=True).shape == (ROWS, 12, 512)
