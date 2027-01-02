# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM_MINIMAX_M3_EP_TAIL_NORM (CPU): a MoE layer's EP combine tail recorded for the next layer's input norm.

* ``launch_ep_combine_tail`` runs the plain tail, or inside ``defer_to_next_norm()`` records the call and returns
  its unwritten output;
* ``ep_tail_input_norm`` runs a recorded call as the fused launch (returns E4M3, E8M0, residual), writes it plainly
  when the norm's operands do not fit (then returns None), returns None with nothing pending, and refuses a tensor
  other than the recorded output while one is pending (a copy of unwritten rows);
* a MoE layer defers only when the next layer's norm is the output's only reader; the input-norm op falls back to
  the TP 1 norm; the model pairs EP MoE layers with the next layer only at TP 1 with the flags on.
The launches are stubbed; the kernels themselves are ``tests/gpu/models/test_minimax_m3_ep_tail_norm_gpu.py``'s.
"""

import itertools
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins; so is MoRI's device module, which the kernel module imports for its
# geometry constants (nothing is built here)
_MORI = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
with atom_under_stubs() as _load:
    _added = [n for n in _MORI if n not in sys.modules]
    sys.modules.update({n: MagicMock(name=n) for n in _added})
    try:
        T = _load("atom.models.minimax_m3.mono.gfx1250.ep_combine_tail")
        K = _load("atom.models.minimax_m3.mono.gfx1250.kernels.ep_combine_tail")
        mm = _load("atom.models.minimax_m3.model")
    finally:
        for _n in _added:
            sys.modules.pop(_n, None)

H = 6144


@pytest.fixture(autouse=True)
def _kernel_module(monkeypatch):
    """Lazy imports of the host and kernel modules get the ones loaded above."""
    monkeypatch.setitem(sys.modules, T.__name__, T)
    monkeypatch.setitem(sys.modules, K.__name__, K)


def _args(n, world=4, scale=1.0):
    return types.SimpleNamespace(
        arena=1,
        xdb_offset=0,
        phase_flag=torch.zeros(1, dtype=torch.int64),
        comb_inp=1,
        comb_inp_nbytes=1 << 40,
        slot_stride=H * 2,
        topk=4,
        hidden=H,
        rank=0,
        world_size=world,
        max_tokens=256,
        token_count=n,
        addend=torch.zeros(n, H, dtype=torch.bfloat16),
        scale=scale,
        before=None,
    )


@pytest.fixture
def launches(monkeypatch):
    rec = {"plain": [], "norm": []}
    monkeypatch.setattr(T, "_plain_launch", lambda call: rec["plain"].append(call))
    monkeypatch.setattr(
        T,
        "_norm_launch",
        lambda call, res, w, eps, q, qs, ro, **kw: rec["norm"].append(
            (call, res, w, eps, q, qs, ro)
        ),
    )
    T._PENDING.clear()
    yield rec
    T._PENDING.clear()


def test_plain_call_launches_at_once(launches):
    out = T.launch_ep_combine_tail(_args(8))
    assert tuple(out.shape) == (8, H) and out.dtype == torch.bfloat16
    assert (
        len(launches["plain"]) == 1
        and launches["plain"][0].out is out
        and not T._PENDING
    )


def test_deferred_call_runs_in_the_input_norm(launches):
    with T.defer_to_next_norm():
        out = T.launch_ep_combine_tail(_args(96, scale=2.0))
    assert launches["plain"] == [] and list(T._PENDING) == [out.data_ptr()]
    res = torch.zeros(96, H, dtype=torch.bfloat16)
    w = torch.zeros(H, dtype=torch.bfloat16)
    q, qs, ro = T.ep_tail_input_norm(out, res, w, 1e-6)
    assert (q.dtype, tuple(q.shape)) == (torch.float8_e4m3fn, (96, H))
    assert (qs.dtype, tuple(qs.shape)) == (torch.float8_e8m0fnu, (96, H // 32))
    assert (ro.dtype, tuple(ro.shape)) == (torch.bfloat16, (96, H))
    ((call, r_, w_, eps, q_, qs_, ro_),) = launches["norm"]
    assert (
        call.out is out and call.scale == 2.0 and r_ is res and w_ is w and eps == 1e-6
    )
    assert (
        q_ is q
        and qs_ is qs
        and ro_ is ro
        and not T._PENDING
        and launches["plain"] == []
    )


def test_a_pending_call_must_be_taken_before_the_next_moe(launches):
    with T.defer_to_next_norm():
        T.launch_ep_combine_tail(_args(8))
    with pytest.raises(RuntimeError, match="never taken"), T.defer_to_next_norm():
        pass


def test_norm_operands_that_do_not_fit_write_the_tail_plainly(launches):
    with T.defer_to_next_norm():
        out = T.launch_ep_combine_tail(_args(8))
    bad_res = torch.zeros(8, H, dtype=torch.float16)
    assert (
        T.ep_tail_input_norm(out, bad_res, torch.zeros(H, dtype=torch.bfloat16), 1e-6)
        is None
    )
    assert len(launches["plain"]) == 1 and launches["plain"][0].out is out
    assert launches["norm"] == [] and not T._PENDING


def test_nothing_pending_is_the_callers_norm(launches):
    x = torch.zeros(8, H, dtype=torch.bfloat16)
    assert (
        T.ep_tail_input_norm(x, x, torch.zeros(H, dtype=torch.bfloat16), 1e-6) is None
    )
    assert launches == {"plain": [], "norm": []}


def test_another_tensor_while_one_is_pending_is_refused(launches):
    with T.defer_to_next_norm():
        T.launch_ep_combine_tail(_args(8))
    copy = torch.zeros(8, H, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="copy"):
        T.ep_tail_input_norm(copy, copy, torch.zeros(H, dtype=torch.bfloat16), 1e-6)


def test_a_declined_call_is_not_recorded(launches):
    with T.defer_to_next_norm():
        assert (
            T.launch_ep_combine_tail(_args(T.TAIL_MAX_TOKENS + 1)) is None
        )  # prefill-sized
        assert (
            T.launch_ep_combine_tail(_args(8, world=64)) is None
        )  # more peers than a wave
    assert not T._PENDING and launches == {"plain": [], "norm": []}


# ---- the model side ----


class _Layer(torch.nn.Module):
    """A decoder layer as `_defer_ep_tail_now` reads it: hooks, `_ep_tail_norm`, and the
    layer after it (which the MoE's `_ep_tail_nxt` names)."""

    def __init__(self, nxt=None, takes=True):
        super().__init__()
        self._after = [nxt]  # a list: not a registered submodule
        self._ep_tail_norm = takes


def _moe(owner, flag=True):
    nxt = owner._after[0]
    return types.SimpleNamespace(
        _ep_tail_next=flag,
        _ep_tail_owner=lambda: owner,
        _ep_tail_nxt=(lambda: nxt) if nxt is not None else None,
    )


def test_moe_defers_only_into_a_norm_that_is_the_only_reader():
    x = torch.zeros(96, 8)
    nxt = _Layer()
    owner = _Layer(nxt)
    defer = mm.MiniMaxM3MoE._defer_ep_tail_now
    assert defer(_moe(owner), x)
    assert not defer(_moe(owner, flag=False), x)  # not paired
    assert not defer(
        _moe(owner), torch.zeros(T.TAIL_NORM_MAX_ROWS + 1, 8)
    )  # prefill-sized: keeps the plain tail + norm
    assert not defer(_moe(owner), torch.zeros(T.TAIL_MAX_TOKENS, 8))
    # few rows: the fused launch (a workgroup a row) is slower than the plain tail + norm there
    assert not defer(_moe(owner), torch.zeros(T.TAIL_NORM_MIN_ROWS - 1, 8))
    assert defer(_moe(owner), torch.zeros(T.TAIL_NORM_MIN_ROWS, 8))
    assert defer(_moe(owner), torch.zeros(T.TAIL_NORM_MAX_ROWS, 8))
    assert not defer(_moe(_Layer(None)), x)  # the last layer: the final norm reads it
    assert not defer(
        _moe(_Layer(_Layer(takes=False))), x
    )  # the next layer's norm does not take it
    tapped = _Layer(nxt)
    tapped.register_forward_hook(
        lambda *a: None
    )  # a DSpark tap reads this layer's output
    assert not defer(_moe(tapped), x)
    hooked_next = _Layer()
    hooked_next.register_forward_pre_hook(lambda *a: None)
    assert not defer(_moe(_Layer(hooked_next)), x)


def test_moe_defers_from_the_bound_the_model_set():
    """ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS: the paired MoE layer's own bound replaces TAIL_NORM_MIN_ROWS."""
    owner = _Layer(_Layer())
    defer = mm.MiniMaxM3MoE._defer_ep_tail_now
    moe = _moe(owner)
    moe._ep_tail_min_rows = 24
    assert not defer(moe, torch.zeros(16, 8))
    assert defer(moe, torch.zeros(24, 8))
    assert defer(moe, torch.zeros(T.TAIL_NORM_MIN_ROWS - 8, 8))
    moe._ep_tail_min_rows = None  # unset: the kernel module's default
    assert not defer(moe, torch.zeros(T.TAIL_NORM_MIN_ROWS - 8, 8))
    assert defer(moe, torch.zeros(T.TAIL_NORM_MIN_ROWS, 8))


def test_input_norm_op_falls_back_to_the_tp1_norm(monkeypatch):
    q = torch.zeros(8, H, dtype=torch.float8_e4m3fn)
    qs = torch.zeros(8, H // 32, dtype=torch.float8_e8m0fnu)
    r = torch.zeros(8, H, dtype=torch.bfloat16)
    seen = []
    norm = types.SimpleNamespace(
        gemma_rmsnorm_mxfp8=lambda *a: seen.append(a) or (q, qs, r)
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.gemma_rmsnorm_mxfp8", norm)
    monkeypatch.setattr(T, "ep_tail_input_norm", lambda *a: None)
    x = torch.zeros(2, 4, H, dtype=torch.bfloat16)
    oq, oqs, _ = mm.minimax_m3_ep_tail_input_norm(x, x, torch.zeros(H), 1e-6)
    assert len(seen) == 1 and tuple(seen[0][0].shape) == (8, H)
    assert tuple(oq.shape) == (2, 4, H) and tuple(oqs.shape) == (2, 4, H // 32)


def test_input_norm_op_reshapes_the_fused_outputs(monkeypatch):
    q = torch.zeros(8, H, dtype=torch.float8_e4m3fn)
    qs = torch.zeros(8, H // 32, dtype=torch.float8_e8m0fnu)
    r = torch.zeros(8, H, dtype=torch.bfloat16)
    monkeypatch.setattr(T, "ep_tail_input_norm", lambda *a: (q, qs, r))
    x = torch.zeros(2, 4, H, dtype=torch.bfloat16)
    oq, oqs, orr = mm.minimax_m3_ep_tail_input_norm(x, x, torch.zeros(H), 1e-6)
    assert (
        tuple(oq.shape) == (2, 4, H)
        and tuple(oqs.shape) == (2, 4, H // 32)
        and tuple(orr.shape) == (2, 4, H)
    )


def _decoder_layer(moe=None):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.is_moe_layer = moe is not None
    layer._ep_tail_norm = False
    layer.tp1 = False
    layer.prev_tp_small_block = None
    layer.input_ar_mxfp8 = True
    layer.self_attn = types.SimpleNamespace(qkv_proj=None)
    if moe is not None:
        layer.block_sparse_moe = moe
    return layer


_moe_ids = itertools.count()


def _ep_moe(ep=True, glue=True):
    prefix = f"model.layers.{next(_moe_ids)}.block_sparse_moe.experts"
    return types.SimpleNamespace(
        reduce_adds_shared=glue,
        experts=types.SimpleNamespace(use_ep=ep, prefix=prefix),
        _ep_tail_next=False,
        _ep_tail_owner=None,
        _ep_tail_nxt=None,
        _ep_tail_name=None,
    )


@pytest.mark.parametrize(
    "on, tp, expect", [(True, 1, True), (False, 1, False), (True, 4, False)]
)
def test_model_pairs_ep_moe_layers_with_the_next_norm(monkeypatch, on, tp, expect):
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_TAIL_NORM", on, raising=False)
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_COMBINE_TAIL", True, raising=False)
    context = {}
    monkeypatch.setattr(
        mm,
        "get_current_atom_config",
        lambda: types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context=context)
        ),
    )
    monkeypatch.setattr(mm, "_linear_consumes_per_token_fp8", lambda linear: False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: tp)
    moes = [_ep_moe(), _ep_moe(ep=False), _ep_moe(glue=False), _ep_moe()]
    layers = [
        _decoder_layer(),
        *(_decoder_layer(m) for m in moes),
    ]  # a dense layer first, then 4 MoE layers
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    mm.MiniMaxM3Model._bind_ep_tail_norm(model)
    # layer 1 (EP + glue) -> layer 2; layers 2 / 3 are not EP-glue; layer 4 is the last
    assert [m._ep_tail_next for m in moes] == [expect, False, False, False]
    # the paired block is found under its name by `minimax_m3_moe_ep_tail`
    assert (context.get(moes[0]._ep_tail_name) is moes[0]) == expect
    # ... a name the compiled graph can carry across processes (no object id)
    if expect:
        assert moes[0]._ep_tail_name == f"{moes[0].experts.prefix}.ep_tail"
    assert (moes[0]._ep_tail_owner is not None) == expect
    assert [layer._ep_tail_norm for layer in layers] == [
        False,
        False,
        expect,
        False,
        False,
    ]


def test_model_pairing_is_redone_on_every_post_load(monkeypatch):
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_TAIL_NORM", True, raising=False)
    monkeypatch.setattr(mm, "_linear_consumes_per_token_fp8", lambda linear: False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        mm,
        "get_current_atom_config",
        lambda: types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={})
        ),
    )
    moes = [_ep_moe(), _ep_moe()]
    layers = [_decoder_layer(m) for m in moes]
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_COMBINE_TAIL", True, raising=False)
    mm.MiniMaxM3Model._bind_ep_tail_norm(model)
    assert [m._ep_tail_next for m in moes] == [True, False]
    assert [layer._ep_tail_norm for layer in layers] == [False, True]
    # without ATOM's combine tail there is no tail to hand over: the rerun unpairs
    monkeypatch.setattr(
        mm.envs, "ATOM_MINIMAX_M3_EP_COMBINE_TAIL", False, raising=False
    )
    mm.MiniMaxM3Model._bind_ep_tail_norm(model)
    assert [m._ep_tail_next for m in moes] == [False, False]
    assert [layer._ep_tail_norm for layer in layers] == [False, False]


def test_a_scale_that_is_not_a_power_of_two_is_declined(launches):
    # aiter scales before rounding, this kernel after: byte-equal only for 2^k
    with T.defer_to_next_norm():
        assert T.launch_ep_combine_tail(_args(8, scale=2.5)) is None
    assert T.launch_ep_combine_tail(_args(8, scale=2.5)) is None
    assert not T._PENDING and launches == {"plain": [], "norm": []}
    assert T.launch_ep_combine_tail(_args(8, scale=2.0)) is not None
    assert len(launches["plain"]) == 1


@pytest.mark.parametrize("env, bound", [(None, None), ("24", 24), ("8", 8)])
def test_model_hands_the_min_rows_env_to_the_paired_layers(monkeypatch, env, bound):
    if env is None:
        monkeypatch.delenv("ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS", raising=False)
    else:
        monkeypatch.setenv("ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS", env)
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_TAIL_NORM", True, raising=False)
    monkeypatch.setattr(mm, "_linear_consumes_per_token_fp8", lambda linear: False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_COMBINE_TAIL", True, raising=False)
    monkeypatch.setattr(
        mm,
        "get_current_atom_config",
        lambda: types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={})
        ),
    )
    moes = [_ep_moe(), _ep_moe(ep=False), _ep_moe()]
    layers = [_decoder_layer(m) for m in moes]
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    mm.MiniMaxM3Model._bind_ep_tail_norm(model)
    assert moes[0]._ep_tail_next and moes[0]._ep_tail_min_rows == bound
    # an unpaired layer keeps no bound
    assert not hasattr(moes[1], "_ep_tail_min_rows")


def test_min_rows_env_above_the_deferral_cap_is_refused(monkeypatch):
    # a bound no step reaches would pair every layer and defer nothing
    monkeypatch.setenv(
        "ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS", str(T.TAIL_NORM_MAX_ROWS + 1)
    )
    monkeypatch.setattr(mm.envs, "ATOM_MINIMAX_M3_EP_TAIL_NORM", True, raising=False)
    monkeypatch.setattr(mm, "get_tensor_model_parallel_world_size", lambda: 1)
    layers = [_decoder_layer(_ep_moe()), _decoder_layer(_ep_moe())]
    model = types.SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))
    with pytest.raises(ValueError, match="ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS"):
        mm.MiniMaxM3Model._bind_ep_tail_norm(model)


def test_min_rows_env_refuses_a_non_positive_bound(monkeypatch):
    monkeypatch.setenv("ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS", "0")
    with pytest.raises(ValueError, match="ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS"):
        _ = mm.envs.ATOM_MINIMAX_M3_EP_TAIL_NORM_MIN_ROWS
