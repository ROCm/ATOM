# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 attention -> o_proj MXFP8 hand-off: ``SparseMHAPagedAttentionImpl._qout_buffers`` (when the NVFP4 decode attention writes
o_proj's MXFP8 input itself), ``attn_qout.oproj_input`` (the o_proj side of the hand-off) and the layer gate
``MiniMaxM3SparseAttention._attn_qout``. Runs on the CPU job against the aiter stand-ins.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    """The modules under test; on a host without a usable AITER (the CPU job) against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            attention_mha=load("atom.model_ops.attention_mha"),
            m3_attn=load("atom.model_ops.minimax_m3.attention_impl"),
            attn_qout=load("atom.model_ops.minimax_m3.attn_qout"),
            m3=load("atom.models.minimax_m3.model"),
        )


def _impl(enabled, parked="stale"):
    return SimpleNamespace(writes_oproj_input=enabled, oproj_input_result=parked)


def _call(m, impl, rows, q_rows=None):
    q = torch.zeros((q_rows or rows, 16, 128), dtype=torch.bfloat16)
    return m.m3_attn.SparseMHAPagedAttentionImpl._qout_buffers(impl, q, rows)


def test_impl_defaults_off(m):
    cls = m.m3_attn.SparseMHAPagedAttentionImpl
    assert cls.writes_oproj_input is False and cls.oproj_input_result is None


def test_buffers_shapes_and_parking(m):
    impl = _impl(True)
    codes, scales = _call(m, impl, 56)
    assert codes.shape == (56, 2048) and codes.dtype == torch.uint8
    assert scales.shape == (56, 64) and scales.dtype == torch.uint8
    pc, ps, rows = impl.oproj_input_result
    assert rows == 56 and pc.dtype == m.attn_qout.FP8_DTYPE
    assert (
        ps.dtype == torch.float8_e8m0fnu
        and pc.shape == (56, 2048)
        and ps.shape == (56, 64)
    )
    # the parked tensors are views of the buffers the attention writes
    assert pc.data_ptr() == codes.data_ptr() and ps.data_ptr() == scales.data_ptr()


@pytest.mark.parametrize(
    "enabled, rows, q_rows",
    [
        (False, 56, 56),  # flag / eligibility off
        (True, 4, 4),  # below the measured window
        (True, 192, 192),  # above it
        (True, 56, 64),  # pad rows: the bf16 output keeps its path
    ],
)
def test_refused_clears_parked_result(m, enabled, rows, q_rows):
    impl = _impl(enabled)
    assert _call(m, impl, rows, q_rows) is None
    assert impl.oproj_input_result is None


# --- the consumer: attn_qout.oproj_input ---------------------------------------------------------------------
# Real tensors: with a usable AITER (a GPU host) ``oproj_input`` dispatches through its torch custom op, which
# only carries tensors.
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _pair(rows, fill):
    """(codes, scales) of ``rows`` o_proj input rows (K 2048), every byte ``fill``."""
    return (
        torch.full((rows, 2048), fill, dtype=torch.uint8, device=DEV),
        torch.full((rows, 64), fill, dtype=torch.uint8, device=DEV),
    )


def _is(got, want):
    return all(torch.equal(g.view(torch.uint8), w) for g, w in zip(got, want))


@pytest.fixture
def consumer(m, monkeypatch):
    """``oproj_input`` against one registered layer whose impl is returned, with ``quantize_fp8`` recorded."""
    impl = _impl(True, parked=None)
    ctx = {"L": SimpleNamespace(impl=impl)}
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=ctx)
    )
    monkeypatch.setattr(m.attn_qout, "get_current_atom_config", lambda: cfg)
    calls = []

    def quantize(x):
        calls.append(tuple(x.shape))
        return _pair(x.shape[0], 2)

    monkeypatch.setattr(m.attn_qout, "quantize_fp8", quantize)
    return impl, calls


def test_consumer_takes_the_parked_codes_once(m, consumer):
    impl, calls = consumer
    out = torch.zeros(56, 16, 128, dtype=torch.bfloat16, device=DEV)
    impl.oproj_input_result = (*_pair(56, 1), 56)
    assert _is(m.attn_qout.oproj_input(out, "L"), _pair(56, 1))
    assert impl.oproj_input_result is None and calls == []
    # a second call (nothing parked any more) quantizes the bf16 output instead
    assert _is(m.attn_qout.oproj_input(out, "L"), _pair(56, 2))
    assert calls == [(56, 2048)]


def test_consumer_without_parked_result_quantizes(m, consumer):
    impl, calls = consumer
    out = torch.zeros(4, 16, 128, dtype=torch.bfloat16, device=DEV)
    assert _is(m.attn_qout.oproj_input(out, "L"), _pair(4, 2))
    assert calls == [(4, 2048)] and impl.oproj_input_result is None


def test_consumer_rejects_a_row_mismatch_and_clears_it(m, consumer):
    impl, calls = consumer
    out = torch.zeros(64, 16, 128, dtype=torch.bfloat16, device=DEV)
    impl.oproj_input_result = (*_pair(56, 1), 56)
    # the attention skipped its bf16 write: quantizing that output would be garbage
    with pytest.raises(RuntimeError, match="56 rows"):
        m.attn_qout.oproj_input(out, "L")
    assert calls == [] and impl.oproj_input_result is None


def test_consumer_quantizes_empty_steps_and_unregistered_layers(m, consumer):
    """Zero rows (a dummy run) and a layer name nothing registered quantize the
    bf16 output (no division by the row count, no KeyError)."""
    impl, calls = consumer
    impl.oproj_input_result = (*_pair(56, 1), 56)
    empty = torch.zeros(0, 16, 128, dtype=torch.bfloat16, device=DEV)
    assert _is(m.attn_qout.oproj_input(empty, "L"), _pair(0, 2))
    out = torch.zeros(8, 16, 128, dtype=torch.bfloat16, device=DEV)
    assert _is(m.attn_qout.oproj_input(out, "other"), _pair(8, 2))
    assert calls == [(0, 2048), (8, 2048)]
    codes, scales = m.attn_qout._fake(empty, "L")
    assert codes.shape == (0, 2048) and scales.shape == (0, 64)


# --- the layer gate: MiniMaxM3SparseAttention._attn_qout ---------------------------------------------------


def _qout_layer(
    m,
    monkeypatch,
    *,
    served=True,
    tp=4,
    runs_bf16=False,
    mode=None,
    sp_columns=None,
    params_dtype=torch.float8_e4m3fn,
    kv="nvfp4",
):
    """A MiniMaxM3SparseAttention stand-in that reaches ``_attn_qout`` with every other gate open."""
    m3 = m.m3
    monkeypatch.setattr(m3, "_attn_qout_kernel_served", lambda: served)
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: tp)
    cc = SimpleNamespace(cudagraph_mode=mode)
    monkeypatch.setattr(
        m3, "get_current_atom_config", lambda: SimpleNamespace(compilation_config=cc)
    )
    impl = SimpleNamespace(
        kv_cache_dtype=kv, indexer_cp_group=None, writes_oproj_input=False
    )
    layer = SimpleNamespace(
        o_proj=SimpleNamespace(
            native_a8_group_rows=4,
            runs_bf16=runs_bf16,
            params_dtype=params_dtype,
        ),
        attn=SimpleNamespace(impl=impl, sp_columns=sp_columns),
    )
    return m3.MiniMaxM3SparseAttention._attn_qout(layer), impl


def test_attn_qout_gate_open(m, monkeypatch):
    ok, impl = _qout_layer(m, monkeypatch)
    assert ok and impl.writes_oproj_input


@pytest.mark.parametrize(
    "kw",
    [
        {"served": False},  # not gfx950, or an aiter without quant_out
        {"tp": 8},  # measured at TP4 only
        {"tp": 2},
        {"params_dtype": torch.float4_e2m1fn_x2},  # a W4A8 o_proj
        {"kv": "fp8"},  # the NVFP4 decode attention writes the codes
    ],
)
def test_attn_qout_off_outside_where_it_was_measured(m, monkeypatch, kw):
    ok, impl = _qout_layer(m, monkeypatch, **kw)
    assert not ok and not impl.writes_oproj_input


def test_attn_qout_refused_on_bf16_oproj(m, monkeypatch):
    ok, impl = _qout_layer(m, monkeypatch, runs_bf16=True)
    assert not ok and not impl.writes_oproj_input


@pytest.mark.parametrize("name", ["TR_HYBRID", "FULL_AND_TR_HYBRID"])
def test_attn_qout_refused_under_tr_hybrid(m, monkeypatch, name):
    from atom.config import CUDAGraphMode

    ok, impl = _qout_layer(m, monkeypatch, mode=CUDAGraphMode[name])
    assert not ok and not impl.writes_oproj_input


def test_attn_qout_allowed_under_full_graph(m, monkeypatch):
    from atom.config import CUDAGraphMode

    ok, _ = _qout_layer(m, monkeypatch, mode=CUDAGraphMode.FULL_DECODE_ONLY)
    assert ok


def test_attn_qout_refused_under_ulysses_sp(m, monkeypatch):
    """The head exchange (gather_heads) only carries the BF16 output, so the codes cannot follow it."""
    ok, impl = _qout_layer(m, monkeypatch, sp_columns=object())
    assert not ok and not impl.writes_oproj_input


def test_kernel_served_is_false_without_a_gpu(m, monkeypatch):
    """``Config.compute_hash`` asks ``kernel_served`` on any TP4 host; aiter's
    ``get_gfx_runtime`` raises where no GPU is visible, which means not served."""
    import sys

    def no_gpu():
        raise RuntimeError("no GPU")

    chip_info = SimpleNamespace(get_gfx_runtime=no_gpu)
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    m.attn_qout.kernel_served.cache_clear()
    try:
        assert m.attn_qout.kernel_served() is False
    finally:
        m.attn_qout.kernel_served.cache_clear()
