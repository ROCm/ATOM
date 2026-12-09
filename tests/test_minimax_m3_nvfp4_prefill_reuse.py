# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The NVFP4 sparse prefill's plan-free reuse kernel (ATOM_M3_SPARSE_PREFILL_REUSE,
aiter ``pa_sparse_prefill_nvfp4``) on a CPU runner: aiter, Triton and FlyDSL are
stand-ins.

- which keywords the kernel gets (``resolve_prefill_reuse_call``): aiter's
  ``M31_PREFILL_CALL`` unless the environment names them, v3's own MXFP8 store
  for o_proj's MXFP8 input;
- which prefills take it: an aiter without the module keeps the paged decode
  (one INFO line, nothing raised), and so do short prefills, decode rows, the
  per-token FP8 output and shapes the kernel does not serve.
"""

import importlib
import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import atom_under_stubs

GROUP, D = 16, 128
REUSE_MODULE = "aiter.ops.flydsl.pa_sparse_prefill"
# aiter's (lirui's aiter `pa_sparse_prefill.py`, aiter#8459).
M31_PREFILL_CALL = {"impl": "v3", "tile_rows": 8}


@pytest.fixture(scope="module")
def nvfp4():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.minimax_m3.sparse_attn_nvfp4")


@pytest.fixture(autouse=True)
def fresh_reuse(nvfp4):
    """The kernel lookup and its keywords are cached per process: re-read them
    in every test, and leave no stale entry behind."""
    nvfp4._prefill_reuse_ops.cache_clear()
    nvfp4._prefill_reuse_call.cache_clear()
    yield
    nvfp4._prefill_reuse_ops.cache_clear()
    nvfp4._prefill_reuse_call.cache_clear()


@pytest.mark.parametrize(
    "m31_call, impl, tq, opts, mxfp8, want",
    [
        # The defaults: aiter's M3.1 call, v3 at 8 tokens a tile.
        (M31_PREFILL_CALL, "", 0, "", False, {"tile_rows": 8, "impl": "v3", "v3": {}}),
        # o_proj's MXFP8 input: v3's own store.
        (
            M31_PREFILL_CALL,
            "",
            0,
            "",
            True,
            {"tile_rows": 8, "impl": "v3", "v3": {"mxfp8": True}},
        ),
        # ...unless the options say otherwise (aiter then runs v2 for it).
        (
            M31_PREFILL_CALL,
            "",
            0,
            "mxfp8=0",
            True,
            {"tile_rows": 8, "impl": "v3", "v3": {"mxfp8": 0}},
        ),
        (
            M31_PREFILL_CALL,
            "",
            0,
            "min_ctas=0",
            False,
            {"tile_rows": 8, "impl": "v3", "v3": {"min_ctas": 0}},
        ),
        # A named implementation takes its own tile (v1 4, v2 2, v3 8).
        (M31_PREFILL_CALL, "v2", 0, "", True, {"tile_rows": 2, "impl": "v2", "v2": {}}),
        (
            M31_PREFILL_CALL,
            "v3",
            0,
            "",
            False,
            {"tile_rows": 8, "impl": "v3", "v3": {}},
        ),
        (M31_PREFILL_CALL, "v1", 0, "pipe=1", False, {"tile_rows": 4}),
        # _TQ wins over every default.
        (M31_PREFILL_CALL, "", 4, "", False, {"tile_rows": 4, "impl": "v3", "v3": {}}),
        (
            M31_PREFILL_CALL,
            "v2",
            4,
            "lean=1, nvfp4_buffers=2",
            False,
            {"tile_rows": 4, "impl": "v2", "v2": {"lean": 1, "nvfp4_buffers": 2}},
        ),
        # An aiter that names no M3.1 call: the kernel's own v1.
        ({}, "", 0, "", True, {"tile_rows": 4}),
    ],
)
def test_reuse_keywords(nvfp4, m31_call, impl, tq, opts, mxfp8, want):
    assert nvfp4.resolve_prefill_reuse_call(m31_call, impl, tq, opts, mxfp8) == want


def _env(monkeypatch, **values):
    """The reuse variables as a launch sets them (read lazily by ``envs``)."""
    defaults = {
        "ATOM_M3_SPARSE_PREFILL_REUSE": "1",
        "ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS": "4",
        "ATOM_M3_SPARSE_PREFILL_REUSE_IMPL": "",
        "ATOM_M3_SPARSE_PREFILL_REUSE_TQ": "0",
        "ATOM_M3_SPARSE_PREFILL_REUSE_OPTS": "",
    }
    defaults.update(values)
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)


def test_env_defaults_are_the_reuse_kernel_on(monkeypatch):
    """Unset, the variables mean: on, from 256 tokens, aiter's implementation
    and tile, no options."""
    from atom.utils.envs import environment_variables as variables

    for suffix in ("", "_MIN_ROWS", "_IMPL", "_TQ", "_OPTS"):
        monkeypatch.delenv(f"ATOM_M3_SPARSE_PREFILL_REUSE{suffix}", raising=False)
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE"]() is True
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS"]() == 256
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE_IMPL"]() == ""
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE_TQ"]() == 0
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE_OPTS"]() == ""
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE", "0")
    assert variables["ATOM_M3_SPARSE_PREFILL_REUSE"]() is False


def _reuse_module(supported=True, m31_call=M31_PREFILL_CALL):
    calls = []

    def kernel(*args, **kw):
        calls.append((args, kw))

    module = SimpleNamespace(
        pa_sparse_prefill_nvfp4=kernel,
        pa_sparse_prefill_nvfp4_supported=lambda *_a: supported,
        __name__=REUSE_MODULE,
    )
    if m31_call is not None:
        module.M31_PREFILL_CALL = m31_call
    return module, calls


def _call(nvfp4, monkeypatch, *, rows=8, kv_heads=1, direct=True, out=None):
    """``_flydsl_attention`` over stand-ins; returns the paged decode's launches."""
    decode_calls = []
    from atom.model_ops import base_attention as base

    # The modules _flydsl_attention imports from (aiter.ops.flydsl re-exports
    # the function `pa_decode` under the module's name).
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    pa_decode_gluon = importlib.import_module("aiter.ops.triton.gluon.pa_decode_gluon")

    monkeypatch.setattr(pa, "pa_decode", lambda *a, **kw: decode_calls.append(kw))
    monkeypatch.setattr(pa_decode_gluon, "get_recommended_splits", lambda *a, **k: 3)
    monkeypatch.setattr(base, "_flydsl_prepare_explicit_plan", lambda **kw: None)
    monkeypatch.setattr(base, "_flydsl_plan_scratch", lambda *a, **k: (None,) * 3)
    monkeypatch.setattr(base, "flydsl_row_chunks", lambda rows, heads: [(0, rows)])
    monkeypatch.setattr(nvfp4, "_cluster_resident_rows", lambda _: 240)
    heads = GROUP * kv_heads
    q = torch.randn(rows, heads, D, dtype=torch.bfloat16)
    payload = torch.zeros(4, kv_heads, 128, 64, dtype=torch.uint8)
    scales = torch.zeros(4, kv_heads, 128, 8, dtype=torch.uint8)
    seqs = rows * kv_heads
    quant = {}
    if out == "mxfp8":
        quant = {
            "quantized_output": torch.zeros(rows, heads * D, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            "output_scale": torch.zeros(rows, heads * D // 32, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            ),
        }
    elif out == "per-token":
        quant = {
            "quantized_output": torch.zeros(rows, heads * D, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            "output_scale": torch.zeros(rows, 1),
        }
    nvfp4._flydsl_attention(
        q, payload, scales, payload, scales,
        torch.zeros(seqs, 16, dtype=torch.int32), torch.ones(seqs, dtype=torch.int32),
        D**-0.5, None, None, quantized_direct=direct, **quant,
    )  # fmt: skip
    return decode_calls


def test_aiter_without_the_kernel_keeps_the_paged_decode(nvfp4, monkeypatch, caplog):
    """No ``aiter.ops.flydsl.pa_sparse_prefill``: every prefill runs the paged
    decode, nothing raises, and one INFO line says so."""
    _env(monkeypatch)
    monkeypatch.setitem(sys.modules, REUSE_MODULE, None)  # import -> ImportError
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(3):
            assert len(_call(nvfp4, monkeypatch)) == 1
    lines = [r for r in caplog.records if "no plan-free reuse kernel" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO


@pytest.mark.parametrize("out", [None, "mxfp8"])
@pytest.mark.parametrize("kv_heads", [1, 4])
def test_prefill_takes_the_reuse_kernel_by_default(nvfp4, monkeypatch, out, kv_heads):
    """With aiter's module the prefill runs it with aiter's M3.1 keywords (and
    v3's own MXFP8 store for o_proj's MXFP8 input), not the paged decode."""
    _env(monkeypatch)
    module, calls = _reuse_module()
    monkeypatch.setitem(sys.modules, REUSE_MODULE, module)
    assert _call(nvfp4, monkeypatch, kv_heads=kv_heads, out=out) == []
    ((args, kw),) = calls
    assert kw["kv_heads"] == kv_heads
    assert kw["tile_rows"] == 8 and kw["impl"] == "v3"
    assert kw["v3"] == ({"mxfp8": True} if out == "mxfp8" else {})
    assert args[1].shape == (8 * kv_heads, GROUP, D)  # (row, kv head) sequences
    assert args[2].shape == (4 * kv_heads, 1, 128, 64)  # the page-128 view
    if out == "mxfp8":
        assert kw["quantized_output"].shape == (8 * kv_heads, GROUP, D)
        assert kw["output_scale"].shape == (8 * kv_heads, GROUP * D // 32)
        assert kw["quantized_pad_rows"] == 0
    else:
        assert "quantized_output" not in kw


@pytest.mark.parametrize(
    "why, env, call_kw, supported",
    [
        ("switched off", {"ATOM_M3_SPARSE_PREFILL_REUSE": "0"}, {}, True),
        ("short prefill", {"ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS": "9"}, {}, True),
        ("decode rows", {}, {"direct": False}, True),
        ("per-token FP8 output", {}, {"out": "per-token"}, True),
        ("shapes aiter does not serve", {}, {}, False),
    ],
)
def test_other_prefills_keep_the_paged_decode(
    nvfp4, monkeypatch, why, env, call_kw, supported
):
    _env(monkeypatch, **env)
    module, calls = _reuse_module(supported=supported)
    monkeypatch.setitem(sys.modules, REUSE_MODULE, module)
    assert len(_call(nvfp4, monkeypatch, **call_kw)) == 1, why
    assert calls == [], why


def test_env_names_the_implementation(nvfp4, monkeypatch):
    """``_IMPL`` / ``_TQ`` / ``_OPTS`` as a launch sets them reach the kernel."""
    _env(
        monkeypatch,
        ATOM_M3_SPARSE_PREFILL_REUSE_IMPL="v2",
        ATOM_M3_SPARSE_PREFILL_REUSE_OPTS="lean=1",
    )
    module, calls = _reuse_module()
    monkeypatch.setitem(sys.modules, REUSE_MODULE, module)
    _call(nvfp4, monkeypatch)
    ((_, kw),) = calls
    assert (kw["impl"], kw["tile_rows"], kw["v2"]) == ("v2", 2, {"lean": 1})
