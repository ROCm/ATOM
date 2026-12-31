# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which NVFP4 sparse prefills take aiter's reuse kernel (``pa_sparse_prefill_nvfp4``)
and what it gets, on a CPU runner: aiter, Triton and FlyDSL are stand-ins."""

import importlib
import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import atom_without_aiter

GROUP, D, ROWS = 16, 128, 256
MODULE = "aiter.ops.flydsl.pa_sparse_prefill"


@pytest.fixture(scope="module")
def nvfp4():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.sparse_attn_nvfp4")


@pytest.fixture(autouse=True)
def fresh_lookup(nvfp4):
    """The kernel is looked up once a process."""
    nvfp4.reuse_prefill_module.cache_clear()
    yield
    nvfp4.reuse_prefill_module.cache_clear()


def _aiter_with_the_kernel(monkeypatch, supported=True, call=None):
    """aiter's module, recording its launches."""
    launches = []
    module = SimpleNamespace(
        pa_sparse_prefill_nvfp4=lambda *args, **kw: launches.append((args, kw)),
        pa_sparse_prefill_nvfp4_supported=lambda *_args: supported,
        M31_PREFILL_CALL=call or {"impl": "v3", "tile_rows": 8},
    )
    monkeypatch.setitem(sys.modules, MODULE, module)
    return launches


def _attention(nvfp4, monkeypatch, *, rows=ROWS, kv_heads=1, prefill=True, out=None):
    """One step's attention; returns the paged decode's launches."""
    launches = []
    # The modules, not the package attributes: aiter.ops.flydsl re-exports the
    # function pa_decode under its module's name.
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    gluon = importlib.import_module("aiter.ops.triton.gluon.pa_decode_gluon")
    base = importlib.import_module("atom.model_ops.base_attention")
    monkeypatch.setattr(pa, "pa_decode", lambda *_args, **kw: launches.append(kw))
    monkeypatch.setattr(gluon, "get_recommended_splits", lambda *_args: 3)
    monkeypatch.setattr(base, "_flydsl_prepare_explicit_plan", lambda **_kw: None)
    monkeypatch.setattr(base, "_flydsl_plan_scratch", lambda *_a, **_kw: (None,) * 3)
    monkeypatch.setattr(base, "flydsl_row_chunks", lambda rows, _heads: [(0, rows)])
    sparse = importlib.import_module("atom.model_ops.minimax_m3.sparse_attn")
    monkeypatch.setattr(sparse, "_fp8_output_plan_budget", lambda _device: None)
    heads, seqs = GROUP * kv_heads, rows * kv_heads
    payload = torch.zeros(4, kv_heads, 128, 64, dtype=torch.uint8)
    scales = torch.zeros(4, kv_heads, 128, 8, dtype=torch.uint8)
    codes = output_scale = None
    if out is not None:
        codes = torch.zeros(rows, heads * D, dtype=torch.uint8)
        codes = codes.view(torch.float8_e4m3fn)
        output_scale = torch.zeros(rows, 1)
    if out == "mxfp8":
        output_scale = torch.zeros(rows, heads * D // 32, dtype=torch.uint8)
        output_scale = output_scale.view(torch.float8_e8m0fnu)
    nvfp4.nvfp4_sparse_attention(
        torch.randn(rows, heads, D, dtype=torch.bfloat16),
        payload,
        scales,
        payload,
        scales,
        torch.zeros(seqs, 16, dtype=torch.int32),
        torch.ones(seqs, dtype=torch.int32),
        D**-0.5,
        quantized_output=codes,
        output_scale=output_scale,
        prefill=prefill,
    )
    return launches


@pytest.mark.parametrize("out", [None, "mxfp8"])
@pytest.mark.parametrize("kv_heads", [1, 4])
def test_a_prefill_takes_the_reuse_kernel(nvfp4, monkeypatch, out, kv_heads):
    """As aiter calls it for MiniMax-M3.1, with v3's own store for the MXFP8 output."""
    launches = _aiter_with_the_kernel(monkeypatch)
    assert _attention(nvfp4, monkeypatch, kv_heads=kv_heads, out=out) == []
    ((args, kw),) = launches
    assert (kw["kv_heads"], kw["impl"], kw["tile_rows"]) == (kv_heads, "v3", 8)
    assert args[1].shape == (ROWS * kv_heads, GROUP, D)  # (row, kv head) sequences
    assert args[2].shape == (4 * kv_heads, 1, 128, 64)  # one page a KV head
    if out == "mxfp8":
        assert kw["v3"] == {"mxfp8": True}
        assert kw["quantized_output"].shape == (ROWS * kv_heads, GROUP, D)
        assert kw["output_scale"].shape == (ROWS * kv_heads, GROUP * D // 32)
        assert kw["quantized_pad_rows"] == 0
    else:
        assert not {"v3", "quantized_output"} & kw.keys()


def test_aiter_may_name_another_implementation(nvfp4, monkeypatch):
    launches = _aiter_with_the_kernel(monkeypatch, call={"impl": "v2", "tile_rows": 2})
    _attention(nvfp4, monkeypatch, out="mxfp8")
    ((_, kw),) = launches
    assert (kw["impl"], kw["tile_rows"], "v3" in kw) == ("v2", 2, False)


@pytest.mark.parametrize(
    "step, supported",
    [
        ({"rows": ROWS - 1}, True),
        ({"prefill": False}, True),
        ({"out": "per-token"}, True),
        ({}, False),
    ],
    ids=["short", "decode", "per-token-fp8", "shapes-aiter-refuses"],
)
def test_every_other_step_runs_the_paged_decode(nvfp4, monkeypatch, step, supported):
    launches = _aiter_with_the_kernel(monkeypatch, supported=supported)
    assert len(_attention(nvfp4, monkeypatch, **step)) == 1
    assert launches == []


def test_an_aiter_without_the_kernel_runs_the_paged_decode(nvfp4, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, MODULE, None)  # the import fails
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(3):
            assert len(_attention(nvfp4, monkeypatch)) == 1
    assert [r.levelno for r in caplog.records if MODULE in r.message] == [logging.INFO]


def test_a_kernel_that_does_not_import_raises(nvfp4, monkeypatch):
    """Falling back would hide a broken aiter build behind a slower prefill."""

    def import_module(name):
        assert name == MODULE
        raise ModuleNotFoundError("No module named 'flydsl.new'", name="flydsl.new")

    monkeypatch.setattr(nvfp4.importlib, "import_module", import_module)
    with pytest.raises(ModuleNotFoundError, match="flydsl.new"):
        nvfp4.reuse_prefill_module()


def test_an_aiter_whose_kernel_lacks_a_name_raises(nvfp4, monkeypatch):
    """An older revision of the module, say."""
    monkeypatch.setitem(sys.modules, MODULE, SimpleNamespace(M31_PREFILL_CALL={}))
    with pytest.raises(AttributeError, match="pa_sparse_prefill_nvfp4"):
        nvfp4.reuse_prefill_module()
