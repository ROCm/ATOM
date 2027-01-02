# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What the two TransformerEngine kernel switches reach, on stand-ins and without a GPU: when the
grouped FP8 quantize is installed, which calls it leaves to TE, and that the native engine's
`initialize()` applies both. The bytes are compared with TE's in test_te_grouped_fp8_quant.py.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.engine.training import megatron_te_rmsnorm as rn
from atomrl.lumen.kernels import te_grouped_fp8_quant as gq
from tests.unit.engine.test_megatron_overlap_grad_reduce import native_engine


@pytest.fixture
def grouped_linear(monkeypatch):
    """TE's module of that name, with the real `transformer_engine_torch` it calls."""
    module = ModuleType("transformer_engine.pytorch.module")
    module.grouped_linear = SimpleNamespace(
        tex=SimpleNamespace(split_quantize=lambda *a, **kw: "TE", other="TE's own")
    )
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.module", module)
    monkeypatch.setattr(gq, "triton", object())
    monkeypatch.setattr(gq, "_TE", lambda: _te())
    return module.grouped_linear


class _Quantizer:
    def __init__(self, **changes):
        self.dtype = torch.float8_e4m3fn
        self.use_existing_amax = self.with_amax_reduction = False
        self.force_pow_2_scales = self.internal = False
        self.amax_epsilon = 0.0
        self.amax, self.scale = torch.ones(1), torch.ones(1)
        self.rowwise_usage, self.columnwise_usage = True, True
        vars(self).update(changes)


class _Other(_Quantizer):
    """A quantizer of another scaling."""


def _te(**changes):
    te = {
        "CurrentScaling": _Quantizer,
        "non_tn_supported": False,
        "to_torch_fp8": lambda d: d,
    }
    return SimpleNamespace(**{**te, **changes})


def _tensor(rows=6, dims=2, cuda=True, dtype=torch.bfloat16):
    return SimpleNamespace(
        dim=lambda: dims, is_cuda=cuda, dtype=dtype, shape=(rows, 8)[:dims]
    )


@pytest.mark.parametrize("value", [None, "0"])
def test_the_grouped_quantize_is_off_unless_asked_for(
    grouped_linear, monkeypatch, value
):
    monkeypatch.delenv(gq.ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(gq.ENV, value)
    tex = grouped_linear.tex

    assert gq.install() is False
    assert grouped_linear.tex is tex


def test_the_grouped_quantize_takes_over_split_quantize_once(
    grouped_linear, monkeypatch
):
    monkeypatch.setenv(gq.ENV, "1")
    te_tex = grouped_linear.tex

    assert gq.install() is True
    tex = grouped_linear.tex
    assert tex is not te_tex and tex.other == "TE's own"
    monkeypatch.setattr(gq._Fused, "__call__", lambda self, *a: "fused")
    ours = [_Quantizer(), _Quantizer()]
    assert tex.split_quantize(_tensor(), [2, 4], ours) == "fused"
    assert tex.split_quantize(_tensor(), [2, 4], [_Other(), _Other()]) == "TE"

    assert gq.install() is True  # the next engine of the process
    assert grouped_linear.tex is tex


def test_a_te_without_a_grouped_linear_is_left_alone_with_a_warning(
    grouped_linear, monkeypatch, caplog
):
    monkeypatch.setenv(gq.ENV, "1")
    monkeypatch.delattr(
        sys.modules["transformer_engine.pytorch.module"], "grouped_linear"
    )
    # with a TE in the process, the import would find its own module here
    monkeypatch.delitem(
        sys.modules, "transformer_engine.pytorch.module.grouped_linear", raising=False
    )
    assert gq.install() is False
    assert gq.ENV in caplog.text


@pytest.mark.parametrize("gone", ["tex", "split_quantize"])
def test_a_te_without_split_quantize_is_left_alone_with_a_warning(
    grouped_linear, monkeypatch, caplog, gone
):
    monkeypatch.setenv(gq.ENV, "1")
    owner = grouped_linear if gone == "tex" else grouped_linear.tex
    delattr(owner, gone)
    before = dict(vars(grouped_linear))

    assert gq.install() is False

    assert vars(grouped_linear) == before
    (record,) = caplog.records
    assert record.levelname == "WARNING" and gq.ENV in record.getMessage()


def test_a_call_with_a_positional_option_goes_to_te_with_it(
    grouped_linear, monkeypatch
):
    """Quantizers the fused path covers, so nothing but the option sends it to TE."""
    monkeypatch.setenv(gq.ENV, "1")
    given = []
    grouped_linear.tex.split_quantize = lambda *a, **kw: given.append((a, kw)) or "TE"
    gq.install()
    monkeypatch.setattr(gq._Fused, "__call__", lambda self, *a: "fused")
    x, ours = _tensor(), [_Quantizer(), _Quantizer()]
    split_quantize = grouped_linear.tex.split_quantize

    assert split_quantize(x, [2, 4], ours) == "fused"
    assert split_quantize(x, [2, 4], ours, True) == "TE"
    assert given == [((x, [2, 4], ours, True), {})]


def test_a_missing_triton_is_reported(grouped_linear, monkeypatch, caplog):
    monkeypatch.setattr(gq, "triton", None)
    monkeypatch.delenv(gq.ENV, raising=False)
    assert gq.install() is False and not caplog.records
    monkeypatch.setenv(gq.ENV, "1")
    assert gq.install() is False
    assert f"{gq.ENV}=1" in caplog.text and "Triton" in caplog.text


def test_the_first_call_left_to_te_is_reported_with_its_reason(
    grouped_linear, monkeypatch, caplog
):
    """On MI300X no call is fused, and nothing else would say so."""
    monkeypatch.setenv(gq.ENV, "1")
    gq.install()
    caplog.clear()
    tex = grouped_linear.tex
    fnuz = [_Quantizer(dtype=torch.float8_e4m3fnuz) for _ in range(2)]
    for _ in range(3):
        assert tex.split_quantize(_tensor(), [2, 4], fnuz) == "TE"
    assert tex.split_quantize(_tensor(), [2, 4], fnuz, "an option") == "TE"
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert gq.ENV in record.getMessage() and "float8_e4m3fnuz" in record.getMessage()


def test_a_te_without_triton_rmsnorm_is_reported(monkeypatch, caplog):
    switch = "ATOMRL_TE_TRITON_RMSNORM_BACKWARD_ONLY"
    monkeypatch.setitem(sys.modules, "transformer_engine_torch", None)
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    monkeypatch.delenv(switch, raising=False)
    rn.install()
    assert not caplog.records
    monkeypatch.setenv(switch, "1")
    rn.install()
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert f"{switch}=1" in record.getMessage()


def test_a_plain_current_scaling_call_is_fused():
    first = _Quantizer()
    fused = gq._Fused(_te())
    assert fused.plan(_tensor(), [2, 4], [first, _Quantizer()], {}) is first


_TE_CALLS = {
    "cpu offloading": {"kwargs": {"disable_bulk_allocation": True}},
    "no split": {"splits": [], "quantizers": []},
    "a quantizer short": {"quantizers": [_Quantizer()]},
    "splits that do not cover the rows": {"splits": [2, 3]},
    "an option of another TE": {"kwargs": {"disable_bulk_allocation": False, "x": 1}},
    # each adds up to the six rows, so the sum alone lets it through
    "a negative split": {"splits": [-1, 7]},
    "a negative split after a longer one": {"splits": [7, -1]},
    "fractional splits": {"splits": [2.5, 3.5]},
    "splits that are bools": {"splits": [True, 5]},
    "splits that are tensors": {"splits": [torch.tensor(2), torch.tensor(4)]},
    "more rows than int32 offsets hold": {
        "tensor": _tensor(rows=2**31 - 8),
        "splits": [0, 2**31 - 8],
    },
    "three dimensions": {"tensor": _tensor(dims=3)},
    "a CPU tensor": {"tensor": _tensor(cuda=False)},
    "fp64": {"tensor": _tensor(dtype=torch.float64)},
    "fp16": {"tensor": _tensor(dtype=torch.float16)},
    "another scaling": {"quantizers": [_Other(), _Other()]},
    "another scaling in one split": {"quantizers": [_Quantizer(), _Other()]},
    "no rowwise data": {
        "quantizers": [_Quantizer(rowwise_usage=False), _Quantizer(rowwise_usage=False)]
    },
    "a GPU whose GEMM needs no transpose": {"te": _te(non_tn_supported=True)},
    "FNUZ E4M3": {
        "quantizers": [_Quantizer(dtype=torch.float8_e4m3fnuz) for _ in range(2)]
    },
    "FNUZ E5M2": {
        "quantizers": [_Quantizer(dtype=torch.float8_e5m2fnuz) for _ in range(2)]
    },
    **{
        f"both quantizers with {name}": {
            "quantizers": [_Quantizer(**{name: value}) for _ in range(2)]
        }
        for name, value in (
            ("use_existing_amax", True),
            ("with_amax_reduction", True),
            ("amax", torch.ones(1, dtype=torch.float64)),
            ("scale", torch.ones(1, dtype=torch.float64)),
        )
    },
    **{
        f"one quantizer with another {name}": {
            "quantizers": [_Quantizer(), _Quantizer(**{name: value})]
        }
        for name, value in (
            ("dtype", torch.float8_e5m2),
            ("force_pow_2_scales", True),
            ("amax_epsilon", 1e-3),
            ("rowwise_usage", False),
            ("columnwise_usage", False),
            ("internal", True),
        )
    },
}


@pytest.mark.parametrize("call", _TE_CALLS.values(), ids=_TE_CALLS)
def test_a_call_the_fused_path_does_not_cover_goes_to_te(call):
    fused = gq._Fused(call.get("te", _te()))
    assert (
        fused.plan(
            call.get("tensor", _tensor()),
            call.get("splits", [2, 4]),
            call.get("quantizers", [_Quantizer(), _Quantizer()]),
            call.get("kwargs", {}),
        )
        is None
    )


def test_empty_splits_and_te_s_default_option_are_fused():
    first = _Quantizer()
    ours = [first, _Quantizer(), _Quantizer(), _Quantizer()]
    kwargs = {"disable_bulk_allocation": False}
    assert gq._Fused(_te()).plan(_tensor(), [0, 2, 0, 4], ours, kwargs) is first


@pytest.mark.parametrize("splits", [[-1, 7], [7, -1], [2.5, 3.5]])
def test_a_malformed_split_reaches_te_and_never_a_kernel(
    grouped_linear, monkeypatch, splits
):
    monkeypatch.setenv(gq.ENV, "1")
    given = []
    grouped_linear.tex.split_quantize = lambda *a, **kw: given.append((a, kw)) or "TE"
    gq.install()

    def kernel(*a, **kw):
        raise AssertionError("the fused path was taken")

    monkeypatch.setattr(gq._Fused, "__call__", kernel)
    x, ours = _tensor(), [_Quantizer(), _Quantizer()]
    assert grouped_linear.tex.split_quantize(x, splits, ours, an_option=3) == "TE"
    assert grouped_linear.tex.split_quantize(x, splits, ours) == "TE"
    assert given == [((x, splits, ours), {"an_option": 3}), ((x, splits, ours), {})]


@pytest.mark.parametrize("build_optimizer", [True, False])
def test_initialize_applies_both_switches_around_the_model_build(
    monkeypatch, tmp_path, build_optimizer
):
    """Also in an engine that only runs forwards, which has neither DDP nor an optimizer. The
    standalone norms exist once the model is built."""
    steps = []

    def ddp(**kwargs):
        steps.append("ddp")
        return SimpleNamespace(zero_grad_buffer=lambda: None)

    options = {"build_optimizer": build_optimizer}
    eng = native_engine(monkeypatch, tmp_path, options, ddp)
    from megatron.core.models.gpt import gpt_model

    build = gpt_model.GPTModel

    def step(name):
        return lambda *a, **kw: steps.append(name)

    monkeypatch.setattr(
        gpt_model, "GPTModel", lambda **kw: steps.append("model") or build(**kw)
    )
    monkeypatch.setattr(gq, "install", step("grouped FP8"))
    monkeypatch.setattr(rn, "install", step("rmsnorm"))
    monkeypatch.setattr(rn, "keep_te_modules", step("q / k norms"))

    eng.initialize()

    built = ["grouped FP8", "rmsnorm", "model", "q / k norms"]
    assert steps == built + (["ddp"] if build_optimizer else [])
