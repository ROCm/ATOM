# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Gluon blockscale GEMM falls back to Triton only when Gluon fails to compile."""

import pytest
import torch

gemm_module = pytest.importorskip("aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale")
errors = pytest.importorskip("triton.compiler.errors")

from atomrl.lumen.ops.quantize import linear as qlinear


class _GluonCompileFailure(errors.CompilationError):
    def __init__(self):
        self.message = "static_assert: layouts are baked for BLOCK_K=128"
        Exception.__init__(self, self.message)


@pytest.fixture
def blockscale(monkeypatch):
    """Patch the AITER GEMM; returns (select_backend, calls)."""
    calls = []
    monkeypatch.setattr(qlinear, "_gluon_blockscale_incompatible", False)
    qlinear._gluon_blockscale_failures.clear()

    def select(name, fail_gluon_with=None):
        monkeypatch.setenv("LUMEN_BLOCKSCALE_BACKEND", name)
        qlinear._blockscale_gemm_backend.cache_clear()

        def fake_gemm(a, w, scale_a, scale_w, backend):
            calls.append(backend)
            if backend == "gluon" and fail_gluon_with is not None:
                raise fail_gluon_with
            return torch.full((2, 2), 7.0)

        monkeypatch.setattr(gemm_module, "gemm_a8w8_blockscale", fake_gemm)

    yield select, calls
    qlinear._blockscale_gemm_backend.cache_clear()
    qlinear._gluon_blockscale_failures.clear()


def _args():
    return (
        torch.zeros(2, 4),
        torch.zeros(4, 4),
        torch.zeros(2, 1),
        torch.zeros(1, 1),
    )


def test_gluon_compile_failure_falls_back_to_triton(blockscale, caplog):
    select, calls = blockscale
    select("gluon", fail_gluon_with=_GluonCompileFailure())
    with caplog.at_level("WARNING"):
        out = qlinear._gemm_blockscale_triton(*_args())
    assert calls == ["gluon", "triton"]
    assert torch.equal(out, torch.full((2, 2), 7.0))
    assert any(
        "Gluon blockscale GEMM failed to compile" in r.message for r in caplog.records
    )


def test_gluon_runtime_error_is_not_swallowed(blockscale):
    select, calls = blockscale
    select("gluon", fail_gluon_with=RuntimeError("device fault"))
    with pytest.raises(RuntimeError, match="device fault"):
        qlinear._gemm_blockscale_triton(*_args())
    select("gluon")
    qlinear._gemm_blockscale_triton(*_args())
    assert calls == ["gluon", "gluon"]


def test_triton_override_never_tries_gluon(blockscale):
    select, calls = blockscale
    select("triton")
    qlinear._gemm_blockscale_triton(*_args())
    assert calls == ["triton"]


def test_failed_signature_is_not_recompiled(blockscale, caplog):
    select, calls = blockscale
    select("gluon", fail_gluon_with=_GluonCompileFailure())
    with caplog.at_level("WARNING"):
        qlinear._gemm_blockscale_triton(*_args())
        qlinear._gemm_blockscale_triton(*_args())
    warnings = [r for r in caplog.records if "failed to compile" in r.message]
    assert len(warnings) == 1
    assert calls == ["gluon", "triton", "triton"]


def test_fallback_does_not_disable_other_gluon_kernels(blockscale):
    select, calls = blockscale
    select("gluon", fail_gluon_with=_GluonCompileFailure())
    qlinear._gemm_blockscale_triton(*_args())
    select("gluon")
    a, w, sa, sw = _args()
    qlinear._gemm_blockscale_triton(a[:1], w, sa[:1], sw)
    qlinear._gemm_blockscale_triton(a, w.T, sa, sw)
    qlinear._gemm_blockscale_triton(a, w, sa, sw)
    assert calls == ["gluon", "triton", "gluon", "gluon", "triton"]


def test_incompatible_layout_api_skips_gluon_for_new_token_counts(blockscale, caplog):
    select, calls = blockscale
    failure = _GluonCompileFailure()
    failure.__cause__ = TypeError(
        "PaddedSharedLayout.__init__() got an unexpected keyword argument 'cga_layout'"
    )
    select("gluon", fail_gluon_with=failure)
    a, w, sa, sw = _args()
    with caplog.at_level("WARNING"):
        qlinear._gemm_blockscale_triton(a, w, sa, sw)
        qlinear._gemm_blockscale_triton(a[:1], w, sa[:1], sw)
    assert calls == ["gluon", "triton", "triton"]
    assert "cga_layout" in caplog.text
