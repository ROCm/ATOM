# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The FlyDSL fused Muse Spark MoE route against ``muse_route``.

Rows whose top-9 keys are all distinct must match the Inductor-compiled
``muse_route`` bit for bit (ids and weights). On rows with tied keys
``torch.topk`` is not deterministic on ROCm, so the route is checked against the
stable order (larger key first, lower expert index first) and the weight
formula instead. The kernel tests need a gfx950 GPU; the dispatch conditions are
checked on the CPU.
"""

import pytest
import torch

from atom.models import muse_route_ops
from atom.models.muse_spark_math import muse_route

C = muse_route_ops.OUTPUT_MULTIPLIER
EXPERTS, TOP_K = muse_route_ops.EXPERTS, muse_route_ops.TOP_K


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx950"


needs_gfx950 = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")


class _Cfg:
    num_local_experts = EXPERTS
    num_experts_per_tok = TOP_K
    output_multiplier = C
    routed_scaling_factor = 1.0


def test_route_supported_requires_the_architecture(monkeypatch):
    monkeypatch.setattr(muse_route_ops, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(muse_route_ops, "_flydsl_importable", lambda: True)
    assert muse_route_ops.route_supported(_Cfg())
    for field, value in (
        ("num_local_experts", 128),
        ("num_experts_per_tok", 4),
        ("output_multiplier", 0.5),
        ("routed_scaling_factor", 2.0),
    ):
        cfg = _Cfg()
        setattr(cfg, field, value)
        assert not muse_route_ops.route_supported(cfg)
    monkeypatch.setattr(muse_route_ops, "_gfx", lambda: "gfx942")
    assert not muse_route_ops.route_supported(_Cfg())
    monkeypatch.setattr(muse_route_ops, "_gfx", lambda: "gfx950")
    monkeypatch.setattr(muse_route_ops, "_flydsl_importable", lambda: False)
    assert not muse_route_ops.route_supported(_Cfg())


def test_the_kernel_takes_its_constants_from_the_ops():
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter.ops.flydsl.kernels.kernels_common")
    from atom.models import muse_route_kernel

    assert (muse_route_kernel.EXPERTS, muse_route_kernel.TOPK) == (EXPERTS, TOP_K)
    assert muse_route_kernel.MULT == C


def _inputs(kind: str, rows: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.randn(rows, EXPERTS, device="cuda", generator=gen)
    if kind == "wide":
        return x * 8
    if kind == "coarse":  # a coarse grid: many exactly equal logits
        return torch.round(x * 8) / 4
    if kind == "saturated":  # sigmoid scores exactly 0 or 1
        big = torch.rand(rows, EXPERTS, device="cuda", generator=gen) < 0.3
        return torch.where(big, torch.sign(x) * 100, x * 4)
    return x * 0.5


def _stable_weights(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    p = scores.gather(1, ids.long())
    total = ((p[:, 0] + p[:, 4]) + (p[:, 2] + p[:, 6])) + (
        (p[:, 1] + p[:, 5]) + (p[:, 3] + p[:, 7])
    )
    return p / (
        total[:, None] + torch.tensor(1e-15, dtype=torch.float32, device=p.device)
    )


@needs_gfx950
@pytest.mark.parametrize("kind", ["narrow", "wide", "coarse", "saturated"])
@pytest.mark.parametrize("bias_shift", [0.3, -3.0])
@pytest.mark.parametrize("rows", [1, 13, 104, 4096, 24576])
def test_route_matches_muse_route(kind, bias_shift, rows):
    gen = torch.Generator(device="cuda").manual_seed(rows * 31 + len(kind))
    bias = torch.randn(EXPERTS, device="cuda", generator=gen) * 0.05 + bias_shift
    bias = (torch.round(bias * 16) / 16 if kind == "coarse" else bias).float()
    logits = _inputs(kind, rows, gen).contiguous()
    weights, ids = muse_route_ops.muse_fused_route(logits, bias)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert bool(((ids >= 0) & (ids < EXPERTS)).all())

    ref_w, ref_i = torch.compile(muse_route, dynamic=True)(logits, bias, TOP_K, C, 1.0)
    scores = torch.compile(lambda t: torch.sigmoid(t * C), dynamic=True)(logits)
    keys = scores + bias
    top9 = torch.topk(keys, TOP_K + 1, dim=-1).values
    tied = (top9[:, :-1] == top9[:, 1:]).any(-1)

    same_i = (ids == ref_i).all(-1)
    same_w = (weights.view(torch.int32) == ref_w.view(torch.int32)).all(-1)
    assert bool((same_i | tied).all()) and bool((same_w | tied).all())
    if bool(tied.any()):
        _, order = torch.sort(keys, dim=-1, descending=True, stable=True)
        stable = order[:, :TOP_K].int()
        assert bool((ids == stable)[tied].all())
        expected = _stable_weights(scores, stable)
        assert bool(
            (weights.view(torch.int32) == expected.view(torch.int32))[tied].all()
        )


@needs_gfx950
def test_route_ignores_nan_rows():
    logits = torch.randn(64, EXPERTS, device="cuda")
    logits[::5, :7] = float("nan")
    logits[::5, 9] = float("inf")
    _, ids = muse_route_ops.muse_fused_route(
        logits.contiguous(), torch.zeros(EXPERTS, device="cuda")
    )
    assert bool(((ids >= 0) & (ids < EXPERTS)).all())


@needs_gfx950
def test_route_rejects_inputs_the_kernel_was_not_written_for():
    ok, bias = torch.zeros(4, EXPERTS, device="cuda"), torch.zeros(
        EXPERTS, device="cuda"
    )
    for logits, b in (
        (ok.bfloat16(), bias),
        (torch.zeros(4, 128, device="cuda"), bias),
        (torch.zeros(EXPERTS, 4, device="cuda").t(), bias),
        (ok, bias.bfloat16()),
        (ok, torch.zeros(128, device="cuda")),
    ):
        with pytest.raises(AssertionError):
            muse_route_ops._route_impl(logits, b)
    muse_route_ops._route_impl(ok, bias)


@needs_gfx950
def test_slot_ones_is_one_persistent_buffer():
    a = muse_route_ops.slot_ones(8, torch.device("cuda", 0))
    b = muse_route_ops.slot_ones(1000, torch.device("cuda", 0))
    assert a.shape == (8, 1) and b.shape == (1000, 1)
    assert a.data_ptr() == b.data_ptr() and bool((b == 1).all())
