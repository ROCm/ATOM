# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which FP8 weights a sync may requantise in place: MXFP8 only on a linear
held as native 1x32 FP8."""

from types import SimpleNamespace

from atom.rollout.reload_policy import FP8_REQUANTISERS, requantises_in_place


def test_mxfp8_linear_is_requantised():
    linear = SimpleNamespace(native_a8_group_rows=1)
    assert "per_1x32" in FP8_REQUANTISERS
    assert requantises_in_place(linear, "per_1x32")


def test_per_1x32_without_native_rows_is_refused():
    # An MoE (gate/up-interleaved MXFP8 experts) or an MXFP4 linear.
    assert not requantises_in_place(SimpleNamespace(), "per_1x32")
    assert not requantises_in_place(
        SimpleNamespace(native_a8_group_rows=32), "per_1x32"
    )


def test_other_schemes_are_unchanged():
    module = SimpleNamespace()
    for name in ("per_1x128", "per_Tensor", "per_Token"):
        assert requantises_in_place(module, name)
    assert not requantises_in_place(module, "No")
    assert not requantises_in_place(module, None)
