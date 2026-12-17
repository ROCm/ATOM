# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ratio verify's startup warmup covers every filter variant a caller can
hand over: `warmup_forms` against `request_filters` on the host, no GPU."""

import itertools

import pytest
import torch

from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    filter_variant,
    warmup_forms,
)


def caller_top_ks(bs):
    """Every kind of top-k `prepare_sample` or a direct caller hands over,
    at several values."""
    yield None
    yield from (1, 20, 256, 257, 5000)
    for values in ([20] * bs, [300] * bs, [20, -1, 300][:bs], [-1, 5000, 7][:bs]):
        yield torch.tensor(values, dtype=torch.int32)


def caller_top_ps(bs):
    yield None
    yield from (0.5, 0.95, 1.0)
    yield torch.full((bs,), 0.9)
    yield torch.tensor([0.9, 1.0, 0.5][:bs])


@pytest.mark.parametrize("bs", [1, 3])
def test_every_filter_form_a_caller_hands_over_is_warmed(bs):
    warmed = {
        filter_variant(request_filters(k, p, 1)) for k, p in warmup_forms(1, "cpu")
    }
    for k, p in itertools.product(caller_top_ks(bs), caller_top_ps(bs)):
        variant = filter_variant(request_filters(k, p, bs))
        assert variant in warmed, (k, p)
