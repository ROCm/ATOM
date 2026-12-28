# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
from types import SimpleNamespace

import pytest

from atom.model_ops.fused_moe.config import moe_kernel_token_capacity


@pytest.mark.parametrize(
    "mbt, enable_dpa, dp_size, use_all2all, dp_logical_ratio, expected",
    [
        # DPA + TP MoE: all-gather, topK must cover dp * mbt (GLM-5.2 CI: 16384*4).
        (16384, True, 4, False, 1, 65536),
        # DPA + EP all2all: topK stays on local tokens, keep per-rank mbt.
        (16384, True, 4, True, 1, 16384),
        # No DPA: no gather, capacity stays mbt even if dp_size > 1.
        (16384, False, 4, False, 1, 16384),
        # Simulated DP: gathered width also multiplies dp_logical_ratio.
        (1024, True, 2, False, 2, 4096),
    ],
)
def test_moe_kernel_token_capacity(
    mbt, enable_dpa, dp_size, use_all2all, dp_logical_ratio, expected
):
    cfg = SimpleNamespace(max_num_batched_tokens=mbt, enable_dp_attention=enable_dpa)
    assert (
        moe_kernel_token_capacity(
            cfg,
            dp_size=dp_size,
            use_all2all=use_all2all,
            dp_logical_ratio=dp_logical_ratio,
        )
        == expected
    )
