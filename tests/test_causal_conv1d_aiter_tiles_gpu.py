# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter's tile conv, which Kimi-K3's KDA prefill calls off main's route,
against `causal_conv1d_fn`'s row kernel at Kimi-K3.1's KDA layout: x a transposed column slice wider than the
tokens it covers, a transposed conv pool wider than the window, a fresh and a
resumed row, and a padded one."""

import pytest
import torch
from aiter_stub import atom_without_aiter

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="aiter's tile conv needs a GPU"
)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_the_tiles_match_the_row_kernel(state_dtype):
    from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
        causal_conv1d_split_qkv_triton_tile_fn as tile,
    )

    with atom_without_aiter() as load:
        cc = load("atom.model_ops.mamba_ops.causal_conv1d")
    torch.manual_seed(0)
    dev, kd, lens, pad = "cuda", 1536, [300, 1025, 7], 64
    dim, t = 3 * kd, sum(lens)
    fused = torch.randn(t + pad, dim + 512, device=dev, dtype=torch.bfloat16)
    x = fused[:, :dim].transpose(0, 1)  # [dim, t + pad], channel stride 1
    weight = torch.randn(dim, 4, device=dev)
    pool = torch.randn(8, 3 + 3, dim, device=dev).to(state_dtype).transpose(-1, -2)
    qsl = torch.tensor([0, 300, 1325, t], device=dev, dtype=torch.int32)
    slots = torch.tensor([2, 5, cc.PAD_SLOT_ID], device=dev, dtype=torch.int32)
    has = torch.tensor([False, True, True], device=dev)
    got = {}
    for tiles in (False, True):
        states = pool.clone()
        if tiles:
            q, k, v = tile(
                x,
                weight,
                None,
                states,
                qsl,
                kd,
                kd,
                cache_indices=slots,
                has_initial_state=has,
                activation="silu",
            )
        else:
            q, k, v = cc.causal_conv1d_fn(
                x,
                weight,
                None,
                conv_states=states,
                query_start_loc=qsl,
                k_dim_size=kd,
                v_dim_size=kd,
                cache_indices=slots,
                cache_indices_in=slots,
                has_initial_state=has,
                activation="silu",
                metadata=None,
            )
        got[tiles] = [o[:1325].float() for o in (q, k, v)], states
    for a, b in zip(got[True][0], got[False][0]):
        torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(got[True][1], got[False][1], rtol=0, atol=0)
