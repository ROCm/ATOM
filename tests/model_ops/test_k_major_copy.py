# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("shape", [(2, 1024, 4096), (3, 67, 129)])
def test_k_major_copy_preserves_bf16_bits(shape):
    from atom.model_ops.deepseek_v41.k_major import k_major_copy

    generator = torch.Generator(device="cuda").manual_seed(4313)
    bits = torch.randint(
        -32768, 32768, shape, device="cuda", dtype=torch.int16, generator=generator
    )
    weight = bits.view(torch.bfloat16)
    result = k_major_copy(weight)

    assert result.is_contiguous()
    assert result.data_ptr() != weight.data_ptr()
    assert result.dtype == weight.dtype
    assert torch.equal(result.view(torch.int16), bits.transpose(1, 2))
