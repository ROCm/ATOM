# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill SWA window fusion: ring boundaries published to the device."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("fused", [False, True])
def test_zero_floor_resume_publishes_cached_boundaries_only_when_fused(device, fused):
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    geo = V41PoolGeometry(1, (), 32, 4, 512, 32, kv_dtype="fp8", layer_ratios=(0,))
    cache = PagedAttentionCache(
        geo, 4, 5, device, max_tokens=8, fuse_norm_prefill=fused
    )

    def publish(floors, cached, decode=False):
        step = SimpleNamespace(
            request_floors=np.array(floors, dtype=np.int32),
            request_cached_until=np.array(cached, dtype=np.int32),
            positions=torch.zeros(8, dtype=torch.int32, device=device),
            decode=decode,
        )
        cache.publish_replay_layout(step, 4)
        return step

    step = publish([0, 0], [16, 0])
    if fused:
        assert step.swa_replay_start.tolist() == [0, 0, 0, 0]
        # A resume from position zero still needs the commit boundary: keeping
        # the five-row shared zero buffer would overwrite already-cached rows.
        # The fused producer indexes by padded query row, so the rows pad.
        assert step.swa_cached_until.tolist() == [16, 0, 0, 0]
    else:
        # Without the fused producer the cache's shared zeros stay, as before.
        zeros = cache._replay_start_zeros(4)
        assert step.swa_replay_start is zeros
        assert step.swa_cached_until is zeros
        assert not zeros.any()
    # Nonzero floors: the fused rows pad to the step width, the others keep the
    # request-count upload.
    step = publish([3, 0], [16, 0])
    expected = [3, 0, 0, 0] if fused else [3, 0]
    assert step.swa_replay_start.tolist() == expected
    assert step.swa_cached_until.tolist() == [16, 0, 0, 0][: len(expected)]
    # A decode step keeps the zeros.
    step = publish([3, 0], [16, 0], decode=True)
    assert not step.swa_replay_start.any() and not step.swa_cached_until.any()
