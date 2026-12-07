# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2a's KV plane arguments: a plane the attention reads is never address 0
(``attn_post.check_kv_planes``). A window-only layer's pool is a zero-row view,
whose data_ptr is 0; its keys are all window rows and a masked one reads ring
row 0, so the pool may be 0 there and nowhere else."""

import pytest
from conftest import require_gpu_stack

require_gpu_stack("aiter")
pytest.importorskip("flydsl")

from atom.models.deepseek_v41.mono.kernels import attn_post as k2a

PLANES = {
    "pool": 0x1000,
    "pool_scale": 0x2000,
    "window": 0x3000,
    "window_scale": 0x4000,
}


def test_window_only_layer_takes_no_pool():
    args = dict(PLANES, pool=0, pool_scale=0)
    k2a.check_kv_planes(args, selects=False, kv_fp8=True)


@pytest.mark.parametrize("name", ["pool", "pool_scale"])
def test_selecting_layer_refuses_a_missing_pool(name):
    with pytest.raises(ValueError, match=name):
        k2a.check_kv_planes(dict(PLANES, **{name: 0}), selects=True, kv_fp8=True)


@pytest.mark.parametrize("selects", [False, True])
@pytest.mark.parametrize("name", ["window", "window_scale"])
def test_every_layer_refuses_a_missing_window(name, selects):
    with pytest.raises(ValueError, match=name):
        k2a.check_kv_planes(dict(PLANES, **{name: 0}), selects=selects, kv_fp8=True)


def test_bf16_cache_reads_its_one_pool():
    args = dict(PLANES, pool_scale=0, window=0, window_scale=0)
    k2a.check_kv_planes(args, selects=False, kv_fp8=False)
    with pytest.raises(ValueError, match="pool"):
        k2a.check_kv_planes(dict(args, pool=0), selects=True, kv_fp8=False)
