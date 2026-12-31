# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which kernel serves a prefill over MiniMax-M3's NVFP4 K/V pool in a GPU test."""

import pytest


def route_prefill(monkeypatch, kernel):
    """Send the test's prefills of any length to aiter's ``reuse`` kernel as ATOM calls it
    (aiter runs v2 on grids as small as a test's) or to its v3 (``reuse-v3``); ``paged``
    changes nothing. Returns a list that grows by one a launch of the reuse kernel, for the
    test to check: an unserved shape falls back to the paged decode without a word.

    Skips only with an aiter that does not have the kernel, as ATOM finds out itself; one
    whose kernel does not import raises."""
    from atom.model_ops.minimax_m3 import sparse_attn_nvfp4

    launches = []
    if kernel == "paged":
        return launches
    module = sparse_attn_nvfp4.reuse_prefill_module()
    if module is None:
        pytest.skip("this aiter has no pa_sparse_prefill (ROCm/aiter#8459)")
    run = module.pa_sparse_prefill_nvfp4

    def launch(*args, **kwargs):
        launches.append(kwargs["impl"])
        return run(*args, **kwargs)

    monkeypatch.setattr(module, "pa_sparse_prefill_nvfp4", launch)
    monkeypatch.setattr(sparse_attn_nvfp4, "REUSE_PREFILL_MIN_ROWS", 1)
    if kernel == "reuse-v3":
        call = {"impl": "v3", "tile_rows": 8, "v3": {"min_ctas": 0}}
        monkeypatch.setattr(module, "M31_PREFILL_CALL", call)
    return launches
