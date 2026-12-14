# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 mono's build plan (``mono.build_plan.M3Plan``): an n-token step
names a sparse layer kernel of each kind the layers take and, with a mono
dense prefix, the dense layers' kernels; each key carries the plan's bound
constants."""

import pytest
from conftest import require_gpu_stack

require_gpu_stack("aiter")
pytest.importorskip("flydsl")

from atom.models.minimax_m3.mono.build_plan import M3Plan
from atom.models.minimax_m3.mono.config import TP, IndexHeads
from atom.models.minimax_m3.mono.kernels.dense_post import DensePostBuild
from atom.models.minimax_m3.mono.kernels.post_attn import K4Build
from atom.models.minimax_m3.mono.kernels.pre_attn import K1Build


def _plan(index_topks=(True, False), dense_swiglu=(1.702, 1.0, 7.0)):
    return M3Plan(
        npes=TP, sm_scale=0.088, eps=1e-6, route_scale=2.5, shared_weight=0.75,
        swiglu_limit=7.0, init_blocks=1, local_blocks=2,
        index_heads=IndexHeads(TP, 1), index_topks=index_topks, timeline=False,
        debug=True, nvfp4=False, attn_mxfp8=True, fused_shared=True,
        dense_swiglu=dense_swiglu,
    )  # fmt: skip


def test_a_step_names_each_sparse_kind_and_the_dense_kernels():
    plan = _plan()
    keys = plan.kernels(4)
    k4 = [k for k in keys if isinstance(k, K4Build)]
    assert {k.index_topk for k in k4} == {True, False}
    assert all(k.tokens == 4 and k.fuse_k1 and k.index_own == 1 for k in k4)
    dense = plan.dense_keys(4)
    assert set(keys) == {*k4, *dense}
    assert dense.pre0.plain_norm and not dense.pre.plain_norm
    assert dense.pre0.dense and dense.pre0.index_heads == 1
    assert isinstance(dense.post, DensePostBuild) and dense.post.index_heads == TP
    assert all(isinstance(k, K1Build) for k in (dense.pre0, dense.pre))


def test_a_prefix_on_its_original_modules_names_no_dense_kernel():
    plan = _plan(index_topks=(True,), dense_swiglu=None)
    assert plan.dense_keys(4) is None
    assert plan.kernels(4) == (plan.k4_key(4, True),)
