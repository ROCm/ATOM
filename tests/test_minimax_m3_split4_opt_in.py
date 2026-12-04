# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's NVFP4 decode scorer call opts in to aiter's four-GPU split4
(ROCm/aiter#9217) only when aiter's scorer takes the keyword and ATOM runs
natively; an older aiter and the plugin bridges keep the one-GPU scorer."""

import pytest

pytest.importorskip("triton", reason="index_topk defines @triton.jit kernels")

from atom.model_ops.minimax_m3 import index_topk as m


def _new_aiter(idx_q, k_data, k_scale, *args, split4=False, **kwargs):
    return split4


def _old_aiter(idx_q, k_data, k_scale, *args, cp_world=1, cp_rank=0, **kwargs):
    return None


@pytest.fixture
def plugin(monkeypatch):
    from atom.plugin import prepare

    state = {"on": False}
    monkeypatch.setattr(prepare, "is_plugin_mode", lambda: state["on"])
    m._split4_kwargs.cache_clear()
    yield state
    m._split4_kwargs.cache_clear()


def test_native_with_new_aiter_opts_in(plugin):
    assert m._split4_kwargs(_new_aiter) == {"split4": True}


def test_older_aiter_keeps_the_call_unchanged(plugin):
    assert m._split4_kwargs(_old_aiter) == {}


def test_plugin_mode_keeps_the_one_gpu_scorer(plugin):
    plugin["on"] = True
    assert m._split4_kwargs(_new_aiter) == {}


def test_uninspectable_callable_keeps_the_call_unchanged(plugin):
    assert m._split4_kwargs(len) == {}
    assert m._split4_kwargs(object()) == {}


def _min_reqs_aiter(
    idx_q, k_data, k_scale, *args, split4=False, split4_min_reqs=None, **kwargs
):
    return split4, split4_min_reqs


def test_long_model_starts_split4_at_16_requests(plugin):
    assert m._split4_kwargs(_min_reqs_aiter, True) == {
        "split4": True,
        "split4_min_reqs": m.SPLIT4_LONG_MIN_REQS,
    }


def test_short_model_keeps_aiters_request_bound(plugin):
    assert m._split4_kwargs(_min_reqs_aiter, False) == {"split4": True}


def test_aiter_without_min_reqs_keeps_its_bound_on_a_long_model(plugin):
    assert m._split4_kwargs(_new_aiter, True) == {"split4": True}


def test_plugin_mode_ignores_a_long_model(plugin):
    plugin["on"] = True
    assert m._split4_kwargs(_min_reqs_aiter, True) == {}


class _Scorer:
    nvfp4 = True
    max_block = 1536


def test_fused_top16_needs_aiters_op(plugin, monkeypatch):
    m._split4_topk_op.cache_clear()
    monkeypatch.setattr(m, "_split4_topk_op", lambda: None)
    assert (
        m.minimax_m3_index_split4_topk_decode(
            None, None, None, None, 0, 1, 1.0, 8, _Scorer(), None, 0, 0
        )
        is False
    )


def test_fused_top16_off_in_plugin_mode(plugin, monkeypatch):
    plugin["on"] = True
    m._split4_topk_op.cache_clear()
    try:
        assert m._split4_topk_op() is None
    finally:
        m._split4_topk_op.cache_clear()


def test_fused_top16_passes_the_long_model_bound(plugin, monkeypatch):
    import torch

    seen = {}

    def op(*args, **kwargs):
        seen.update(kwargs)
        return True

    monkeypatch.setattr(m, "_split4_topk_op", lambda: op)
    monkeypatch.setattr(m, "_check_uniform_decode", lambda *a: 8)
    monkeypatch.setattr(m, "_fp4_index_ops", lambda s: (lambda c: (c, c), None, None))
    q = torch.zeros(8, 1, 128)
    assert m.minimax_m3_index_split4_topk_decode(
        q, q, q, torch.zeros(1, dtype=torch.int32), 1000, 1, 1.0, 8, _Scorer(), q, 1, 2
    )
    assert seen == {
        "init_blocks": 1,
        "local_blocks": 2,
        "min_reqs": m.SPLIT4_TOPK_LONG_MIN_REQS,
    }
