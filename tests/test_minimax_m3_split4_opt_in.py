# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's opt-in to aiter's four-GPU index scorer (split4) and its fused
top-16: only natively and only on an aiter that takes the keywords."""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    """index_topk; on a host without a usable AITER (the CPU job) against its
    stand-ins."""
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.index_topk")


def _aiter_9217(q, d, s, *a, split4=False, **kw):
    pass


def _aiter_9258(q, d, s, *a, split4=False, split4_min_reqs=None, **kw):
    pass


def _old_aiter(q, d, s, *a, cp_world=1, cp_rank=0, **kw):
    pass


@pytest.fixture
def plugin(monkeypatch, m):
    from atom.plugin import prepare

    state = {"on": False}
    monkeypatch.setattr(prepare, "is_plugin_mode", lambda: state["on"])
    m._split4_kwargs.cache_clear()
    m._split4_topk_op.cache_clear()
    yield state
    m._split4_kwargs.cache_clear()
    m._split4_topk_op.cache_clear()


@pytest.mark.parametrize(
    "fn,long_model,plugin_on,expected",
    [
        (_aiter_9258, True, False, {"split4": True, "split4_min_reqs": 16}),
        (_aiter_9258, False, False, {"split4": True}),
        (_aiter_9217, True, False, {"split4": True}),
        (_old_aiter, True, False, {}),
        (len, True, False, {}),
        (_aiter_9258, True, True, {}),
    ],
)
def test_split4_kwargs(m, plugin, fn, long_model, plugin_on, expected):
    plugin["on"] = plugin_on
    assert m._split4_kwargs(fn, long_model) == expected


class _Scorer:
    nvfp4, max_block = True, 1536


def test_fused_top16_hook(m, plugin, monkeypatch):
    import torch

    seen = {}

    def op(
        *,
        idx_q,
        k_data,
        k_scale,
        block_table,
        seq_lens,
        S,
        H,
        sm_scale,
        max_block,
        topk_idx,
        init_blocks,
        local_blocks,
        min_reqs,
    ):
        # keyword-only, as aiter#9258's names: a positional call or a renamed
        # argument fails here
        seen.update(S=S, H=H, max_block=max_block, topk_idx=topk_idx is q)
        seen.update(init=init_blocks, local=local_blocks, min_reqs=min_reqs)
        return True

    ops = type("Ops", (), {"minimax_m3_index_split4_topk": staticmethod(op)})
    monkeypatch.setattr(m, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(m, "_check_uniform_decode", lambda *a: 8)
    monkeypatch.setattr(m, "nvfp4_page_views", lambda c: (c, c))
    q = torch.zeros(8, 1, 128)
    args = (q, q, q, torch.zeros(1, dtype=torch.int32), 1000, 1, 1.0, 8)
    assert m.minimax_m3_index_split4_topk_decode(*args, _Scorer(), q, 1, 2)
    assert seen == {
        "S": 8,
        "H": 1,
        "max_block": 1536,
        "topk_idx": True,
        "init": 1,
        "local": 2,
        "min_reqs": m.SPLIT4_TOPK_LONG_MIN_REQS,
    }
    # declined before aiter: no bound on the scorer record, not NVFP4, plugin mode
    nobound = type("S", (), {"nvfp4": True})()
    assert not m.minimax_m3_index_split4_topk_decode(*args, nobound, q, 1, 2)
    plugin["on"] = True
    m._split4_topk_op.cache_clear()
    assert not m.minimax_m3_index_split4_topk_decode(*args, _Scorer(), q, 1, 2)
    # an aiter whose entry lacks the keywords is not called
    plugin["on"] = False
    m._split4_topk_op.cache_clear()
    ops.minimax_m3_index_split4_topk = staticmethod(lambda *a: True)
    assert not m.minimax_m3_index_split4_topk_decode(*args, _Scorer(), q, 1, 2)


class _Uninspectable:
    """A callable whose signature cannot be read (``inspect`` raises)."""

    __signature__ = property(lambda self: (_ for _ in ()).throw(ValueError()))

    def __call__(self, *a, **kw):
        raise AssertionError("must not be called")


@pytest.mark.parametrize("entry", [_Uninspectable(), lambda idx_q, k_data: True])
def test_fused_top16_declines_an_unusable_entry(m, plugin, monkeypatch, caplog, entry):
    ops = type("Ops", (), {"minimax_m3_index_split4_topk": staticmethod(entry)})
    monkeypatch.setattr(m, "flydsl_ops", lambda: ops)
    with caplog.at_level("WARNING", logger="atom"):
        assert m._split4_topk_op() is None
    assert "fused top-16 off" in caplog.text


def test_split4_kwargs_declines_an_uninspectable_scorer(m, plugin):
    assert m._split4_kwargs(_Uninspectable(), True) == {}
