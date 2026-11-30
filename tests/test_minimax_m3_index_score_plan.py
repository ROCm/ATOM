"""MiniMax-M3 decode indexer: the FlyDSL scorer's plan rows are stored by the step's first call and loaded by its
later calls with the same tensors, never across steps, shapes, captures or other tensors (CPU only; aiter's plan API
is faked)."""
import types

import pytest
import torch

from atom.model_ops.minimax_m3 import index_topk as it


class _Step:
    """A step's decode metadata (the plan owner)."""


@pytest.fixture
def fake_api(monkeypatch):
    made = []

    def rows(batch, max_block):
        return 1000 + batch * (-(-max_block // 128) + 1)

    def buffer(batch, max_block, device):
        made.append((batch, max_block))
        return torch.empty(rows(batch, max_block), 160, dtype=torch.int32)  # host memory: no GPU here

    monkeypatch.setattr(it, "_aiter_score_plan_api", lambda: (rows, buffer))
    monkeypatch.setattr(it, "_SCORE_PLAN_BUFFERS", {})
    return made


def _call(owner, seq_lens, bt, max_block=8193, ql=8, heads=4):
    idx_q = torch.empty(seq_lens.shape[0] * ql, heads, 128)
    return it._score_plan_kwargs(owner, idx_q, bt, seq_lens, max_block, ql)


def _tensors(batch, blocks=8193):
    return torch.zeros(batch, dtype=torch.int32), torch.zeros(batch, blocks, dtype=torch.int32)


def test_store_then_load_in_a_step(fake_api):
    sl, bt = _tensors(13)
    step = _Step()
    first = _call(step, sl, bt)
    assert first["plan_mode"] == "store"
    for _ in range(5):
        later = _call(step, sl, bt)
        assert later["plan_mode"] == "load" and later["plan"] is first["plan"]


def test_new_step_stores_again(fake_api):
    sl, bt = _tensors(13)
    s1, s2 = _Step(), _Step()
    assert _call(s1, sl, bt)["plan_mode"] == "store"
    assert _call(s1, sl, bt)["plan_mode"] == "load"
    # the next step (same tensors, new lengths inside): its first call plans again
    assert _call(s2, sl, bt)["plan_mode"] == "store"


def test_no_owner_or_no_api_plans(monkeypatch, fake_api):
    sl, bt = _tensors(4)
    assert _call(None, sl, bt) == {}
    monkeypatch.setattr(it, "_aiter_score_plan_api", lambda: None)
    assert _call(_Step(), sl, bt) == {}


def test_other_tensors_in_a_step_fall_back(fake_api):
    sl, bt = _tensors(13)
    sl2, bt2 = _tensors(13)
    step = _Step()
    assert _call(step, sl, bt)["plan_mode"] == "store"
    # another call's tensors with the same shape: it plans, and so does every later call of that shape
    assert _call(step, sl2, bt2) == {}
    assert _call(step, sl, bt) == {}
    assert _call(step, sl2, bt2) == {}


def test_bucket_change_keeps_its_own_rows(fake_api):
    sl13, bt13 = _tensors(13)
    sl16, bt16 = _tensors(16)
    step = _Step()
    a = _call(step, sl13, bt13)
    b = _call(step, sl16, bt16)
    assert a["plan_mode"] == b["plan_mode"] == "store"
    assert a["plan"] is not b["plan"]
    assert _call(step, sl13, bt13)["plan"] is a["plan"]
    assert _call(step, sl16, bt16)["plan"] is b["plan"]


def test_capture_records_its_own_store(monkeypatch, fake_api):
    sl, bt = _tensors(8)
    step = _Step()
    assert _call(step, sl, bt)["plan_mode"] == "store"  # warm-up, eager
    assert _call(step, sl, bt)["plan_mode"] == "load"
    # the capture shares the metadata: its first call must store (it is what the graph replays)
    monkeypatch.setattr(it.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(it.torch.cuda, "current_stream", lambda device=None: types.SimpleNamespace(cuda_stream=7))
    import contextlib

    import aiter.utility.graph_alloc as ga

    pools = []
    monkeypatch.setattr(ga, "persistent_alloc", lambda device: pools.append(device) or contextlib.nullcontext())
    gpu = torch.device("cuda", 0)
    idx_q = types.SimpleNamespace(device=gpu, shape=(64, 4, 128))
    first = it._score_plan_kwargs(step, idx_q, bt, sl, 8193, 8)
    assert first["plan_mode"] == "store"
    assert it._score_plan_kwargs(step, idx_q, bt, sl, 8193, 8)["plan_mode"] == "load"
    assert pools == [gpu]  # the capture's buffer came from the persistent pool, once


def test_rows_follow_the_scorers_block_bound(fake_api):
    # the scorer's bound is min(plane width, table width): the rows must be sized for it
    sl, bt = _tensors(4, blocks=1000)
    out = _call(_Step(), sl, bt, max_block=8193)
    assert out["plan"].shape[0] == 1000 + 4 * (-(-1000 // 128) + 1)
    assert fake_api[-1] == (4, 1000)


def test_decode_entry_takes_the_owner():
    import inspect

    assert "plan_step_owner" in inspect.signature(it.minimax_m3_index_topk_decode).parameters
