# SPDX-License-Identifier: MIT
"""The decode-graph capture warms the drafter's target-context KV write at every captured size.

Served D (DP attention, DSpark): the write runs after each graph replay, and its first call at a new row count stalled
every DP rank for 74-280 ms (one stall per first-seen batch size). The capture now calls it once at each size, outside
the recording. CPU only: the runner's gate on stand-ins.
"""

import types

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def mr():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


class _Drafter:
    def __init__(self, captures_aux=True, duplicates=False, warmable=True):
        self._captures_aux = captures_aux
        self.draft_kv_duplicates_propose = duplicates
        self.draft_kv_warmable = warmable
        self.calls = []

    def compute_draft_kv(self, positions, hidden_states, next_token_ids):
        self.calls.append((positions, hidden_states, next_token_ids))


def _runner(drafter, producer=False):
    return types.SimpleNamespace(
        drafter=drafter,
        tokenID_processor=types.SimpleNamespace(is_pd_producer=producer),
    )


def _stage(monkeypatch, mr, world_size=1, last=True):
    monkeypatch.setattr(
        mr,
        "get_pp_group",
        lambda: types.SimpleNamespace(world_size=world_size, is_last_rank=last),
    )


def test_dspark_consumer_warms(mr, monkeypatch):
    _stage(monkeypatch, mr)
    assert mr.ModelRunner._draft_kv_warm_supported(_runner(_Drafter()), False)


@pytest.mark.parametrize(
    "drafter, producer, tr_hybrid",
    [
        (None, False, False),  # no drafter
        (
            _Drafter(captures_aux=False),
            False,
            False,
        ),  # no aux taps: compute_draft_kv returns at once
        (
            _Drafter(duplicates=True),
            False,
            False,
        ),  # EAGLE: the write is propose's own first step
        (
            _Drafter(warmable=False),
            False,
            False,
        ),  # the K3.1 window ring: its write takes the step's staged plan
        (_Drafter(), True, False),  # a PD producer: no decode graphs to serve
        (_Drafter(), False, True),  # TR hybrid: no whole-forward decode graph
    ],
)
def test_no_warm_where_no_decode_write(mr, monkeypatch, drafter, producer, tr_hybrid):
    _stage(monkeypatch, mr)
    assert not mr.ModelRunner._draft_kv_warm_supported(
        _runner(drafter, producer), tr_hybrid
    )


def test_no_warm_on_a_non_last_pp_stage(mr, monkeypatch):
    _stage(monkeypatch, mr, world_size=2, last=False)
    assert not mr.ModelRunner._draft_kv_warm_supported(_runner(_Drafter()), False)
