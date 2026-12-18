# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_AQ_LOCAL_REQS: the local AQ launch on its own for TP-local decode steps of
up to N requests (CPU; the stand-ins of test_minimax_m3_aq_local_rows.py).

- N = 4 with ATOM_M3_AQ and ATOM_M3_AQ_LOCAL off: a local step of 1-4 requests of
  8 rows takes the launch, ``max_query_len`` a request's rows, outputs sized by the
  step's rows; an indexer-CP step keeps production's chain (no AQ CP modes).
- N = 2: a 3-request local step keeps production's chain.
- N = 0 (default) with ATOM_M3_AQ off: nothing changes (production's chain).
"""

import pytest
import torch
from test_minimax_m3_aq_local_rows import GATE, NIQ, NQ, HD, QL, RANK, _Chain, _Ext, _impl, _step, am


class _Ext4(_Ext):
    """The extension's AQ module with the 32-row local launch (LOCAL_MAX_REQS 4)."""

    def __init__(self):
        super().__init__(rows_check=True)
        self.LOCAL_MAX_REQS = 4

    def _rows(self, m, niq, batch, max_query_len):
        if not 1 <= batch <= self.LOCAL_MAX_REQS or m != batch * max_query_len:
            return "requests"
        if batch > 1 and max_query_len != QL:
            return "rows a request"
        if m > 32 or (batch == 1 and m > 16) or niq * max_query_len > 32:
            return "rows"
        return None


@pytest.fixture
def hook4(monkeypatch):
    import sys
    import types

    from test_minimax_m3_aq_local_rows import mm

    def install(local_reqs, aq=False, aq_local=False):
        ext, chain = _Ext4(), _Chain()
        ext.aq_local_rows_supported = ext._rows
        monkeypatch.setitem(sys.modules, am.__name__, am)
        monkeypatch.setitem(sys.modules, mm.__name__, mm)
        monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250", chain)
        monkeypatch.setattr(mm, "_minimax_m3_cos_sin_cache", lambda rotary, q: "cos_sin")
        monkeypatch.setattr(am.ext_kernels, "load", lambda name: ext)
        monkeypatch.setattr(am, "get_forward_context", lambda: None)
        monkeypatch.setattr(
            am,
            "get_current_atom_config",
            lambda: types.SimpleNamespace(dcp_config=types.SimpleNamespace(indexer_cp_local_min_ctx=GATE)),
        )
        monkeypatch.setattr(am.envs, "ATOM_M3_CP_SCORE_FLYDSL", True, raising=False)
        monkeypatch.setattr(am.envs, "ATOM_M3_AQ", aq, raising=False)
        monkeypatch.setattr(am.envs, "ATOM_M3_AQ_LOCAL", aq_local, raising=False)
        monkeypatch.setattr(am.envs, "ATOM_M3_AQ_LOCAL_REQS", local_reqs, raising=False)
        return ext, chain

    return install


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_local_step_takes_the_launch_alone(hook4, batch):
    ext, chain = hook4(local_reqs=4)
    impl, md = _impl(batch=batch, local=True)
    _step(impl, batch * QL)
    assert chain.launched == [] and len(ext.launched) == 1
    _, kw = ext.launched[0]
    assert kw["max_query_len"] == QL and kw["local"] is True and kw["scores"] is None
    assert kw["seq_lens"] is md.seq_lens and kw["block_table"] is md.block_table
    ex = kw["exchange"]
    assert tuple(ex["indices"].shape) == (1, batch * QL, 16)
    assert tuple(ex["sparse_bt"].shape) == (batch * QL, 16)
    assert tuple(ex["sparse_ctx"].shape) == (batch * QL,)
    assert ext.asked_local == [(NIQ, RANK, 16, QL, 1, GATE)]


@pytest.mark.parametrize("batch", [1, 2])
def test_cp_step_keeps_production_without_aq(hook4, batch):
    ext, chain = hook4(local_reqs=4)
    impl, _ = _impl(batch=batch, local=False)
    _step(impl, batch * QL)
    assert ext.launched == [] and chain.launched == [(batch * QL, NQ * HD)]


def test_more_requests_than_the_bound_decline(hook4):
    ext, chain = hook4(local_reqs=2)
    impl, _ = _impl(batch=3, local=True)
    _step(impl, 3 * QL)
    assert ext.launched == [] and chain.launched == [(3 * QL, NQ * HD)]
    impl, _ = _impl(batch=2, local=True)
    _step(impl, 2 * QL)
    assert len(ext.launched) == 1


@pytest.mark.parametrize("local", [True, False])
def test_default_is_unchanged(hook4, local):
    ext, chain = hook4(local_reqs=0)
    impl, _ = _impl(batch=1, local=local)
    _step(impl, QL)
    assert ext.launched == [] and chain.launched == [(QL, NQ * HD)]


def test_one_request_cp_step_under_aq_is_unchanged(hook4):
    """ATOM_M3_AQ on: a CP step keeps the AQ's CP launch whatever ATOM_M3_AQ_LOCAL_REQS says."""
    ext, chain = hook4(local_reqs=4, aq=True)
    impl, _ = _impl(batch=1, local=False)
    _step(impl, QL)
    assert chain.launched == [] and len(ext.launched) == 1
    assert "local" not in ext.launched[0][1]
    assert torch.is_tensor(ext.launched[0][1]["scores"])
