# SPDX-License-Identifier: MIT
"""CPU-only transport and DP state checks using the production loop methods."""

import ast
import logging
import pickle
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from atom.model_engine.block_table_codec import BlockTableDeltaEncoder
from atom.model_engine.dep4 import dep4_fast_host
from atom.model_engine.sequence import new_block_table
from atom.utils.zmq_push import PushSender


@pytest.fixture(autouse=True)
def opt(monkeypatch):
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setenv("ATOM_SHM_DP_COLLECTIVES", "0")
    monkeypatch.delenv("ATOM_DEP4_FAST_HOST", raising=False)


def _method(file, owner, method, **bindings):
    path = Path(__file__).resolve().parents[1] / "atom/model_engine" / file
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == owner
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    scope = dict(
        torch=torch,
        time=time,
        dep4_fast_host=dep4_fast_host,
        logger=logging.getLogger(),
        **bindings,
    )
    exec(compile(ast.Module([fn], []), str(path), "exec"), scope)  # noqa: S102
    return scope[method]


@pytest.mark.parametrize("on", [False, True])
def test_sync_rewrites_all_peer_bits(monkeypatch, on):
    sync = _method("engine_core.py", "DPEngineCoreProc", "_sync_dp_state")
    core = NS(
        label="rank",
        _shutting_down=False,
        dp_group=object(),
        _dp_slot=None,
        _dp_expired_ids=[],
        scheduler=NS(has_running_decode=lambda: False),
    )
    if on:
        flags = torch.empty(8, device="cpu", dtype=torch.int64)
        core._dp_vote = flags, flags.numpy()
    calls = []

    def reduce(tensor, *, op, group):
        assert group is core.dp_group and op == torch.distributed.ReduceOp.MAX
        assert tensor.dtype == torch.int64 and tensor.device.type == "cpu"
        assert tensor.tolist() == [int(not calls), 0, 0, 0, 0, 0, 0, 0]
        if not calls:
            tensor[:5].fill_(1)
        calls.append(tensor)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert sync(core, True) == (True, True, True, False)
    assert core._dp_group_hidden_work and core.dp_group_decoding
    assert sync(core, False) == (False, False, False, False)
    assert not core._dp_group_hidden_work and not core.dp_group_decoding
    assert (calls[0] is calls[1]) == on
    core._shutting_down = True
    assert sync(core, True, local_held=True) == (True, True, True, False)
    assert len(calls) == 2


@pytest.mark.parametrize("channel,enabled", [(1, True), (1, False), (2, True)])
def test_one_inband_result_frame(monkeypatch, channel, enabled):
    if not enabled:
        monkeypatch.setenv("ATOM_DEP4_FAST_HOST", "0")
    frames = []
    sender = object.__new__(PushSender)
    sender._socket = NS(send=lambda data, flags=0: frames.append(data))
    sender._protocol = (
        pickle.HIGHEST_PROTOCOL
        if channel == 1 and dep4_fast_host()
        else pickle.DEFAULT_PROTOCOL
    )
    data = NS(req_ids=[7], token_ids=[(11, 12)], num_bonus=np.array([1], np.int32))
    sender.send(data)
    (frame,) = frames
    protocol = (
        pickle.HIGHEST_PROTOCOL
        if channel == 1 and enabled
        else pickle.DEFAULT_PROTOCOL
    )
    assert frame == pickle.dumps(data, protocol=protocol)
    received = pickle.loads(memoryview(frame))
    assert received.req_ids == [7] and received.token_ids == [(11, 12)]
    assert received.num_bonus.flags.writeable
    np.testing.assert_array_equal(received.num_bonus, data.num_bonus)


def test_sparse_tails_have_identical_wire_bytes(monkeypatch):
    fast = BlockTableDeltaEncoder()
    monkeypatch.setenv("ATOM_DEP4_FAST_HOST", "0")
    baseline = BlockTableDeltaEncoder()
    assert fast._skip_empty_tails and not baseline._skip_empty_tails
    rows = [new_block_table([i]) for i in range(5)]
    batch = NS(req_ids=list(range(5)), block_tables=rows, total_seqs_num_prefill=0)
    for changes in ([], [], [1, 4], [0], []):
        for i in changes:
            rows[i].append(100 + i)
        assert pickle.dumps(fast.encode(batch)) == pickle.dumps(baseline.encode(batch))
    monkeypatch.setenv("AITER_DEP4_PHASE2", "0")
    monkeypatch.setenv("ATOM_DEP4_FAST_HOST", "1")
    assert not dep4_fast_host()
