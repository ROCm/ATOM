# SPDX-License-Identifier: MIT
"""The last published block becomes readable without another model forward."""

import ast
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import stubbed_aiter
from test_dp_idle_when_blocked import Loop
from test_umbp_fabric_lifecycle import FakeEvent, owner  # noqa: F401 - fixture
from test_umbp_l1_pool import FakeL1, make_pool, toks

from atom.kv_transfer.pool.umbp.pool import UmbpBlockPool
from atom.model_engine.block_pool import BlockPool

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore


def engine(pool):
    proc = EngineCore.__new__(EngineCore)
    proc._is_rl_weights_offloaded = False
    proc._last_requested_pool_progress = 0
    proc.scheduler = SimpleNamespace(block_manager=SimpleNamespace(kv=pool))
    proc.runner_mgr = SimpleNamespace(
        call_func=Mock(side_effect=lambda *a, **k: time.monotonic_ns())
    )
    return proc


@pytest.mark.parametrize("owner", ["fabric"], indirect=True)
@pytest.mark.parametrize("late_release", [False, True])
def test_dp_idle_commits_final_apply_only_after_the_owner_event(
    owner, monkeypatch, late_release  # noqa: F811 - imported pytest fixture
):
    memory, _ = owner
    client = FakeL1()
    pool = make_pool(client, "owner", 4, grant_batch=1)
    slot = pool.pop()
    pool.allocate(slot)
    committed = threading.Event()

    def commit(pool_id, stamp, **kwargs):
        client.commit(pool_id, stamp)
        committed.set()

    memory._client.commit.side_effect = commit
    old_stamp = memory.writes_issued()
    assert committed.wait(1)
    committed.clear()
    pool.publish(slot, 101, toks(1, 2, 3, 4))
    pool.flush()  # Final postprocess is later than the last forward's event.
    assert pool.owner_progress_stamp > old_stamp
    assert not client._readable("owner", slot)

    final_event = FakeEvent()
    monkeypatch.setattr(torch.cuda, "Event", lambda: final_event)
    deferred = {1: object()} if late_release else {}
    scheduler = SimpleNamespace(
        block_manager=SimpleNamespace(
            kv=pool, complete_previous_checkpoint_batch=lambda: None
        ),
        deferred_free_blocks=deferred,
        waiting=[],
        is_finished=lambda: not deferred,
        has_forward_work=lambda: False,
    )
    loop = Loop(scheduler, enabled=True, shutdown_at=2)
    proc = loop.proc
    proc._last_requested_pool_progress = 0

    def record(name, applied, *, wait_out):
        assert name == "record_kv_pool_progress" and wait_out
        assert applied == pool.owner_progress_stamp
        if late_release:
            assert client.pools["owner"]["state"][slot] == "C"
        return memory.writes_issued()

    proc.runner_mgr = SimpleNamespace(call_func=Mock(side_effect=record))

    def cleanup():
        pool.free(slot)  # The last completion only queues this Release.
        deferred.clear()

    proc._advance_idle_kv_transfer = cleanup
    assert loop.run(monkeypatch) == ["exit"]  # No real or dummy forward.
    proc.runner_mgr.call_func.assert_called_once()
    assert not committed.wait(0.03)
    assert not client._readable("owner", slot)
    final_event.set()
    assert committed.wait(1)
    assert client._readable("owner", slot)
    assert client.pools["owner"]["committed"] >= pool.owner_progress_stamp


@pytest.mark.parametrize("split", [False, True])
def test_fetch_disabled_still_advances_and_repeated_idle_does_not_send(split):
    client = FakeL1()
    pool = make_pool(client, "owner", 4, grant_batch=1)
    pool.shares_content = False
    slot = pool.pop()
    pool.allocate(slot)
    pool.publish(slot, 101, toks(1, 2, 3, 4))
    exposed = UmbpBlockPool(BlockPool(2), pool, 2) if split else pool
    proc = engine(exposed)
    proc._advance_pool_before_idle()
    first = exposed.owner_progress_stamp
    proc._advance_pool_before_idle()
    proc.runner_mgr.call_func.assert_called_once()
    pool.free(slot)
    proc._advance_pool_before_idle()
    assert exposed.owner_progress_stamp > first
    assert proc.runner_mgr.call_func.call_count == 2


def test_local_or_offloaded_pool_does_not_flush_or_rpc():
    for pool, offloaded in [(BlockPool(4), False), (Mock(), True)]:
        pool.flush = Mock()
        proc = engine(pool)
        proc._is_rl_weights_offloaded = offloaded
        proc._advance_pool_before_idle()
        pool.flush.assert_not_called()
        proc.runner_mgr.call_func.assert_not_called()


def test_failed_owner_confirmation_keeps_metadata_dirty():
    pool = make_pool(FakeL1(), "owner", 4, grant_batch=1)
    slot = pool.pop()
    pool.allocate(slot)
    pool.publish(slot, 101, toks(1, 2, 3, 4))
    proc = engine(pool)
    proc.runner_mgr.call_func.side_effect = [None, time.monotonic_ns() + 10**9]
    with pytest.raises(RuntimeError, match="owner event"):
        proc._advance_pool_before_idle()
    assert proc._last_requested_pool_progress == 0
    proc._advance_pool_before_idle()
    assert proc._last_requested_pool_progress == pool.owner_progress_stamp


def test_runner_records_on_its_device_without_creating_a_provider():
    # Execute the real small method without importing the GPU model stack.
    path = Path(__file__).resolve().parents[1] / "atom/model_engine/model_runner.py"
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if getattr(n, "name", "") == "ModelRunner"
    )
    method = next(
        n for n in cls.body if getattr(n, "name", "") == "record_kv_pool_progress"
    )
    active = []

    @contextmanager
    def device(value):
        active.append(value)
        yield
        active.pop()

    def record():
        assert active == ["owner-device"]
        return 21

    scope = {"torch": SimpleNamespace(cuda=SimpleNamespace(device=device))}
    exec(  # noqa: S102 -- execute only the checked-in method under test
        compile(ast.Module([method], []), str(path), "exec"), scope
    )
    progress = scope["record_kv_pool_progress"]
    runner = SimpleNamespace(
        _kv_pool_memory_provider=SimpleNamespace(
            shares_blocks=True, writes_issued=record
        ),
        device="owner-device",
    )
    assert progress(runner, 20) == 21
    with pytest.raises(RuntimeError, match="did not cover"):
        progress(runner, 22)
    # V4.1 owns its arena through the provider, with no legacy kv_cache field.
    runner._kv_pool_memory_provider.writes_issued = lambda: None
    with pytest.raises(RuntimeError, match="did not cover"):
        progress(runner, 20)
    runner._kv_pool_memory_provider = None
    with pytest.raises(RuntimeError, match="no resident"):
        progress(runner, 20)


def test_pp_idle_progress_is_forwarded_once_after_flushing_the_head():
    with stubbed_aiter():
        from atom.model_engine.pp_engine_core import PPEngineCoreProc
    from atom.distributed.pp_transport import PPPoolProgress

    pool = make_pool(FakeL1(), "pp", 4, grant_batch=1)
    slot = pool.pop()
    pool.allocate(slot)
    pool.publish(slot, 101, toks(1, 2, 3, 4))
    proc = PPEngineCoreProc.__new__(PPEngineCoreProc)
    proc.__dict__.update(engine(pool).__dict__)
    sent = []

    def send(marker):
        assert marker.stamp == pool.owner_progress_stamp
        proc.runner_mgr.call_func.assert_called_with(
            "record_kv_pool_progress", marker.stamp, wait_out=True
        )
        sent.append(marker)

    proc.pp_transport = SimpleNamespace(send_metadata=send)
    proc._advance_pool_before_idle()
    proc._advance_pool_before_idle()
    assert sent == [PPPoolProgress(pool.owner_progress_stamp)]
