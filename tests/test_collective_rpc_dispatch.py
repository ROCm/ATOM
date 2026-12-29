# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``EngineUtilityHandler`` dispatch for the generic collective RPC.

Three pre-existing hangs are covered here, all with the same shape: a command
that produces no ``UTILITY_RESPONSE`` leaves ``broadcast_utility_command_sync``
blocked on its 300s queue get, so the caller learns "timeout" and never the
cause.

- an unrecognised command was logged and dropped
- ``update_weights`` never answered, so it could only ever time out
- a handler that raised never answered either, on any command

The opposite mistake is covered too. ``abort_request`` is fire-and-forget, and
answering it anyway leaves a reply nobody asked for on the shared queue, where
the next synchronous caller takes it as its own.

``engine_utility`` must stay importable without a real AITER build, which is why
the wire types live in ``atom.model_engine.collective_rpc`` rather than in
``async_proc``; ``test_dispatch_does_not_need_aiter`` pins that.
"""

import queue
from types import SimpleNamespace

import pytest

from atom.model_engine import engine_utility
from atom.model_engine.collective_rpc import RpcPayload, RpcResult
from atom.model_engine.engine_utility import (
    FIRE_AND_FORGET_UTILITY_CMDS,
    EngineUtilityHandler,
)

# ── harness ────────────────────────────────────────────────────────────────


class _RunnerMgr:
    """Stands in for ``AsyncIOProcManager``."""

    def __init__(self, proc_num=2, replies=None, raises=None):
        self.proc_num = proc_num
        self.calls = []
        self._replies = replies
        self._raises = raises

    def collective_rpc(self, method, payload, timeout=300.0):
        self.calls.append((method, payload, timeout))
        if self._raises is not None:
            raise self._raises
        if self._replies is not None:
            return self._replies
        return [
            RpcResult(payload.request_id, r, value=f"rank{r}")
            for r in range(self.proc_num)
        ]

    def utility_rpc(self, method, payload, timeout=300.0):
        if method == "get_worker_capabilities":
            # Asked once, before the first sync: every runner takes every sync.
            return [
                RpcResult(payload.request_id, r, value={"unavailable": {}})
                for r in range(self.proc_num)
            ]
        self.calls.append((method, payload, timeout))
        if method == "discard_failed_weight_sync":
            return [
                RpcResult(payload.request_id, r, value=True)
                for r in range(self.proc_num)
            ]
        if self._raises is not None:
            raise self._raises
        if self._replies is not None:
            return self._replies
        return [
            RpcResult(payload.request_id, r, value=f"rank{r}")
            for r in range(self.proc_num)
        ]

    def call_func(self, name, *args, wait_out=False):
        self.calls.append((name, args, wait_out))
        return 7


class _Engine:
    _has_pending_utility = True
    _is_rl_weights_offloaded = False
    _weight_sync_fenced = False
    _rl_weights_inconsistent = False

    def prepare_weight_sync(self, deadline):
        pass

    def defer_memory_wake(self, args, tags):
        return False

    def prepare_kv_change(self, *, weights, deadline):
        pass

    def hold_group_command(self, cmd, args):
        return False


def _handler(**kw):
    mgr = _RunnerMgr(**kw)
    out = queue.Queue()
    handler = EngineUtilityHandler(mgr, out, label="test")
    # As process_queue sets it before running any handler.
    handler.engine = _Engine()
    return handler, mgr, out


def _responses(out):
    drained = []
    while not out.empty():
        kind, body = out.get_nowait()
        assert kind == "UTILITY_RESPONSE"
        drained.append(body)
    return drained


def _counts(*updated):
    """One direct-update reply per rank, each with its updated-parameter count."""
    return [RpcResult("u", rank, value=n) for rank, n in enumerate(updated)]


# ── the command is registered and reachable ────────────────────────────────


def test_collective_rpc_is_registered():
    """Without the registry entry the handler is unreachable and every call
    falls into the unknown-command path."""
    assert EngineUtilityHandler._UTILITY_HANDLERS["collective_rpc"] == (
        "_handle_collective_rpc"
    )


def test_every_registered_command_resolves_to_a_real_method():
    """A registry naming a method that does not exist would raise inside the
    busy loop and take the EngineCore down."""
    h, _, _ = _handler()
    for cmd, name in EngineUtilityHandler._UTILITY_HANDLERS.items():
        assert callable(getattr(h, name, None)), f"{cmd} -> {name} is not callable"


def test_it_runs_through_the_real_dispatcher_and_answers():
    h, mgr, out = _handler(proc_num=3)
    h._execute_utility_command("collective_rpc", {"method": "ping", "request_id": "x1"})

    assert [c[0] for c in mgr.calls] == ["ping"]
    body = _responses(out)[0]
    assert body["cmd"] == "collective_rpc"
    assert body["request_id"] == "x1"
    assert body["tp_world_size"] == 3
    assert body["worker_world_size"] == 3
    assert [r["tp_rank"] for r in body["results"]] == [0, 1, 2]
    assert [r["value"] for r in body["results"]] == ["rank0", "rank1", "rank2"]
    assert all(r["error"] is None for r in body["results"])


def test_args_kwargs_barrier_and_timeout_all_reach_the_manager():
    h, mgr, _ = _handler()
    h._handle_collective_rpc(
        {
            "method": "m",
            "request_id": "x2",
            "args": [1, 2],
            "kwargs": {"k": "v"},
            "barrier": True,
            "timeout": 12.5,
        }
    )
    method, payload, timeout = mgr.calls[0]
    assert method == "m"
    assert isinstance(payload, RpcPayload)
    assert payload.args == (1, 2)  # list in, tuple out: the wire type is frozen
    assert payload.call_kwargs() == {"k": "v"}
    assert payload.barrier is True
    assert timeout == 12.5


def test_omitted_optionals_get_safe_defaults():
    h, mgr, _ = _handler()
    h._handle_collective_rpc({"method": "m", "request_id": "x3"})
    _, payload, timeout = mgr.calls[0]
    assert payload.args == ()
    assert payload.call_kwargs() == {}
    assert payload.barrier is False
    assert timeout == 300.0


# ── failures answer instead of hanging or killing the loop ──────────────────


def test_a_missing_method_or_request_id_answers_with_an_error():
    for args in ({"request_id": "x4"}, {"method": "m"}, {}):
        h, mgr, out = _handler()
        h._handle_collective_rpc(args)
        body = _responses(out)[0]
        assert body.get("error")
        assert mgr.calls == [], "nothing should be broadcast for a malformed request"


def test_a_non_string_method_is_refused_before_the_broadcast():
    """Truthy but not a name: it reached getattr on every TP worker, which
    raises TypeError outside the worker's own error handling."""
    h, mgr, out = _handler()
    h._handle_collective_rpc({"method": 123, "request_id": "x8"})
    (body,) = _responses(out)
    assert body["request_id"] == "x8", "the reply must still reach its caller"
    assert body["error"]
    assert mgr.calls == [], "nothing may reach the workers"


def test_a_non_string_request_id_is_refused_before_the_broadcast():
    """The manager routes replies with the id as a dict key, so an unhashable
    one ended its output thread once the replies came back."""
    h, mgr, out = _handler()
    h._handle_collective_rpc({"method": "m", "request_id": ["x9"]})
    (body,) = _responses(out)
    assert body["error"]
    assert mgr.calls == [], "nothing may reach the workers"


def test_a_raising_manager_is_reported_not_propagated():
    """Raising out of a handler kills the EngineCore busy loop, which takes the
    whole engine with it."""
    h, _, out = _handler(raises=RuntimeError("shm is gone"))
    h._handle_collective_rpc({"method": "m", "request_id": "x5"})
    body = _responses(out)[0]
    assert body["error"] == "RuntimeError: shm is gone"
    assert body["request_id"] == "x5"


def test_per_rank_failures_are_reported_without_losing_the_successes():
    h, _, out = _handler(
        replies=[
            RpcResult("x6", 0, value="fine"),
            RpcResult("x6", 1, error="ValueError: boom"),
        ]
    )
    h._handle_collective_rpc({"method": "m", "request_id": "x6"})
    results = _responses(out)[0]["results"]
    assert results[0]["value"] == "fine" and results[0]["error"] is None
    assert results[1]["error"] == "ValueError: boom"


# ── the three pre-existing hangs ───────────────────────────────────────────


def test_an_unknown_command_answers_instead_of_being_dropped():
    h, _, out = _handler()
    h._execute_utility_command("no_such_command", {})
    body = _responses(out)[0]
    assert body["cmd"] == "no_such_command"
    assert "unknown utility command" in body["error"]


def test_update_weights_now_answers():
    """Previously response-less, so broadcast_utility_command_sync on it could
    only time out. The _shm and _ipc variants always answered."""
    h, _, out = _handler(replies=_counts(4, 4))
    h._execute_utility_command("update_weights", {"named_tensors": []})
    body = _responses(out)[0]
    assert body == {"cmd": "update_weights", "result": 4}


def _draft(args):
    """A draft update: the common command with ``scope="draft"``."""
    return {**args, "scope": "draft"}


# id -> (command, args). A draft case is the policy command plus a scope.
_DIRECT_UPDATE_CASES = {
    "update_weights": (
        "update_weights",
        {"named_tensors": ["t"], "flush_cache": False},
    ),
    "draft-update_weights": ("update_weights", _draft({"named_tensors": ["d"]})),
    "update_weights_shm": (
        "update_weights_shm",
        {"shm_name": "s", "bucket_meta": {"w": 1}},
    ),
    "draft-update_weights_shm": (
        "update_weights_shm",
        _draft({"shm_name": "s", "bucket_meta": {"w": 1}, "expected_names": ["w"]}),
    ),
    "update_weights_ipc": (
        "update_weights_ipc",
        {"ipc_handle": "h", "bucket_meta": {"w": 1}, "is_last": False},
    ),
    "draft-update_weights_ipc": (
        "update_weights_ipc",
        _draft(
            {
                "ipc_handle": "h",
                "bucket_meta": {"w": 1},
                "is_last": False,
                "expected_names": ["w"],
            }
        ),
    ),
    "receive_weights_rdma": (
        "receive_weights_rdma",
        {"group_name": "g", "version": 3},
    ),
}
_DIRECT_UPDATES = [
    pytest.param(cmd, args, id=case)
    for case, (cmd, args) in _DIRECT_UPDATE_CASES.items()
]
_DIRECT_UPDATE_CALLS = {
    "update_weights": ("update_weights", (["t"], False)),
    "draft-update_weights": ("update_draft_weights", (["d"], True)),
    "update_weights_shm": ("update_weights_from_shm", ("s", {"w": 1}, True)),
    "draft-update_weights_shm": (
        "update_draft_weights_from_shm",
        ("s", {"w": 1}, True),
    ),
    "update_weights_ipc": ("update_weights_from_ipc", ("h", {"w": 1}, False, None)),
    "draft-update_weights_ipc": (
        "update_draft_weights_from_ipc",
        ("h", {"w": 1}, False, None),
    ),
    "receive_weights_rdma": ("receive_weights_rdma", ("g", 3)),
}


@pytest.mark.parametrize("case", list(_DIRECT_UPDATE_CASES))
def test_a_direct_update_runs_on_every_rank(case):
    """call_func waited on rank 0's answer alone, so every other rank's outcome
    went unheard."""
    cmd, args = _DIRECT_UPDATE_CASES[case]
    h, mgr, out = _handler(replies=_counts(4, 4, 4))
    h._execute_utility_command(cmd, args)

    ((method, payload, _),) = mgr.calls
    assert (method, payload.args) == _DIRECT_UPDATE_CALLS[case]
    # By name: appended to the arguments, it reached whichever parameter came
    # last in each runner method.
    expected = {"require_full": False}
    if case in ("draft-update_weights_shm", "draft-update_weights_ipc"):
        expected["expected_names"] = ["w"]
    if cmd == "receive_weights_rdma":
        expected["committed_version"] = None
    assert payload.call_kwargs() == expected
    assert _responses(out) == [{"cmd": cmd, "result": 4}]


@pytest.mark.parametrize(
    ("case", "barrier"),
    [
        ("update_weights", False),
        ("draft-update_weights", False),
        ("update_weights_shm", True),
        ("draft-update_weights_shm", True),
        ("update_weights_ipc", True),
        ("draft-update_weights_ipc", True),
        ("receive_weights_rdma", False),
    ],
)
def test_the_shared_buffer_updates_keep_their_barrier(case, barrier):
    """Shared-buffer updates explicitly wait until every TP rank has read it."""
    h, mgr, _ = _handler(replies=_counts(4, 4))
    h._execute_utility_command(*_DIRECT_UPDATE_CASES[case])
    ((_, payload, _),) = mgr.calls
    assert payload.barrier is barrier


@pytest.mark.parametrize(
    "cmd",
    ["update_draft_weights", "update_draft_weights_shm", "update_draft_weights_ipc"],
)
def test_there_is_no_separate_draft_update_command(cmd):
    """``scope="draft"`` on the common commands is the only way to say draft."""
    assert cmd not in engine_utility.WEIGHT_UPDATE_UTILITY_CMDS
    assert cmd not in engine_utility.EngineUtilityHandler._UTILITY_HANDLERS


@pytest.mark.parametrize(("cmd", "args"), _DIRECT_UPDATES)
def test_ranks_that_updated_different_counts_are_an_error(cmd, args):
    """Every rank is sent the same tensors. One that updated fewer skipped a
    tensor its peers wrote -- a shape it could not shard, say -- and still
    returned normally, so no rank failed and rank 0's count read as success."""
    h, _, out = _handler(replies=_counts(4, 3))
    h._execute_utility_command(cmd, args)

    assert _responses(out) == [
        {
            "cmd": cmd,
            "error": "TP ranks updated different numbers of parameters: "
            "rank 0 updated 4, rank 1 updated 3",
        }
    ]
    assert h.runner_mgr.calls[-1][0] == "discard_failed_weight_sync"


@pytest.mark.parametrize(("cmd", "args"), _DIRECT_UPDATES)
def test_a_direct_update_that_fails_on_a_nonzero_rank_is_an_error(cmd, args):
    """Rank 0 succeeding said nothing about rank 1, and the caller went on with
    a partly updated model."""
    h, _, out = _handler(
        replies=[
            RpcResult("u1", 0, value=4),
            RpcResult("u1", 1, error="ValueError: rejected q_proj"),
        ]
    )
    h._execute_utility_command(cmd, args)

    assert _responses(out) == [
        {"cmd": cmd, "error": "TP rank 1: ValueError: rejected q_proj"}
    ]
    assert h.runner_mgr.calls[-1][0] == "discard_failed_weight_sync"
    assert h.runner_mgr.calls[-1][2] == 1.0


@pytest.mark.parametrize(("cmd", "args"), _DIRECT_UPDATES)
def test_a_direct_update_the_manager_cannot_run_is_answered(cmd, args):
    h, _, out = _handler(raises=RuntimeError("shm is gone"))
    h._execute_utility_command(cmd, args)
    assert _responses(out) == [{"cmd": cmd, "error": "RuntimeError: shm is gone"}]


# ── a bucketed sync and the engine's sleep state ───────────────────────────


def _asleep_after(cmd, is_last, **kw):
    """Run one bucket of a sync on an engine whose weights are offloaded."""
    h, _, out = _handler(**kw)
    engine = _Engine()
    engine._is_rl_weights_offloaded = True
    pending = queue.Queue()
    pending.put_nowait((cmd, {"bucket_meta": {}, "is_last": is_last}))
    h.process_queue(pending, engine)
    assert len(_responses(out)) == 1, "the bucket must still be answered"
    return engine._is_rl_weights_offloaded


@pytest.mark.parametrize("cmd", ["update_weights_shm", "update_weights_ipc"])
def test_even_the_last_local_bucket_waits_for_a_global_finish(cmd):
    assert _asleep_after(cmd, True, replies=_counts(4, 4))
    assert _asleep_after(cmd, False, replies=_counts(4, 4))


@pytest.mark.parametrize("cmd", ["update_weights_shm", "update_weights_ipc"])
@pytest.mark.parametrize(
    "outcome",
    [
        {"replies": [RpcResult("u", 0, value=4), RpcResult("u", 1, error="boom")]},
        {"replies": _counts(4, 3)},
        {"raises": RuntimeError("shm is gone")},
    ],
    ids=["a rank failed", "the ranks disagree", "the manager failed"],
)
def test_a_failed_last_bucket_leaves_the_engine_asleep(cmd, outcome):
    """A failed update is answered rather than taking the engine down, so the
    loop carries on -- and waking would then schedule onto weights that are
    part old and part new."""
    assert _asleep_after(cmd, True, **outcome)


def _process_one(handler, out, engine, cmd, args):
    engine._has_pending_utility = True
    pending = queue.Queue()
    pending.put_nowait((cmd, args))
    handler.process_queue(pending, engine)
    return _responses(out)


def test_any_failed_bucket_fences_an_engine_that_was_awake():
    h, _, out = _handler(
        replies=[RpcResult("u", 0, value=4), RpcResult("u", 1, error="boom")]
    )
    engine = _Engine()
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False

    _process_one(h, out, engine, "update_weights_ipc", {"is_last": False})

    assert engine._rl_weights_inconsistent
    assert engine._weight_sync_fenced
    assert not engine._is_rl_weights_offloaded


_TWO_RANKS_OK = _counts(4, 4)
_ONE_RANK_FAILED = [RpcResult("u", 0, value=4), RpcResult("u", 1, error="boom")]


def _bucket(request_id, is_last, sync_id="s1"):
    return {"sync_id": sync_id, "request_id": request_id, "is_last": is_last}


def test_a_failed_sync_recovers_through_sleep_wake_up_and_a_new_sync():
    """The RL loop after a failed bucket: sleep(level=2) releases the weights,
    wake_up gives them storage back, then a new sync commits. wake_up was
    refused while fenced, and only it re-allocates a released parameter, so no
    later sync could complete and the engine stayed fenced until a restart."""
    h, mgr, out = _handler(replies=_ONE_RANK_FAILED)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("u1", False))
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent

    mgr._replies = [
        RpcResult("u", rank, value={"weights_discarded": True}) for rank in (0, 1)
    ]
    _process_one(h, out, engine, "release_memory", {"tags": ["weights"]})
    assert engine._is_rl_weights_offloaded
    (resume,) = _process_one(h, out, engine, "resume_memory", {"tags": ["weights"]})
    assert "error" not in resume
    assert not engine._is_rl_weights_offloaded
    # The storage is back, but nothing in it is a model yet.
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent

    mgr._replies = _TWO_RANKS_OK
    _process_one(
        h, out, engine, "update_weights_shm", _bucket("u2", True, sync_id="s2")
    )
    (finish,) = _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s2", "completed_request_id": "u2"},
    )
    assert finish == {"cmd": "finish_weight_sync", "result": True}
    assert not engine._weight_sync_fenced
    assert not engine._rl_weights_inconsistent
    assert not engine._is_rl_weights_offloaded


@pytest.mark.parametrize(
    ("replies", "steps", "finish", "refusal"),
    [
        pytest.param(
            _ONE_RANK_FAILED,
            [("update_weights_shm", _bucket("u1", True))],
            {"sync_id": "s1", "completed_request_id": "u1"},
            "weight sync 's1' failed",
            id="its update failed",
        ),
        pytest.param(
            _TWO_RANKS_OK,
            [("update_weights_ipc", _bucket("u1", False))],
            {"sync_id": "s1", "completed_request_id": "u1"},
            "no complete weight update",
            id="only a non-final bucket",
        ),
        pytest.param(
            _TWO_RANKS_OK,
            [("update_weights_ipc", _bucket("u1", True))],
            {"sync_id": "s1", "completed_request_id": "forged"},
            "no complete weight update",
            id="a different update",
        ),
        pytest.param(
            _TWO_RANKS_OK,
            [("update_weights", {"sync_id": "s1", "request_id": "u1"})],
            {"sync_id": "s1"},
            "no complete weight update",
            id="no update named",
        ),
        pytest.param(
            _TWO_RANKS_OK,
            [
                ("update_weights_shm", _bucket("u1", True)),
                ("discard_failed_weight_sync", {}),
            ],
            {"sync_id": "s1", "completed_request_id": "u1"},
            "weight sync 's1' failed",
            id="its update was aborted",
        ),
        pytest.param(
            _TWO_RANKS_OK,
            [("update_weights_shm", _bucket("u1", True))],
            {"sync_id": "s2", "completed_request_id": "u1"},
            "is not the sync this engine is in",
            id="a different sync",
        ),
    ],
)
def test_finish_cannot_unfence_an_engine_with_no_complete_update_to_commit(
    replies, steps, finish, refusal
):
    """A finish cleared the fence and the inconsistent flag whatever had come
    before it, so one reaching an engine any other way served whatever its
    weights had become."""
    h, _, out = _handler(replies=replies)
    engine = _Engine()
    for cmd, args in steps:
        _process_one(h, out, engine, cmd, args)
    inconsistent = engine._rl_weights_inconsistent

    (reply,) = _process_one(h, out, engine, "finish_weight_sync", finish)

    assert refusal in reply["error"]
    assert engine._weight_sync_fenced
    assert engine._rl_weights_inconsistent is inconsistent


def test_the_rest_of_a_failed_sync_cannot_commit():
    """Bucket b2 of sync s1 failed and was discarded. A caller that swallowed
    that error and sent the last bucket anyway committed a model missing b2:
    nothing told the rest of s1 apart from a new one-bucket sync."""
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("b1", False))
    mgr._replies = _ONE_RANK_FAILED
    _process_one(h, out, engine, "update_weights_shm", _bucket("b2", False))
    _process_one(h, out, engine, "discard_failed_weight_sync", {})

    mgr._replies = _TWO_RANKS_OK
    (last,) = _process_one(h, out, engine, "update_weights_shm", _bucket("b3", True))
    (finish,) = _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s1", "completed_request_id": "b3"},
    )

    assert "already failed" in last["error"]
    assert "error" in finish
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent
    sent = [call for call in mgr.calls if call[0] == "update_weights_from_shm"]
    assert len(sent) == 2, "the refused bucket must not reach the workers"


def test_a_new_sync_first_clears_what_an_abandoned_one_left():
    """A sync that stopped between buckets without an abort left its packed
    shards and cached IPC mapping on the workers, for the next sync to build
    on."""
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_ipc", _bucket("a1", False))
    _process_one(
        h, out, engine, "update_weights_ipc", _bucket("b1", True, sync_id="s2")
    )
    assert [call[0] for call in mgr.calls] == [
        "update_weights_from_ipc",
        "discard_failed_weight_sync",
        "update_weights_from_ipc",
    ]


class _RacingQueue(queue.Queue):
    """Delivers *late* the moment the drain first finds the queue empty, the
    way the input thread can: enqueue, then set the flag."""

    def __init__(self, engine, late):
        super().__init__()
        self._engine = engine
        self._late = late

    def get_nowait(self):
        try:
            return super().get_nowait()
        except queue.Empty:
            if self._late is not None:
                late, self._late = self._late, None
                self.put_nowait(late)
                self._engine._has_pending_utility = True
            raise


def test_a_command_landing_as_the_queue_drains_is_not_stranded():
    """The flag was cleared after the last empty get, erasing the input
    thread's set, so the command waited for whatever came next. For a FINISH
    that was the manager's timeout and a DISCARD of a sync that succeeded."""
    h, _, out = _handler()
    engine = _Engine()
    engine._has_pending_utility = True
    pending = _RacingQueue(engine, ("get_weight_sync_status", {"request_id": "late"}))

    h.process_queue(pending, engine)  # empty, as the late command lands
    h.process_queue(pending, engine)  # the busy loop's next pass

    assert [reply.get("request_id") for reply in _responses(out)] == ["late"]


def test_a_global_abort_fences_an_engine_whose_local_update_succeeded():
    h, _, out = _handler(replies=_counts(4, 4))
    engine = _Engine()
    engine._is_rl_weights_offloaded = False
    engine._weight_sync_fenced = False
    engine._rl_weights_inconsistent = False

    _process_one(h, out, engine, "update_weights_ipc", {"is_last": True})
    # This is the later command CoreManager sends after a different DP engine
    # reports failure.
    _process_one(h, out, engine, "discard_failed_weight_sync", {})

    assert engine._weight_sync_fenced
    assert not engine._is_rl_weights_offloaded
    assert engine._rl_weights_inconsistent


def test_weight_sync_status_explains_a_fence():
    h, _, out = _handler(replies=_counts(4, 4))
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", {"is_last": False})
    (status,) = _process_one(h, out, engine, "get_weight_sync_status", {})

    assert status["result"] == {
        "fenced": True,
        "in_progress": True,
        "failure": None,
        "whole": True,
        "inconsistent_scopes": [],
    }


# ── one fence, one lift rule, for every transport ──────────────────────────


def _require_full(call):
    """What the engine told the runners: that the weights were not whole."""
    return call[1].call_kwargs()["require_full"]


def test_a_weight_stream_is_a_sync_the_engine_fences_and_finish_lifts():
    """It ran as a collective RPC, outside the session that owns the fence, so
    a fence of its own settled on its outcome next to FINISH/DISCARD."""
    h, _, out = _handler(replies=_counts(435, 435))
    engine = _Engine()
    stream = {"sync_id": "s1", "request_id": "r1", "group_name": "g", "version": 1}

    (reply,) = _process_one(h, out, engine, "receive_weights_rdma", stream)
    assert reply == {"cmd": "receive_weights_rdma", "result": 435, "request_id": "r1"}
    assert engine._weight_sync_fenced

    finish = {"sync_id": "s1", "completed_request_id": "r1"}
    _process_one(h, out, engine, "finish_weight_sync", finish)
    assert not engine._weight_sync_fenced


def test_a_weight_stream_waits_for_its_runners_not_its_callers_deadline():
    """Under the caller's budget a long stream was recorded as failed and
    fenced, then written on every runner."""
    h, mgr, _ = _handler(replies=_counts(1, 1))
    h._execute_utility_command(
        "receive_weights_rdma", {"group_name": "g", "version": 1, "timeout": 5.0}
    )
    ((method, _, timeout),) = mgr.calls
    assert method == "receive_weights_rdma"
    assert timeout == engine_utility.WEIGHT_STREAM_TIMEOUT_S


class _RefusingEngine(_Engine):
    def prepare_kv_change(self, *, weights, deadline):
        raise RuntimeError("1 batch(es) still in the pipeline")


def test_a_refused_weight_stream_is_still_drained_and_changes_nothing():
    """The trainer is already broadcasting; a stream refused without the
    runners taking it in left the trainer in its first broadcast."""
    h, mgr, out = _handler(replies=_counts(1, 1))
    engine = _RefusingEngine()
    stream = {"sync_id": "s1", "request_id": "r1", "group_name": "g", "version": 7}

    (reply,) = _process_one(h, out, engine, "receive_weights_rdma", stream)

    assert reply["error"] == "refused: 1 batch(es) still in the pipeline"
    ((method, payload, _),) = mgr.calls
    assert (method, payload.args) == ("receive_weights_rdma", ("g", 7))
    assert payload.kwargs == {
        "refusal": "1 batch(es) still in the pipeline",
        "committed_version": None,
    }
    assert not engine._weight_sync_fenced and not engine._rl_weights_inconsistent


class _UnclearableMgr(_RunnerMgr):
    """A runner manager whose ranks cannot clear what a sync left."""

    def utility_rpc(self, method, payload, timeout=300.0):
        if method != "discard_failed_weight_sync":
            return super().utility_rpc(method, payload, timeout)
        self.calls.append((method, payload, timeout))
        return [RpcResult(payload.request_id, 0, error="rank 0 is stuck")]


def test_a_weight_stream_its_sync_cannot_take_is_still_drained():
    """A stream whose sync began by failing to clear an abandoned one was
    answered at once, leaving its trainer in the first broadcast until the
    group timed out."""
    mgr, out = _UnclearableMgr(replies=_TWO_RANKS_OK), queue.Queue()
    h = EngineUtilityHandler(mgr, out, label="test")
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_ipc", _bucket("a1", False))
    stream = {"sync_id": "s2", "request_id": "r1", "group_name": "g", "version": 7}

    (reply,) = _process_one(h, out, engine, "receive_weights_rdma", stream)

    assert "not cleared" in reply["error"]
    method, payload, _ = mgr.calls[-1]
    assert (method, payload.args) == ("receive_weights_rdma", ("g", 7))
    assert "not cleared" in payload.kwargs["refusal"]


@pytest.mark.parametrize(("discarded", "whole"), [(True, False), (False, True)])
def test_released_weights_are_not_whole_until_a_full_sync(discarded, whole):
    """Released, the weights' storage is dropped and resumed as unwritten
    memory, yet the engine called them whole: a sync sending part of them
    committed, and the rest served whatever the memory held."""
    replies = [
        RpcResult("u", r, value={"weights_discarded": discarded}) for r in (0, 1)
    ]
    h, _, out = _handler(replies=replies)
    engine = _Engine()

    _process_one(h, out, engine, "release_memory", {"tags": ["weights"]})

    assert engine._rl_weights_inconsistent is not whole
    assert engine._weight_sync_fenced is not whole


@pytest.mark.parametrize(
    ("replies", "drops"),
    [
        (
            [
                RpcResult(
                    "u", r, error="WeightReloadRefused: no", refused_before_writing=True
                )
                for r in (0, 1)
            ],
            False,
        ),
        (_TWO_RANKS_OK, True),
    ],
    ids=["refused-before-writing", "written"],
)
def test_only_an_update_that_wrote_drops_the_prefix_cache(replies, drops):
    """Refused before it wrote, the sync still emptied the prefix cache, and
    the log said serving was unchanged."""
    dropped = []
    scheduler = SimpleNamespace(
        admission_closed=False,
        block_manager=SimpleNamespace(clear_cache=lambda: dropped.append(True)),
    )
    mgr, out = _RunnerMgr(replies=replies), queue.Queue()
    h = EngineUtilityHandler(mgr, out, label="test", scheduler=scheduler)

    _process_one(h, out, _Engine(), "update_weights_ipc", _bucket("u1", True))

    assert bool(dropped) is drops


def test_draft_buckets_use_global_fence_finish_and_failure_flow():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    first = {
        **_bucket("d1", False),
        "expected_names": ["fc.weight", "norm.weight"],
    }
    _process_one(h, out, engine, "update_weights_shm", _draft(first))
    assert engine._weight_sync_fenced
    assert not engine._rl_weights_inconsistent

    _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        _draft(_bucket("d2", True)),
    )
    assert engine._weight_sync_fenced, "completion still waits for FINISH"
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s1", "completed_request_id": "d2"},
    )
    assert not engine._weight_sync_fenced

    mgr._replies = _ONE_RANK_FAILED
    _process_one(
        h,
        out,
        engine,
        "update_weights_ipc",
        _draft({**_bucket("d3", False, "s2"), "expected_names": ["fc.weight"]}),
    )
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent


def test_joint_policy_commit_keeps_engine_fenced_until_draft_commits():
    """The policy half of a joint version must not unfence the engine: a draft
    sync refused before it writes would otherwise serve the new target with
    the old draft."""
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        {**_bucket("p1", True, "s1"), "joint_draft_pending": True},
    )
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s1", "completed_request_id": "p1"},
    )
    assert engine._weight_sync_fenced, "draft half has not committed"
    assert engine._rl_weights_inconsistent

    # The draft sync is refused before writing anything: still fenced.
    mgr._replies = _ONE_RANK_FAILED
    _process_one(
        h,
        out,
        engine,
        "update_weights_ipc",
        _draft({**_bucket("d1", False, "s2"), "expected_names": ["fc.weight"]}),
    )
    assert engine._weight_sync_fenced

    mgr._replies = _TWO_RANKS_OK
    _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        _draft({**_bucket("d2", True, "s3"), "expected_names": ["fc.weight"]}),
    )
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s3", "completed_request_id": "d2"},
    )
    assert not engine._weight_sync_fenced
    assert not engine._rl_weights_inconsistent


def test_joint_publication_is_refused_when_the_draft_cannot_be_reloaded():
    """Arming the joint fence is only safe when a draft sync can lift it."""
    from atom.model_engine.capabilities import DRAFT_WEIGHT_RELOAD_FEATURE

    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    h._runner_capabilities = {DRAFT_WEIGHT_RELOAD_FEATURE: "drafter is not Qwen3"}
    engine = _Engine()

    (reply,) = _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        {**_bucket("p1", True, "s1"), "joint_draft_pending": True},
    )

    assert "joint" in reply["error"] and "not Qwen3" in reply["error"]
    assert [call[0] for call in mgr.calls].count("update_weights_from_shm") == 0
    assert not engine._weight_sync_fenced


def test_a_plain_policy_sync_abandons_an_unfinished_joint_publication():
    h, _mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        {**_bucket("p1", True, "s1"), "joint_draft_pending": True},
    )
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s1", "completed_request_id": "p1"},
    )
    assert engine._weight_sync_fenced, "the draft half has not arrived"

    # The draft never comes (e.g. co-training was turned off); a plain policy
    # sync must not leave the engine fenced for good.
    _process_one(h, out, engine, "update_weights_shm", _bucket("p2", True, "s2"))
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s2", "completed_request_id": "p2"},
    )

    assert not engine._weight_sync_fenced
    assert engine._rl_inconsistent_weight_scopes == set()


def test_policy_only_sync_without_joint_flag_still_unfences():
    h, _mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("p1", True, "s1"))
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s1", "completed_request_id": "p1"},
    )
    assert not engine._weight_sync_fenced


@pytest.mark.parametrize(
    ("failed_scope", "repair_scope", "remaining", "final_scope"),
    [
        ("draft", "policy", {"draft"}, "draft"),
        ("policy", "draft", {"policy"}, "policy"),
    ],
)
def test_a_full_sync_repairs_only_its_own_weight_scope(
    failed_scope, repair_scope, remaining, final_scope
):
    h, mgr, out = _handler(replies=_ONE_RANK_FAILED)
    engine = _Engine()
    engine._rl_inconsistent_weight_scopes = set()

    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {
            "sync_id": "s1",
            "request_id": "failed",
            "named_tensors": [],
            "scope": failed_scope,
        },
    )
    assert engine._rl_inconsistent_weight_scopes == remaining
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent

    mgr._replies = _TWO_RANKS_OK
    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {
            "sync_id": "s2",
            "request_id": "repair",
            "named_tensors": [],
            "scope": repair_scope,
        },
    )
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s2", "completed_request_id": "repair"},
    )
    assert engine._rl_inconsistent_weight_scopes == remaining
    assert engine._weight_sync_fenced and engine._rl_weights_inconsistent

    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {
            "sync_id": "s3",
            "request_id": "final",
            "named_tensors": [],
            "scope": final_scope,
        },
    )
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s3", "completed_request_id": "final"},
    )
    assert engine._rl_inconsistent_weight_scopes == set()
    assert not engine._weight_sync_fenced
    assert not engine._rl_weights_inconsistent


def test_mixed_weight_scopes_cannot_continue_the_same_sync():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        _draft({**_bucket("d1", False), "expected_names": ["fc.weight"]}),
    )
    (reply,) = _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        _bucket("p1", True),
    )
    assert "scope" in reply["error"] and "draft" in reply["error"]
    assert [call[0] for call in mgr.calls].count("update_weights_from_shm") == 0
    assert engine._weight_sync_fenced


def test_malformed_scope_on_a_continuing_bucket_is_refused_not_raised():
    h, _mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("p1", False))

    (reply,) = _process_one(
        h,
        out,
        engine,
        "update_weights_shm",
        {**_bucket("p2", False), "scope": "bogus"},
    )

    assert "scope" in reply["error"]
    assert engine._weight_sync_fenced


@pytest.mark.parametrize(
    ("scope", "inconsistent", "require_full"),
    [
        ("policy", {"draft"}, False),
        ("draft", {"draft"}, True),
        ("policy", {"policy"}, True),
        ("draft", {"policy"}, False),
    ],
)
def test_require_full_is_routed_per_weight_scope(scope, inconsistent, require_full):
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    engine._rl_inconsistent_weight_scopes = set(inconsistent)
    engine._rl_weights_inconsistent = bool(inconsistent)
    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {"sync_id": "s1", "request_id": "u1", "named_tensors": [], "scope": scope},
    )
    assert _require_full(mgr.calls[0]) is require_full


def test_legacy_policy_inconsistent_bool_still_requires_full():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    engine._rl_weights_inconsistent = True
    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {"sync_id": "s1", "request_id": "u1", "named_tensors": []},
    )
    assert _require_full(mgr.calls[0]) is True
    assert engine._rl_inconsistent_weight_scopes == {"policy"}


def test_draft_scope_routes_the_common_command_to_the_draft_updater():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    engine._rl_inconsistent_weight_scopes = {"draft"}
    engine._rl_weights_inconsistent = True
    _process_one(
        h,
        out,
        engine,
        "update_weights",
        {
            "sync_id": "s1",
            "request_id": "u1",
            "scope": "draft",
            "named_tensors": [],
        },
    )
    assert mgr.calls[0][0] == "update_draft_weights"
    assert _require_full(mgr.calls[0]) is True


def test_draft_scope_cannot_carry_a_checkpoint_format_bucket():
    """Checkpoint-format buckets write the policy's own tensors only."""
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    (reply,) = _process_one(
        h,
        out,
        _Engine(),
        "update_weights_ipc",
        _draft({**_bucket("d1", True), "is_checkpoint_format": True}),
    )
    assert "checkpoint-format" in reply["error"]
    assert mgr.calls == []


def test_invalid_explicit_weight_scope_is_refused_before_runners():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    (reply,) = _process_one(
        h,
        out,
        _Engine(),
        "update_weights",
        {"sync_id": "s1", "scope": "both", "named_tensors": []},
    )
    assert "invalid weight scope" in reply["error"]
    assert mgr.calls == []


def test_weight_discard_marks_only_policy_inconsistent_and_keeps_draft_whole():
    replies = [
        RpcResult("u", rank, value={"weights_discarded": True}) for rank in (0, 1)
    ]
    h, _, out = _handler(replies=replies)
    engine = _Engine()
    engine._has_drafter = True
    _process_one(h, out, engine, "release_memory", {"tags": ["weights"]})
    assert engine._rl_inconsistent_weight_scopes == {"policy"}
    assert "draft" not in engine._rl_inconsistent_weight_scopes
    assert engine._rl_weights_inconsistent and engine._weight_sync_fenced


def test_weight_sync_status_reports_inconsistent_scopes():
    h, _, out = _handler()
    engine = _Engine()
    engine._rl_inconsistent_weight_scopes = {"policy", "draft"}
    engine._rl_weights_inconsistent = True
    (reply,) = _process_one(h, out, engine, "get_weight_sync_status", {})
    assert reply["result"]["whole"] is False
    assert reply["result"]["inconsistent_scopes"] == ["draft", "policy"]


def test_complete_draft_sync_invalidates_prefix_and_kv_state():
    dropped = []
    scheduler = SimpleNamespace(
        admission_closed=False,
        block_manager=SimpleNamespace(clear_cache=lambda: dropped.append(True)),
    )
    mgr, out = _RunnerMgr(replies=_TWO_RANKS_OK), queue.Queue()
    h = EngineUtilityHandler(mgr, out, label="test", scheduler=scheduler)
    engine = _Engine()
    prepared = []
    engine.prepare_kv_change = lambda **kwargs: prepared.append(kwargs)

    _process_one(
        h,
        out,
        engine,
        "update_weights",
        _draft({"sync_id": "s1", "request_id": "d1", "named_tensors": []}),
    )

    assert len(prepared) == 1
    assert dropped == [True]


def test_after_a_failed_sync_only_a_full_one_can_lift_the_fence():
    """An SHM sync failed halfway, then one tensor went through a direct
    update and its FINISH served half the model at each version. Now the
    runners are told the weights are not whole, and refuse to complete a sync
    that leaves any parameter as it was."""
    h, mgr, out = _handler(replies=_ONE_RANK_FAILED)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("u1", False))
    assert _require_full(mgr.calls[0]) is False
    mgr._replies = _TWO_RANKS_OK

    direct = {"sync_id": "s2", "request_id": "u2", "named_tensors": [("w", 1)]}
    _process_one(h, out, engine, "update_weights", direct)

    (update,) = [call for call in mgr.calls if call[0] == "update_weights"]
    assert _require_full(update) is True
    _process_one(
        h,
        out,
        engine,
        "finish_weight_sync",
        {"sync_id": "s2", "completed_request_id": "u2"},
    )
    assert not engine._rl_weights_inconsistent and not engine._weight_sync_fenced


def test_a_sync_abandoned_between_its_buckets_leaves_the_weights_not_whole():
    h, mgr, out = _handler(replies=_TWO_RANKS_OK)
    engine = _Engine()
    _process_one(h, out, engine, "update_weights_shm", _bucket("a1", False))
    assert not engine._rl_weights_inconsistent

    _process_one(h, out, engine, "update_weights_shm", _bucket("b1", True, "s2"))

    assert engine._rl_weights_inconsistent
    assert _require_full(mgr.calls[-1]) is True


def test_every_answered_utility_command_stamps_the_callers_request_id():
    h, _, out = _handler()
    h._execute_utility_command("clear_kv_cache", {"request_id": "utility-1"})
    assert _responses(out) == [
        {"cmd": "clear_kv_cache", "result": "rank0", "request_id": "utility-1"}
    ]


def test_a_partial_weight_release_stops_serving_until_all_rank_resume():
    h, mgr, out = _handler(
        replies=[
            RpcResult("m", 0, value={"weights_discarded": True}),
            RpcResult("m", 1, error="RuntimeError: cannot release weights"),
        ]
    )
    engine = _Engine()
    engine._is_rl_weights_offloaded = False
    replies = _process_one(h, out, engine, "release_memory", {"tags": ["weights"]})
    assert replies == [
        {
            "cmd": "release_memory",
            "error": "TP rank 1: RuntimeError: cannot release weights",
        }
    ]
    assert engine._is_rl_weights_offloaded

    mgr._replies = _counts(True, True)
    _process_one(h, out, engine, "resume_memory", {"tags": ["weights"]})
    assert not engine._is_rl_weights_offloaded


@pytest.mark.parametrize("field", ["args", "kwargs"])
def test_a_malformed_collective_rpc_payload_is_answered_without_ending_the_loop(field):
    """Payload conversion itself must sit inside the handler's guard: a scalar
    args or kwargs value used to raise before it and end the EngineCore loop."""
    h, mgr, out = _handler()
    h._execute_utility_command(
        "collective_rpc", {"method": "m", "request_id": "x7", field: 5}
    )
    (body,) = _responses(out)
    assert body["request_id"] == "x7"
    assert body["error"].startswith("TypeError")
    assert mgr.calls == []


@pytest.mark.parametrize(
    "args",
    [
        {"req_id": "present"},
        {"req_id": None},
        {},  # no req_id at all
    ],
)
def test_abort_request_never_answers(args):
    """Every caller is a client-disconnect path that sends and moves on, so an
    answer is only ever a stray reply on the shared queue."""
    h, _, out = _handler()
    h.scheduler = None
    h._execute_utility_command("abort_request", args)
    assert out.empty()


def test_a_fire_and_forget_handler_that_raises_stays_silent():
    class _TornDown:
        waiting = ()

        @property
        def running(self):
            raise RuntimeError("scheduler torn down")

    h, _, out = _handler()
    h.scheduler = _TornDown()
    with pytest.raises(RuntimeError, match="torn down"):
        h._execute_utility_command("abort_request", {"req_id": "abc"})
    assert out.empty()


def test_abort_request_still_aborts_the_matching_sequence():
    from atom.model_engine.sequence import SequenceStatus

    class _Seq:
        def __init__(self, sid):
            self.id = sid
            self.status = None

    class _Sched:
        def __init__(self, seqs):
            self.running = seqs
            self.waiting = []

    target = _Seq("abc")
    other = _Seq("xyz")
    h, _, out = _handler()
    h.scheduler = _Sched([target, other])
    h._execute_utility_command("abort_request", {"req_id": "abc"})

    assert target.status == SequenceStatus.ABORTED
    assert other.status is None
    assert out.empty()


def test_every_handler_answers_unless_it_is_fire_and_forget():
    """Both directions are bugs. A handler that never answers is a 300s hang for
    a synchronous caller; a fire-and-forget one that answers leaves a reply for
    the next synchronous caller to take as its own. So each handler is pinned
    to exactly one side, by the same set the manager refuses to wait on."""
    import ast
    import inspect

    handlers = EngineUtilityHandler._UTILITY_HANDLERS
    assert FIRE_AND_FORGET_UTILITY_CMDS <= set(handlers)
    fire_and_forget = {handlers[cmd] for cmd in FIRE_AND_FORGET_UTILITY_CMDS}

    src = inspect.getsource(EngineUtilityHandler)
    tree = ast.parse(
        "class C:\n" + "\n".join("    " + ln for ln in src.splitlines()[1:])
    )
    answers = {
        node.name: "UTILITY_RESPONSE" in ast.dump(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_handle_")
    }
    silent = sorted(n for n, a in answers.items() if not a and n not in fire_and_forget)
    chatty = sorted(n for n, a in answers.items() if a and n in fire_and_forget)
    assert silent == [], f"handlers that never answer: {silent}"
    assert chatty == [], f"fire-and-forget handlers that answer anyway: {chatty}"


# ── the import boundary ────────────────────────────────────────────────────


def test_dispatch_does_not_need_aiter():
    """This module imported ``engine_utility`` at the top without stubbing
    AITER, which only works while the wire types stay out of ``async_proc``.
    Putting ``RpcPayload`` back there would make the dispatch layer
    unimportable on any machine without a GPU build."""
    import sys

    assert "aiter" not in sys.modules or sys.modules["aiter"] is not None
    mod = sys.modules["atom.model_engine.collective_rpc"]
    assert not hasattr(mod, "MessageQueue")
    assert RpcPayload.__module__ == "atom.model_engine.collective_rpc"
    assert RpcResult.__module__ == "atom.model_engine.collective_rpc"
