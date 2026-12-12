# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What the rollout pipelines publish: groups, submission states, drain and pause."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import torch
from atomrl.insight.api.identity import GROUP_ID_COLUMN, RESPONSE_ID_COLUMN
from atomrl.insight.api.observer import NULL_OBSERVER
from atomrl.insight.api.stages import SPAN_SYNC_DRAIN, SPAN_SYNC_PAUSE
from atomrl.trainer import fully_async_rollout, rl_trainer
from atomrl.trainer.fully_async_rollout import StreamingRollout
from atomrl.trainer.one_step_off_policy import OneStepOffPolicyRollout
from atomrl.trainer.rl_trainer import RLTrainer


def _eventually(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


class Backend:
    """Prompt ``index`` is its own handle and rows; odd prompts drop when asked."""

    def __init__(self, drop_odd: bool = False) -> None:
        self._lock = threading.Lock()
        self.submitted: list[int] = []
        self.calls: list[str] = []
        self._drop_odd = drop_odd

    def submit(self, index: int) -> int:
        with self._lock:
            self.submitted.append(index)
        return index

    def wait(self, handles, timeout):
        time.sleep(min(timeout, 0.005))
        return list(handles)

    def finish(self, handle):
        return None if self._drop_odd and handle % 2 else handle

    def group_stats(self, handle):
        return {
            "group_id": handle,
            "rows": 2,
            "response_tokens": 10 + handle,
            "replica": 0,
        }

    def pause(self) -> None:
        self.calls.append("pause")

    def resume(self) -> None:
        self.calls.append("resume")


def _rollout(
    backend, observer, *, partial: bool = False, staleness: float = 0.0
) -> StreamingRollout:
    rollout = StreamingRollout(
        backend,
        list,
        groups_per_step=2,
        sync_every=1,
        staleness_threshold=staleness,
        max_inflight=4,
        partial_rollout=partial,
        poll_s=0.005,
        observer=observer,
    )
    rollout.start()
    return rollout


def test_groups_states_and_drain(recorder) -> None:
    backend = Backend()
    rollout = _rollout(backend, recorder, staleness=1.0)  # queues a step ahead
    batch, _, _ = rollout.take(0, 0)
    assert batch == [0, 1]
    _eventually(lambda: len(recorder.of("group")) >= 4)
    first = recorder.of("group")[0]
    assert first["group_id"] == 0 and first["kept"] is True
    assert (first["start_version"], first["finish_version"]) == (0, 0)
    assert first["response_tokens"] == 10 and first["rows"] == 2
    assert first["finished_wall_ns"] >= first["submitted_wall_ns"] > 0
    blocked = {"budget_blocked", "inflight_cap"}
    _eventually(lambda: any(e["name"] in blocked for e in recorder.of("rollout_state")))
    rollout.before_sync()
    assert any(span[0] == SPAN_SYNC_DRAIN for span in recorder.spans)
    _eventually(lambda: recorder.of("rollout_state")[-1]["name"] == "paused")
    rollout.after_sync(1)
    _eventually(lambda: recorder.of("rollout_state")[-1]["name"] != "paused")
    _eventually(lambda: len(rollout._ready) > 0)
    rollout.close()
    closed = recorder.of("rollout_state", "closed")[-1]
    assert closed["groups_expired"] >= 1 and closed["tokens_expired"] > 0
    assert closed["tokens_queued"] == closed["tokens_expired"]


BLOCKED = {"budget_blocked", "inflight_cap"}


def _state_names(recorder) -> list[str]:
    return [e["name"] for e in recorder.of("rollout_state")]


def test_submitting_is_recorded_when_submission_starts_and_resumes(recorder) -> None:
    backend = Backend()
    rollout = _rollout(backend, recorder)  # on-policy: the step's batch is taken
    rollout.take(0, 0)
    rollout.before_sync()
    _eventually(lambda: _state_names(recorder)[-1] == "paused")
    rollout.after_sync(1)
    _eventually(lambda: _state_names(recorder)[-1] in BLOCKED)
    rollout.close()
    states = _state_names(recorder)
    assert states[0] == "submitting"
    assert states[states.index("paused") + 1] == "submitting"
    assert states.count("submitting") == 2, states


class MostlyRejecting(Backend):
    """Keeps one group in four, so rejected groups keep freeing the budget."""

    def finish(self, handle):
        return handle if handle % 4 == 0 else None


def test_refills_after_rejected_groups_arent_recorded_as_submitting(recorder) -> None:
    backend = MostlyRejecting()
    rollout = _rollout(backend, recorder)
    _eventually(lambda: len(rollout._ready) == 2)  # the step's two kept groups
    rollout.close()
    assert len(backend.submitted) > 4  # refilled after the first burst
    assert _state_names(recorder).count("submitting") == 1


def test_partial_rollout_records_the_pause(recorder) -> None:
    backend = Backend()
    rollout = _rollout(backend, recorder, partial=True)
    rollout.take(0, 0)
    rollout.before_sync()
    rollout.after_sync(1)
    rollout.close()
    assert backend.calls == ["pause", "resume"]
    pauses = [span for span in recorder.spans if span[0] == SPAN_SYNC_PAUSE]
    assert len(pauses) == 1 and pauses[0][4]["version"] == 1
    assert not any(span[0] == SPAN_SYNC_DRAIN for span in recorder.spans)


def test_dropped_groups_are_reported(recorder) -> None:
    rollout = _rollout(Backend(drop_odd=True), recorder)
    assert rollout.take(0, 0)[0] == [0, 2]
    rollout.close()
    kept = {e["group_id"]: e["kept"] for e in recorder.of("group")}
    assert kept[0] is True and kept[1] is False and kept[2] is True


class GatedBackend(Backend):
    """Holds ``finish`` for prompt 0 until released."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def finish(self, handle):
        if handle == 0:
            self.entered.set()
            self.release.wait()
        return super().finish(handle)


class NeverFinishes(Backend):
    def wait(self, handles, timeout):
        time.sleep(min(timeout, 0.005))
        return []


class DropAll(Backend):
    def finish(self, handle):
        return None


def test_the_group_that_trips_the_drop_limit_is_still_published(recorder) -> None:
    rollout = StreamingRollout(
        DropAll(),
        list,
        groups_per_step=2,
        sync_every=1,
        staleness_threshold=0.0,
        max_inflight=4,
        partial_rollout=False,
        poll_s=0.005,
        observer=recorder,
        max_consecutive_drops=2,
    )
    rollout.start()
    with pytest.raises(RuntimeError, match="streaming rollout failed"):
        rollout.take(0, 0)
    rollout.close()
    groups = recorder.of("group")
    assert [(g["group_id"], g["kept"], g["response_tokens"]) for g in groups] == [
        (0, False, 10),
        (1, False, 11),
    ]


def _closed(recorder) -> dict:
    [closed] = recorder.of("rollout_state", "closed")
    return closed


def test_groups_finishing_while_close_joins_are_counted_as_expired(recorder) -> None:
    backend = GatedBackend()
    rollout = _rollout(backend, recorder)
    _eventually(backend.entered.is_set)
    closer = threading.Thread(target=rollout.close)
    closer.start()
    time.sleep(0.05)
    backend.release.set()
    closer.join(15.0)
    kinds = [kind for kind, name, _, _ in recorder.events if kind != "rollout_state"]
    groups = recorder.of("group")
    closed = _closed(recorder)
    assert groups and kinds == ["group"] * len(groups)
    last_group = max(i for i, e in enumerate(recorder.events) if e[0] == "group")
    closed_at = next(i for i, e in enumerate(recorder.events) if e[1] == "closed")
    assert last_group < closed_at
    assert closed["groups_expired"] == len(groups)
    assert closed["tokens_expired"] == sum(g["response_tokens"] for g in groups)
    assert closed["groups_cancelled"] == closed["groups_unresolved"] == 0


def test_groups_still_running_when_close_gives_up_are_unresolved(
    recorder, monkeypatch
) -> None:
    monkeypatch.setattr(fully_async_rollout, "CLOSE_TIMEOUT_S", 0.1)
    backend = GatedBackend()
    rollout = _rollout(backend, recorder)
    _eventually(backend.entered.is_set)
    rollout.close()
    closed = _closed(recorder)
    assert closed["groups_unresolved"] == closed["groups_in_flight"] >= 1
    assert closed["groups_cancelled"] == 0
    backend.release.set()
    time.sleep(0.2)
    assert recorder.of("group") == []


def test_groups_an_exited_rollout_left_running_are_cancelled(recorder) -> None:
    rollout = _rollout(NeverFinishes(), recorder)
    _eventually(lambda: recorder.of("rollout_state"))
    rollout.close()
    closed = _closed(recorder)
    assert closed["groups_cancelled"] == closed["groups_in_flight"] >= 1
    assert closed["groups_unresolved"] == 0 and closed["groups_expired"] == 0


def test_batches_and_submissions_are_the_same_with_insight_off(recorder) -> None:
    def run(observer):
        backend = Backend()
        rollout = _rollout(backend, observer)
        batches = []
        for step in range(3):
            batches.append(rollout.take(step, step)[0])
            rollout.before_sync()
            rollout.after_sync(step + 1)
        rollout.close()
        return batches, backend.submitted[:6]

    assert run(NULL_OBSERVER) == run(recorder)


def test_one_step_drain_span(recorder) -> None:
    pipeline = OneStepOffPolicyRollout(
        lambda step: step, total_steps=3, observer=recorder
    )
    pipeline.submit(0, 0)
    assert pipeline.take(0, 0)[0] == 0
    pipeline.before_sync()
    pipeline.close()
    assert [span[0] for span in recorder.spans] == [SPAN_SYNC_DRAIN]


def test_ray_backend_attaches_ids_and_reports_stats(monkeypatch, recorder) -> None:
    import ray

    trainer = object.__new__(RLTrainer)
    trainer.observer = recorder
    trainer._ray_rollout_mgr = SimpleNamespace(
        servers=[
            SimpleNamespace(
                generate_group=SimpleNamespace(remote=lambda p, n, sp: ("r0", n))
            )
        ]
    )
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(calculate_log_probs=False)
            ),
            max_total_sequence_length=64,
        )
    )
    trainer._ray_sampling_params = lambda want_lp: {}
    trainer._get_prompts_range = lambda start, count: ([f"p{start}"], [f"gt{start}"])
    trainer._ray_rollout_prompt_ids = lambda prompts: [[1, 2]]
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]])
    trainer._assemble_ray_rollout = lambda results, want_topk=False: (
        torch.zeros(2, 5),
        mask,
        [2, 2],
        None,
        {"rollout_routing": ["a", "b"]},
    )
    accs = iter([[1.0, 0.0], [1.0, 1.0]])
    trainer._compute_rewards_full = lambda seqs, mask, plen, gts, verbose: (
        torch.zeros(2),
        ["x", "y"],
        next(accs),
    )
    monkeypatch.setattr(ray, "get", lambda handle: [])
    backend = rl_trainer._RayRolloutGroups(trainer, num_generations=2, use_filter=True)
    kept_handle = backend.submit(41)
    rows = backend.finish(kept_handle)
    assert rows[7][GROUP_ID_COLUMN] == [41, 41] and rows[7][RESPONSE_ID_COLUMN] == [
        0,
        1,
    ]
    assert rows[7]["rollout_routing"] == ["a", "b"]
    assert backend.group_stats(kept_handle) == {
        "group_id": 41,
        "replica": 0,
        "rows": 2,
        "response_tokens": 3,
        "kept": True,
    }
    assert backend.group_stats(kept_handle) is None
    dropped = backend.submit(42)
    assert backend.finish(dropped) is None
    assert backend.group_stats(dropped)["kept"] is False


def test_ray_backend_adds_nothing_with_insight_off(monkeypatch) -> None:
    import ray

    trainer = object.__new__(RLTrainer)
    trainer._ray_rollout_mgr = SimpleNamespace(
        servers=[
            SimpleNamespace(
                generate_group=SimpleNamespace(remote=lambda p, n, sp: ("r0", n))
            )
        ]
    )
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(calculate_log_probs=False)
            ),
            max_total_sequence_length=64,
        )
    )
    trainer._ray_sampling_params = lambda want_lp: {}
    trainer._get_prompts_range = lambda start, count: ([f"p{start}"], [f"gt{start}"])
    trainer._ray_rollout_prompt_ids = lambda prompts: [[1, 2]]
    trainer._assemble_ray_rollout = lambda results, want_topk=False: (
        torch.zeros(2, 5),
        torch.ones(2, 5),
        [2, 2],
        None,
        {},
    )
    trainer._compute_rewards_full = lambda seqs, mask, plen, gts, verbose: (
        torch.zeros(2),
        ["x", "y"],
        [1.0, 0.0],
    )
    monkeypatch.setattr(ray, "get", lambda handle: [])
    backend = rl_trainer._RayRolloutGroups(trainer, num_generations=2, use_filter=False)
    handle = backend.submit(0)
    assert backend.finish(handle)[7] == {}
    assert backend.group_stats(handle) is None
