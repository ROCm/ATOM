# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The early tier load on Kimi-K3's prefill node with a UMBP tier, on CPU.

`Scheduler._early_load_tier_prefixes` admits and parks a waiting request as
soon as its prefetched UMBP lookup has answered, on any tick and wherever it
waits, rather than only when the admission pass reaches it with prefill budget
to spare (``ATOM_UMBP_EARLY_LOAD``, off by default). The node is
`test_umbp_store_k3_e2e`'s: the real scheduler, `BlockManager`, state index
and joint gate, the UMBP K3 scheduler under ``multi``, the PP head's poll and
eight stage workers over a stood-in server, the last stage reporting a step
late. These tests check that:

- the load of a request behind one the admission pass refuses starts anyway;
- a K3 load keeps both legs together: the KV rows and the KDA image go out in
  one step under one joint park, and the request prefills only once both
  landed on every stage -- or, when a leg misses, from the start;
- the loads that land in one step all prefill in the next pass;
- a prefetched answer past its TTL is asked again, off the scheduler thread,
  and the request still gets one load and one park;
- the e2e scenarios hold with the early load taking every admission it can;
- the early loads in flight are bounded by the stage's load threads, a K3
  tier's by its image load threads too.
"""

from __future__ import annotations

import logging

import pytest
import test_umbp_store_k3_e2e as e2e
from test_umbp_store_k3_e2e import (
    BLOCK,
    PROMPT,
    _anchor_hash,
    _next_turn,
    _sent_out_and_evicted,
    _seq,
)

from atom.kv_transfer.offload.umbp_store import scheduler as umbp_scheduler
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

# The e2e node's fixtures (`_process_state` is autouse), bound by assignment:
# a test's parameter of the same name then redefines no import.
_process_state = e2e._process_state
server = e2e.server
prefill_node = e2e.prefill_node

PARKED = SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.fixture
def early(monkeypatch):
    """The early load on, its KV and slot bounds lifted: the node's pool of
    ten blocks and four Active Slots is far smaller than a prefill node's,
    where one request is a few percent of either."""
    monkeypatch.setenv("ATOM_UMBP_EARLY_LOAD", "1")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_KV_WATERMARK", "1")
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "1")


class _Delayer:
    """HOLD until `allow`: no admission pass runs, only the early load."""

    is_local = False
    max_queue_ms = None
    kv_high_watermark = 0.9
    rank_prefill_costs: tuple = ()

    def __init__(self):
        self.allow = False

    def protects_decode(self, running_decode_batch):
        return False

    def should_allow_prefill(self, **_):
        return PrefillDecision(allow=self.allow, prefillable_ranks=1)

    def notify_prefill_executed(self): ...


def _hold(node) -> _Delayer:
    delayer = _Delayer()
    node.engine.set_prefill_delayer(delayer)
    return delayer


def _record_parks(node) -> list[tuple[int, str, bool, bool]]:
    """(stage, request, needs KV, needs state) per joint park a worker arms."""
    armed = []
    for stage in node.stages:
        park = stage.worker._joint_park
        arm = park.arm

        def record(req_id, *, needs_kv, needs_state, kv_id=None, i=stage.index, a=arm):
            armed.append((i, req_id, needs_kv, needs_state))
            a(req_id, needs_kv=needs_kv, needs_state=needs_state, kv_id=kv_id)

        park.arm = record
    return armed


def _first_forward(node, seq) -> int | None:
    """Where `seq`'s first prefill forward started, None before it ran."""
    return next((lo for sid, lo, _end in node.forwards if sid == seq.id), None)


def _out_of_a_larger_hbm(node):
    """`_sent_out_and_evicted` for an eager node with room for more than one
    request: `first` is prefilled, its rows and anchor image stored at READY,
    and a filler the size of HBM evicts it. Returns `first`, its anchor
    tokens and hash."""
    assert node.policy == "eager"
    first = _seq(PROMPT)
    node.serve(first)
    node.settle()
    anchor_tokens, h = node.anchor(first)
    node.serve(_seq(node.kv_blocks - 1, base=100_000))
    node.settle()
    assert not node.bm.paged_state_checkpoints.contains(h)
    assert h in node.bm.state_offload.hashes
    return first, anchor_tokens, h


# --------------------------------------------------------------------- the knob
@pytest.mark.parametrize(
    ("env", "threads", "on", "says"),
    [
        ("1", 1, True, "early tier load on (ATOM_UMBP_EARLY_LOAD=1)"),
        ("0", 1, False, "early tier load off (ATOM_UMBP_EARLY_LOAD=0)"),
        ("1", 0, False, "umbp_store.lookup_threads is 0"),
    ],
)
def test_startup_says_whether_the_early_load_is_armed(
    prefill_node, monkeypatch, caplog, env, threads, on, says
):
    monkeypatch.setenv("ATOM_UMBP_EARLY_LOAD", env)
    with caplog.at_level(logging.INFO, logger="atom"):
        node = prefill_node(policy="lazy", lookup_threads=threads)
    assert node.connector.supports_early_load is on
    assert any(says in r.getMessage() for r in caplog.records)


def test_the_early_load_is_off_by_default(prefill_node, monkeypatch):
    monkeypatch.delenv("ATOM_UMBP_EARLY_LOAD", raising=False)
    assert not prefill_node(policy="eager").connector.supports_early_load


@pytest.mark.parametrize(
    ("load_workers", "state_workers", "cap"),
    [
        (None, None, 4),  # both legs: DEFAULT_STATE_LOAD_WORKERS threads
        (None, "2", 2),  # the KV leg follows the image threads
        ("6", "2", 2),  # the image leg narrows a wider KV leg
        ("1", None, 1),  # and the KV leg a wider image leg
    ],
)
def test_early_loads_in_flight_are_bounded_by_the_load_threads(
    prefill_node, monkeypatch, caplog, load_workers, state_workers, cap
):
    """A K3 tier hit lands once both legs have, so the early loads in flight
    are bounded by the narrower leg's load threads: the threads the stage's
    worker really runs (`config.kv_load_workers` / `state_load_workers`)."""
    monkeypatch.setenv("ATOM_UMBP_EARLY_LOAD", "1")
    for env, value in (
        ("OFFLOAD_LOAD_WORKERS", load_workers),
        ("ATOM_UMBP_STATE_LOAD_WORKERS", state_workers),
    ):
        if value is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, value)
    with caplog.at_level(logging.INFO, logger="atom"):
        node = prefill_node(policy="eager")
    assert node.connector.early_load_inflight_cap == cap
    assert node.sched.early_load_inflight_cap == cap
    assert any(f"by {cap} in flight" in r.getMessage() for r in caplog.records)
    # The threads every stage's worker runs, each leg's.
    for stage in node.stages:
        worker = stage.worker
        assert min(worker.load_workers, worker._state_tier.load_workers) == cap


# ------------------------------------------------- behind a refused request
def test_a_load_starts_behind_a_request_the_admission_pass_refuses(
    prefill_node, server, early
):
    """A long prompt's prefill takes the whole budget of every pass, so the
    admission pass refuses the request at the head; the request behind it
    has its rows and image in the tier, and its load starts all the same,
    while the long prefill still runs."""
    node = prefill_node(policy="eager", kv_blocks=24)
    first, anchor_tokens, h = _out_of_a_larger_hbm(node)
    hog = _seq(12, base=300_000)
    node.engine.add(hog)
    node.step()
    head = _seq(2, base=400_000)
    again = _next_turn(first)
    node.engine.add(head)
    node.engine.add(again)
    node.step_until(lambda: again.status == PARKED, steps=4)
    # The long prefill is still running and the head still waits for budget.
    assert hog.num_cached_tokens < hog.num_prompt_tokens
    assert head.status == SequenceStatus.WAITING and not head.block_table
    assert [req.req_id for req in node.loads] == [again.id]
    assert [(rid, ph) for rid, ph, _slot in node.state_loads] == [(again.id, h)]
    assert node.engine._early_load.submitted_total == 1
    # And it resumes at the anchor on its prefix's KV and state, in its turn.
    node.step_until(lambda: _first_forward(node, again) is not None, steps=30)
    assert _first_forward(node, again) == anchor_tokens
    assert all(kv and state for _id, _lo, kv, state in node.resumes)
    assert node.engine._num_parked_remote_kv == 0


# ------------------------------------------------------------ the joint load
def test_a_joint_early_load_lands_both_legs_before_its_prefill(
    prefill_node, server, early
):
    node = prefill_node(policy="lazy")
    first, anchor_tokens, h = _sent_out_and_evicted(node)
    delayer = _hold(node)
    armed = _record_parks(node)
    again = _next_turn(first)
    node.engine.add(again)
    node.step_until(lambda: again.status == PARKED, steps=4)
    # One step carried both legs, and every stage armed one park for them.
    assert [req.req_id for req in node.loads] == [again.id]
    assert [(rid, ph) for rid, ph, _slot in node.state_loads] == [(again.id, h)]
    assert sorted(i for i, *_ in armed) == list(range(len(node.stages)))
    assert all(rid == again.id and kv and st for _i, rid, kv, st in armed)
    # The last stage reports a step late: a FIRE now finds it still loading.
    delayer.allow = True
    node.step()
    assert _first_forward(node, again) is None
    # Both legs in on every stage: it resumes at the anchor on both.
    node.step()
    assert node.resumes[-1] == (again.id, anchor_tokens, True, True)
    stats = node.bm.state_offload.stats()
    assert (stats["loads_completed"], stats["loads_failed"]) == (1, 0)
    assert node.engine._early_load.submitted_total == 1


def test_a_joint_early_load_with_a_missing_leg_uses_neither(
    prefill_node, server, early
):
    node = prefill_node(policy="lazy")
    first, _anchor_tokens, h = _sent_out_and_evicted(node)
    delayer = _hold(node)
    server.fail_gets.add(node.stage_of(5).state.key(h))
    again = _next_turn(first)
    node.engine.add(again)
    node.step_until(lambda: again.status == PARKED, steps=4)
    assert len(node.loads) == 1 and len(node.state_loads) == 1
    delayer.allow = True
    node.step_until(lambda: _first_forward(node, again) is not None, steps=10)
    # Stage 5's image missed: the pair failed on every stage, and the request
    # computed its prompt from the start -- the KV leg that landed unused.
    assert _first_forward(node, again) == 0
    stats = node.bm.state_offload.stats()
    assert (stats["loads_completed"], stats["loads_failed"]) == (0, 1)
    assert h not in node.bm.state_offload.hashes
    node.step_until(lambda: again.num_cached_tokens >= again.num_prompt_tokens)
    assert node.holds(again)


def _turn(first, base) -> Sequence:
    """`first`'s prompt and one new block of its own."""
    return Sequence(
        list(first.token_ids[: first.num_prompt_tokens])
        + list(range(base, base + BLOCK)),
        BLOCK,
        sampling_params=SamplingParams(max_tokens=2),
        has_per_req_cache=True,
    )


def test_every_joint_load_that_lands_in_a_step_prefills_in_the_next_pass(
    prefill_node, server, early
):
    node = prefill_node(policy="eager", kv_blocks=24)
    first, anchor_tokens, h = _out_of_a_larger_hbm(node)
    delayer = _hold(node)
    a, b = _turn(first, 50_000), _turn(first, 60_000)
    node.engine.add(a)
    node.engine.add(b)
    node.step_until(lambda: a.status == b.status == PARKED, steps=4)
    loads = sorted((rid, ph) for rid, ph, _slot in node.state_loads)
    assert loads == sorted([(a.id, h), (b.id, h)])
    assert node.engine._still_loading(a) and node.engine._still_loading(b)
    node.step()  # the late stage's report: both parks released together
    assert not node.engine._still_loading(a)
    assert not node.engine._still_loading(b)
    delayer.allow = True
    forwards = len(node.forwards)
    node.step()
    assert {sid for sid, _lo, _end in node.forwards[forwards:]} == {a.id, b.id}
    assert _first_forward(node, a) == _first_forward(node, b) == anchor_tokens
    assert all(kv and state for _id, _lo, kv, state in node.resumes)


# ------------------------------------------------------ a stale prefetch answer
def test_a_stale_answer_is_asked_again_and_the_request_loads_once(
    prefill_node, server, early, monkeypatch
):
    """Its answer outlives the TTL while the request cannot be loaded early
    (no Active Slot to spare): it is asked again on a lookup thread, never on
    the scheduler's. Then its admission waits for a touch verdict on its
    image. Through both it gets one park, one KV load and one image load."""
    node = prefill_node(policy="lazy")
    first, anchor_tokens, h = _sent_out_and_evicted(node)
    delayer = _hold(node)
    lookup = node.sched._lookup_client
    sync_lookups, submits = [], []
    run, submit = lookup._run, lookup.submit
    lookup._run = lambda *a: sync_lookups.append(a) or run(*a)
    lookup.submit = lambda seq, sid: submits.append(sid) or submit(seq, sid)
    monkeypatch.setattr(umbp_scheduler, "_ANSWER_TTL_S", 0.0)
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "0")  # no slot share
    again = _next_turn(first)
    sid = str(again.id)
    node.engine.add(again)
    for _ in range(3):
        node.step()
    # Every pass found the last answer stale and asked again; none was taken.
    assert submits.count(sid) >= 3
    assert not node.sched.lookup_ready(again)
    assert again.status == SequenceStatus.WAITING and not again.block_table
    # Room again, a fresh answer, and an image the index wants confirmed:
    # the admission waits for its touch verdict.
    monkeypatch.setattr(umbp_scheduler, "_ANSWER_TTL_S", 60.0)
    monkeypatch.setenv("ATOM_OFFLOAD_EARLY_LOAD_MAX_FRAC", "1")
    offload = node.bm.state_offload
    offload.verified_for_s = 0.0
    node.step_until(lambda: offload.stats()["loads_deferred_for_verify"] >= 1)
    assert again.status == SequenceStatus.WAITING and not again.block_table
    asked = submits.count(sid)
    # The verdict confirms the image: it parks, once.
    offload.verified_for_s = 60.0
    node.step_until(lambda: again.status == PARKED, steps=20)
    assert {t.prefix_hash for t in node.touches} == {h}
    assert submits.count(sid) == asked  # its held answer was not asked again
    assert node.engine._num_parked_remote_kv == 1
    delayer.allow = True
    node.step_until(lambda: again.status == SequenceStatus.FINISHED, steps=20)
    assert [req.req_id for req in node.loads] == [again.id]
    assert [(rid, ph) for rid, ph, _slot in node.state_loads] == [(again.id, h)]
    assert _first_forward(node, again) == anchor_tokens
    assert all(kv and state for _id, _lo, kv, state in node.resumes)
    assert offload.stats()["loads_attempted"] == 1
    assert not offload.pending_loads
    assert node.engine._num_parked_remote_kv == 0
    assert node.engine._early_load.submitted_total == 1
    assert sid not in lookup.pending_ids()
    assert sync_lookups == []


# ------------------------------------------------ the e2e scenarios, early
@pytest.mark.parametrize(
    "scenario",
    [
        "test_an_image_one_stage_cannot_read_is_recomputed_and_forgotten",
        "test_a_state_only_load_when_the_kv_stayed_in_hbm",
        "test_an_abort_during_a_joint_load_settles",
        "test_a_newer_anchor_supersedes_the_tier_copy_and_an_older_one_still_serves",
    ],
)
def test_the_e2e_scenarios_hold_with_the_early_load(
    prefill_node, server, early, scenario
):
    getattr(e2e, scenario)(prefill_node, server)


@pytest.mark.parametrize("policy", ["eager", "lazy"])
def test_the_round_trip_holds_with_the_early_load(prefill_node, server, early, policy):
    e2e.test_a_k3_prompt_evicted_from_hbm_comes_back_with_its_state_on_every_stage(
        prefill_node, server, policy
    )


def test_the_touch_verdict_hold_holds_with_the_early_load(
    prefill_node, server, early, monkeypatch
):
    e2e.test_a_touch_that_finds_an_image_gone_lowers_the_boundary_before_parking(
        prefill_node, server, monkeypatch
    )


def test_a_kv_chunk_one_stage_lost_caps_the_joint_before_an_early_load(
    prefill_node, server, early
):
    """`test_a_kv_chunk_one_stage_lost_caps_the_joint`, early: no rung above
    the HBM hit, so nothing is loaded and the image stays loadable. (Its exact
    `no_rung_above_hbm` count does not carry over: the gate counts each time a
    lookup answer is weighed, and the early load weighs it as well.)"""
    node = prefill_node(policy="lazy")
    first, anchor_tokens, h = _sent_out_and_evicted(node)
    del server.at()[node.kv_key(6, e2e._digests(first)[anchor_tokens // BLOCK - 1])]
    again = _next_turn(first)
    node.prefill(again)
    assert node.bm.joint_skips.get("no_rung_above_hbm", 0) >= 1
    assert node.loads == [] and node.state_loads == []
    assert node.engine._early_load.skips["no_tier_load"] >= 1
    assert h in node.bm.state_offload.hashes
    assert node.holds(again)


def test_the_round_trip_loads_early(prefill_node, server, early):
    """The scenarios above take the early load, not the admission pass."""
    node = prefill_node(policy="lazy")
    first, _anchor_tokens, h = _sent_out_and_evicted(node)
    assert node.engine._early_load.submitted_total == 0
    node.prefill(_next_turn(first))
    assert node.engine._early_load.submitted_total == 1
    assert _anchor_hash(node, first) == h
