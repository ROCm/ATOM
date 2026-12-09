# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Prefill policy while decodes run: ATOM_SCHED_DECODE_PREFILL_CAP and
# ATOM_SCHED_PREFILL_DUTY (atom/model_engine/scheduler.py, prefill_policy.py).
from collections import deque
from unittest import mock

from conftest import MockConfig

from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus, SequenceType

# The ITL-risk stall model has no default; tests that turn the hold on give
# it one (an empty value unsets it again).
_STALL_MODEL = {
    "ATOM_SCHED_ITL_RISK_PF_FIXED_MS": "31.6",
    "ATOM_SCHED_ITL_RISK_PF_MS_PER_KTOK": "18.65",
}


def _sched(**env):
    env = {**_STALL_MODEL, **env}
    with mock.patch.dict("os.environ", {k: str(v) for k, v in env.items()}):
        return Scheduler(
            MockConfig(
                max_num_seqs=4,
                max_num_batched_tokens=512,
                max_model_len=4096,
                num_kvcache_blocks=400,
                enable_chunked_prefill=True,
            )
        )


def _decoding(seq_factory, tokens):
    seq = seq_factory(tokens)
    seq.status = SequenceStatus.RUNNING
    seq.type = SequenceType.DECODE
    return seq


def test_cap_applies_only_while_decoding(seq_factory):
    sched = _sched(ATOM_SCHED_DECODE_PREFILL_CAP=128)
    assert sched._decode_prefill_cap == 128
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    # No decode running: the full 512-token budget.
    assert batch.total_tokens_num_prefill == 400

    sched = _sched(ATOM_SCHED_DECODE_PREFILL_CAP=128)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 128
    # The cap rides in the tick's prefill limits; the budget is never lowered.
    assert sched.max_num_batched_tokens == 512


def test_cap_off_by_default(seq_factory):
    sched = _sched()
    assert not sched._decode_prefill_cap
    assert sched._prefill_duty is None
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 400


def test_duty_hold_schedules_decode_only(seq_factory):
    sched = _sched(ATOM_SCHED_PREFILL_DUTY=0.5)
    assert sched._prefill_duty is not None
    dec = _decoding(seq_factory, [1, 2, 3, 4])
    sched.running = deque([dec])
    sched.add(seq_factory(list(range(64))))
    with mock.patch.object(sched._prefill_duty, "hold", return_value=True) as hold:
        batch, _ = sched.schedule()
    hold.assert_called_once()
    assert batch.total_seqs_num_prefill == 0
    assert batch.total_seqs_num_decode == 1
    assert len(sched.waiting) == 1
    with mock.patch.object(sched._prefill_duty, "hold", return_value=False):
        batch, _ = sched.schedule()
    assert batch.total_seqs_num_prefill == 1


def test_no_duty_hold_when_waiting_holds_no_local_prefill(seq_factory):
    # A decode rank whose waiting queue holds only a request parked for its
    # remote KV (nothing to prefill locally) is not held: the hold would only
    # delay that request's admission once its KV lands.
    sched = _sched(ATOM_SCHED_PREFILL_DUTY=0.5)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    parked = seq_factory(list(range(64)))
    sched.add(parked)
    parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    decoding = []
    hold = sched._prefill_duty.hold

    def record(now, is_decoding, oldest_wait_s=None):
        decoding.append(is_decoding)
        return hold(now, is_decoding, oldest_wait_s)

    with mock.patch.object(sched._prefill_duty, "hold", side_effect=record):
        sched.schedule()
    assert decoding == [False]
    # With a local prefill waiting, the same rank is asked as decoding.
    sched.add(seq_factory(list(range(64))))
    decoding.clear()
    with mock.patch.object(sched._prefill_duty, "hold", side_effect=record):
        sched.schedule()
    assert decoding == [True]


def test_idle_cap_applies_only_without_decodes(seq_factory):
    # ATOM_SCHED_IDLE_PREFILL_CAP is the idle twin.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=256)
    assert sched._idle_prefill_cap == 256 and not sched._decode_prefill_cap
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 256
    assert sched.max_num_batched_tokens == 512

    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=256)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    # decodes running and no decode cap: the full budget, as before
    assert batch.total_tokens_num_prefill == 400


def test_idle_and_decode_caps_together(seq_factory):
    env = {"ATOM_SCHED_IDLE_PREFILL_CAP": 256, "ATOM_SCHED_DECODE_PREFILL_CAP": 128}
    sched = _sched(**env)
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 256
    sched = _sched(**env)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 128
    assert sched.max_num_batched_tokens == 512


def test_idle_cap_off_by_default_and_clamped(seq_factory):
    assert _sched()._idle_prefill_cap == 0
    assert _sched(ATOM_SCHED_IDLE_PREFILL_CAP=4096)._idle_prefill_cap == 512


def _sched_no_chunking(**env):
    with mock.patch.dict("os.environ", {k: str(v) for k, v in env.items()}):
        return Scheduler(
            MockConfig(
                max_num_seqs=4,
                max_num_batched_tokens=512,
                max_model_len=4096,
                num_kvcache_blocks=400,
                enable_chunked_prefill=False,
            )
        )


def test_caps_are_ignored_without_chunked_prefill(seq_factory):
    # A 400-token prompt cannot be split; under a 128-token cap it would have
    # been rejected as "input tokens > max_num_batched_tokens=128".
    sched = _sched_no_chunking(ATOM_SCHED_DECODE_PREFILL_CAP=128)
    assert sched._decode_prefill_cap == 0
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 400
    assert not sched._rejected


def test_cap_rides_in_prefill_limits_not_the_configured_budget(seq_factory):
    # Inside a capped tick only `PrefillLimits.tokens` drops: chunk geometry,
    # calibration and static admissibility keep reading the configured budget.
    sched = _sched(ATOM_SCHED_DECODE_PREFILL_CAP=128)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(400))))
    seen = []
    capped = sched._capped_prefill_limits

    def spy():
        limits = capped()
        seen.append((limits.tokens, sched.max_num_batched_tokens))
        return limits

    with mock.patch.object(sched, "_capped_prefill_limits", side_effect=spy):
        batch, _ = sched.schedule()
    assert seen == [(128, 512)]
    assert batch.total_tokens_num_prefill == 128
    atomic = seq_factory(list(range(400)))
    sched.enable_chunked_prefill = False  # atomic prompt (as multimodal is)
    assert sched._unschedulable_reason(atomic) is None  # 400 <= 512


def test_nonpositive_duty_time_constant_is_rejected_at_startup():
    import pytest

    for bad in ("0", "-1", "nan"):
        with pytest.raises(ValueError):
            _sched(ATOM_SCHED_PREFILL_DUTY=0.5, ATOM_SCHED_PREFILL_DUTY_TAU_S=bad)


def test_negative_caps_are_rejected_at_startup():
    import pytest

    for name in ("ATOM_SCHED_DECODE_PREFILL_CAP", "ATOM_SCHED_IDLE_PREFILL_CAP"):
        with pytest.raises(ValueError):
            _sched(**{name: -1})
        with pytest.raises(ValueError):
            _sched(**{name: "x"})


def test_decode_cap_is_floored_at_one_full_decode_batch():
    # (spec_k + 1) * max_num_seqs = 4 here: a smaller cap would starve decode.
    assert _sched(ATOM_SCHED_DECODE_PREFILL_CAP=1)._decode_prefill_cap == 4


def test_atomic_prompt_above_the_cap_is_admitted(seq_factory):
    # An atomic (never chunked) prompt larger than the idle cap used to be
    # requeued on every tick, with nothing running to change the cap.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=256)
    seq = seq_factory(list(range(400)))
    seq.multimodal_data = {}  # no embedding spans: atomic
    sched.add(seq)
    batch, _ = sched.schedule()
    assert batch is not None and batch.total_tokens_num_prefill == 400
    assert sched.max_num_batched_tokens == 512
    # A chunkable prompt is still capped.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=256)
    sched.add(seq_factory(list(range(400))))
    batch, _ = sched.schedule()
    assert batch.total_tokens_num_prefill == 256


def test_observe_is_fed_by_every_schedule_call(seq_factory):
    sched = _sched(ATOM_SCHED_PREFILL_DUTY=0.5, ATOM_SCHED_ITL_RISK_MS=5.0)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    with (
        mock.patch.object(sched._prefill_duty, "observe") as duty_obs,
        mock.patch.object(sched._itl_risk, "observe") as risk_obs,
    ):
        sched.schedule()
        sched.add(seq_factory(list(range(64))))
        sched.schedule()
    assert [c.args[1] for c in duty_obs.call_args_list] == ["d", "p"]
    assert [c.args[1] for c in risk_obs.call_args_list] == ["d", "p"]


def test_local_holds_stay_off_when_the_group_prefills(seq_factory):
    # With token graphs, the group prefill decision is the delayer's reduce;
    # the per-rank holds must not veto it (they would turn this rank's decode
    # into an idle step).
    sched = _sched(ATOM_SCHED_PREFILL_DUTY=0.5, ATOM_SCHED_FINISH_HOLD_LEFT=8)
    sched.running = deque([_decoding(seq_factory, [1, 2, 3, 4])])
    sched.add(seq_factory(list(range(64))))
    with (
        mock.patch.object(sched, "_group_prefill_tick", return_value=True),
        mock.patch.object(sched._prefill_duty, "hold") as duty_hold,
        mock.patch.object(sched._finish_hold, "hold") as finish_hold,
    ):
        sched.schedule()
    duty_hold.assert_not_called()
    finish_hold.assert_not_called()


def test_disaggregated_prefill_scheduler_warns_about_ignored_flags(caplog):
    import logging

    from atom.model_engine.scheduler import PrefillScheduler

    cfg = MockConfig(
        max_num_seqs=4,
        max_num_batched_tokens=512,
        max_model_len=4096,
        num_kvcache_blocks=400,
        enable_chunked_prefill=True,
    )
    env = {"ATOM_SCHED_DECODE_PREFILL_CAP": "128", "ATOM_SCHED_PREFILL_DUTY": "0.5"}
    with mock.patch.dict("os.environ", env), caplog.at_level(logging.WARNING):
        PrefillScheduler(cfg)
    assert "ATOM_SCHED_DECODE_PREFILL_CAP" in caplog.text
    assert "ATOM_SCHED_PREFILL_DUTY" in caplog.text


def test_capped_stateful_prefill_budget_covers_the_replay(seq_factory):
    # A forward that finishes a stateful prompt starts `min_final_prefill_rows`
    # before its end (`replay_start`), so with a cap near that size the next
    # chunk ended at or below `resume` and `_partial_prefill_chunk` returned 0
    # on every capped tick. The tick's budget must cover replay + one block.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=128)
    seq = seq_factory(list(range(200)))
    seq.status = SequenceStatus.RUNNING
    seq.num_cached_tokens = 128
    seq.is_partial_prefill = True
    sched.running = deque([seq])
    sched._partial_prefill_count = 1
    with mock.patch.object(sched.block_manager, "replay_start", return_value=0):
        seen = _budget_seen(sched)
    assert seen == [128 + sched.block_manager.hash_block_size]
    assert sched.max_num_batched_tokens == 512


def _budget_seen(sched):
    """The prefill token budget (`PrefillLimits.tokens`) one `schedule()`
    hands to `_schedule()`'s admission."""
    seen = []
    capped = sched._capped_prefill_limits

    def spy():
        limits = capped()
        seen.append(limits.tokens)
        return limits

    with (
        mock.patch.object(sched, "_capped_prefill_limits", side_effect=spy),
        mock.patch.object(
            sched, "_prioritize_ready_remote_kv_requests", side_effect=_StopTick
        ),
    ):
        try:
            sched.schedule()
        except _StopTick:
            pass
    return seen


class _StopTick(Exception):
    """Ends a tick right after its prefill limits are chosen."""


def test_replay_floor_skips_partials_that_do_not_replay(seq_factory):
    # A stateless (or already past its replay) partial prefill keeps the cap;
    # a full hash block is only added when the chunk restarts below `resume`.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=2)
    seq = seq_factory(list(range(200)))
    seq.status = SequenceStatus.RUNNING
    seq.num_cached_tokens = 128
    seq.is_partial_prefill = True
    sched.running = deque([seq])
    sched._partial_prefill_count = 1
    assert sched.block_manager.hash_block_size > 2
    assert _budget_seen(sched) == [2]  # replay_start(...) == resume: no replay


def test_waiting_prefix_hit_gets_the_replay_floor(seq_factory):
    # A waiting stateful prefix hit resumes `replay_start` below its hit; under
    # a cap narrower than that replay, `_waits_below_resume` requeued it on
    # every tick. The capped budget covers replay + one hash block.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=16)
    bm = sched.block_manager
    hbs = bm.hash_block_size
    seq = seq_factory(list(range(200)))
    seq.has_per_req_cache = True
    sched.add(seq)
    hit_blocks = 128 // hbs
    with (
        mock.patch.object(bm, "can_allocate_memoized", return_value=hit_blocks),
        mock.patch.object(bm, "replay_start", side_effect=lambda s, r, hit: r - 64),
    ):
        assert _budget_seen(sched) == [64 + hbs]
    # Without a hit nothing replays: the cap stays.
    with mock.patch.object(bm, "can_allocate_memoized", return_value=0):
        assert _budget_seen(sched) == [16]
    # A DeepSeek-V4 bounded replay never waits: the cap stays.
    seq.replays_hit = True
    with (
        mock.patch.object(bm, "can_allocate_memoized", return_value=hit_blocks),
        mock.patch.object(bm, "replay_start", side_effect=lambda s, r, hit: r - 64),
    ):
        assert _budget_seen(sched) == [16]


def test_waiting_tier_resume_gets_the_replay_floor(seq_factory):
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=16)
    hbs = sched.block_manager.hash_block_size
    seq = seq_factory(list(range(200)))
    seq.has_per_req_cache = True
    sched.add(seq)
    with mock.patch.object(sched, "_tier_waiter_resume", return_value=(128, 64)):
        assert _budget_seen(sched) == [64 + hbs]


def test_waiting_replay_is_admitted_across_capped_ticks():
    # Multi-tick, nothing mocked: a stateful Scheduler under a `replay` state
    # transfer (a hit rebuilds its state from one hash block below it), a real
    # prefix hit from a finished identical prompt, and an idle cap of 2 tokens,
    # below that block. Without the floor the second request waited below its
    # resume (`_waits_below_resume`) on every tick, forever.
    from test_state_checkpoint import BLOCK, ckpt_config, run_prompt, stateful_seq

    from atom.model_engine.state_runtime import StateRuntime, StateTransfer

    with mock.patch.dict("os.environ", {"ATOM_SCHED_IDLE_PREFILL_CAP": "2"}):
        sched = Scheduler(
            ckpt_config(), state_runtime=StateRuntime(transfer=StateTransfer.replay())
        )
    bm = sched.block_manager
    prompt = list(range(1000, 1000 + 10 * BLOCK + 1))
    first = stateful_seq(prompt)
    run_prompt(bm, first)
    bm.deallocate(first)
    second = stateful_seq(prompt)
    sched.add(second)
    assert bm.can_allocate_memoized(second) > 0  # a real hit, which replays
    admitted = False
    for _ in range(5):
        out = sched.schedule()
        if out is not None and out[0].total_seqs_num_prefill:
            admitted = True
            break
    assert admitted and second not in sched.waiting
    # It resumed one block below its hit, and the step passed the hit.
    assert out[0].total_tokens_num_prefill > BLOCK


def test_all_flags_unset_leaves_schedule_untouched(seq_factory):
    # Default-off guarantee: no cap, no hold object, no probe walk, and
    # `_schedule()` sees the configured budget and the same limits object.
    sched = _sched()
    assert sched._prefill_duty is None
    assert sched._finish_hold is None and sched._itl_risk is None
    assert not sched.block_manager.demote_generated
    limits = sched._unreserved_prefill_limits
    seq = seq_factory(list(range(400)))
    seq.has_per_req_cache = True
    sched.add(seq)
    seen = []
    with mock.patch.object(
        sched.block_manager, "can_allocate_memoized", side_effect=AssertionError
    ):
        assert sched._capped_prefill_limits() is limits
    with (
        mock.patch.object(
            sched.block_manager, "can_allocate_memoized", side_effect=AssertionError
        ),
        mock.patch.object(
            sched,
            "_schedule",
            side_effect=lambda: seen.append(
                (sched.max_num_batched_tokens, sched._unreserved_prefill_limits)
            ),
        ),
    ):
        sched.schedule()
    assert seen == [(512, limits)]


def test_timing_holds_are_off_under_pipeline_parallelism(caplog):
    import logging

    env = {
        **_STALL_MODEL,
        "ATOM_SCHED_PREFILL_DUTY": "0.5",
        "ATOM_SCHED_ITL_RISK_MS": "5",
    }
    cfg = MockConfig(
        max_num_seqs=4,
        max_num_batched_tokens=512,
        max_model_len=4096,
        num_kvcache_blocks=400,
        enable_chunked_prefill=True,
        pipeline_parallel_size=2,
    )
    with mock.patch.dict("os.environ", env), caplog.at_level(logging.WARNING):
        sched = Scheduler(cfg)
    assert sched._prefill_duty is None and sched._itl_risk is None
    assert "pipeline parallelism" in caplog.text


def test_schedule_resets_pending_timing_after_an_idle_gap(seq_factory):
    sched = _sched(ATOM_SCHED_PREFILL_DUTY=0.5, ATOM_SCHED_ITL_RISK_MS=5.0)
    with (
        mock.patch.object(sched._prefill_duty, "idle") as duty_idle,
        mock.patch.object(sched._itl_risk, "idle") as risk_idle,
    ):
        sched.add(seq_factory(list(range(64))))
        sched.schedule()  # nothing in flight before it: an idle boundary
        assert duty_idle.call_count == 1 and risk_idle.call_count == 1
        sched.schedule()  # the prefill is running now: not idle
        assert duty_idle.call_count == 1 and risk_idle.call_count == 1


def test_a_head_parked_for_remote_kv_is_not_probed(seq_factory):
    # A stateful head parked for a remote / tier KV load keeps the replay flags
    # admission set for that load: the capped budget must not re-probe it
    # (`_replay_hit` clears them), and it gets no replay floor this tick.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=16)
    bm = sched.block_manager
    seq = seq_factory(list(range(200)))
    seq.has_per_req_cache = True
    sched.add(seq)
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    seq.replays_hit = seq.replay_kv_load = True
    with mock.patch.object(bm, "can_allocate_memoized") as probe:
        assert sched._capped_prefill_limits().tokens == 16
    probe.assert_not_called()
    assert seq.replays_hit and seq.replay_kv_load


def test_caps_and_holds_are_off_with_mixed_prefill_decode(caplog):
    # A mixed step schedules decodes inside the prefill budget: a cap would
    # leave tail decodes behind the prefill, and the holds would count every
    # mixed step as a prefill stall.
    import logging

    env = {
        **_STALL_MODEL,
        "ATOM_SCHED_DECODE_PREFILL_CAP": "512",
        "ATOM_SCHED_IDLE_PREFILL_CAP": "256",
        "ATOM_SCHED_PREFILL_DUTY": "0.5",
        "ATOM_SCHED_FINISH_HOLD_LEFT": "64",
        "ATOM_SCHED_ITL_RISK_MS": "5",
    }
    cfg = MockConfig(
        max_num_seqs=4,
        max_num_batched_tokens=512,
        max_model_len=4096,
        num_kvcache_blocks=400,
        enable_chunked_prefill=True,
        enable_mixed_prefill_decode=True,
    )
    with mock.patch.dict("os.environ", env), caplog.at_level(logging.WARNING):
        sched = Scheduler(cfg)
    assert sched._decode_prefill_cap == 0 and sched._idle_prefill_cap == 0
    assert sched._prefill_duty is None
    assert sched._finish_hold is None and sched._itl_risk is None
    assert "enable_mixed_prefill_decode" in caplog.text


def test_floors_skip_a_head_phase2_walks_past(seq_factory):
    # A head parked on a tier lookup is walked past by Phase 2; the atomic
    # floor is sized for the waiter it would admit instead, so that one is not
    # held back until the head's lookup resolves.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=256)
    parked = seq_factory(list(range(64)))
    atomic = seq_factory(list(range(400)))
    atomic.multimodal_data = {}  # no embedding spans: atomic
    sched.add(parked)
    sched.add(atomic)
    with mock.patch.object(
        sched, "_head_waits_on_tier_lookup", side_effect=lambda s: s is parked
    ):
        assert sched._first_admissible_waiter() is atomic
        assert sched._capped_prefill_limits().tokens == 400
    # Without the parked head in front, the same waiter gets the same floor.
    with mock.patch.object(sched, "_head_waits_on_tier_lookup", return_value=False):
        assert sched._first_admissible_waiter() is parked
        assert sched._capped_prefill_limits().tokens == 256


def test_floors_skip_a_parked_load_and_stop_at_the_bypass_limit(seq_factory):
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=64)
    loading = seq_factory(list(range(300)))
    loading.multimodal_data = {}  # atomic, but its remote KV load is in flight
    nxt = seq_factory(list(range(32)))
    sched.add(loading)
    sched.add(nxt)
    loading.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert sched._first_admissible_waiter() is nxt
    assert sched._capped_prefill_limits().tokens == 64
    # Phase 2 walks past at most `_prefix_bypass_limit()` lookup waiters.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=64)
    parked = [seq_factory(list(range(8))) for _ in range(sched._prefix_bypass_limit())]
    for seq in parked:
        sched.add(seq)
    last = seq_factory(list(range(8)))
    sched.add(last)
    in_lookup = set(map(id, parked))
    with mock.patch.object(
        sched, "_head_waits_on_tier_lookup", side_effect=lambda s: id(s) in in_lookup
    ):
        assert sched._first_admissible_waiter() is last
        in_lookup.add(id(last))
        assert sched._first_admissible_waiter() is None


def test_finish_hold_knobs_read_through_the_validated_helper(monkeypatch):
    import pytest

    from atom.utils import envs

    monkeypatch.setenv("ATOM_SCHED_FINISH_HOLD_LEFT", "")
    monkeypatch.setenv("ATOM_SCHED_FINISH_HOLD_MAX_TOKENS", "")
    assert envs.ATOM_SCHED_FINISH_HOLD_LEFT == 0
    assert envs.ATOM_SCHED_FINISH_HOLD_MAX_TOKENS == 400
    monkeypatch.setenv("ATOM_SCHED_FINISH_HOLD_MAX_TOKENS", "-1")
    with pytest.raises(ValueError, match="ATOM_SCHED_FINISH_HOLD_MAX_TOKENS"):
        _ = envs.ATOM_SCHED_FINISH_HOLD_MAX_TOKENS
    monkeypatch.setenv("ATOM_SCHED_FINISH_HOLD_LEFT", "x")
    with pytest.raises(ValueError, match="ATOM_SCHED_FINISH_HOLD_LEFT"):
        _ = envs.ATOM_SCHED_FINISH_HOLD_LEFT


def test_floor_walk_stops_after_four_examined_waiters(seq_factory):
    # One walk (`_phase2_heads`) serves the prefillable probe and the floors,
    # so the floors stop where the probe does: four examined entries.
    sched = _sched(ATOM_SCHED_IDLE_PREFILL_CAP=64)
    gone = [seq_factory(list(range(8))) for _ in range(4)]
    for seq in gone:
        sched.add(seq)
        seq.status = SequenceStatus.ABORTED
    sched.add(seq_factory(list(range(8))))
    assert sched._first_admissible_waiter() is None
    assert not sched._can_admit_head_prefill()


def test_itl_risk_needs_its_stall_model_set(caplog):
    # No default stall model: the constants are one model's prefill timing.
    import logging

    with caplog.at_level(logging.WARNING):
        sched = _sched(
            ATOM_SCHED_ITL_RISK_MS=5.0, ATOM_SCHED_ITL_RISK_PF_MS_PER_KTOK=""
        )
    assert sched._itl_risk is None
    assert "ATOM_SCHED_ITL_RISK_PF_FIXED_MS" in caplog.text
    sched = _sched(
        ATOM_SCHED_ITL_RISK_MS=5.0,
        ATOM_SCHED_ITL_RISK_PF_FIXED_MS=30,
        ATOM_SCHED_ITL_RISK_PF_MS_PER_KTOK=20,
    )
    assert sched._itl_risk is not None
    assert abs(sched._itl_risk.stall_s(1000) - 0.05) < 1e-12
