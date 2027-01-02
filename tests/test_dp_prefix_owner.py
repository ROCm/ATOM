# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Session affinity with ATOM_DP_SESSION_PREFIX_OWNER_TOKENS
(`dp_routing/prefix_owner.py`).

Session affinity places a new session on the lightest rank. With the switch
set, a new session goes to the rank whose completed prefills cover the longest
prefix of its prompt instead, when that is enough tokens more than the
lightest rank holds and the rank is not too far ahead in requests in flight.
Later turns stay on the session's rank, or leave it once it is crowded where
the KV connector sets `session_migrate_margin`.

Managers with their shared state set up as at startup (`_init_shared_state`)
and no engine cores, sockets or GPU.
"""

import array
import functools
import logging
from types import SimpleNamespace

import pytest

from atom.config import KVEventsConfig
from atom.kv_transfer.disaggregation.factory import OffloadTierProfile
from atom.kv_transfer.offload.tier import PoolSharing, PrefixResume
from atom.model_engine.dp_routing.policies import PrefixCredit, SessionPolicy
from atom.model_engine.dp_routing.prefix_owner import (
    PrefixOwnerSessionPolicy,
    session_policy,
)
from atom.model_engine.dp_routing.prefix_spread import PrefixSpreadRouter
from atom.model_engine.engine_core_mgr import CoreManager
from atom.model_engine.prefix_hash import ShippedChain

HBS = 128
SWITCH = "ATOM_DP_SESSION_PREFIX_OWNER_TOKENS"


class _Seq:
    def __init__(self, seq_id, tokens, session=None, first_block=0):
        self.id = seq_id
        self.num_prompt_tokens = tokens
        self.dp_session_id = session
        self.dp_parent_session_id = None
        self.cache_seed = -1
        # Prompts with the same `first_block` are prefixes of one token stream.
        blocks = range(first_block, first_block + tokens // HBS)
        self.prompt_hash_chain = ShippedChain(
            HBS, -1, tokens, 0, array.array("Q", blocks)
        )


def _config(**overrides):
    values = {
        "dp_load_balance": "least_tokens",
        "max_num_seqs": 256,
        "keep_finished_outputs": False,
        "asyncio_mode": False,
        "kv_events_config": KVEventsConfig(),
        "enable_prefix_caching": True,
        "enable_dwdp": False,
        "pipeline_parallel_size": 1,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _mgr(
    monkeypatch, n_ranks=2, owner_tokens=16384, extra_reqs=8, affinity=True, **config
):
    """A manager as `CoreManager.__init__` sets it up, short of its engines."""
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1" if affinity else "0")
    monkeypatch.setenv(SWITCH, str(owner_tokens))
    monkeypatch.setenv("ATOM_DP_SESSION_PREFIX_OWNER_MAX_EXTRA_REQS", str(extra_reqs))
    mgr = CoreManager.__new__(CoreManager)
    mgr._init_shared_state(
        _config(**config), label="Engine Core Mgr", local_engine_count=n_ranks
    )
    return mgr


def _route(mgr, seq, explicit_rank=None):
    with mgr._lb_lock:
        route = mgr._select_dp_rank_for_seq_locked(seq, explicit_rank)
        mgr._charge_seq_load_locked(seq, route.rank, credit=route.credit)
    return route.rank


def _finish(mgr, seq):
    """First token out, then the request ends."""
    mgr._mark_seq_prefill_complete(seq.id)
    mgr._release_seq(seq.id)


def _count(mgr, name):
    return mgr._dp_route_counters[name]


def _counters(mgr):
    """The rule's own counters, without the new sessions it has seen."""
    counters = dict(mgr._get_dp_policy().counters)
    del counters["new_sessions"]
    return counters


def _first_session(mgr, tokens=65536):
    """A finished session; returns its request and rank."""
    first = _Seq(1, tokens, session="parent")
    rank = _route(mgr, first)
    _finish(mgr, first)
    return first, rank


NOTHING = {"follows": 0, "refused_threshold": 0, "refused_guard": 0, "gained_tokens": 0}


def test_new_session_follows_the_rank_that_holds_its_prefix(monkeypatch):
    mgr = _mgr(monkeypatch)
    assert isinstance(mgr._get_dp_policy(), PrefixOwnerSessionPolicy)
    _, owner = _first_session(mgr)
    # The owner is the heavier rank now: by load alone the child goes elsewhere.
    mgr._rank_tokens[owner] = 20_000
    child = _Seq(2, 70_000, session="child")
    assert _route(mgr, child) == owner
    assert mgr._dp_session_owners["child"] == owner
    assert _counters(mgr) == {**NOTHING, "follows": 1, "gained_tokens": 65_536}
    # A new session to the manager like any other.
    assert _count(mgr, "affinity_new_total") == 2
    # Charged its prompt less the prefix it moved for.
    assert mgr._seq_load[2][2] == 70_000 - 65_536


def test_off_places_by_load_alone(monkeypatch):
    mgr = _mgr(monkeypatch, owner_tokens=0)
    assert mgr._session_policy is SessionPolicy
    assert type(mgr._get_dp_policy()) is SessionPolicy
    _, owner = _first_session(mgr)
    mgr._rank_tokens[owner] = 20_000
    child = _Seq(2, 70_000, session="child")
    assert _route(mgr, child) == 1 - owner
    assert mgr._seq_load[2][2] == 70_000
    assert _count(mgr, "affinity_new_total") == 2


def test_a_prefix_below_the_threshold_does_not_move_a_session(monkeypatch):
    mgr = _mgr(monkeypatch)
    _, owner = _first_session(mgr, tokens=8192)
    mgr._rank_tokens[owner] = 20_000
    child = _Seq(2, 70_000, session="child")
    assert _route(mgr, child) == 1 - owner
    assert mgr._seq_load[2][2] == 70_000
    assert _counters(mgr) == {**NOTHING, "refused_threshold": 1}


@pytest.mark.parametrize(
    "owner_tokens, rank, charged", [(16384, 1, 70_000), (8192, 0, 70_000 - 65_536)]
)
def test_the_threshold_counts_what_the_lightest_rank_lacks(
    monkeypatch, owner_tokens, rank, charged
):
    """Both ranks hold a prefix: only the difference is a reason to move."""
    mgr = _mgr(monkeypatch, owner_tokens=owner_tokens)
    for seq_id, at, tokens in ((1, 0, 65536), (2, 1, 57344)):
        seq = _Seq(seq_id, tokens, session=f"s{seq_id}")
        assert _route(mgr, seq, explicit_rank=at) == at
        _finish(mgr, seq)
    mgr._rank_tokens[:] = [20_000, 0]
    # Rank 0 holds 65536 of the prompt, the lightest rank 57344: 8192 more.
    assert _route(mgr, _Seq(3, 70_000, session="child")) == rank
    assert mgr._seq_load[3][2] == charged


def test_a_prefix_still_being_prefilled_is_not_followed(monkeypatch):
    mgr = _mgr(monkeypatch)
    first = _Seq(1, 65536, session="parent")
    owner = _route(mgr, first)  # no first token yet
    child = _Seq(2, 70_000, session="child")
    assert _route(mgr, child) == 1 - owner
    assert _counters(mgr) == NOTHING
    mgr._mark_seq_prefill_complete(1)
    sibling = _Seq(3, 70_000, session="sibling")
    mgr._rank_tokens[owner] += 10**6
    assert _route(mgr, sibling) == owner


def test_a_request_without_a_session_leaves_a_prefix_to_follow(monkeypatch):
    """Every request is recorded, not only those of sessions: a prompt first
    seen in a plain request is a prefix for the sessions that start from it."""
    mgr = _mgr(monkeypatch)
    plain = _Seq(1, 65536)
    owner = _route(mgr, plain)
    assert _count(mgr, "load_balanced_total") == 1
    _finish(mgr, plain)
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, _Seq(2, 70_000, session="child")) == owner
    assert _counters(mgr) == {**NOTHING, "follows": 1, "gained_tokens": 65_536}


def test_load_guard_keeps_a_session_off_a_crowded_owner(monkeypatch):
    mgr = _mgr(monkeypatch, extra_reqs=4)
    _, owner = _first_session(mgr)
    mgr._rank_reqs[owner] = 5  # five more in flight than the other rank
    assert _route(mgr, _Seq(2, 70_000, session="child")) == 1 - owner
    assert _counters(mgr) == {**NOTHING, "refused_guard": 1}
    # Four more is inside the guard; the other rank is still the lightest.
    mgr._rank_reqs[:] = [0, 0]
    mgr._rank_reqs[owner] = 4
    mgr._rank_tokens[:] = [0, 0]
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, _Seq(3, 70_000, session="sibling")) == owner
    assert _counters(mgr) == {
        "follows": 1,
        "refused_threshold": 0,
        "refused_guard": 1,
        "gained_tokens": 65_536,
    }


def test_later_turns_stay_on_the_session_rank(monkeypatch):
    mgr = _mgr(monkeypatch)
    _, owner = _first_session(mgr)
    child = _Seq(2, 70_000, session="child")
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, child) == owner
    _finish(mgr, child)
    mgr._rank_tokens[owner] = 10**6
    turn = _Seq(3, 75_000, session="child")
    assert _route(mgr, turn) == owner
    assert _count(mgr, "affinity_owner_hit_total") == 1
    # As without the switch: only the prompt's growth is charged.
    assert mgr._seq_load[3][2] == 5_000


def test_the_longest_prefix_wins_and_a_tie_goes_to_the_lighter_rank(monkeypatch):
    mgr = _mgr(monkeypatch, n_ranks=3)
    for seq_id, rank, tokens in ((1, 0, 32768), (2, 1, 65536), (3, 2, 65536)):
        seq = _Seq(seq_id, tokens, session=f"s{seq_id}")
        assert _route(mgr, seq, explicit_rank=rank) == rank
        _finish(mgr, seq)
    mgr._rank_tokens[:] = [0, 30_000, 30_000]
    mgr._rank_reqs[:] = [0, 2, 1]
    assert _route(mgr, _Seq(4, 70_000, session="child")) == 2


def test_an_aborted_prefill_leaves_no_prefix_to_follow(monkeypatch):
    mgr = _mgr(monkeypatch)
    first = _Seq(1, 65536, session="parent")
    owner = _route(mgr, first)
    policy = mgr._get_dp_policy()
    assert policy.prefilling(1) and policy.index.indexed_tokens == 65536
    mgr._release_seq(1)  # gone before its first token
    # Nothing of it stays in the index, in flight or as a prefix.
    assert not policy.prefilling(1) and policy.index.indexed_tokens == 0
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, _Seq(2, 70_000, session="child")) == 1 - owner
    assert policy.index.confirmed_hits(first, 2) == {}


def test_reset_keeps_the_index_and_drops_the_sessions(monkeypatch):
    mgr = _mgr(monkeypatch)
    _, owner = _first_session(mgr)
    mgr.reset_dp_router()
    assert mgr._dp_session_owners == {}
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, _Seq(2, 70_000, session="child")) == owner


def test_reset_forgets_a_prefill_in_flight(monkeypatch):
    """A reset drops the request that was still prefilling with the rest of
    the in-flight state: its prefix is nobody's, whatever it does later."""
    mgr = _mgr(monkeypatch)
    first = _Seq(1, 65536, session="parent")
    owner = _route(mgr, first)
    policy = mgr._get_dp_policy()
    assert policy.prefilling(1)
    mgr.reset_dp_router()
    assert not policy.prefilling(1)
    mgr._mark_seq_prefill_complete(1)  # late: the reset has forgotten it
    mgr._rank_tokens[owner] = 20_000
    assert _route(mgr, _Seq(2, 70_000, session="child")) == 1 - owner
    assert policy.index.confirmed_hits(first, 2) == {}


def test_a_session_with_nothing_to_gain_is_not_counted(monkeypatch):
    """No prefix anywhere, or the lightest rank already holds the longest."""
    mgr = _mgr(monkeypatch)
    _, owner = _first_session(mgr)
    mgr._rank_tokens[1 - owner] = 20_000  # the prefix's rank is the lightest
    assert _route(mgr, _Seq(2, 70_000, session="child")) == owner
    assert _count(mgr, "affinity_new_total") == 2
    assert _counters(mgr) == NOTHING
    assert mgr._get_dp_policy().counters["new_sessions"] == 2


@pytest.mark.parametrize("migrate", [False, True])
def test_the_guard_reads_load_without_enabling_session_spill(monkeypatch, migrate):
    """`SessionPolicy` moves sessions off a crowded rank only where it is
    given `rank_reqs`. The guard reads the same counts through its own reader,
    so the switch does not turn that on."""
    mgr = _mgr(monkeypatch)
    if migrate:
        mgr._prefix_credit = PrefixCredit(move=PoolSharing(0.25, _KEY))
    _, owner = _first_session(mgr)
    policy = mgr._get_dp_policy()
    assert policy.load_reqs() is mgr._rank_reqs
    assert (policy.rank_reqs is not None) == migrate
    mgr._rank_reqs[:] = [40 if rank == owner else 0 for rank in range(2)]
    turn = _Seq(2, 70_000, session="parent")
    assert _route(mgr, turn) == (1 - owner if migrate else owner)
    assert _count(mgr, "affinity_spill_total") == int(migrate)


@pytest.mark.parametrize("migrate", [False, True])
def test_a_session_is_not_sent_to_a_rank_its_next_turn_would_leave(
    monkeypatch, migrate
):
    """Where sessions may move, the rule does not place a new session on a
    rank the move rule finds crowded: its next turn would move it off and
    load its history again. The extra-requests guard alone lets it through."""
    mgr = _mgr(monkeypatch, extra_reqs=16)
    if migrate:
        mgr._prefix_credit = PrefixCredit(move=PoolSharing(0.1, _KEY))
    _, owner = _first_session(mgr)
    mgr._rank_tokens[owner] = 20_000
    mgr._rank_reqs[:] = [10 if rank == owner else 2 for rank in range(2)]
    child = _Seq(2, 70_000, session="child")
    assert _route(mgr, child) == (1 - owner if migrate else owner)
    counters = _counters(mgr)
    assert counters["refused_guard"] == int(migrate)
    assert counters["follows"] == int(not migrate)


# A Store tier as `KVConnectorFactory.pool_sharing` reads one: 512-token
# floor, 256 chunks.
_STORE = OffloadTierProfile(
    loads=True,
    min_load_tokens=512,
    load_chunk_tokens=256,
    lowers_hbm_hit_to_chunk=True,
)
_KEY = "mooncake_store.session_migrate_margin"


@pytest.mark.parametrize("warm, charged", [(False, 300), (True, 300 - 256)])
def test_a_moved_session_keeps_the_prefix_its_new_rank_holds(
    monkeypatch, warm, charged
):
    """A session spilled onto a rank whose completed prefills hold its prompt's
    prefix is charged only past it; the Store floor (512) applies to what
    lies beyond, so a cold rank, with 256 tokens of history to load, is
    charged the whole prompt."""
    mgr = _mgr(monkeypatch)
    mgr._prefix_credit = PrefixCredit(move=PoolSharing(0.1, _KEY, tier=_STORE))
    first = _Seq(1, 256, session="s")
    assert _route(mgr, first, explicit_rank=0) == 0
    _finish(mgr, first)
    if warm:
        other = _Seq(2, 256, session="other")
        assert _route(mgr, other, explicit_rank=1) == 1
        _finish(mgr, other)
    mgr._rank_reqs[:] = [10, 0]
    turn = _Seq(3, 300, session="s")
    assert _route(mgr, turn) == 1
    assert _count(mgr, "affinity_spill_total") == 1
    assert mgr._seq_load[3][2] == charged


def _owner_lines(caplog):
    lines = [record.getMessage() for record in caplog.records]
    return [line for line in lines if "dp prefix owner:" in line]


def test_log_line_carries_the_counters_and_is_rate_limited(monkeypatch, caplog):
    mgr = _mgr(monkeypatch)
    now = [1000.0]
    mgr._session_policy = functools.partial(mgr._session_policy, clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger="atom"):
        _, owner = _first_session(mgr)  # the first new session: a line at once
        assert len(_owner_lines(caplog)) == 1
        mgr._rank_tokens[owner] = 20_000
        _route(mgr, _Seq(2, 70_000, session="child"))  # follows; within the minute
        _route(mgr, _Seq(3, 75_000, session="child"))  # a later turn
        assert len(_owner_lines(caplog)) == 1
        now[0] += 61.0
        _route(mgr, _Seq(4, 1024, session="other", first_block=10**6))
        assert len(_owner_lines(caplog)) == 2
        # Many new sessions inside one minute: a line every so many of them.
        every = PrefixOwnerSessionPolicy.LOG_SESSIONS
        for n in range(every):
            assert len(_owner_lines(caplog)) == 2
            _route(mgr, _Seq(5 + n, 1024, session=f"s{n}", first_block=(n + 2) * 10**6))
    lines = _owner_lines(caplog)
    assert len(lines) == 3
    assert lines[0].endswith(
        "Engine Core Mgr: dp prefix owner: new_sessions=1 follows=0 "
        "refused_threshold=0 refused_guard=0 gained_tokens=0 index_tokens=65536"
    )
    assert "new_sessions=3 follows=1 refused_threshold=0 refused_guard=0" in lines[1]
    assert "gained_tokens=65536" in lines[1]
    assert f"new_sessions={3 + every} follows=1" in lines[2]


def test_off_logs_nothing(monkeypatch, caplog):
    mgr = _mgr(monkeypatch, owner_tokens=0)
    with caplog.at_level(logging.INFO, logger="atom"):
        _first_session(mgr)
        _route(mgr, _Seq(2, 70_000, session="child"))
    assert _owner_lines(caplog) == []


@pytest.mark.parametrize(
    ("setup", "missing"),
    [
        ({"affinity": False}, "ATOM_DP_SESSION_AFFINITY=1"),
        ({"n_ranks": 1}, "more than one routable engine"),
        ({"pipeline_parallel_size": 2}, "no pipeline parallelism"),
        ({"enable_rapidserve": True}, "no RapidServe"),
        ({"enable_prefix_caching": False}, "--enable_prefix_caching"),
    ],
)
def test_a_manager_that_cannot_apply_the_switch_does_not_start(
    monkeypatch, setup, missing
):
    """Set where there is no session to place, no rank to place it on or no
    prefix to place it by, the switch stops the server instead of being
    ignored."""
    with pytest.raises(ValueError, match=SWITCH) as refused:
        _mgr(monkeypatch, **setup)
    assert missing in str(refused.value)


def test_no_prompt_hash_chain_is_refused_too(monkeypatch):
    monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", "0")
    with pytest.raises(ValueError, match="ATOM_FRONTEND_PREFIX_HASH=1"):
        _mgr(monkeypatch)


def test_off_the_setup_is_not_looked_at(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert (
        session_policy(
            SimpleNamespace(),
            session_affinity=False,
            routable_engines=1,
            load_reqs=list,
        )
        is SessionPolicy
    )


def test_confirmed_hits_require_every_ancestor():
    # A completed descendant cannot supply credit across a missing ancestor.
    router = PrefixSpreadRouter(
        32768, OffloadTierProfile(loads=False, min_load_tokens=0), max_seqs=256
    )
    root, child = object(), object()
    router.index = {root: {0: None}, child: {0: None, 1: None}}
    router._path = lambda chain: [(root, 128), (child, 256)]
    seq = SimpleNamespace(prompt_hash_chain=object())
    assert router.confirmed_hits(seq, 2) == {0: 256}
    router.pending[(root, 0)] = 123
    assert router.confirmed_hits(seq, 2) == {}


def _resume(interval, needs=True):
    """An engine's `PrefixResume`: a state resumed only from a checkpoint
    (Kimi-K3's KDA), the hash blocks here, anchors on a 256-token grid."""
    return PrefixResume(needs, interval, 0, HBS, 256, HBS, 0, False)


@pytest.mark.parametrize(
    "resume,charged",
    [(_resume(0, needs=False), 256), (_resume(0), 8448), (_resume(8192), 512)],
)
def test_a_returning_session_is_credited_only_what_its_state_resumes(
    monkeypatch, resume, charged
):
    """Checkpointing off, its rank resumes nothing; on, the previous prompt's
    end anchor (7936 of 8192). The policy exists before READY narrows it."""
    mgr = _mgr(monkeypatch, owner_tokens=0)
    mgr._get_dp_policy()
    mgr._record_ready_payload({"prefix_resume": resume})
    first = _Seq(1, 8192, session="s")
    owner = _route(mgr, first)
    _finish(mgr, first)
    assert _route(mgr, _Seq(2, 8448, session="s")) == owner
    assert _count(mgr, "affinity_owner_hit_total") == 1
    assert mgr._seq_load[2][2] == charged


@pytest.mark.parametrize(
    "resume,gained",
    [
        (_resume(0, needs=False), 65_536),
        # The anchor of the 65536-token prefix: 65408 floored to 256.
        (_resume(8192), 65_280),
        # Checkpointing off: the owner's prefix restores nothing, so the
        # session stays on the lightest rank, the prefix refused as too small.
        (_resume(0), 0),
    ],
)
def test_a_session_follows_a_prefix_only_for_what_its_state_resumes(
    monkeypatch, resume, gained
):
    mgr = _mgr(monkeypatch)
    mgr._record_ready_payload({"prefix_resume": resume})
    _, owner = _first_session(mgr)
    mgr._rank_tokens[owner] = 20_000
    rank = _route(mgr, _Seq(2, 70_000, session="child"))
    assert mgr._seq_load[2][2] == 70_000 - gained
    if gained:
        assert rank == owner
        assert _counters(mgr) == {**NOTHING, "follows": 1, "gained_tokens": gained}
    else:
        assert rank == 1 - owner
        assert _counters(mgr) == {**NOTHING, "refused_threshold": 1}


@pytest.mark.parametrize("store", [True, False])
@pytest.mark.parametrize(
    "resume,charged",
    [
        (_resume(0, needs=False), 8448 - 8192),
        # A replayed state: the held prefix less the replay.
        (PrefixResume(False, 0, 0, HBS, 256, HBS, 128, False), 8448 - 8064),
        # Checkpointing off: the held prefix resumes nothing.
        (_resume(0), 8448),
        # On: the held prefix's anchor, 8192 - 128 floored to 256.
        (_resume(8192), 8448 - 7936),
    ],
)
def test_a_moved_session_is_credited_what_a_resume_restores_of_its_new_ranks_prefix(
    monkeypatch, store, resume, charged
):
    """A session whose 256-token history is under the Store's floor spills onto
    a rank that holds 8192 tokens of its prompt, over the Store or a copied
    pool (umbp_pool, no tier): it is credited that prefix only as far as a
    resume restores it; READY arrives after the policy is built."""
    mgr = _mgr(monkeypatch)
    tier = _STORE if store else None
    mgr._prefix_credit = PrefixCredit(move=PoolSharing(0.1, _KEY, tier=tier))
    first = _Seq(1, 256, session="s")
    assert _route(mgr, first, explicit_rank=0) == 0
    _finish(mgr, first)
    other = _Seq(2, 8192, session="other")
    assert _route(mgr, other, explicit_rank=1) == 1
    _finish(mgr, other)
    mgr._record_ready_payload({"prefix_resume": resume})
    mgr._rank_reqs[:] = [10, 0]
    assert _route(mgr, _Seq(3, 8448, session="s")) == 1
    assert _count(mgr, "affinity_spill_total") == 1
    assert mgr._seq_load[3][2] == charged


def test_equal_credit_goes_to_the_rank_holding_more_of_the_prompt(monkeypatch):
    """Two ranks whose prefixes a resume restores equally far (both to the
    65536 anchor on its 256 grid): the longer prefix wins, not the lower rank."""
    mgr = _mgr(monkeypatch, n_ranks=3)
    mgr._record_ready_payload({"prefix_resume": _resume(8192)})
    for seq_id, at, tokens in ((1, 0, 65536 + HBS), (2, 1, 65536 + 2 * HBS)):
        seq = _Seq(seq_id, tokens, session=f"s{seq_id}")
        assert _route(mgr, seq, explicit_rank=at) == at
        _finish(mgr, seq)
    mgr._rank_tokens[:] = [20_000, 20_000, 0]
    assert _route(mgr, _Seq(3, 70_000, session="child")) == 1
    assert mgr._seq_load[3][2] == 70_000 - 65_536


@pytest.mark.parametrize("owner_tokens,names_switch", [(0, False), (16384, True)])
def test_the_checkpointing_off_warning_names_the_prefix_owner_switch_only_when_set(
    monkeypatch, caplog, owner_tokens, names_switch
):
    mgr = _mgr(monkeypatch, owner_tokens=owner_tokens)
    with caplog.at_level(logging.WARNING, logger="atom"):
        mgr._record_ready_payload({"prefix_resume": _resume(0)})
    (message,) = [record.getMessage() for record in caplog.records]
    assert message.startswith("Session affinity credits no session history")
    assert (SWITCH in message) is names_switch
