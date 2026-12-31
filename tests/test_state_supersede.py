# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A session's older CPU state images are demoted once it moves two turns on.

Without this, every turn of every session leaves one image in the CPU tier and
the tier's LRU cap is spent on images no request will load again (c80 AgentX:
600 kept, 5,485 evicted in 3,600 s).
"""

import itertools
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.hybrid.kimi_k3.superseded import DemoteSuperseded
from atom.model_engine import state_retention
from atom.model_engine.state_offload import StateOffloadIndex
from atom.model_engine.state_retention import DemotedFirstLRU


def _index(cap=1000, **kw):
    """An index of about `cap` images with the LMCache tier's policy on it."""
    ix = StateOffloadIndex(max_cpu_entries=cap + 16, **kw)
    ix.retention = DemoteSuperseded()
    return ix


def _load(ix, req, h):
    assert ix.request_load(req, h)
    ix.complete_load(req)


def _release(ix, req, resumed, *stored):
    ix.on_release(req, resumed, stored, lambda h: False, lambda: stored)


def _turns(ix, *images):
    """A session: each image is stored by a request resumed from the last."""
    parent = -1
    for h in images:
        if parent != -1:
            ix.on_restore(parent)
        ix.note_stored(h)
        _release(ix, f"r{h}", parent, h)
        parent = h


def _order(ix):
    """The index's images, the next one trimmed first."""
    return list(ix._eviction)


def _codec_order(codec):
    """The codec's keys, the next one evicted first."""
    return list(codec._eviction)


class _Codec:
    """The real `demote`/`rewarm` on a codec with only its eviction order, and
    with `cap`, the real `put`, which trims at the put."""

    def __init__(self, keys, cap=None):
        import threading

        from atom.kv_transfer.offload.hybrid.kimi_k3.state_object import (
            StateByteCodec,
        )

        self._eviction = DemotedFirstLRU()
        for k in keys:
            self._eviction.add(k)
        self._cache_lock = threading.Lock()
        self._store_lock = threading.Lock()
        self._max_entries = cap
        self._storage = SimpleNamespace(remove=lambda key: None)
        self._touch_key = lambda key: None  # not held by LMCache already
        self._put = lambda h, unit_ids, on_source_released: True
        self.key = lambda h: h
        self.demote = StateByteCodec.demote.__get__(self)
        self.rewarm = StateByteCodec.rewarm.__get__(self)
        self.put = StateByteCodec.put.__get__(self)

    def apply(self, reorders):
        """What `KimiK3OffloadConnector._reorder_states` does."""
        demotes, rewarms = reorders
        for h in demotes:
            self.demote(h)
        for h in rewarms:
            self.rewarm(h)


class TestWhatIsDemoted:
    """Turn k+1 resumed from turn k's image, whose request resumed from turn
    k-1's: turn k-1's is what goes. Turn k's is kept, as HBM keeps it, for a
    next turn that diverges inside its anchor block."""

    def test_the_image_two_turns_back(self):
        ix = _index()
        _turns(ix, 11, 22)
        assert ix.retention.superseded_demoted == 0
        ix.on_restore(22)
        ix.note_stored(33)
        assert _order(ix) == [11, 22, 33]  # not before the request ends
        _release(ix, "r", 22, 33)
        assert _order(ix) == [11, 22, 33] and ix.retention.superseded_demoted == 1
        assert ix.retention.take_reorders(ix) == ([11], [])
        assert ix.could_serve(11)  # demoted, not removed

    def test_demoted_images_go_oldest_demote_first_then_lru(self):
        # Sessions A (1 -> 2 -> 3 -> 4) and C (5 -> 6 -> 7): 1, then 2, then 5
        # are demoted, in that order, each before every image not demoted.
        ix = _index(cap=8)
        ix.note_stored(9)  # older than every session image
        _turns(ix, 1, 2, 3)
        _turns(ix, 5)
        ix.on_restore(5)
        ix.note_stored(6)
        ix.on_restore(3)
        ix.note_stored(4)
        _release(ix, "r4", 3, 4)
        _release(ix, "r6", 5, 6)
        ix.on_restore(6)
        ix.note_stored(7)
        _release(ix, "r7", 6, 7)
        assert ix.retention.take_reorders(ix) == ([1, 2, 5], [])
        assert _order(ix) == [1, 2, 5, 9, 3, 6, 4, 7]
        trimmed = []
        for h in (101, 102, 103, 104):
            before = set(ix.hashes)
            ix.note_stored(h)
            trimmed += sorted(before - ix.hashes)
        assert trimmed == [1, 2, 5, 9]

    def test_without_a_policy_a_re_store_or_forget_leaves_the_queue(self):
        ix = StateOffloadIndex(max_cpu_entries=19)  # 3 images
        for h in (1, 2, 3):
            ix.note_stored(h)
        assert ix.demote(2) and ix.demote(3) and not ix.demote(9)
        ix.note_stored(2)  # stored again: warm, off the queue
        ix.forget(3)
        assert _order(ix) == [1, 2]
        ix.note_stored(4)
        ix.note_stored(5)
        assert ix.hashes == {2, 4, 5}

    @pytest.mark.parametrize("found", [True, False])
    def test_a_touch_takes_a_demoted_image_off_the_queue(self, found):
        # The index twin of the codec's
        # `test_a_touch_takes_a_demoted_key_off_the_queue`.
        ix = StateOffloadIndex(max_cpu_entries=1016)
        for h in (1, 2, 3):
            ix.note_stored(h)
        assert ix.demote(1) and ix.demote(2)
        ix.apply_touch_verdict(1, found)
        assert _order(ix) == ([2, 3, 1] if found else [2, 3])

    def test_a_load_that_lands_after_its_image_left_leaves_no_trace(self):
        ix = StateOffloadIndex(max_cpu_entries=1016, verified_for_s=5.0)
        ix.note_stored(1)
        assert ix.request_load("a", 1) and ix.request_load("b", 1)
        ix.fail_load("b")  # forgets 1
        ix.complete_load("a")
        assert 1 not in ix._verified_at and _order(ix) == []

    def test_a_demoted_image_used_again_leaves_the_queue(self):
        ix = _index()
        _turns(ix, 1, 2, 3, 4)
        assert _order(ix)[:2] == [1, 2]
        ix.on_restore(1)
        assert _order(ix) == [1, 2, 3, 4]  # nothing applied before it goes out
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([2], [1])
        assert _order(ix) == [2, 3, 4, 1]
        # The codec saw the four stores; it ends in the index's order.
        codec = _Codec([1, 2, 3, 4])
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix)

    @pytest.mark.parametrize("sent", [True, False])
    def test_the_cap_takes_a_demoted_image_first_once_it_went_out(self, sent):
        # Once the demote went out; until then the codec, not yet told, trims
        # the LRU image, and so does the index.
        ix = _index(cap=4)
        ix.note_stored(9)  # older than all of the session's
        _turns(ix, 11, 22, 33)
        assert _order(ix) == [9, 11, 22, 33]
        if sent:
            assert ix.retention.take_reorders(ix) == ([11], [])
            assert _order(ix) == [11, 9, 22, 33]
        ix.note_stored(44)
        assert ix.hashes == ({9, 22, 33, 44} if sent else {11, 22, 33, 44})

    def test_a_request_resumed_by_a_tier_load(self):
        ix = _index()
        _turns(ix, 11, 22)
        _load(ix, "r", 22)
        ix.note_stored(33)
        _release(ix, "r", -1, 33)
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_the_hbm_image_wins_over_an_earlier_load(self):
        ix = _index()
        _turns(ix, 11, 22)
        _load(ix, "r", 11)
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r", 22, 33)
        assert ix.retention._parent[33] == 22

    def test_a_store_that_lands_after_the_release(self):
        ix = _index()
        _turns(ix, 11, 22)
        _release(ix, "r", 22, 33)
        assert ix.retention.take_reorders(ix) == ([], [])
        ix.note_stored(33)
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_the_next_turn_is_released_first(self):
        # 22's request is still running when the next turn resumes from 22,
        # stores 33 and ends: 11 is demoted once 22's request ends too.
        ix = _index()
        _turns(ix, 11)
        ix.on_restore(11)
        ix.note_stored(22)
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r33", 22, 33)
        assert ix.retention.take_reorders(ix) == ([], [])
        _release(ix, "r22", 11, 22)
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_two_turns_whose_stores_land_newest_first(self):
        # One step's reports are a set: 33 may be noted before 22.
        ix = _index()
        _turns(ix, 11)
        ix.on_restore(11)
        _release(ix, "r22", 11, 22)
        ix.on_restore(22)
        _release(ix, "r33", 22, 33)
        ix.note_stored(33)
        assert ix.retention.take_reorders(ix) == ([], [])
        ix.note_stored(22)
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_three_turns_whose_stores_land_newest_first(self):
        # 44, 33, then 22: 22 is two turns behind 44 as well, as when they
        # land oldest first.
        ix = _index()
        _turns(ix, 11)
        for parent, h in ((11, 22), (22, 33), (33, 44)):
            ix.on_restore(parent)
            _release(ix, f"r{h}", parent, h)
        ix.note_stored(44)
        ix.note_stored(33)
        assert ix.retention.take_reorders(ix) == ([], [])
        ix.note_stored(22)
        assert ix.retention.take_reorders(ix) == ([11, 22], [])
        assert _order(ix) == [11, 22, 44, 33]

    @pytest.mark.parametrize("landing", list(itertools.permutations((11, 22, 33, 44))))
    def test_any_landing_order_demotes_the_same(self, landing):
        # Chain 11 -> 22 -> 33 -> 44, all four requests released first.
        ix = _index()
        parent = -1
        for h in (11, 22, 33, 44):
            if parent != -1:
                ix.on_restore(parent)
            _release(ix, f"r{h}", parent, h)
            parent = h
        for h in landing:
            ix.note_stored(h)
        demotes, rewarms = ix.retention.take_reorders(ix)
        assert sorted(demotes) == [11, 22] and rewarms == []
        assert ix.retention.superseded_demoted == 2

    def test_an_image_already_out_of_the_tier_is_not_demoted(self):
        ix = _index()
        _turns(ix, 11, 22)
        ix.forget(11)  # its load failed, or a touch found it gone
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r", 22, 33)
        assert ix.retention.take_reorders(ix) == ([], [])
        assert ix.retention.superseded_demoted == 0

    def test_an_interval_checkpoint_is_left_to_the_lru(self):
        # A request leaves a rung (5) next to its prompt end; nobody resumes
        # from the rung.
        ix = _index()
        _turns(ix, 11)
        ix.on_restore(11)
        ix.note_stored(5)
        ix.note_stored(22)
        _release(ix, "r22", 11, 5, 22)
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r33", 22, 33)
        assert ix.retention.take_reorders(ix) == ([11], [])
        assert _order(ix) == [11, 5, 22, 33]

    def test_the_store_that_replaces_it_trims_it_at_once(self):
        # The cap is reached by the very store that demotes 11.
        ix = _index(cap=3)
        ix.note_stored(9)
        _turns(ix, 11, 22)
        _release(ix, "r", 22, 33)
        ix.note_stored(33)
        # The codec, not yet told, trims the LRU image (9); so does the index.
        assert ix.hashes == {11, 22, 33}
        # It still needs the demote.
        assert ix.retention.take_reorders(ix) == ([11], [])
        assert _order(ix) == [11, 22, 33]

    def test_a_purge_keeps_the_links_of_indexed_images(self):
        ix = _index(cap=20)
        _turns(ix, 11, 22)
        # Stores that never land, up to the purge they trigger.
        for i in range(2 * 20 + 1024):
            _release(ix, f"x{i}", 11, -2 - i)
        assert ix.retention._parent == {22: 11}
        assert ix.retention._children == {11: {22}}
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r", 22, 33)
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_an_index_without_the_policy_keeps_its_order(self):
        ix = StateOffloadIndex()  # the Mooncake Store's: no cap
        _turns(ix, 9, 11, 22, 33)
        assert ix.retention is None and _order(ix) == [9, 11, 22, 33]


class TestWhatIsKept:
    @pytest.mark.parametrize("why", ["store_failed", "gone"])
    def test_the_grandparent_of_a_parent_not_in_the_tier(self, why):
        # 11 is still the tier's fallback for the session.
        ix = _index()
        _turns(ix, 11)
        ix.on_restore(11)
        if why == "gone":
            ix.note_stored(22)
        _release(ix, "r22", 11, 22)
        if why == "gone":
            ix.forget(22)  # a touch found it gone
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r", 22, 33)
        assert ix.retention.superseded_demoted == 0

    def test_when_the_next_turn_left_nothing_in_the_tier(self):
        ix = _index()
        _turns(ix, 11)
        ix.on_restore(11)
        ix.note_stored(22)
        ix.on_restore(22)
        _release(ix, "r33", 22, 33)  # 33's store has not landed
        _release(ix, "r22", 11, 22)
        assert ix.retention.superseded_demoted == 0

    def test_when_a_request_leaves_no_image_in_the_tier(self):
        ix = _index()
        _turns(ix, 11, 22)
        ix.on_restore(22)
        _release(ix, "aborted before it stored one", 22)
        ix.on_restore(11)
        _release(ix, "its store failed", 22, 33)
        assert ix.request_load("load failed", 22)
        ix.abandon_load("load failed")
        ix.note_stored(44)
        _release(ix, "load failed", -1, 44)
        _release(ix, "stored what it resumed from", 22, 22)
        assert ix.retention.superseded_demoted == 0

    @pytest.mark.parametrize("resume", ["hbm", "tier", "hbm_record"])
    def test_an_image_two_requests_resumed_from(self, resume):
        ix = _index()
        _turns(ix, 11, 22)  # 22's request restored 11 once
        if resume == "hbm":
            ix.on_restore(11)
        elif resume == "tier":
            _load(ix, "other", 11)
        ix.note_stored(33)
        # HBM's own record of 11 (`is_shared`), whatever this policy counted.
        ix.on_release(
            "r", 22, (33,), lambda h: resume == "hbm_record" and h == 11, lambda: (33,)
        )
        assert ix.retention.superseded_demoted == 0

    def test_an_image_being_loaded(self):
        ix = _index()
        _turns(ix, 11, 22)
        assert ix.request_load("other", 11)
        ix.note_stored(33)
        _release(ix, "r", 22, 33)
        assert ix.retention.superseded_demoted == 0

    def test_an_indexed_image_stays_shared_past_the_uses_cap(self, monkeypatch):
        monkeypatch.setattr(state_retention, "_RETENTION_CAP", 8)
        ix = _index(cap=3)
        ix.note_stored(5)
        for h in (5, 5, 6, 6):  # 6 is not in the tier
            ix.on_restore(h)
        for h in range(100, 200):  # HBM only
            ix.on_restore(h)
        policy = ix.retention
        never = lambda h: False
        assert policy.is_shared(5, never)
        assert not policy.is_shared(6, never)
        assert len(policy._uses) == 8 + len(ix.hashes)
        _turns(ix, 50, 51)  # 5 -> 50 -> 51 would supersede 5
        _release(ix, "r50", 5, 50)
        assert 5 not in policy._demoted and policy.superseded_demoted == 0


class TestFanOut:
    """A shared prefix (a system prompt) has one child per request that
    resumed from it; no turn scans them."""

    @staticmethod
    def shared(n):
        ix = _index(cap=4 * n + 64)
        ix.note_stored(1)
        for c in range(100, 100 + n):
            ix.on_restore(1)
            ix.note_stored(c)
            _release(ix, f"r{c}", 1, c)
        return ix

    def test_a_shared_or_demoted_image_is_not_scanned(self, monkeypatch):
        ix = self.shared(64)
        _turns(ix, 7, 8, 9)  # 7 demoted
        assert ix.retention.take_reorders(ix) == ([7], [])
        scanned = []
        real = DemoteSuperseded._superseded
        monkeypatch.setattr(
            DemoteSuperseded,
            "_superseded",
            lambda self, index, x: scanned.append(x) or real(self, index, x),
        )
        for c in (500, 501):  # a turn: another child of the shared 1
            ix.on_restore(1)
            ix.note_stored(c)
            _release(ix, f"r{c}", 1, c)
            ix.note_stored(c + 100)  # and its child
            _release(ix, f"r{c + 100}", c, c + 100)
        _release(ix, "r51", 50, 51)  # 50 never reached the tier
        ix.note_stored(51)
        ix.note_stored(52)
        _release(ix, "r52", 51, 52)
        ix.note_stored(19)  # 8 -> 19: 7, its grandparent, is demoted
        _release(ix, "r19", 8, 19)
        ix.note_stored(10)
        _release(ix, "r10", 9, 10)
        assert not {1, 7, 50} & set(scanned)
        assert ix.retention.take_reorders(ix) == ([8], [])

    @pytest.mark.parametrize("seed", range(20))
    def test_the_refusals_first_decide_the_same(self, seed):
        """Random sessions, shared prefixes, loads and forgets: the queue
        and the index order match the scan-first rule's step for step."""
        import random

        class ScanFirst(DemoteSuperseded):
            def _demote_around(self, index, h, *, itself):
                parent = self._parent.get(h, -1)
                for x in (self._parent.get(parent, -1), parent, h if itself else -1):
                    if (
                        self._superseded(index, x)
                        and self._demotable(index, x)
                        and not index.is_loading(x)
                        and not index.is_touch_out(x)
                    ):
                        self._queue_demote(x)

        rng = random.Random(seed)
        ixs = [_index(cap=40), _index(cap=40)]
        ixs[1].retention = ScanFirst()
        images, nxt = [-1], 1
        for step in range(400):
            op = rng.random()
            parent = rng.choice(images)
            settle = rng.random()  # else the load stays pending
            h = nxt
            for ix in ixs:
                if op < 0.6:
                    if parent != -1:
                        ix.on_restore(parent)
                    ix.note_stored(h)
                    _release(ix, f"r{h}", parent, h)
                elif op < 0.7 and parent != -1:
                    ix.on_restore(parent)
                elif op < 0.8 and parent != -1 and parent in ix.hashes:
                    if ix.request_load(f"l{step}", parent):
                        if settle < 0.4:
                            ix.complete_load(f"l{step}")
                        elif settle < 0.7:
                            ix.fail_load(f"l{step}")
                elif parent != -1:
                    ix.forget(parent)
            if op < 0.6:
                images.append(h)
                nxt += 1
            a, b = (ix.retention.take_reorders(ix) for ix in ixs)
            assert a == b and _order(ixs[0]) == _order(ixs[1])
        assert ixs[0].retention.superseded_demoted > 0


class TestUsedAgain:
    @staticmethod
    def demoted():
        ix = _index(verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22, 33)
        # Demoted, not yet sent: the index applies it when it goes out.
        assert ix.retention._demoted == {11}
        assert _order(ix) == [9, 11, 22, 33]
        return ix

    def test_before_the_demote_goes_out_a_rewarm_replaces_it(self):
        ix = self.demoted()
        ix.on_restore(11)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [11])
        assert _order(ix)[-1] == 11
        # The codec never saw the demote, but must still see the use.
        codec = _Codec([9, 11, 22, 33])
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix)

    @pytest.mark.parametrize("use", ["restore", "load"])
    def test_after_it_went_out_sends_one_rewarm(self, use):
        ix = self.demoted()
        assert ix.retention.take_reorders(ix) == ([11], [])
        ix.want_touch(11)
        assert ix.take_touches() == [11]  # just touched: no throttle here
        if use == "restore":
            ix.on_restore(11)
            ix.on_restore(11)
        else:
            assert ix.request_load("r", 11)  # the rewarm rides with the load
        assert ix.retention.take_reorders(ix) == ([], [11])
        assert ix.retention.take_reorders(ix) == ([], [])
        assert ix.retention.superseded_rewarmed == 1
        assert _order(ix)[-1] == 11

    @pytest.mark.parametrize("verdict_first", [True, False])
    def test_no_demote_crosses_a_touch_that_is_out(self, verdict_first):
        # 9, then 11 -> 22. A waiting request's touch of 11 goes out; the next
        # turn stores 33, which would demote 11, but the touch is out; then the
        # touch's verdict comes back, before or after the next metadata.
        ix = _index(verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22)
        codec = _Codec([9, 11, 22])
        ix.want_touch(11)
        assert ix.take_touches() == [11]
        assert ix.is_touch_out(11) and not ix.is_touch_out(22)
        codec._eviction.use(11)  # the worker applies the touch as it goes out
        ix.on_restore(22)
        ix.note_stored(33)
        codec._eviction.add(33)
        _release(ix, "r33", 22, 33)
        assert ix.retention.superseded_demoted == 0
        reorders = []
        if verdict_first:
            ix.apply_touch_verdict(11, True)
            reorders.append(ix.retention.take_reorders(ix))
        else:
            reorders.append(ix.retention.take_reorders(ix))
            ix.apply_touch_verdict(11, True)
            reorders.append(ix.retention.take_reorders(ix))
        assert not ix.is_touch_out(11)
        assert all(r == ([], []) for r in reorders) and not ix.retention._demoted
        # 11 is warm on both sides, past 9 and 22. Whether it sits before or
        # after 33 is main's touch timing (applied at the send on the codec
        # and at the verdict on the index), with no demote in between.
        assert _codec_order(codec)[:2] == _order(ix)[:2] == [9, 22]
        assert set(_codec_order(codec)) == ix.hashes

    @pytest.mark.parametrize("verdict_first", [True, False])
    def test_a_full_tier_keeps_the_same_images_while_a_touch_is_out(
        self, verdict_first
    ):
        # 9, then 11 -> 22 -> 33 fill the tier (33's store was put before the
        # touch and reported after it). 11's touch goes out; 33's report would
        # demote 11, but the touch is out. The next step puts 44, the codec
        # trimming at its put; the verdict comes back before or after the
        # next metadata. A demote of 11 that went out before the verdict
        # would have the codec trim 11 at 44 and the index 9.
        ix = _index(cap=4, verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22)
        codec = _Codec([9, 11, 22], cap=4)
        codec.put(33, ())
        ix.want_touch(11)
        assert ix.take_touches() == [11]
        codec._eviction.use(11)  # the worker applies the touch as it goes out
        ix.on_restore(22)
        ix.note_stored(33)
        _release(ix, "r33", 22, 33)
        if verdict_first:
            ix.apply_touch_verdict(11, True)
            codec.apply(ix.retention.take_reorders(ix))
        else:
            codec.apply(ix.retention.take_reorders(ix))
        codec.put(44, ())
        if not verdict_first:
            ix.apply_touch_verdict(11, True)
        ix.note_stored(44)
        codec.apply(ix.retention.take_reorders(ix))
        assert ix.hashes == set(_codec_order(codec)) == {11, 22, 33, 44}
        assert _codec_order(codec) == _order(ix)
        for h in (55, 66):  # and they stay equal
            codec.put(h, ())
            ix.note_stored(h)
            codec.apply(ix.retention.take_reorders(ix))
            assert _codec_order(codec) == _order(ix)
        assert ix.hashes == {11, 44, 55, 66}
        assert ix.retention.superseded_demoted == 0

    @pytest.mark.parametrize("verdict_first", [True, False])
    @pytest.mark.parametrize("sent", [True, False])
    def test_a_touch_sent_after_the_demote_rewarms_with_it(self, sent, verdict_first):
        # 9, then 11 -> 22 -> 33 fill the tier, which demotes 11; the demote
        # went out, or not yet. A request diverging back to 11 sends its
        # touch, and the codec applies the touch's metadata: the reorders,
        # then the touch. The next step puts 44, the codec trimming at its
        # put, and 44 is reported before the verdict, which comes back before
        # or after the next metadata. Undone only at the verdict, the demote
        # would have the index trim 11 at 44 and the codec 9.
        ix = _index(cap=4, verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22, 33)
        assert ix.retention._demoted == {11}
        codec = _Codec([9, 11, 22, 33], cap=4)
        if sent:
            codec.apply(ix.retention.take_reorders(ix))
            assert _codec_order(codec) == _order(ix) == [11, 9, 22, 33]
        ix.want_touch(11)
        assert ix.take_touches() == [11]
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [11])
        codec.apply(reorders)
        codec._eviction.use(11)  # the touch, after the reorders
        assert _codec_order(codec) == _order(ix) == [9, 22, 33, 11]
        codec.put(44, ())
        ix.note_stored(44)
        if verdict_first:
            ix.apply_touch_verdict(11, True)
            codec.apply(ix.retention.take_reorders(ix))
        else:
            codec.apply(ix.retention.take_reorders(ix))
            ix.apply_touch_verdict(11, True)
            codec.apply(ix.retention.take_reorders(ix))
        assert ix.hashes == set(_codec_order(codec)) == {11, 22, 33, 44}
        # Where 11 sits against 44 is main's touch timing (the codec at the
        # send, the index at the verdict); the next trims agree.
        for h, kept in ((55, {11, 33, 44, 55}), (66, {11, 44, 55, 66})):
            codec.put(h, ())
            ix.note_stored(h)
            codec.apply(ix.retention.take_reorders(ix))
            assert ix.hashes == set(_codec_order(codec)) == kept
        assert ix.retention.superseded_rewarmed == 1
        assert not ix.retention._demoted

    @pytest.mark.parametrize("verdict_first", [True, False])
    def test_a_re_store_while_a_touch_is_out_does_not_demote(self, verdict_first):
        # 9, then 11 -> 22 -> 33 fill the tier; 11's demote went out. A touch
        # of 11 goes out (undoing the demote), then a re-store of 11 lands
        # before the verdict. Were the store to end the touch, it would
        # demote 11 again behind the touch the codec already applied, and the
        # verdict would move 11 back in the index only: 44 would then trim 9
        # in the index and 11 in the codec.
        ix = _index(cap=4, verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22, 33)
        codec = _Codec([9, 11, 22, 33], cap=4)
        codec.apply(ix.retention.take_reorders(ix))
        ix.want_touch(11)
        assert ix.take_touches() == [11]
        codec.apply(ix.retention.take_reorders(ix))
        codec._eviction.use(11)  # the touch, after the reorders
        codec.put(11, ())
        ix.note_stored(11)
        assert ix.is_touch_out(11) and not ix.retention._demoted
        if verdict_first:
            ix.apply_touch_verdict(11, True)
            codec.apply(ix.retention.take_reorders(ix))
        else:
            codec.apply(ix.retention.take_reorders(ix))
            ix.apply_touch_verdict(11, True)
        assert not ix.is_touch_out(11)
        codec.put(44, ())
        ix.note_stored(44)
        codec.apply(ix.retention.take_reorders(ix))
        assert ix.hashes == set(_codec_order(codec)) == {11, 22, 33, 44}

    def test_a_second_touch_out_keeps_the_image_from_demotes(self):
        # 9, then 11 -> 22 -> 33 fill the tier; 11's demote went out. Two
        # touches of 11 go out a throttle interval apart (a held request
        # over a long step). The first verdict comes back, then a re-store of
        # 11 lands; the second touch is still out, so 11 is not demoted: the
        # codec applied that touch before any such demote, and the index
        # applies it at its verdict. 44 then trims 9 on both sides.
        ix = _index(cap=4, verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22, 33)
        codec = _Codec([9, 11, 22, 33], cap=4)
        codec.apply(ix.retention.take_reorders(ix))
        for _ in range(2):
            ix.want_touch(11)
            assert ix.take_touches() == [11]
            ix._touch_sent_at[11] -= 1.0  # the throttle interval passes
            codec.apply(ix.retention.take_reorders(ix))
            codec._eviction.use(11)  # the touch, after the reorders
        ix.apply_touch_verdict(11, True)
        assert ix.is_touch_out(11)
        codec.put(11, ())
        ix.note_stored(11)
        assert not ix.retention._demoted
        codec.apply(ix.retention.take_reorders(ix))
        ix.apply_touch_verdict(11, True)
        assert not ix.is_touch_out(11)
        codec.put(44, ())
        ix.note_stored(44)
        codec.apply(ix.retention.take_reorders(ix))
        assert ix.hashes == set(_codec_order(codec)) == {11, 22, 33, 44}

    def test_a_store_reported_before_the_rewarm_goes_out_sits_before_it(self):
        # 11 demoted and sent; a failed touch forgets 33, which rewarms 11;
        # 44's store lands (the codec put it first) before the metadata.
        ix = self.demoted()
        codec = _Codec([9, 11, 22, 33])
        codec.apply(ix.retention.take_reorders(ix))
        ix.forget(33)
        codec._eviction.discard(33)
        codec._eviction.add(44)
        ix.note_stored(44)
        codec.apply(ix.retention.take_reorders(ix))
        assert _codec_order(codec) == _order(ix) == [9, 22, 44, 11]

    @pytest.mark.parametrize("sent", [True, False])
    def test_a_rewarm_decided_before_a_full_tiers_stores_trims_alike(self, sent):
        # 9, then 11 -> 22 -> 33 fill the tier; 11's demote went out, or not
        # yet. One step puts 44 and 45, each codec trimming at its put; in the
        # update, 33's touch comes back gone first, which rewarms 11, and the
        # stores are reported after it, the index trimming at each.
        ix = _index(cap=4, verified_for_s=1.0)
        ix.note_stored(9)
        _turns(ix, 11, 22, 33)
        codec = _Codec([9, 11, 22, 33], cap=4)
        if sent:
            codec.apply(ix.retention.take_reorders(ix))
        ix.want_touch(33)
        assert ix.take_touches() == [33]
        codec._eviction.discard(33)  # the touch found it gone
        codec.put(44, ())
        codec.put(45, ())
        ix.apply_touch_verdict(33, False)
        ix.note_stored(44)
        ix.note_stored(45)
        codec.apply(ix.retention.take_reorders(ix))
        # Sent: both trimmed the demoted 11 at 45. Not sent: both trimmed 9,
        # and the rewarm moves 11 on both.
        assert _order(ix) == ([9, 22, 44, 45] if sent else [22, 44, 45, 11])
        assert _codec_order(codec) == _order(ix)
        for h in (46, 47):  # and they stay equal
            codec.put(h, ())
            ix.note_stored(h)
        codec.apply(ix.retention.take_reorders(ix))
        assert _codec_order(codec) == _order(ix)

    def test_mixed_touch_verdicts_keep_the_rewarm_order(self):
        # 11 and 44 demoted and sent. 11's touch goes out (the codec moves it);
        # the verdicts: 33 and 46 gone, which rewarms 11 then 44, and 11 found.
        ix = _index(verified_for_s=1.0)
        _turns(ix, 11, 22, 33)
        _turns(ix, 44, 45, 46)
        codec = _Codec([11, 22, 33, 44, 45, 46])
        assert ix.retention.take_reorders(ix) == ([11, 44], [])
        codec.apply(([11, 44], []))
        ix.want_touch(11)
        assert ix.take_touches() == [11]
        codec._eviction.use(11)
        for gone in (33, 46):
            ix.forget(gone)
            codec._eviction.discard(gone)
        ix.apply_touch_verdict(11, True)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [11, 44])
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix) == [22, 45, 11, 44]

    def test_rewarms_go_out_in_the_order_of_the_uses(self):
        ix = _index()
        _turns(ix, 1, 2, 3, 4)
        ix.retention.take_reorders(ix)
        ix.on_restore(2)
        ix.on_restore(1)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [2, 1])
        codec = _Codec([1, 2, 3, 4])
        codec.apply(([1, 2], []))
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix) == [3, 4, 2, 1]

    def test_a_second_demote_does_not_hide_the_first(self):
        # A request's several images all demote the same one.
        ix = self.demoted()
        ix.retention.take_reorders(ix)
        ix.note_stored(34)
        _release(ix, "r34", 22, 34)  # 22 -> 34 supersedes 11 again
        assert ix.retention.take_reorders(ix) == ([], [])
        ix.on_restore(11)
        assert ix.retention.take_reorders(ix) == ([], [11])

    def test_a_re_store_sends_no_rewarm(self):
        # The codec's `put` warmed its copy when the store landed; a rewarm
        # applied next step would move it past 44, stored after it.
        ix = self.demoted()
        codec = _Codec([9, 11, 22, 33])
        codec.apply(ix.retention.take_reorders(ix))
        codec._eviction.use(11)  # `put` of a held key (`_touch_key`)
        codec._eviction.add(44)  # `put` of a new one
        ix.note_stored(11)
        ix.note_stored(44)
        assert ix.retention.take_reorders(ix) == ([], [])
        codec.apply(([], []))
        assert _codec_order(codec) == _order(ix) == [9, 22, 33, 11, 44]
        assert ix.retention.superseded_rewarmed == 0

    def test_a_demote_after_an_unsent_rewarm_replaces_it(self):
        ix = self.demoted()
        assert ix.retention.take_reorders(ix) == ([11], [])
        ix.forget(33)  # a failed load: 11 is the fallback, a rewarm queued
        ix.note_stored(34)
        _release(ix, "r34", 22, 34)  # 22 -> 34 supersedes 11 again
        assert ix.retention.take_reorders(ix) == ([11], [])

    def test_a_re_link_re_checks_the_parent_it_leaves(self):
        # 11 -> 22 -> 33 demotes 11. A request resumed from 9 reaches 22
        # already stored: 22 moves to 9, which it supersedes; 11 has no child
        # left. A failed load of 22 then leaves nothing demoted.
        ix = self.demoted()
        assert ix.retention.take_reorders(ix) == ([11], [])
        _release(ix, "r9", 9, 22)
        assert ix.retention._demoted == {9}
        assert ix.retention.take_reorders(ix) == ([9], [11])
        ix.forget(22)
        assert not ix.retention._demoted
        assert ix.retention.take_reorders(ix) == ([], [9])

    def test_a_re_demote_goes_behind_the_demotes_sent_since(self):
        # Demotes 11, 40, 44 went out. A failed load forgets 33, which
        # undemotes 11; a new child of 22 lands and demotes 11 again before
        # the next metadata: the index and the codec both trim 40, 44, 11.
        ix = _index()
        _turns(ix, 11, 22, 33)
        _turns(ix, 40, 41, 42)
        _turns(ix, 44, 45, 46)
        codec = _Codec([11, 22, 33, 40, 41, 42, 44, 45, 46])
        assert ix.retention.take_reorders(ix) == ([11, 40, 44], [])
        codec.apply(([11, 40, 44], []))
        assert _codec_order(codec) == _order(ix)
        ix.forget(33)
        codec._eviction.discard(33)
        ix.note_stored(35)
        codec._eviction.add(35)
        _release(ix, "r35", 22, 35)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([11], [])
        codec.apply(reorders)
        assert _order(ix)[:3] == [40, 44, 11]
        assert _codec_order(codec) == _order(ix)

    def test_a_re_stored_image_is_demoted_again_by_a_later_turn(self):
        ix = self.demoted()
        assert ix.retention.take_reorders(ix) == ([11], [])
        ix.note_stored(11)  # warm again
        assert _order(ix)[-1] == 11
        ix.note_stored(34)
        _release(ix, "r34", 22, 34)  # 22 -> 34 moves past 11 again
        assert ix.retention.take_reorders(ix) == ([11], [])
        assert _order(ix)[0] == 11

    def test_a_use_then_a_re_store_before_the_metadata_sends_no_rewarm(self):
        ix = self.demoted()
        codec = _Codec([9, 11, 22, 33])
        codec.apply(ix.retention.take_reorders(ix))
        ix.on_restore(11)  # a rewarm queued
        codec._eviction.use(11)  # `put` of a held key
        codec._eviction.add(44)
        ix.note_stored(11)  # its re-store lands first: the put warmed it
        ix.note_stored(44)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [])
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix) == [9, 22, 33, 11, 44]

    def test_a_used_image_forgotten_sends_no_rewarm(self):
        ix = self.demoted()
        ix.retention.take_reorders(ix)
        ix.on_restore(11)  # a rewarm queued
        ix.forget(11)  # then its load failed
        assert ix.retention.take_reorders(ix) == ([], [])
        assert ix.retention.superseded_rewarmed == 0

    @pytest.mark.parametrize("rewarm", [False, True])
    def test_a_trimmed_image_starts_afresh(self, rewarm):
        ix = _index(cap=3)
        _turns(ix, 11, 22, 33)
        ix.retention.take_reorders(ix)
        if rewarm:
            ix.on_restore(11)  # its rewarm is not sent when the cap takes it
        for h in (44, 55, 66):
            ix.note_stored(h)
        assert ix.hashes == {44, 55, 66}
        assert not ix.retention._parent and not ix.retention._children
        ix.note_stored(11)
        assert ix.retention.take_reorders(ix) == ([], [])

    @pytest.mark.parametrize("gone", [44, 33])
    def test_a_re_store_after_a_trim_is_judged_afresh(self, gone):
        ix = _index(cap=3)
        _turns(ix, 11, 22, 33)
        ix.note_stored(44)  # trims 11 before its demote went out
        assert 11 not in ix.hashes
        ix.forget(gone)  # room for 11
        ix.note_stored(11)
        assert 11 in ix.hashes
        if gone == 44:
            # Two turns behind 33 still: one demote, sent after the store.
            assert ix.retention.take_reorders(ix) == ([11], [])
            assert _order(ix)[0] == 11
        else:
            # 33 is gone: 11 is the fallback again, and its old demote is
            # not sent.
            assert ix.retention.take_reorders(ix) == ([], [])
            assert _order(ix)[-1] == 11

    def test_a_re_store_is_not_demoted_again_by_its_own_release(self):
        ix = self.demoted()
        ix.retention.take_reorders(ix)
        ix.on_restore(9)
        ix.note_stored(11)  # a request resumed from 9 stores 11 again
        _release(ix, "again", 9, 11)
        # 9 is now two turns behind 22; 11, just used, stays warm.
        assert ix.retention.take_reorders(ix) == ([9], [])
        assert _order(ix) == [9, 22, 33, 11]

    @pytest.mark.parametrize("gone", [22, 33])
    def test_a_live_successor_forgotten_rewarms_the_ancestor(self, gone):
        # 11 -> 22 -> 33: a failed load of 22 or 33 leaves 11 the fallback.
        ix = _index()
        _turns(ix, 11, 22, 33)
        codec = _Codec([11, 22, 33])
        codec.apply(ix.retention.take_reorders(ix))
        ix.forget(gone)
        codec._eviction.discard(gone)
        reorders = ix.retention.take_reorders(ix)
        assert reorders == ([], [11])
        codec.apply(reorders)
        assert _codec_order(codec) == _order(ix) and _order(ix)[-1] == 11

    def test_an_ancestor_another_chain_still_supersedes_stays_demoted(self):
        # 11 -> 22 -> {33, 34}: 33 forgotten, 22 -> 34 still moves past 11.
        ix = _index()
        _turns(ix, 11, 22, 33)
        ix.note_stored(34)
        _release(ix, "r34", 22, 34)
        ix.retention.take_reorders(ix)
        ix.forget(33)
        assert ix.retention.take_reorders(ix) == ([], [])
        assert _order(ix)[0] == 11

    def test_a_demoted_image_forgotten_rewarms_nothing(self):
        # 11 and 22 demoted: 22's failed load, or the cap trimming it, says
        # nothing of 11, three turns behind 44.
        ix = _index()
        _turns(ix, 11, 22, 33, 44)
        assert ix.retention.take_reorders(ix) == ([11, 22], [])
        ix.forget(22)
        assert ix.retention.take_reorders(ix) == ([], [])
        assert _order(ix)[0] == 11

    def test_a_re_stored_image_has_one_parent(self):
        ix = _index()
        _release(ix, "a", 11, 22)
        _release(ix, "b", 9, 22)
        assert ix.retention._parent == {22: 9}
        assert ix.retention._children == {9: {22}}


def test_requests_never_released_leave_nothing_behind(monkeypatch):
    monkeypatch.setattr(state_retention, "_RETENTION_CAP", 4)
    ix = _index(cap=20)
    policy = ix.retention
    for h in range(1, 3000):
        ix.note_stored(h)
        _load(ix, f"never released {h}", h)
        _release(ix, f"r{h}", h, -h - 1)  # an image whose store never lands
    assert len(policy._loaded) == 4 and len(policy._parent) <= 2 * 20 + 1024
    assert sum(map(len, policy._children.values())) == len(policy._parent)
    assert policy._demoted <= ix.hashes


def test_demoted_first_lru():
    order = DemotedFirstLRU()
    for k in (1, 2, 3, 4):
        order.add(k)
    assert order.demote(3) and order.demote(1) and not order.demote(9)
    assert list(order) == [3, 1, 2, 4]  # oldest demote first
    # A repeat goes behind the others, as the index has after a use.
    assert order.demote(3) and list(order) == [1, 3, 2, 4]
    assert order.demote(3) and list(order) == [1, 3, 2, 4]
    assert order.use(3) and not order.use(9)
    assert list(order) == [1, 2, 4, 3] and order.next_victim() == 1
    order.add(1)  # stored again: warm, off the queue
    assert list(order) == [2, 4, 3, 1] and order.next_victim() == 2
    assert order.demote(4) and order.discard(4) and not order.discard(4)
    assert list(order) == [2, 3, 1] and order.next_victim() == 2
    assert len(order) == 3 and 3 in order and 4 not in order


def test_codec_demote_and_rewarm_move_the_key():
    codec = _Codec([1, 2, 3, 4])
    assert codec.demote(3) and codec.demote(1)
    assert _codec_order(codec) == [3, 1, 2, 4]  # oldest demote first
    assert codec.demote(3)  # a repeat goes behind the others
    assert _codec_order(codec) == [1, 3, 2, 4]
    assert codec.rewarm(3)
    assert _codec_order(codec) == [1, 2, 4, 3]
    assert not codec.demote(9) and not codec.rewarm(9)


def test_the_worker_applies_reorders_before_the_steps_loads():
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
    )

    codec = _Codec([1, 2, 3, 4])
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._state_tier = SimpleNamespace(codec=codec)
    worker._reorder_states(SimpleNamespace(state_demotes=[3, 4], state_rewarms=[1]))
    assert _codec_order(codec) == [3, 4, 2, 1]
    worker._state_tier = None  # the tier is off on this worker
    worker._reorder_states(SimpleNamespace(state_demotes=[3], state_rewarms=[1]))


def test_the_lmcache_scheduler_installs_the_policy():
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadScheduler,
    )

    for ix in (StateOffloadIndex(max_cpu_entries=1000), None):
        s = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
        s._block_manager = None
        bm = SimpleNamespace(state_offload=ix)
        s.bind_block_manager(bm)
        assert s._block_manager is bm
        if ix is None:
            assert s._superseded is None
        else:
            assert isinstance(ix.retention, DemoteSuperseded)
            assert ix.retention is s._superseded


@pytest.mark.parametrize("field", ["state_demotes", "state_rewarms"])
def test_a_step_with_only_a_reorder_is_work(field):
    # The engine drops metadata without work, and the lists are drained by then.
    from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata

    meta = LMCacheOffloadMetadata()
    assert not meta.has_work()
    setattr(meta, field, [11])
    assert meta.has_work()


def test_the_policys_reorders_reach_the_codec_before_the_steps_loads(monkeypatch):
    """The whole handoff: the K3 metadata carries the policy's decisions, and
    the worker applies them before its loads."""
    from atom.kv_transfer.offload.dense.connector import DenseOffloadScheduler
    from atom.kv_transfer.offload.hybrid.kimi_k3.connector import (
        KimiK3OffloadConnector,
        KimiK3OffloadScheduler,
    )
    from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata

    monkeypatch.setattr(
        DenseOffloadScheduler,
        "build_connector_meta",
        lambda self: LMCacheOffloadMetadata(),
    )
    k3 = KimiK3OffloadScheduler.__new__(KimiK3OffloadScheduler)
    k3._block_manager = None
    k3._pending_state_loads = []
    k3._pending_state_stores = []
    k3._pending_state_touches = []
    k3._refresh_save_stall = lambda: None
    # Installed as the engine installs it, so the metadata reads its index.
    ix = StateOffloadIndex(max_cpu_entries=1016)
    k3.bind_block_manager(SimpleNamespace(state_offload=ix))
    assert ix.retention is k3._superseded

    # 12 was demoted and sent, then restored again; 11 is demoted now.
    _turns(ix, 12, 13, 14)
    assert k3.build_connector_meta().state_demotes == [12]
    ix.on_restore(12)
    _turns(ix, 11, 15, 16)
    meta = k3.build_connector_meta()
    assert (meta.state_demotes, meta.state_rewarms) == ([11], [12])
    # Applied to the engine's own index too, as the codecs apply them.
    assert _order(ix) == [11, 13, 14, 15, 16, 12]
    after = k3.build_connector_meta()
    assert (after.state_demotes, after.state_rewarms) == ([], [])

    codec = _Codec([12, 13, 11])
    seen = []
    worker = KimiK3OffloadConnector.__new__(KimiK3OffloadConnector)
    worker._state_tier = SimpleNamespace(codec=codec)
    worker._touch_states = lambda m: None
    worker._arm_joint_loads = lambda m: None
    worker._start_state_loads = lambda m: seen.append(_codec_order(codec))
    worker._start_state_stores = lambda m: None
    worker.producer_fence = SimpleNamespace(reset=lambda: None)
    worker.start_load_kv(meta)
    assert seen == [[11, 13, 12]]
