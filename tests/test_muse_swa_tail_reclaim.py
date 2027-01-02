# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SWA tail retention (360 s grace, touches, shared HBM/loads), lookup renewal/degrade, single-DP defaults."""

from __future__ import annotations

from collections import Counter, OrderedDict
from types import SimpleNamespace as SN

import pytest
import test_mooncake_store_offload as offload_t
import test_muse_plan_c_sa as plan_t

from atom.kv_transfer.disaggregation.types import ConnectorCompletion, SaveOperationId
from atom.kv_transfer.offload import muse_swa as mswa
from atom.kv_transfer.offload.kv_store import keys as K
from atom.kv_transfer.offload.kv_store.scheduler import prompt_chunk_hashes
from atom.kv_transfer.offload.mooncake_store import scheduler as scheduler_mod
from atom.kv_transfer.offload.mooncake_store.config import StorePool

CHUNK, BLOCK, WORLD, NS = 256, 64, 2, "atomkv1-tail-reclaim"


@pytest.fixture(name="cluster")
def _cluster_fixture(monkeypatch):
    offload_t.install_fake_aiter(monkeypatch)
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    fake, sc = offload_t.FakeCluster(), offload_t.store_client
    monkeypatch.setattr(sc, "_new_distributed_store", fake.new_store)
    monkeypatch.setattr(sc, "_new_replicate_config", lambda g: SN(group_ids=list(g)))
    monkeypatch.setattr(
        sc, "_new_marker_config", lambda n: SN(replica_num=n, with_hard_pin=True)
    )
    monkeypatch.setattr(offload_t.pool_mod, "_UNSETTLED_ALLOCATIONS", [])
    return fake


class _Seq:
    def __init__(self, sid, tokens, *, anchor=0):
        self.id, self.token_ids = sid, list(tokens)
        self.num_prompt_tokens = self.num_tokens = len(tokens)
        self.swa_tail_anchor, self.cache_seed = anchor, -1
        self.block_table = list(range(max(1, len(tokens) // BLOCK + 2)))


_tok = lambda n, start=0: list(range(start, start + n))
_tks = lambda d: [mswa.tail_keys(NS, r, WORLD, d, 1)[0] for r in range(WORLD)]
_pages = lambda *a: list(range(1, 33))


def _digest(seq, boundary):
    hashes, c = prompt_chunk_hashes(seq, CHUNK), boundary // CHUNK
    return hashes[(c - 1) * K.DIGEST_BYTES : c * K.DIGEST_BYTES]


def _sched(monkeypatch, *, dp=1, env_drop="1", affinity=None, clock=None, grace=0.0):
    s = object.__new__(mswa.MuseSwaScheduler)
    s.chunk_size, s.virtual_block_size = CHUNK, BLOCK
    s._swa_on, s._swa_image = True, False
    s._swa_tails, s._swa_pending, s._swa_inflight = OrderedDict(), {}, set()
    s._swa_tail_index = mswa._TailIndex(s._swa_tails)
    s._swa_resumed, s._swa_boundaries = OrderedDict(), OrderedDict()
    s._swa_pre, s._swa_load_digest = {}, {}
    s._swa_removed_parents = {}
    s._swa_policy, s._swa_policy_configured = None, False
    s._swa_back_blocks, s._lookup_client, s.swa_stats = 32, None, Counter()
    s._config = SN(parallel_config=SN(data_parallel_size=dp))
    swa = SN(
        back_blocks=32,
        _page_of={},
        _ref=[],
        page_ref_count=lambda block_id: 0,
        hold_window=_pages,
        reserve_for_load=_pages,
    )
    swa.release_hold = lambda *a: True
    s._block_manager = SN(
        swa=swa,
        kv=SN(lookup=lambda h: -1, block=lambda b: SN(ref_count=0)),
        hash_block_size=BLOCK,
        swa_checkpoints=None,
        paged_state_checkpoints=None,
    )
    env = "ATOM_STORE_STATE_DROP_SUPERSEDED"
    monkeypatch.delenv(env, raising=False)
    if env_drop is not None:
        monkeypatch.setenv(env, str(env_drop))
    monkeypatch.delenv("ATOM_DP_SESSION_AFFINITY", raising=False)
    if affinity is not None:
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", str(affinity))
    s._configure_swa_reclaim()
    if s._swa_policy is not None:
        g = mswa.SUPERSEDED_GRACE_S if grace is None else grace
        s._swa_policy = mswa.SupersededImages(
            grace_seconds=g,
            clock=clock,
            defer_loads=True,
            inflight_loads=s._swa_load_digest,
        )
    return s


def _save_tail(s, seq, nonce=0):
    b, tab = s._tail_boundary(seq), seq.block_table
    req = s._build_save_request(seq, 0, b, SaveOperationId(seq.id, nonce), tab, True)
    assert req is not None and req.swa_save is not None
    assert req.swa_save.digest == _digest(seq, b)
    assert (
        s.connector_completion(
            ConnectorCompletion(mswa.SWA_SAVE_CHANNEL, req.save_operation, True)
        )
        is None
    )
    return req.swa_save.digest


def _queued(monkeypatch):
    now = [100.0]
    s = _sched(monkeypatch, grace=None, clock=lambda: now[0])
    d = _save_tail(s, _Seq(1, _tok(3 * CHUNK), anchor=2 * CHUNK))
    turn = _Seq(2, _tok(5 * CHUNK), anchor=4 * CHUNK)
    assert s._swa_hit_cap(turn, 4 * CHUNK) == 2 * CHUNK
    d1 = _save_tail(s, turn)
    assert d1 != d and d in s._swa_tails and d in s._swa_policy._grace
    return s, now, d, d1


def test_single_chain_grace_expires_and_removes(monkeypatch):
    s, now, d, d1 = _queued(monkeypatch)
    p, st = s._swa_policy, s.swa_stats
    assert p._grace_seconds == 360.0 and d1 in s._swa_tails
    assert p.take_removes() == [] and not p.has_removes()
    assert (st["tail_grace_queued"], st["tail_reclaimed"]) == (1, 0)
    now[0] += 359.0
    assert p.drain_due(s._swa_tail_index) == 0 and d in s._swa_tails
    now[0] += 1.0
    assert (
        p.drain_due(s._swa_tail_index) == 1 and d not in s._swa_tails and d in p.retired
    )
    assert p.take_removes() == [d]
    s._sync_swa_policy_stats()
    assert s.swa_stats["tail_reclaimed"] == 1


@pytest.mark.parametrize("entry", ["resumed", "load_started", "stored", "restored"])
def test_grace_cancelled_by_touch(monkeypatch, entry):
    s, now, d, _ = _queued(monkeypatch)
    p = s._swa_policy
    if entry == "resumed":
        s._swa_note_resume(_Seq(9, _tok(3 * CHUNK), anchor=2 * CHUNK), d, 2 * CHUNK)
    elif entry == "load_started":
        p.load_started(s._swa_tail_index, d)
    elif entry == "stored":
        p.stored(s._swa_tail_index, d)
    else:
        p.restored(s._swa_tail_index, d)
    assert p.images_grace_cancelled == 1 and p._uses[d] >= 2
    assert d not in p._grace and d in s._swa_tails
    now[0] += 1000.0
    assert p.drain_due(s._swa_tail_index) == 0 and p.take_removes() == []
    assert d in s._swa_tails and d not in p.retired


def test_shared_prefix_and_hbm_ref_count_keep_tail(monkeypatch):
    s, toks = _sched(monkeypatch), _tok(5 * CHUNK)
    d = _save_tail(s, _Seq(1, toks[: 3 * CHUNK], anchor=2 * CHUNK))
    a, b = _Seq(2, toks, anchor=4 * CHUNK), _Seq(3, toks, anchor=4 * CHUNK)
    assert [s._swa_hit_cap(x, 4 * CHUNK) for x in (a, b)] == [2 * CHUNK] * 2
    assert s._swa_policy._uses[d] == 2
    assert _save_tail(s, a) in s._swa_tails and d in s._swa_tails
    assert not s._swa_policy.has_removes()

    s2 = _sched(monkeypatch)
    dm = _save_tail(s2, _Seq(1, toks[: 3 * CHUNK], anchor=2 * CHUNK))
    c = _Seq(2, toks, anchor=4 * CHUNK)
    assert s2._swa_hit_cap(c, 4 * CHUNK) == 2 * CHUNK
    s2._block_manager.kv = SN(lookup=lambda h: 7, block=lambda x: SN(ref_count=2))
    assert _save_tail(s2, c) in s2._swa_tails and dm in s2._swa_tails
    assert s2.swa_stats["tail_reclaimed"] == 0 and not s2._swa_policy.has_removes()


def test_in_flight_load_defers_grace_expiry(monkeypatch):
    now = [100.0]
    s = _sched(monkeypatch, grace=None, clock=lambda: now[0])
    p = s._swa_policy
    d = _save_tail(s, _Seq(1, _tok(3 * CHUNK), anchor=2 * CHUNK))
    p.load_started(s._swa_tail_index, d)
    other = _Seq(3, _tok(5 * CHUNK), anchor=4 * CHUNK)
    assert s._swa_hit_cap(other, 2 * CHUNK) == 2 * CHUNK
    _save_tail(s, other)
    assert d in p._grace and d in s._swa_tails
    now[0] += 360.0
    assert p.drain_due(s._swa_tail_index) == 0 and d in p._deferred
    p.load_done(s._swa_tail_index, d)
    assert d not in s._swa_tails and p.take_removes() == [d]
    s._sync_swa_policy_stats()
    assert s.swa_stats["tail_reclaimed"] == 1


def test_a_tail_load_is_marked_in_flight_for_the_policy(monkeypatch):
    from atom.kv_transfer.offload.kv_store.scheduler import KVStoreOffloadScheduler

    monkeypatch.setattr(
        KVStoreOffloadScheduler,
        "_build_load_request",
        lambda self, seq, *args: mswa.SwaReqMeta(seq.id, [], []),
    )
    s = _sched(monkeypatch)
    seq = _Seq(4, _tok(3 * CHUNK), anchor=2 * CHUNK)
    d = _save_tail(s, seq)
    req = s._build_load_request(
        seq, SN(lmcache_cached_tokens=2 * CHUNK), SN(), 2 * CHUNK
    )
    assert req.swa_load.digest == d
    assert s._swa_load_digest == {str(seq.id): d}


def test_dp_gating_and_no_muse_code_defaults(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="atom"):
        s2 = _sched(monkeypatch, dp=2, affinity=None)
    assert (
        s2._swa_policy is None and "DP ranks share the Store namespace" in caplog.text
    )
    # DP > 1 needs session affinity; explicit 1 wins over the code default.
    assert _sched(monkeypatch, dp=2, affinity="1")._swa_policy is not None
    assert _sched(monkeypatch, dp=2, affinity="0")._swa_policy is None
    # The switch is off unless the operator sets it (the recipe does for Muse).
    assert _sched(monkeypatch, dp=1, env_drop=None)._swa_policy is None
    assert _sched(monkeypatch, dp=1, env_drop="0")._swa_policy is None
    assert _sched(monkeypatch, dp=1, env_drop="1")._swa_policy is not None
    # Affinity alone turns nothing on.
    assert _sched(monkeypatch, dp=1, env_drop=None, affinity="1")._swa_policy is None
    assert not hasattr(mswa.MuseSwaScheduler, "DEFAULT_COEVICT_ORPHANS")
    assert not hasattr(
        scheduler_mod.MooncakeStoreOffloadScheduler, "DEFAULT_COEVICT_ORPHANS"
    )
    assert mswa.MuseSwaStateScheduler._superseded_grace_s == 360.0


def test_coevict_is_only_the_env_flag(cluster, monkeypatch):
    cfg = plan_t._muse_hybrid()
    for dp, env, want in (
        (1, None, False),
        (1, "1", True),
        (1, "0", False),
        (2, "1", True),
    ):
        if env is None:
            monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
        else:
            monkeypatch.setenv("ATOM_STORE_COEVICT_ORPHANS", env)
        cfg.parallel_config = SN(data_parallel_size=dp)
        sched = mswa.MuseSwaScheduler(cfg)
        assert sched._lookup_client.backend._coevict is want
        sched.close()


class _Client:
    def __init__(self):
        self.objects, self.calls, self.leased = set(), [], set()

    def exists(self, asked):
        self.calls.append(("exists", list(asked)))
        self.leased.update(k for k in asked if k in self.objects)
        return [int(k in self.objects) for k in asked]

    def asked(self, op):
        return [b for n, b in self.calls if n == op]


def _lookup(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_COEVICT_ORPHANS", raising=False)
    masters = [StorePool(offload_t.MASTER, offload_t.METADATA)]
    cfg = SN(store_masters=lambda: masters, local_hostname="10.0.0.2")
    lookup = scheduler_mod._StoreLookup(
        cfg, namespace=NS, world=WORLD, chunk_tokens=CHUNK
    )
    lookup._pools[0].client = _Client()
    return lookup


def test_lookup_verifies_tails_and_drops_missing(monkeypatch):
    lk, toks = _lookup(monkeypatch), _tok(6 * CHUNK)
    hashes = K.chunk_hash_chain(toks, CHUNK)
    seq, client = _Seq(0, toks), lk._pools[0].client
    for r in range(WORLD):
        client.objects.update(K.chunk_keys(NS, r, WORLD, hashes, 0, 6))
    high, low = K.chunk_digest(hashes, 3), K.chunk_digest(hashes, 1)
    known = {high, low}
    lk.window_probe = mswa.StoreTailProbe(
        NS, WORLD, lambda d: d in known, lambda d: False
    )
    client.objects.update(_tks(low))
    assert lk.lookup(seq, "L") == 6 * CHUNK
    assert high in lk.take_dropped_windows("L") and lk.take_found_windows("L") == []
    assert all(k not in client.leased for k in _tks(high))
    s = _sched(monkeypatch)
    seq = _Seq(7, _tok(6 * CHUNK))
    h2 = prompt_chunk_hashes(seq, CHUNK)
    hi, lo = K.chunk_digest(h2, 3), K.chunk_digest(h2, 1)
    s._swa_tails[hi] = s._swa_tails[lo] = 1.0
    be = SN(take_dropped_windows=lambda sid: [hi], take_found_windows=lambda sid: [])
    s._lookup_client = SN(backend=be)
    assert s._swa_hit_cap(seq, 6 * CHUNK) == 2 * CHUNK
    assert hi not in s._swa_tails and lo in s._swa_tails
    assert s.swa_stats["tail_dropped_on_check"] == 1
