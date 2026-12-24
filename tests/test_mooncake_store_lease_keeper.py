# SPDX-License-Identifier: MIT
"""CPU coverage for the optional Store lease keeper and admission reach."""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload

from atom.kv_transfer.offload.metadata import LoadSpec
from atom.kv_transfer.offload.mooncake_store import async_lookup as async_mod
from atom.kv_transfer.offload.mooncake_store import scheduler as mod
from atom.kv_transfer.offload.mooncake_store.state_tier import (
    MooncakeStoreStateScheduler,
)
from atom.model_engine.scheduler import Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

aiter_arch = offload.aiter_arch
cluster = offload.cluster


def wait_for(predicate, timeout=2):
    end = time.perf_counter() + timeout
    while not predicate():
        if time.perf_counter() >= end:
            raise AssertionError("background task did not finish")
        time.sleep(0.001)


def backend(world=1):
    return mod._StoreLookup(
        offload.parse_mooncake_store_config(offload._config().kv_transfer_config),
        namespace=offload.NAMESPACE,
        world=world,
        chunk_tokens=offload.CHUNK,
    )


def seq(sid=1, chunks=4):
    return offload._seq(sid, chunks * offload.CHUNK, status=SequenceStatus.WAITING)


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_LEASE_KEEPER", "1")
    monkeypatch.delenv("ATOM_STORE_KEEP_REACH", raising=False)
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    instance = mod.MooncakeStoreOffloadScheduler(offload._config())
    yield instance
    instance.close()


def armed(instance, request, age=2):
    sid = str(request.id)
    instance._lookup_results[sid] = (request, request.num_prompt_tokens)
    instance._load_specs[sid] = LoadSpec(0, request.num_prompt_tokens, False)
    instance._looked_up_at[sid] = time.monotonic() - age
    return sid


def lease(instance, request, *, age=1, codes=None, images=None, tainted=frozenset()):
    count = request.num_prompt_tokens // offload.CHUNK
    return mod.KeptLease.from_codes(
        request,
        time.monotonic() - age,
        count,
        [1] * count if codes is None else codes,
        1,
        images or {},
        tainted,
    )


def test_flags_default_off(monkeypatch):
    for name in ("ATOM_STORE_LEASE_KEEPER", "ATOM_STORE_KEEP_REACH"):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False
    instance = mod.MooncakeStoreOffloadScheduler(offload._config())
    try:
        assert instance._lookup_client._keeper is None
        assert not hasattr(instance, "keep_leases")
        assert (
            instance._ensure_lookup_pin.__func__
            is mod.MooncakeStoreOffloadScheduler._ensure_lookup_pin
        )
    finally:
        instance.close()


@pytest.mark.parametrize("other", ["ATOM_STORE_ASYNC_RENEW", "ATOM_STORE_KEEP_REACH"])
def test_invalid_flag_combinations_fail_at_construction(monkeypatch, other):
    monkeypatch.setenv(other, "1")
    monkeypatch.setenv(
        "ATOM_STORE_LEASE_KEEPER", "1" if other == "ATOM_STORE_ASYNC_RENEW" else "0"
    )
    with pytest.raises(ValueError, match="ATOM_STORE"):
        mod.MooncakeStoreOffloadScheduler(offload._config())


@pytest.mark.parametrize("world", [1, 2, 8])
@pytest.mark.parametrize("hole", [0, None])
def test_kept_codes_cover_only_the_confirmed_range(world, hole):
    client = backend(world)
    request = seq()
    codes = [1] * (4 * world)
    codes[-2] = hole
    answer = mod.KeptLease.from_codes(request, 0, 4, codes, world, {}, frozenset())
    try:
        expected = 2 * offload.CHUNK if hole == 0 else mod.NOT_COVERED
        assert client.kept_held_end(answer, 0, 4 * offload.CHUNK) == expected
        assert client.kept_held_end(answer, 0, 2 * offload.CHUNK) == 2 * offload.CHUNK
        assert client.kept_held_end(answer, 0, 5 * offload.CHUNK) is mod.NOT_COVERED
    finally:
        client.close()


def test_missing_or_unknown_state_image_is_uncovered():
    client = backend()
    request = seq()
    try:
        for images, expected in [
            ({}, mod.NOT_COVERED),
            ({42: (None,)}, mod.NOT_COVERED),
            ({42: (0,)}, 0),
            ({42: (1,)}, request.num_prompt_tokens),
        ]:
            answer = mod.KeptLease.from_codes(
                request, 0, 4, [1] * 4, 1, images, frozenset()
            )
            assert (
                client.kept_held_end(answer, 0, request.num_prompt_tokens, (42,))
                == expected
            )
    finally:
        client.close()


def test_keep_merges_shared_keys_without_changing_renew_count_api(monkeypatch, cluster):
    client = backend()
    requests = [seq(1), seq(2)]
    calls = []
    monkeypatch.setattr(
        client, "_ask", lambda keys: calls.append(tuple(keys)) or [1] * len(keys)
    )
    try:
        kept, sent = client.keep([(str(r.id), r, 4, ()) for r in requests])
        assert len(calls) == 1 and len(calls[0]) == 4
        assert sent == 4
        assert kept["1"].seq is requests[0] and kept["2"].seq is requests[1]
        assert client.renew_keys(("a", "b")) == 2
        assert client.renew_key_codes(("a", "b")) == (1, 1)
    finally:
        client.close()


def test_short_keeper_answer_is_not_trusted(monkeypatch):
    client = backend()
    monkeypatch.setattr(client, "renew_key_codes", lambda keys: (1,))
    try:
        kept, _ = client.keep([("1", seq(), 4, ())])
        assert kept == {}
    finally:
        client.close()


def test_valid_keeper_answer_skips_sync_renewal(scheduler, monkeypatch):
    request = seq()
    sid = armed(scheduler, request)
    scheduler._kept_leases[sid] = lease(scheduler, request)
    monkeypatch.setattr(
        scheduler,
        "_renew_before_load",
        lambda *args: pytest.fail("synchronous renewal"),
    )
    assert (
        scheduler._ensure_lookup_pin(request, sid, scheduler._load_specs[sid]) is True
    )
    assert scheduler._perf_counters["renew_kept"] == 1
    assert sid not in scheduler._kept_leases


@pytest.mark.parametrize(
    "reason", ["older_lookup", "expired", "new_taint", "different_seq", "missing_key"]
)
def test_unusable_keeper_answer_uses_existing_dispatch_fallback(
    scheduler, monkeypatch, reason
):
    request = seq()
    sid = armed(scheduler, request)
    kept = lease(
        scheduler,
        seq() if reason == "different_seq" else request,
        age=6 if reason == "expired" else 3 if reason == "older_lookup" else 1,
        codes=[1, 1, 1, 0] if reason == "missing_key" else None,
    )
    scheduler._kept_leases[sid] = kept
    if reason == "new_taint":
        monkeypatch.setattr(
            scheduler._lookup_client.backend, "tainted_pools", lambda: frozenset({0})
        )
    calls = []
    monkeypatch.setattr(
        scheduler, "_renew_before_load", lambda *args: calls.append(args) or True
    )
    assert (
        scheduler._ensure_lookup_pin(request, sid, scheduler._load_specs[sid]) is True
    )
    assert len(calls) == 1


def test_joint_image_uncovered_uses_joint_renewal(scheduler, monkeypatch):
    request = seq()
    sid = armed(scheduler, request)
    scheduler._kept_leases[sid] = lease(scheduler, request)
    monkeypatch.setattr(scheduler, "_load_image_hashes", lambda request: (42,))
    calls = []
    monkeypatch.setattr(
        scheduler, "_renew_before_load", lambda *args: calls.append(args) or True
    )
    assert (
        scheduler._ensure_lookup_pin(request, sid, scheduler._load_specs[sid]) is True
    )
    assert len(calls) == 1
    state = object.__new__(MooncakeStoreStateScheduler)
    assert state._load_image_hashes(SimpleNamespace(offload_joint=None)) == ()
    assert state._load_image_hashes(
        SimpleNamespace(offload_joint=SimpleNamespace(load_hash=42))
    ) == (42,)


def test_stuck_keeper_never_parks_one_leg_of_joint_load(scheduler, monkeypatch):
    request = seq()
    sid = armed(scheduler, request)
    monkeypatch.setattr(scheduler._lookup_client, "keep_stuck", lambda: True)
    monkeypatch.setattr(
        scheduler,
        "_renew_before_load",
        lambda *args: pytest.fail("waited behind keeper"),
    )
    assert (
        scheduler._ensure_lookup_pin(request, sid, scheduler._load_specs[sid]) is True
    )


def test_gate_probe_does_not_start_clock_or_queue_outside_window(
    scheduler, monkeypatch
):
    request = seq()
    sid = armed(scheduler, request)
    queued = []
    monkeypatch.setattr(
        scheduler._lookup_client,
        "keep_submit",
        lambda *args, **kwargs: queued.append(args) or 1,
    )
    assert scheduler.lookup_would_defer(request) is True
    assert scheduler.lookup_pending(request) is True
    assert scheduler._lease_wait_since == {} and queued == []
    scheduler._keep_window = frozenset({sid})
    assert scheduler.lookup_pending(request) is True
    assert sid in scheduler._lease_wait_since and len(queued) == 1


def test_gate_timeout_and_failure_both_allow_admission(scheduler, monkeypatch):
    request = seq()
    sid = armed(scheduler, request)
    scheduler._keep_window = frozenset({sid})
    scheduler._lease_wait_since[sid] = (
        time.monotonic() - envs.OFFLOAD_LOOKUP_DEFER_S - 1
    )
    assert scheduler.lookup_pending(request) is False
    scheduler._lease_wait_since[sid] = time.monotonic()
    scheduler._keep_failed_at[sid] = time.monotonic()
    assert scheduler.lookup_pending(request) is False


def test_prefetch_starts_background_refresh(scheduler, monkeypatch, cluster):
    request = seq()
    sid = armed(scheduler, request)
    monkeypatch.setattr(
        scheduler._lookup_client.backend,
        "renew_key_codes",
        lambda keys: (1,) * len(keys),
    )
    scheduler.prefetch_lookups([request])
    wait_for(lambda: not scheduler._lookup_client.keep_outstanding(sid))
    scheduler._harvest_kept_leases()
    assert scheduler._kept_leases[sid].seq is request


def test_release_clears_keeper_lifecycle_state(scheduler):
    request = seq()
    sid = armed(scheduler, request)
    scheduler._kept_leases[sid] = lease(scheduler, request)
    scheduler._lease_wait_since[sid] = 1
    scheduler._keep_failed_at[sid] = 1
    scheduler._release_lookup(sid)
    assert sid not in scheduler._kept_leases
    assert sid not in scheduler._lease_wait_since
    assert sid not in scheduler._keep_failed_at


def test_lookups_peek_is_bound_to_original_sequence():
    client = async_mod.AsyncStoreLookup(SimpleNamespace(close=lambda: None))
    original, reused = seq(), seq()
    f = Future()
    f.set_result(32)
    client.pending["1"] = f
    client._pending_seqs["1"] = original
    client.asked_at["1"] = 1
    try:
        assert client.peek("1", seq=original) == (32, 1)
        assert client.peek("1", seq=reused) is None
    finally:
        client.close()


def test_forget_running_keeper_discards_late_answer():
    entered, release = threading.Event(), threading.Event()

    def keep(items):
        entered.set()
        assert release.wait(2)
        return {item[0]: object() for item in items}, len(items)

    client = async_mod.AsyncStoreLookup(
        SimpleNamespace(keep=keep, keep_cost=lambda item: (1, 4), close=lambda: None)
    )
    client.start_keeper()
    try:
        assert client.keep_submit([("a",)]) == 1
        assert entered.wait(2)
        client.keep_forget("a")
        release.set()
        wait_for(lambda: not client.keep_outstanding("a"))
        assert client.keep_take() == {}
    finally:
        release.set()
        client.close()


def test_keeper_queue_respects_client_capacity():
    entered, release = threading.Event(), threading.Event()

    def keep(items):
        entered.set()
        assert release.wait(2)
        return {}, 0

    client = async_mod.AsyncStoreLookup(
        SimpleNamespace(keep=keep, keep_cost=lambda item: (1, 1), close=lambda: None),
        capacity=2,
    )
    client.start_keeper()
    try:
        client.keep_submit([("a",)])
        assert entered.wait(2)
        assert client.keep_submit([("b",), ("c",)]) == 1
        assert client.keep_outstanding("b") and not client.keep_outstanding("c")
    finally:
        release.set()
        client.close()


def test_keep_reach_refreshes_only_eligible_waiters(monkeypatch):
    monkeypatch.setenv("ATOM_STORE_LEASE_KEEPER", "1")
    monkeypatch.setenv("ATOM_STORE_KEEP_REACH", "1")
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    instance = mod.MooncakeStoreOffloadScheduler(offload._config())
    try:
        requests = [seq(i) for i in range(4)]
        for request in requests:
            armed(instance, request)
        requests[0].status = SequenceStatus.RUNNING
        calls = []
        monkeypatch.setattr(
            instance._lookup_client,
            "keep_submit",
            lambda items: calls.extend(items) or len(items),
        )
        instance.keep_leases(deque(requests), 2)
        assert instance._keep_window == frozenset({"1", "2"})
        assert [item[0] for item in calls] == ["1", "2"]
    finally:
        instance.close()


def test_scheduler_forwards_reach_without_copying_waiting_queue(monkeypatch):
    monkeypatch.setenv("OFFLOAD_ASYNC_LOOKUP_DEPTH", "3")
    instance = object.__new__(Scheduler)
    instance.waiting = deque(range(10))
    calls = []
    instance.kv_connector = SimpleNamespace(
        prefetch_lookups=lambda rows: calls.append(("prefetch", list(rows))),
        keep_leases=lambda rows, reach: calls.append(("keep", rows, reach)),
    )
    instance._prefix_bypass_limit = lambda: 4
    instance._prefetch_waiting_lookups()
    assert calls[0] == ("prefetch", [0, 1, 2])
    assert calls[1] == ("keep", instance.waiting, 7)
    assert calls[1][1] is instance.waiting


@pytest.mark.parametrize("age_for_gate", [False, True])
def test_window_cannot_starve_behind_queries(age_for_gate):
    slot = async_mod._BackendSlot()
    served = []

    def take(name, order):
        with slot.take(order=order):
            served.append(name)

    threads = [
        threading.Thread(target=take, args=("window", slot.WINDOW)),
        threading.Thread(target=take, args=("query1", slot.QUERY)),
        threading.Thread(target=take, args=("query2", slot.QUERY)),
    ]
    with slot.take(renewal=True):
        for thread in threads:
            thread.start()
        wait_for(lambda: sum(slot._waiting) == 3)
        if age_for_gate:
            slot.age_window()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()
    assert served.index("window") == (0 if age_for_gate else 1)


def test_dispatch_renewal_precedes_gate_query_and_window():
    slot = async_mod._BackendSlot()
    served = []

    def take(name, order):
        with slot.take(order=order):
            served.append(name)

    threads = [
        threading.Thread(target=take, args=(name, order))
        for name, order in (
            ("window", slot.WINDOW),
            ("query", slot.QUERY),
            ("gate", slot.GATE),
            ("renewal", slot.RENEWAL),
        )
    ]
    with slot.take(renewal=True):
        for thread in threads:
            thread.start()
        wait_for(lambda: sum(slot._waiting) == 4)
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()
    assert served == ["renewal", "gate", "query", "window"]


def test_progress_callback_exception_does_not_stop_keeper(monkeypatch):
    calls = []

    def keep(items):
        calls.extend(item[0] for item in items)
        return {}, 0

    def broken_notification():
        raise RuntimeError("injected progress callback failure")

    monkeypatch.setattr(async_mod, "on_answer", broken_notification)
    client = async_mod.AsyncStoreLookup(
        SimpleNamespace(keep=keep, keep_cost=lambda item: (1, 1), close=lambda: None)
    )
    client.start_keeper()
    try:
        client.keep_submit([("a",)])
        wait_for(lambda: not client._keeper.active)
        client.keep_submit([("b",)])
        wait_for(lambda: not client._keeper.active)
        assert calls == ["a", "b"]
    finally:
        client.close()


def test_joint_state_images_survive_index_consumption_for_keeper(monkeypatch, cluster):
    import test_mooncake_store_state_tier as state_helpers

    monkeypatch.setenv("ATOM_STORE_LEASE_KEEPER", "1")
    monkeypatch.delenv("ATOM_STORE_ASYNC_RENEW", raising=False)
    monkeypatch.delenv("ATOM_STORE_KEEP_REACH", raising=False)
    instance = MooncakeStoreStateScheduler(
        state_helpers._k3_config(offload_min_load_tokens=0)
    )
    try:
        state_helpers._bind_state(instance)
        request = offload._seq(
            10, 40, num_tokens=40, cache_seed=-1, status=SequenceStatus.WAITING
        )
        client = instance._lookup_client.backend
        images, image_keys = client.image_probe.keys(request)
        hashes = mod.prompt_chunk_hashes(request, offload.CHUNK)
        objects = cluster.objects.setdefault(offload.MASTER, {})
        for key in client._rank_keys(
            hashes, 0, len(hashes) // offload.keys.DIGEST_BYTES
        ):
            objects[key] = b"kv"
        for key in image_keys:
            objects[key] = b"state"
        lookup = instance._lookup_client
        assert lookup.submit(request, "10")
        wait_for(lambda: lookup.answered("10"))
        assert lookup.lookup(request, "10") == 40
        assert lookup.take_found_images("10", request) == tuple(images)
        assert tuple(request._store_found_images) == tuple(images)
        request.offload_joint = SimpleNamespace(load_hash=images[-1])
        sid = armed(instance, request)
        kept, _ = client.keep([instance._keep_item(request, sid, 40)])
        instance._kept_leases.update(kept)
        calls = []
        monkeypatch.setattr(
            instance, "_renew_before_load", lambda *args: calls.append(args) or True
        )
        assert (
            instance._ensure_lookup_pin(request, sid, instance._load_specs[sid]) is True
        )
        assert calls == []
        for key in client.image_probe.image_keys(images[-1]):
            objects.pop(key)
        kept, _ = client.keep([instance._keep_item(request, sid, 40)])
        instance._kept_leases.update(kept)
        assert (
            instance._ensure_lookup_pin(request, sid, instance._load_specs[sid]) is True
        )
        assert len(calls) == 1
    finally:
        instance.close()


@pytest.mark.parametrize("active", [False, True])
def test_offload_wrapper_only_exposes_enabled_keep_reach(monkeypatch, active):
    from atom.kv_transfer.offload import connector

    calls = []
    impl = SimpleNamespace()
    if active:
        impl.keep_leases = lambda waiting, reach: calls.append((waiting, reach))
    monkeypatch.setattr(connector, "_build_scheduler", lambda config: impl)
    wrapper = connector.LMCacheOffloadConnectorScheduler(None)
    assert hasattr(wrapper, "keep_leases") is active
    if active:
        waiting = deque([1, 2])
        wrapper.keep_leases(waiting, 5)
        assert calls == [(waiting, 5)]


@pytest.mark.parametrize("active", [False, True])
def test_multi_wrapper_forwards_keep_reach_only_to_supporting_subs(monkeypatch, active):
    from atom.kv_transfer.disaggregation.multi import multi_connector

    calls = []
    subs = [
        SimpleNamespace(is_offload=True, cancels_undispatched_loads=False),
        SimpleNamespace(is_offload=False, cancels_undispatched_loads=False),
    ]
    if active:
        subs[0].keep_leases = lambda waiting, reach: calls.append((waiting, reach))
    monkeypatch.setattr(
        multi_connector, "_build_subconnectors", lambda config, role: subs
    )
    wrapper = multi_connector.MultiConnectorScheduler(None)
    assert hasattr(wrapper, "keep_leases") is active
    if active:
        waiting = deque([1, 2])
        wrapper.keep_leases(waiting, 5)
        assert calls == [(waiting, 5)]
