# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import time
from concurrent.futures import Future
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from conftest import MockConfig
from wait_helpers import WAIT_S, wait_until

from atom.kv_transfer.disaggregation.multi.multi_connector import (
    MultiConnectorScheduler,
)
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.lookup_client import LookupClient
from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup
from atom.kv_transfer.offload.mooncake_store.layouts import (
    REPLAY_PAGE_CODEC_ID,
    mooncake_codec_id,
)


def _counting_submits(monkeypatch, executor):
    """Count the tasks handed to `executor`."""
    submitted = []
    submit = executor.submit

    def counted(fn, *args):
        submitted.append(fn)
        return submit(fn, *args)

    monkeypatch.setattr(executor, "submit", counted)
    return submitted


def test_arrival_offer_cannot_overtake_terminal_cleanup():
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
    from atom.kv_transfer.offload.mooncake_store.scheduler import (
        MooncakeStoreOffloadScheduler,
    )
    from atom.model_engine.sequence import Sequence, SequenceStatus

    lookup = AsyncStoreLookup(
        SimpleNamespace(lookup=lambda *a, **kw: 0, close=lambda: None), capacity=1
    )
    sched = MooncakeStoreOffloadScheduler.__new__(MooncakeStoreOffloadScheduler)
    ChunkedOffloadSchedulerBase.__init__(
        sched, MockConfig(kv_cache_block_size=16), chunk_size=256, lookup_client=lookup
    )
    entered, finishing, finished = Event(), Event(), Event()
    seq = Sequence(list(range(512)), 16)
    errors = []

    def lookup_len(value):
        entered.set()  # WAITING was observed; now let teardown run.
        assert finishing.wait(5)
        # Without the shared lock, deterministically finish cleanup before
        # the late submit. With it, teardown must wait for this offer.
        if not lookup.lock._is_owned():
            assert finished.wait(5)
        return value.num_prompt_tokens

    sched._lookup_wanted = lookup_len

    def finish():
        try:
            assert entered.wait(5)
            seq.status = SequenceStatus.ABORTED
            finishing.set()
            sched.request_finished(seq)
        except BaseException as exc:  # noqa: BLE001 - propagate thread failures below
            errors.append(exc)
        finally:
            finished.set()

    thread = Thread(target=finish)
    thread.start()
    try:
        sched.offer_lookups([seq])
        thread.join(5)
        assert not thread.is_alive()
        assert not errors
        assert lookup.pending_ids() == set()
        assert not lookup.discarded_hits
        # No permanent terminal tombstone: a new lifecycle can reuse the ID.
        assert lookup.submit(Sequence(list(range(512)), 16), str(seq.id))
    finally:
        finishing.set()
        thread.join(5)
        lookup.close()


def _store_scheduler(lookup):
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase
    from atom.kv_transfer.offload.mooncake_store.scheduler import (
        MooncakeStoreOffloadScheduler,
    )

    client = AsyncStoreLookup(SimpleNamespace(lookup=lookup, close=lambda: None))
    sched = MooncakeStoreOffloadScheduler.__new__(MooncakeStoreOffloadScheduler)
    sched._looked_up_at = {}
    sched._replaced_hits = {}
    ChunkedOffloadSchedulerBase.__init__(
        sched, MockConfig(kv_cache_block_size=16), chunk_size=256, lookup_client=client
    )
    return sched, client


def test_a_failed_repeat_keeps_an_answer_only_the_memo_holds(monkeypatch):
    """A repeat that was not taken dropped the load spec, and the held answer went
    with it at the next dispatch."""
    from atom.model_engine.sequence import Sequence

    answers = [512, None]
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    sched, client = _store_scheduler(lambda _seq, lookup_id=None: answers.pop(0))
    seq = Sequence(list(range(4096)), 16)
    sid = str(seq.id)
    try:
        sched.offer_lookups([seq])
        wait_until(lambda: client.answered(sid), "first answer")
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        with monkeypatch.context() as m:
            m.setattr(client, "submit", lambda *a, **k: False)
            assert not sched.ask_tier_again(seq)
        sched.build_connector_meta()
        assert sid not in sched._lookup_results
        assert sched.ask_tier_again(seq)
        wait_until(lambda: client.answered(sid), "second answer")
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
    finally:
        client.close()


def test_a_waiting_request_is_looked_up_anew(monkeypatch):
    """Its first answer is kept however long it waits, until it is asked for again:
    by then the turn before it is stored."""
    from atom.model_engine.sequence import Sequence

    held, gate = [512], Event()
    gate.set()

    def lookup(_seq, lookup_id=None):
        assert gate.wait(WAIT_S)
        return held[0]

    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    sched, client = _store_scheduler(lookup)
    seq = Sequence(list(range(4096)), 16)
    sid = str(seq.id)
    try:
        sched.offer_lookups([seq])
        wait_until(lambda: client.answered(sid), "first answer")
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        held[0] = 3072
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        # A lookup that is not taken leaves the answer there was, as old as it was.
        asked_at = sched._looked_up_at[sid]
        with monkeypatch.context() as m:
            m.setattr(client, "submit", lambda *a, **k: False)
            assert not sched.ask_tier_again(seq)
        assert sched._looked_up_at[sid] == asked_at
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        gate.clear()
        sched._lookup_defer_since[sid] = 0.0  # the first answer came after its window
        assert sched.ask_tier_again(seq)
        assert not sched._load_specs and sid not in sched._lookup_results
        # Out: admission waits for it, from now on, and it is not sent twice.
        assert sched.lookup_would_defer(seq) and sched.lookup_pending(seq)
        assert not sched.ask_tier_again(seq)
        gate.set()
        wait_until(lambda: client.answered(sid), "second answer")
        assert not sched.lookup_pending(seq)
        assert sched.get_num_new_matched_tokens(seq) == (3072, True)
        # Its load is on the way: nothing to ask.
        sched._active_load_operations[sid] = (seq, 1)
        assert not sched.ask_tier_again(seq)
        assert sched._lookup_results[sid] == (seq, 3072)
        sched._active_load_operations.clear()
        # Nor where the server only saves, while an earlier request with the same id
        # holds an answer, or after a load of its own failed.
        other = Sequence([1], 16)
        for name, value in (
            ("_do_load", False),
            ("_lookup_results", {sid: (other, 9)}),
            ("_load_failed_seqs", {sid: seq}),
        ):
            with monkeypatch.context() as m:
                m.setattr(sched, name, value)
                assert not sched.ask_tier_again(seq)
        assert sched.ask_tier_again(seq)
    finally:
        gate.set()
        client.close()


@pytest.mark.parametrize("min_load, asked", [("0", True), ("8192", False)])
def test_a_repeated_lookup_that_fails_keeps_the_old_answer(
    monkeypatch, min_load, asked
):
    """And one that could never lead to a load is not sent."""
    from atom.model_engine.sequence import Sequence

    held, gate = [512], Event()
    gate.set()

    def lookup(_seq, lookup_id=None):
        assert gate.wait(WAIT_S)
        return held[0]

    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", min_load)
    sched, client = _store_scheduler(lookup)
    seq = Sequence(list(range(4096)), 16)
    sid = str(seq.id)
    try:
        if not asked:
            sched.get_num_new_matched_tokens(seq)
            assert not sched.ask_tier_again(seq)
            return
        sched.offer_lookups([seq])
        wait_until(lambda: client.answered(sid), "first answer")
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        held[0], asked_at = None, sched._looked_up_at[sid]
        assert sched.ask_tier_again(seq)
        wait_until(lambda: client.answered(sid), "second answer")
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        assert sched._looked_up_at[sid] == asked_at
        # Still out when admission asks: the old answer, and it can be asked again.
        gate.clear()
        assert sched.ask_tier_again(seq)
        assert sched.get_num_new_matched_tokens(seq) == (512, True)
        gate.set()
        wait_until(lambda: sid not in client.pending_ids(), "the dropped query")
        assert sched.ask_tier_again(seq)
    finally:
        client.close()


def test_the_multi_connector_asks_its_tier_again():
    multi = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    asked = []
    producer = SimpleNamespace(is_offload=False)
    tier = SimpleNamespace(
        is_offload=True, ask_tier_again=lambda seq: asked.append(seq) or seq.id == 1
    )
    multi._connectors, multi._load_winner = [producer, tier], {1: 0, 2: 0}
    first, second = SimpleNamespace(id=1), SimpleNamespace(id=2)
    assert multi.ask_tier_again(first) and not multi.ask_tier_again(second)
    assert asked == [first, second] and multi._load_winner == {2: 0}


def test_failed_lookup_warning_is_rate_limited_and_preserves_nonanswer(caplog):
    client = AsyncStoreLookup(
        SimpleNamespace(lookup=lambda *args, **kwargs: None, close=lambda: None)
    )
    try:
        for _ in range(2):
            future = Future()
            future.set_exception(RuntimeError("Store unavailable"))
            client.pending["failed"] = future
            assert client.lookup(SimpleNamespace(id="failed")) is None
        warnings = [r for r in caplog.records if "Store lookup failed" in r.message]
        assert len(warnings) == 1
        assert "Store unavailable" in warnings[0].message
    finally:
        client.close()


def test_async_query_is_bounded_and_cancellable():
    gate = Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            assert gate.wait(WAIT_S)
            return 8192

    client = AsyncStoreLookup(Backend(), capacity=2)
    try:
        assert client.submit(object(), "a")
        assert not client.submit(object(), "a")
        assert not client.answered("a")  # still in flight
        assert client.submit(object(), "b")
        assert not client.submit(object(), "c")
        client.clear_lookup_status("b")
        gate.set()
        wait_until(lambda: client.answered("a"), "a answered")
        client.clear_lookup_status("a")
        assert not client.answered("a")
        assert not client.pending_ids()
    finally:
        gate.set()
        client.close()
    assert not client.submit(object(), "after-close")


def test_v41_page_path_does_not_admit_other_hybrid_models():
    for name, allowed in [
        ("deepseek_v41_text", True),
        ("kimi_linear", False),
        ("deepseek_v4", False),
        ("qwen3_next", False),
    ]:
        config = SimpleNamespace(hf_config=SimpleNamespace(model_type=name))
        assert (offcfg.select_offload_layout(config) == "dsv41") == allowed
        if allowed:
            assert mooncake_codec_id(config) == REPLAY_PAGE_CODEC_ID


def test_multi_prefetch_tier_is_the_offload_leaf():
    tier = SimpleNamespace(
        is_offload=True,
        chunk_size=256,
        lookup_ready=lambda s: True,
        lowers_hbm_hit_to_chunk=True,
    )
    m = MultiConnectorScheduler.__new__(MultiConnectorScheduler)
    m._connectors = [SimpleNamespace(is_offload=False), tier]
    for producer in (True, False):  # with a P/D producer beside it, or alone
        m.is_producer = producer
        assert m.chunk_size == 256
        assert m.lowers_hbm_hit_to_chunk
        assert m.lookup_ready(object())


def test_answered_is_read_only_and_marks_lookup_ready():
    gate = Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            gate.wait(WAIT_S)
            return 512

    from atom.kv_transfer.offload.chunked_scheduler import (
        ChunkedOffloadSchedulerBase,
    )

    lookup = AsyncStoreLookup(Backend())
    sched = ChunkedOffloadSchedulerBase.__new__(ChunkedOffloadSchedulerBase)
    sched._lookup_client = lookup
    sched._lookup_results = {}
    seq = SimpleNamespace(id=7)
    try:
        assert lookup.submit(seq, "7")
        assert lookup.is_pending("7") and not lookup.answered("7")
        assert not sched.lookup_ready(seq)  # in flight
        gate.set()
        wait_until(lambda: lookup.answered("7"), "the lookup answered")
        # Answered but not taken: early-loadable.
        assert not lookup.is_pending("7") and lookup.answered("7")
        assert sched.lookup_ready(seq)
        assert lookup.answered("7")  # reading it consumed nothing
        lookup.clear_lookup_status("7")
        assert not sched.lookup_ready(seq)
    finally:
        lookup.close()


def test_a_detached_lookup_is_reconciled_and_dropped_each_step():
    """The Store detaches lookups too; its detached requests must not pile up."""
    from atom.kv_transfer.offload.chunked_scheduler import ChunkedOffloadSchedulerBase

    sched = ChunkedOffloadSchedulerBase.__new__(ChunkedOffloadSchedulerBase)
    seq = SimpleNamespace(id=1)
    lowered = []
    sched._lookup_client = SimpleNamespace(
        pump=lambda: None,
        pop_discarded_hits=lambda: {"1": 512},
        pending_ids=lambda: set(),
    )
    sched._detached_lookups["1"] = seq
    sched._chunk_floor = lambda tokens: tokens // 256 * 256
    sched._lower_save_floor = lambda sid, s, tokens: lowered.append(tokens) or True
    sched._perf_bump = lambda name: None
    sched._reconcile_lookups_each_step()
    assert lowered == [512]
    assert sched._detached_lookups == {}  # answered: forgotten, nothing piles up


def test_renew_does_not_queue_behind_lookups_and_is_bounded(monkeypatch):
    import threading

    from atom.kv_transfer.offload.mooncake_store import async_lookup
    from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup

    entered, release = threading.Event(), threading.Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            entered.set()
            release.wait(30)
            return 1

        def renew(self, seq, start, end):
            return 7

    monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", 0.2)
    lookup = AsyncStoreLookup(Backend())
    try:
        for i in range(3):  # one query is being served, two are queued behind it
            lookup.submit(SimpleNamespace(id=i), str(i))
        assert entered.wait(WAIT_S)  # the worker holds the client in a query
        assert lookup.renew(SimpleNamespace(id=9), 0, 256) == 0  # bounded wait
        # Bounded by its timeout, not by the query it waited behind: that one
        # runs until the release below.
        assert lookup.is_pending("0")
        release.set()
        # The timed-out renewal still runs once the client is free, and blocks
        # renewals until it returns; then the queries drain.
        wait_until(lambda: not lookup._renewing, "the late renewal returned")
        wait_until(lambda: not lookup.is_pending("2"), "the queries drained")
        monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", WAIT_S)
        assert lookup.renew(SimpleNamespace(id=9), 0, 256) == 7  # nothing in its way
    finally:
        release.set()
        lookup.close()


class _QueueBehindARenewal(LookupClient):
    """Its first query stays in flight until a renewal waits for the client;
    a renewal records which queries were answered before it."""

    def __init__(self):
        self.lookup_client = None  # the `AsyncStoreLookup` it serves
        self.in_flight = Event()
        self.answered = []
        self.answered_before_renewal = None
        # Read by the test: an assert here, on the backend's worker thread,
        # would only fail the lookup's future.
        self.renewal_waited = None

    def lookup(self, seq, lookup_id=None):
        if not self.in_flight.is_set():
            self.in_flight.set()
            slot = self.lookup_client.backend_slot
            wait_until(lambda: slot._renewals > 0, "a renewal waiting for the client")
            self.renewal_waited = True
        self.answered.append(lookup_id)
        return 1

    def _renewed(self, value):
        self.answered_before_renewal = list(self.answered)
        return value

    def renew(self, seq, start, end):
        return self._renewed(7)

    def renew_keys(self, keys):
        return self._renewed(len(keys))


def _queued_lookups(monkeypatch):
    """40 arrival lookups queued behind one in flight; renewals wait for as
    long as a test waits for anything."""
    from atom.kv_transfer.offload.mooncake_store import async_lookup

    monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", WAIT_S)
    backend = _QueueBehindARenewal()
    lookup = backend.lookup_client = AsyncStoreLookup(backend)
    for i in range(40):
        assert lookup.submit(SimpleNamespace(id=i), str(i))
    assert backend.in_flight.wait(WAIT_S)
    return lookup, backend


def test_renewal_is_served_ahead_of_queued_lookups(monkeypatch):
    lookup, backend = _queued_lookups(monkeypatch)
    try:
        assert lookup.renew(SimpleNamespace(id=99), 0, 256) == 7
        # It waited for the call in flight, not for the queue behind it.
        assert backend.renewal_waited
        assert backend.answered_before_renewal == ["0"]
    finally:
        lookup.close()


def test_async_renewal_is_served_ahead_of_queued_lookups(monkeypatch):
    lookup, backend = _queued_lookups(monkeypatch)
    states = []

    def settled():
        states.append(lookup.renew_async("99", (0, 256), lambda: ("k",)))
        return states[-1] != "pending"

    try:
        wait_until(settled, "the async renewal settled")
        assert states[-1] == "ready"
        # It waited for the call in flight, not for the queue behind it.
        assert backend.renewal_waited
        assert backend.answered_before_renewal == ["0"]
    finally:
        lookup.close()


def test_close_does_not_wait_for_a_hung_query():
    import threading

    from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup

    entered, release, returned = threading.Event(), threading.Event(), threading.Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            entered.set()
            release.wait(30)
            returned.set()

    lookup = AsyncStoreLookup(Backend())
    lookup.submit(SimpleNamespace(id=1), "1")
    assert entered.wait(WAIT_S)
    try:
        lookup.close()
        # close() came back while the query was still hung in the backend.
        assert not returned.is_set()
    finally:
        release.set()


def test_batch_renewal_skips_a_stalled_backend_without_per_request_wait(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store import async_lookup

    entered, release = Event(), Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            entered.set()
            release.wait(WAIT_S)
            return 1

        def renew(self, seq, start, end):
            return 7

    monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", 0.05)
    lookup = AsyncStoreLookup(Backend())
    renewals = _counting_submits(monkeypatch, lookup.renew_executor)
    try:
        lookup.submit(SimpleNamespace(id=1), "1")
        assert entered.wait(WAIT_S)
        for i in range(32):
            assert lookup.renew(SimpleNamespace(id=i), 0, 256) == 0
        # Only the first waited out its timeout; the rest skipped renewal.
        assert len(renewals) == 1
    finally:
        release.set()
        lookup.close()


def test_batch_renewal_skips_an_earlier_stalled_renewal(monkeypatch):
    from atom.kv_transfer.offload.mooncake_store import async_lookup

    release = Event()

    class Backend(LookupClient):
        def renew(self, seq, start, end):
            release.wait(WAIT_S)
            return 7

    monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", 0.05)
    lookup = AsyncStoreLookup(Backend())
    renewals = _counting_submits(monkeypatch, lookup.renew_executor)
    try:
        assert lookup.renew(SimpleNamespace(id=1), 0, 256) == 0
        for i in range(32):
            assert lookup.renew(SimpleNamespace(id=i), 0, 256) == 0
        # The stalled renewal is the only one sent; the rest skipped renewal.
        assert len(renewals) == 1
    finally:
        release.set()
        lookup.close()


def test_a_hung_store_call_does_not_keep_the_process_alive():
    """The workers are daemon threads: a process that closed its lookup while an
    RPC hangs still exits."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import threading
        from types import SimpleNamespace
        from atom.kv_transfer.offload.lookup_client import LookupClient
        from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup

        entered = threading.Event()

        class Backend(LookupClient):
            def lookup(self, seq, lookup_id=None):
                entered.set()
                threading.Event().wait()  # never returns
            def renew(self, seq, start, end):
                threading.Event().wait()

        lookup = AsyncStoreLookup(Backend())
        lookup.submit(SimpleNamespace(id=1), "1")
        assert entered.wait({WAIT_S})  # the worker hangs in the query
        lookup.close()
        print("closed", flush=True)
        """)
    # A process the hung worker kept alive would run into this timeout.
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=2 * WAIT_S,
        check=False,
    )
    assert "closed" in done.stdout, done.stderr


@pytest.mark.parametrize("pools", [1, 2])
def test_a_hung_store_master_does_not_keep_the_process_alive(pools):
    """The real lookup client, asking one shared pool or two per-NIC pools at
    once, with a master RPC that never returns: after close() the process
    exits. Two pools are asked on per-pool workers, which must be daemons."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import threading
        from atom.kv_transfer.offload.mooncake_store import scheduler as S
        from atom.kv_transfer.offload.lookup_client import LookupClient
        from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup
        from atom.kv_transfer.offload.mooncake_store.config import (
            parse_mooncake_store_config,
        )
        from atom.model_engine.sequence import Sequence

        entered = threading.Event()

        class HungClient:
            def __init__(self, **kwargs):
                pass

            def exists(self, keys):
                entered.set()
                threading.Event().wait()  # the master never answers

        S.store_client.MooncakeStoreClient = HungClient
        if {pools} == 1:
            extra = {{"mooncake_store.master": "127.0.0.1:1",
                      "mooncake_store.metadata": "http://127.0.0.1:2/metadata"}}
        else:
            extra = {{"mooncake_store.pools": {{
                f"nic{{i}}": {{"master": f"127.0.0.{{i + 1}}:1",
                              "metadata": f"http://127.0.0.{{i + 1}}:2/metadata"}}
                for i in range({pools})}}}}
        cfg = parse_mooncake_store_config({{"kv_connector_extra_config": extra}})
        lookup = AsyncStoreLookup(
            S._StoreLookup(cfg, namespace="t", world=1, chunk_tokens=cfg.chunk_tokens)
        )
        assert lookup.submit(Sequence(list(range(4 * cfg.chunk_tokens)), 16), "1")
        assert entered.wait({WAIT_S})
        lookup.close()
        print("closed", flush=True)
        """)
    # A process a hung worker kept alive would run into this timeout.
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=2 * WAIT_S,
        check=False,
    )
    assert "closed" in done.stdout, done.stderr
    assert done.returncode == 0, done.stderr


def test_cancelled_lookups_do_not_pile_up_behind_a_stalled_rpc():
    import threading

    from atom.kv_transfer.offload.mooncake_store.async_lookup import AsyncStoreLookup

    gate = threading.Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            gate.wait(WAIT_S)
            return 0

    lk = AsyncStoreLookup(Backend(), capacity=4)
    try:
        accepted = 0
        for i in range(50):
            if lk.submit(object(), f"s{i}"):
                accepted += 1
            lk.clear_lookup_status(f"s{i}")
        # One is being served; at most `capacity` more wait in the queue.
        assert accepted <= 5 + 1
    finally:
        gate.set()
        lk.close()


def test_multi_connector_fans_the_forward_stream_out_to_children():
    from atom.kv_transfer.disaggregation.base import KVConnectorBase
    from atom.kv_transfer.disaggregation.multi.multi_connector import MultiConnector

    class DefaultStreamConnector(KVConnectorBase):
        def register_kv_caches(self, *args, **kwargs): ...
        def start_load_kv(self, metadata): ...
        def get_finished(self):
            return set(), set()

    got = []
    m = MultiConnector.__new__(MultiConnector)
    m._connectors = [
        SimpleNamespace(set_forward_stream=got.append),
        DefaultStreamConnector(),
    ]
    m.set_forward_stream("stream-B")
    assert got == ["stream-B"]


def test_hashing_a_prompt_on_the_lookup_worker_never_blocks_a_token_append():
    """The async lookup hashes the prompt on its worker while the scheduler
    thread appends the request's tokens: the append must never meet an array
    that exports its buffer (BufferError fails the engine step)."""
    from atom.kv_transfer.offload.mooncake_store import scheduler as store_sched
    from atom.kv_transfer.offload.mooncake_store.config import (
        parse_mooncake_store_config,
    )
    from atom.model_engine.sequence import Sequence

    class Client:
        def __init__(self, **kwargs):
            pass

        def exists(self, keys):
            return [0] * len(keys)

    original = store_sched.store_client.MooncakeStoreClient
    store_sched.store_client.MooncakeStoreClient = Client
    try:
        cfg = parse_mooncake_store_config(
            {
                "kv_connector_extra_config": {
                    "mooncake_store.master": "127.0.0.1:1",
                    "mooncake_store.metadata": "http://127.0.0.1:2/metadata",
                }
            }
        )
        lookup = AsyncStoreLookup(
            store_sched._StoreLookup(
                cfg, namespace="t", world=1, chunk_tokens=cfg.chunk_tokens
            )
        )
        appends = 0
        for trial in range(20):
            seq = Sequence(list(range(1_000_000)), 16)
            sid = f"s{trial}"
            assert lookup.submit(seq, sid)
            deadline = time.monotonic() + WAIT_S
            while time.monotonic() < deadline and not lookup.answered(sid):
                seq.append_token(7)  # raised BufferError while hashing in place
                appends += 1
            assert lookup.answered(sid)
            lookup.clear_lookup_status(sid)
        assert appends > 0
        lookup.close()
    finally:
        store_sched.store_client.MooncakeStoreClient = original


def test_pending_store_fallback_never_blocks_the_admission_thread():
    gate = Event()
    entered = Event()

    class Backend(LookupClient):
        def lookup(self, seq, lookup_id=None):
            entered.set()
            assert gate.wait(WAIT_S)
            return 8192

    client = AsyncStoreLookup(Backend(), capacity=4)
    seq = SimpleNamespace(id="pending")
    try:
        assert client.submit(seq, "pending")
        assert entered.wait(WAIT_S)
        for _ in range(4):
            assert client.lookup(seq, lookup_id="pending") is None
        # Each lookup came back while the Store query was still in flight.
        assert client.is_pending("pending")
        gate.set()
        wait_until(lambda: client.poll("pending"), "the pending lookup answered")
        assert client.lookup(seq, lookup_id="pending") == 8192
        assert not client.is_pending("pending")
    finally:
        gate.set()
        client.close()
