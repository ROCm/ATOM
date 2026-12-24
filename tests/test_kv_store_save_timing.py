# SPDX-License-Identifier: MIT
"""Serial save submission, entry, preparation and actual native-call clocks."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import test_mooncake_store_offload as offload

from atom.kv_transfer.offload.kv_store import profiling
from atom.kv_transfer.offload.mooncake_store import client as store_client

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker


class Clock:
    ns = 10_000_000

    def __call__(self):
        return self.ns

    def advance(self, ns):
        self.ns += ns


class HeldExecutor:
    def __init__(self):
        self.calls = []

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.calls.append((future, fn, args, kwargs))
        return future

    def run(self):
        future, fn, args, kwargs = self.calls.pop(0)
        future.set_running_or_notify_cancel()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)
            raise

    def shutdown(self, **kwargs):
        assert not self.calls


def records(caplog, marker):
    return [
        dict(item.split("=", 1) for item in record.getMessage().split()[1:])
        for record in caplog.records
        if record.getMessage().startswith(marker + " ")
    ]


@pytest.fixture
def armed(make_worker, monkeypatch):
    monkeypatch.setenv("ATOM_STORE_SAVE_BATCH_CHUNKS", "0")
    worker, gpu = make_worker(save_slots=8)
    worker._config.parallel_config = SimpleNamespace(data_parallel_rank=3)
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    clock = Clock()
    monkeypatch.setattr(profiling, "monotonic_ns", clock)
    return worker, gpu, clock


def test_submission_entry_and_stream_preparation_are_separate(
    armed, monkeypatch, caplog
):
    worker, _, clock = armed
    executor = HeldExecutor()
    old = worker._save_executor
    old.shutdown(wait=True)
    worker._save_executor = executor
    monkeypatch.setattr(
        worker, "_pin_in_place_stream", lambda: clock.advance(2_000_000)
    )
    native = worker._client._store.batch_put_from

    def call(*args):
        clock.advance(3_000_000)
        return native(*args)

    monkeypatch.setattr(worker._client._store, "batch_put_from", call)
    req = offload._save_req(101, 16, generation=7)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._submit_save(req, None)
        [submitted] = records(caplog, "[OFFLOAD-SAVE-TIMING]")
        assert submitted["phase"] == "submit"
        assert submitted["entry_mono_ns"] == "unrecorded"
        clock.advance(5_000_000)
        thread = threading.Thread(target=executor.run)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
    events = {row["phase"]: row for row in records(caplog, "[OFFLOAD-SAVE-TIMING]")}
    assert set(events) == {"submit", "entry", "service", "end"}
    entry, service = events["entry"], events["service"]
    assert int(entry["entry_mono_ns"]) - int(entry["submit_mono_ns"]) == 5_000_000
    assert (
        int(service["service_start_mono_ns"]) - int(entry["entry_mono_ns"]) == 2_000_000
    )
    assert entry["native_tid"] != submitted["native_tid"]
    [put] = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert put["native_tid"] == entry["native_tid"]
    assert int(put["mono_end_ns"]) - int(put["mono_start_ns"]) == 3_000_000
    assert put["save_id"] == entry["save_id"]
    assert put["save_generation"] == "7"
    assert put["dp_rank"] == "3" and put["pid"] == str(os.getpid())
    assert put["clock"] == "CLOCK_MONOTONIC" and put["result_status"] == "ok"
    assert events["end"]["status"] == "ok"


def test_multiple_segments_have_distinct_native_call_records(armed, cluster, caplog):
    worker, _, _ = armed
    req = offload._save_req(102, 48, generation=8)
    objects = cluster.objects.setdefault(offload.MASTER, {})
    for index in (1, 3, 4):
        objects[offload._key(req.chunk_hashes, index)] = b"held"
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(req)
    puts = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert len(puts) == 3
    assert len({row["put_id"] for row in puts}) == 3
    assert len({row["save_id"] for row in puts}) == 1
    assert {(int(row["run_start"]), int(row["run_stop"])) for row in puts} == {
        (5, 6),
        (2, 3),
        (0, 1),
    }
    assert all(
        row["key_count"] == "1" and row["attempted_bytes"] == str(offload.CHUNK_BYTES)
        for row in puts
    )
    [summary] = records(caplog, "[OFFLOAD-SAVE-PROF]")
    assert summary["save_id"] == puts[0]["save_id"]
    assert summary["save_generation"] == "8" and summary["segments"] == "3"
    assert all(
        row["submit_mono_ns"] == "unrecorded"
        for row in records(caplog, "[OFFLOAD-SAVE-TIMING]")
    )


@pytest.mark.parametrize("outcome", ["failed_codes", "raised", "short", "bad_code"])
def test_each_failed_native_call_keeps_its_actual_elapsed_time(
    armed, monkeypatch, caplog, outcome
):
    worker, _, clock = armed

    def call(keys, *_):
        clock.advance(9_000_000)
        if outcome == "raised":
            raise RuntimeError("native call failed")
        if outcome == "short":
            return []
        if outcome == "bad_code":
            return [object() for _ in keys]
        return [-200 for _ in keys]

    monkeypatch.setattr(worker._client._store, "batch_put_from", call)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req(103, 16))
    [put] = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert int(put["mono_end_ns"]) - int(put["mono_start_ns"]) == 9_000_000
    assert put["native_status"] == ("raised" if outcome == "raised" else "returned")
    assert put["result_status"] == (
        "invalid_result" if outcome in ("short", "bad_code") else outcome
    )
    if outcome == "failed_codes":
        assert put["failed_keys"] == "2" and put["first_bad_code"] == "-200"
        assert worker._pool.quarantined("save") == 0
    else:
        assert put["error_type"] != "none"
        assert worker._pool.quarantined("save") == 2
    [end] = [
        row for row in records(caplog, "[OFFLOAD-SAVE-TIMING]") if row["phase"] == "end"
    ]
    assert end["status"] == (
        "put_failed" if outcome == "failed_codes" else "put_raised"
    )


def test_preflight_refusal_has_no_native_record(armed, monkeypatch, caplog):
    worker, _, _ = armed

    def refuse(_):
        raise ValueError("group config refused")

    monkeypatch.setattr(store_client, "_new_replicate_config", refuse)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req(104, 16))
    assert records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]") == []
    assert records(caplog, "[OFFLOAD-SAVE-TIMING]")[-1]["status"] == "put_refused"
    assert worker._pool.quarantined("save") == 0


def test_two_submissions_of_same_object_have_distinct_contexts(armed, caplog):
    worker, _, clock = armed
    worker._save_executor.shutdown(wait=True)
    executor = worker._save_executor = HeldExecutor()
    req = offload._save_req(105, 16)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._submit_save(req, None)
        clock.advance(4_000_000)
        worker._submit_save(req, None)
        clock.advance(5_000_000)
        executor.run()
        executor.run()
    events = records(caplog, "[OFFLOAD-SAVE-TIMING]")
    entries = [row for row in events if row["phase"] == "entry"]
    assert len(entries) == 2 and len({row["save_id"] for row in entries}) == 2
    assert [int(row["submit_mono_ns"]) for row in entries] == [10_000_000, 14_000_000]
    assert [
        int(row["entry_mono_ns"]) - int(row["submit_mono_ns"]) for row in entries
    ] == [9_000_000, 5_000_000]


def test_entry_failure_records_end_and_leaves_service_unrecorded(
    armed, monkeypatch, caplog
):
    worker, _, _ = armed

    def fail():
        raise RuntimeError("stream preparation failed")

    monkeypatch.setattr(worker, "_pin_in_place_stream", fail)
    with (
        caplog.at_level(logging.INFO, logger="atom"),
        pytest.raises(RuntimeError, match="stream preparation"),
    ):
        worker._do_save_req(offload._save_req(106, 16))
    events = records(caplog, "[OFFLOAD-SAVE-TIMING]")
    assert [row["phase"] for row in events] == ["entry", "end"]
    assert events[-1]["status"] == "raised"
    assert all(row["service_start_mono_ns"] == "unrecorded" for row in events)
    assert not records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")


def test_profile_disabled_preserves_call_kwargs_and_adds_no_clock_or_record(
    make_worker, monkeypatch, caplog
):
    worker, _ = make_worker()
    monkeypatch.setattr(worker, "_profile_enabled", lambda: False)

    def unexpected_clock():
        raise AssertionError("disabled profile read its clock")

    monkeypatch.setattr(profiling, "monotonic_ns", unexpected_clock)
    original = worker._client.put
    calls = []

    def put(*args, **kwargs):
        calls.append(set(kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(worker._client, "put", put)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._submit_save(offload._save_req(107, 16), None)
        worker._save_executor.shutdown(wait=True)
    assert calls == [{"group_ids"}]
    assert not records(caplog, "[OFFLOAD-SAVE-TIMING]")
    assert not records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")


def test_pipeline_summary_marks_new_identity_unrecorded(
    make_worker, monkeypatch, caplog
):
    monkeypatch.setenv("ATOM_STORE_SAVE_BATCH_CHUNKS", "2")
    worker, _ = make_worker()
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req(108, 16, generation=9))
    [summary] = records(caplog, "[OFFLOAD-SAVE-PROF]")
    assert summary["save_id"] == "unrecorded" and summary["save_generation"] == "9"
    assert not records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert not records(caplog, "[OFFLOAD-SAVE-TIMING]")


def test_profile_logging_failure_does_not_change_native_result(armed, monkeypatch):
    worker, _, _ = armed
    profile = profiling.SaveProfile(worker, offload._save_req(109, 16))
    call = profile.native_put(range(1), 1, 0)

    def bad_logger(*_args, **_kwargs):
        raise OSError("log destination failed")

    monkeypatch.setattr(profiling.logger, "info", bad_logger)
    monkeypatch.setattr(worker._client._store, "batch_put_from", lambda *_: [0])
    assert worker._client.put(["empty-profile-test"], [0], [0], _profile=call) == [0]
    call.publish()


@pytest.mark.parametrize("code,quarantined", [(0, 0), (-200, 0), (-800, 2)])
def test_native_log_delay_is_outside_store_call_clock(
    armed, monkeypatch, caplog, code, quarantined
):
    worker, _, clock = armed

    class CallClock:
        def __init__(self):
            self.start = clock.ns

        def seconds(self):
            return (clock.ns - self.start) / 1e9

    monkeypatch.setattr(store_client, "CallClock", CallClock)
    emit = profiling._emit

    def delayed_log(marker, fields):
        if marker == "[OFFLOAD-NATIVE-PUT-PROF]":
            clock.advance(70_000_000_000)
        emit(marker, fields)

    monkeypatch.setattr(profiling, "_emit", delayed_log)
    monkeypatch.setattr(
        worker._client._store, "batch_put_from", lambda keys, *_: [code] * len(keys)
    )
    call_seconds = []
    buffer_settled = store_client.buffer_settled

    def observe_settlement(rc, seconds):
        call_seconds.append(seconds)
        return buffer_settled(rc, seconds)

    monkeypatch.setattr(store_client, "buffer_settled", observe_settlement)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req(110, 16))
    [put] = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert put["mono_start_ns"] == put["mono_end_ns"]
    # Logging remains outside the diagnostic clock for the native call.
    # The result code determines settlement even when native returned fast.
    assert call_seconds == [0.0, 0.0]
    assert worker._pool.quarantined("save") == quarantined


def test_empty_save_records_no_native_call(armed, caplog):
    worker, _, _ = armed
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(offload._save_req(111, 0))
    assert not records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert records(caplog, "[OFFLOAD-SAVE-TIMING]")[-1]["status"] == "empty"


def test_close_waits_for_the_real_call_before_publishing_its_completion(
    armed, monkeypatch, caplog
):
    worker, _, _ = armed
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    native = worker._client._store.batch_put_from

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return native(*args)

    def close():
        worker.close()
        closed.set()

    monkeypatch.setattr(worker._client._store, "batch_put_from", blocked)
    closer = threading.Thread(target=close)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._submit_save(offload._save_req(112, 16), None)
        assert entered.wait(5)
        closer.start()
        try:
            assert not closed.wait(0.05)
            assert not records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
        finally:
            release.set()
            closer.join(5)
        assert closed.is_set()
    [put] = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert put["result_status"] == "ok"
    assert records(caplog, "[OFFLOAD-SAVE-TIMING]")[-1]["status"] == "ok"


def test_native_base_exception_still_records_end_and_preserves_exception(
    armed, monkeypatch, caplog
):
    worker, _, clock = armed
    request = offload._save_req(113, 8)
    profile = profiling.SaveProfile(worker, request)
    slots = worker._pool.acquire("save", 1)

    def interrupted(*_):
        clock.advance(11_000_000)
        raise KeyboardInterrupt("interrupted native call")

    monkeypatch.setattr(worker._client._store, "batch_put_from", interrupted)
    try:
        with (
            caplog.at_level(logging.INFO, logger="atom"),
            pytest.raises(KeyboardInterrupt, match="interrupted native"),
        ):
            worker._put_chunks(
                worker._client, request, range(1), ["test-key"], slots, _profile=profile
            )
    finally:
        worker._pool.release(slots)  # this CPU fake posts no transfer
    [put] = records(caplog, "[OFFLOAD-NATIVE-PUT-PROF]")
    assert put["native_status"] == put["result_status"] == "raised"
    assert put["error_type"] == "KeyboardInterrupt"
    assert int(put["mono_end_ns"]) - int(put["mono_start_ns"]) == 11_000_000
