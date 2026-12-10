# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# ruff: noqa: F811  # the tests take the imported fixtures by name

"""ATOM_UMBP_KV_VERIFY on CPU: a UMBP worker keeps the digest of each chunk
it packs for a put and checks each chunk it loads, once the reaper has seen
its unpack done, against what the server returned and against the
destination blocks packed back. The worker, the fake device and the fake
server are `test_kv_store_load_pipeline`'s.
"""

from __future__ import annotations

import logging

from kv_store_test_support import load_req as _load_req
from kv_store_test_support import save_req as _save_req
from test_kv_store_load_pipeline import (  # noqa: F401  # fixtures
    PAGE_BLOCK_BYTES,
    FakeFence,
    _finished,
    _load,
    _process,
    _stored,
    pipeline,
    server,
)
from test_umbp_store_offload import _key as _store_key

OUTCOMES = (
    "kv_verify_ok",
    "kv_verify_server_mismatch",
    "kv_verify_dest_mismatch",
    "kv_verify_unknown",
)


def _counts(worker) -> dict[str, int]:
    return {name: worker._load_counts[name] for name in OUTCOMES}


def _saved_and_loaded(p, req_id, tokens, *, before_load=None):
    """Save ``tokens`` of request ``req_id`` from blocks 0.., then load them
    into blocks 100.. and wait for the report."""
    worker = p.worker
    p.copies.gate.set()
    save = _save_req(req_id, tokens)
    worker._do_save_req(save, producer_event=FakeFence("producer"))
    if before_load is not None:
        before_load(save)
    load = _load_req(
        req_id, hbm=0, lmc=tokens, block_ids=list(range(100, 100 + tokens // 4))
    )
    worker._do_load_req(load)
    done, failed = _finished(worker)
    return load, done, failed


def test_a_loaded_chunk_matches_what_this_worker_packed(pipeline, monkeypatch):
    monkeypatch.setenv("ATOM_UMBP_KV_VERIFY", "1")
    p = pipeline(load_slots=8, load_workers=1)
    assert p.worker._kv_verify
    load, done, _ = _saved_and_loaded(p, 20, 32)
    assert done == {load.load_operation}
    assert len(p.worker._kv_verify_digests) == 4
    assert _counts(p.worker) == {
        "kv_verify_ok": 4,
        "kv_verify_server_mismatch": 0,
        "kv_verify_dest_mismatch": 0,
        "kv_verify_unknown": 0,
    }


def test_other_bytes_from_the_server_are_a_server_mismatch(
    pipeline, monkeypatch, caplog
):
    monkeypatch.setenv("ATOM_UMBP_KV_VERIFY", "1")
    p = pipeline(load_slots=8, load_workers=1)

    def tamper(save):
        key = _store_key(save.chunk_hashes, 1)
        p.server.at()[key] = bytes(reversed(p.server.at()[key]))

    with caplog.at_level(logging.ERROR, logger="atom"):
        _saved_and_loaded(p, 21, 32, before_load=tamper)
    counts = _counts(p.worker)
    assert counts["kv_verify_server_mismatch"] == 1 and counts["kv_verify_ok"] == 3
    assert "[UMBP-KV-VERIFY]" in caplog.text and "chunk=1 " in caplog.text


def test_an_unpack_into_other_bytes_is_a_destination_mismatch(
    pipeline, monkeypatch, caplog
):
    monkeypatch.setenv("ATOM_UMBP_KV_VERIFY", "1")
    p = pipeline(load_slots=8, load_workers=1)
    codec = p.worker._codec
    unpack = codec.chunk_major_device_buffer_to_gpu_prepared

    def unpack_then_overwrite(buf, owner, index, *, stream):
        unpack(buf, owner, index, stream=stream)
        # What a refilled or early-released slot would leave in a block.
        codec.kv[owner.groups[index][2][0]] = bytes(PAGE_BLOCK_BYTES)

    codec.chunk_major_device_buffer_to_gpu_prepared = unpack_then_overwrite
    with caplog.at_level(logging.ERROR, logger="atom"):
        _saved_and_loaded(p, 22, 32)
    counts = _counts(p.worker)
    assert counts["kv_verify_dest_mismatch"] == 1 and counts["kv_verify_ok"] == 3
    assert "kv_verify_dest_mismatch" in caplog.text and "chunk=2 " in caplog.text


def test_a_chunk_this_worker_never_packed_is_unknown(pipeline, monkeypatch):
    monkeypatch.setenv("ATOM_UMBP_KV_VERIFY", "1")
    p = pipeline(load_slots=8, load_workers=1)
    p.copies.gate.set()
    _stored(p.server, 23, 2)
    request = _load(23, 2)
    p.worker._do_load_req(request)
    done, _ = _finished(p.worker)
    assert done == {request.load_operation}
    assert _counts(p.worker)["kv_verify_unknown"] == 2


def test_off_by_default_nothing_is_digested_or_reported(pipeline, caplog):
    p = pipeline(load_slots=8, load_workers=1)
    assert not p.worker._kv_verify
    with caplog.at_level(logging.INFO, logger="atom"):
        load, done, _ = _saved_and_loaded(p, 24, 32)
    assert done == {load.load_operation}
    assert len(p.worker._kv_verify_digests) == 0
    assert all(value == 0 for value in _counts(p.worker).values())
    assert "kv_verify" not in caplog.text
