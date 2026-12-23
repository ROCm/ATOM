# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Mooncake Store offload under --enable-dwdp: on a P/D prefill instance
its copies stage on side streams (ATOM_STORE_SIDE_STREAM_COPY), and under any
DWDP it takes the DWDP save / load widths and load region; nowhere else, and
never for UMBP. CPU only."""

from __future__ import annotations

import logging
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from kv_store_test_support import CHUNK, engine_config

from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.kv_store import worker as store_worker_mod
from atom.kv_transfer.offload.mooncake_store.config import (
    DWDP_LOAD_POOL_MIB,
    apply_dwdp_defaults,
    parse_mooncake_store_config,
    store_copy_widths,
)
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector

_ENVS = (
    "ATOM_STORE_SIDE_STREAM_COPY",
    "OFFLOAD_COPY_WORKERS",
    "OFFLOAD_LOAD_WORKERS",
    "ATOM_STORE_SAVE_BATCH_CHUNKS",
)
_IGNORED = "ATOM_STORE_SIDE_STREAM_COPY=1 ignored"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)


def _store_extra(**overrides):
    extra = {
        "mooncake_store.master": "10.0.0.1:26051",
        "mooncake_store.metadata": "http://10.0.0.1:26080/metadata",
        "mooncake_store.local_hostname": "10.0.0.2",
        "mooncake_store.protocol": "tcp",
        "mooncake_store.chunk_tokens": CHUNK,
    }
    extra.update({f"mooncake_store.{k}": v for k, v in overrides.items()})
    return extra


# Deployment -> (enable_dwdp, dwdp_prefill) as `Config._init_dwdp` sets them.
_DEPLOYMENTS = {
    "dwdp_prefill": (True, True),
    "dwdp_aggregated": (True, False),
    "no_dwdp": (False, False),
}


def _store_config(*, dwdp: bool, prefill: bool | None = None):
    return engine_config(
        "mooncake_store",
        _store_extra(),
        enable_dwdp=dwdp,
        dwdp_prefill=dwdp if prefill is None else prefill,
    )


def _umbp_config(*, dwdp: bool):
    extra = {
        "address": "unix:///tmp/umbp-test/server.sock",
        "share_ratio": 0,
        "chunk_tokens": CHUNK,
    }
    return engine_config("umbp_pool", extra, enable_dwdp=dwdp, dwdp_prefill=dwdp)


def _build(cls, config, caplog):
    with caplog.at_level(logging.WARNING, logger="atom"):
        return cls(config)


@pytest.fixture
def side_streams(monkeypatch):
    """`torch.cuda.Stream` without a GPU: a new object per call."""
    made = []

    def stream(device=None):
        made.append(SimpleNamespace(device=device))
        return made[-1]

    monkeypatch.setattr(store_worker_mod.torch.cuda, "Stream", stream)
    return made


def _in_place_stream_on(worker, forward):
    """The stream a copy thread's in-place pack / unpack runs on once the
    forward reported `forward` (`_copy_in_place`)."""
    worker.set_forward_stream(forward)
    worker._pin_in_place_stream()
    return worker._in_place_stream()


@pytest.mark.parametrize(
    "deployment,env,side",
    [
        ("dwdp_prefill", None, True),  # the DWDP P/D prefill default
        ("dwdp_prefill", "1", True),
        ("dwdp_prefill", "0", False),  # an explicit 0 wins
        ("dwdp_aggregated", None, False),  # aggregated DWDP is not validated
        ("dwdp_aggregated", "1", False),  # refused there too
        ("no_dwdp", None, False),  # main's default
        ("no_dwdp", "1", False),  # refused outside DWDP
    ],
)
def test_in_place_copies_stage_on_side_streams_only_on_a_dwdp_prefill(
    monkeypatch, caplog, side_streams, deployment, env, side
):
    if env is not None:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", env)
    dwdp, prefill = _DEPLOYMENTS[deployment]
    config = _store_config(dwdp=dwdp, prefill=prefill)
    worker = _build(MooncakeStoreOffloadConnector, config, caplog)
    try:
        worker._codec = SimpleNamespace(device=torch.device("cpu"))
        forward = object()
        stream = _in_place_stream_on(worker, forward)
        assert worker.STAGES_ON_FORWARD_STREAM is (not side)
        if side:
            # Each copy thread its own stream, the same one every window.
            assert stream is not forward and stream in side_streams
            assert worker._in_place_stream() is stream
            other = []
            thread = threading.Thread(
                target=lambda: other.append(_in_place_stream_on(worker, forward))
            )
            thread.start()
            thread.join()
            assert other[0] is not stream and other[0] in side_streams
            # The staged path gets no forward stream either.
            assert worker._forward_stream is None
        else:
            assert stream is forward and side_streams == []
            assert worker._forward_stream is forward
        # Bound per instance; the class and its other users keep their default.
        assert MooncakeStoreOffloadConnector.STAGES_ON_FORWARD_STREAM is True
        refused = deployment != "dwdp_prefill"
        assert (_IGNORED in caplog.text) is (env == "1" and refused)
    finally:
        worker.close()


@pytest.mark.parametrize("env", [None, "1"])
def test_umbp_never_stages_on_side_streams(monkeypatch, caplog, env):
    """UMBP does not opt in (side streams are not validated on it), DWDP or not."""
    if env is not None:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", env)
    worker = _build(UMBPStoreOffloadConnector, _umbp_config(dwdp=True), caplog)
    try:
        assert worker.STAGES_ON_FORWARD_STREAM is True
        forward = object()
        worker.set_forward_stream(forward)
        assert worker._forward_stream is forward
        assert (_IGNORED in caplog.text) is (env == "1")
        # Nor the Store's DWDP widths.
        assert (worker.save_workers, worker.load_workers) == (1, 1)
    finally:
        worker.close()


@pytest.mark.parametrize(
    "dwdp,env,widths",
    [
        (False, {}, (1, 1)),
        (False, {"OFFLOAD_COPY_WORKERS": "3"}, (3, 1)),
        (True, {}, (2, 4)),
        (True, {"OFFLOAD_COPY_WORKERS": "1"}, (1, 4)),
        (True, {"OFFLOAD_LOAD_WORKERS": "2"}, (2, 2)),
        # The batched save pipeline needs one save thread.
        (True, {"ATOM_STORE_SAVE_BATCH_CHUNKS": "8"}, (1, 4)),
    ],
)
def test_store_copy_widths(monkeypatch, dwdp, env, widths):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert store_copy_widths(SimpleNamespace(enable_dwdp=dwdp)) == widths


def test_a_dwdp_store_worker_runs_and_budgets_the_dwdp_widths():
    worker = MooncakeStoreOffloadConnector(_store_config(dwdp=True))
    try:
        assert (worker.save_workers, worker.load_workers) == (2, 4)
    finally:
        worker.close()
    # Its HBM reserve counts one staging buffer per thread, six not two.
    reserve = MooncakeStoreOffloadConnector.kv_budget_reserve_bytes
    grow = reserve(_store_config(dwdp=True)) - reserve(_store_config(dwdp=False))
    assert grow == 4 * store_worker_mod._staging_buffer_bound()


def _store_sub(extra):
    return {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": extra,
    }


def _load_pool_mib(kvc):
    return parse_mooncake_store_config(kvc).load_pool_mib


def test_dwdp_load_region_for_a_store_alone():
    given = _store_sub(_store_extra())
    config = SimpleNamespace(kv_transfer_config=given)
    apply_dwdp_defaults(config)
    assert _load_pool_mib(config.kv_transfer_config) == DWDP_LOAD_POOL_MIB
    # The caller's dict is not written.
    assert "mooncake_store.load_pool_mib" not in given["kv_connector_extra_config"]
    # Without DWDP the default stays.
    assert _load_pool_mib(given) == 1024


def test_dwdp_load_region_for_a_store_beside_a_pd_connector():
    pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    config = SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "multi",
            "connectors": [pd, _store_sub(_store_extra())],
        }
    )
    apply_dwdp_defaults(config)
    pd_after, store = config.kv_transfer_config["connectors"]
    assert pd_after == pd
    assert _load_pool_mib(store) == DWDP_LOAD_POOL_MIB


def test_dwdp_load_region_reads_settings_without_an_extra_config():
    """`connector_extras` reads the top level when there is no extra config."""
    config = SimpleNamespace(
        kv_transfer_config={
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            **_store_extra(),
        }
    )
    apply_dwdp_defaults(config)
    assert _load_pool_mib(config.kv_transfer_config) == DWDP_LOAD_POOL_MIB


def test_an_explicit_load_region_wins_under_dwdp():
    config = SimpleNamespace(
        kv_transfer_config=_store_sub(_store_extra(load_pool_mib=4096))
    )
    apply_dwdp_defaults(config)
    assert _load_pool_mib(config.kv_transfer_config) == 4096


def test_a_staged_unpack_waits_on_its_fence_before_any_kv_write():
    """The staged load orders its pack stream (block-ID upload, KV writes)
    after the load's fence, device-side, as the staged pack does."""
    trace = []
    fence = SimpleNamespace(
        synchronize=lambda: pytest.fail("the fence must not host-synchronize")
    )
    pack_stream = SimpleNamespace(wait_event=lambda e: trace.append(("wait", e)))
    state = SimpleNamespace(pack_stream=pack_stream, copy_stream=object())
    connector = BlockGPUConnector.__new__(BlockGPUConnector)
    connector._capture_transfer_stats = lambda: nullcontext({})
    connector._prepare_transfer = lambda *_args, **_kwargs: (state, [object()])
    connector._record_transfer_shape = lambda *_args: None

    def prepare_block_id_stage(*_args):
        trace.append(("block_ids", None))
        return SimpleNamespace(stream=pack_stream), None, False

    connector._prepare_block_id_stage = prepare_block_id_stage
    connector._run_staged_pipeline = lambda *_a, **_k: trace.append(("pipeline", None))
    connector.batched_to_gpu([object()], [0], [8], producer_event=fence)
    assert trace == [("wait", fence), ("block_ids", None), ("pipeline", None)]
