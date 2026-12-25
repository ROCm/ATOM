# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Mooncake Store offload on a --enable-dwdp P/D prefill instance: its
copies stage on side streams (by default for MiniMax-M3.1-Flash only, which the
model declares; any model opts in with ATOM_STORE_SIDE_STREAM_COPY=1); nowhere
else, aggregated DWDP included, and never for UMBP. CPU only."""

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
from atom.kv_transfer.offload.mooncake_store.worker import (
    MooncakeStoreOffloadConnector,
)
from atom.kv_transfer.offload.umbp_store.worker import UMBPStoreOffloadConnector
from atom.model_engine.capabilities import side_copies_validated

_IGNORED = "ATOM_STORE_SIDE_STREAM_COPY=1 ignored"
_UNVALIDATED = "side streams were not run on"
_SPARSE = {"use_sparse_attention": True, "sparse_attention_freq": [1, 1]}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("ATOM_STORE_SIDE_STREAM_COPY", raising=False)


def _store_extra():
    return {
        "mooncake_store.master": "10.0.0.1:26051",
        "mooncake_store.metadata": "http://10.0.0.1:26080/metadata",
        "mooncake_store.local_hostname": "10.0.0.2",
        "mooncake_store.protocol": "tcp",
        "mooncake_store.chunk_tokens": CHUNK,
    }


# Deployment -> (enable_dwdp, pd_kv_role) as `Config` resolves them.
_DEPLOYMENTS = {
    "dwdp_prefill": (True, "kv_producer"),
    "dwdp_aggregated": (True, None),
    "no_dwdp": (False, None),
}


def _store_config(*, dwdp: bool, role: str | None = "kv_producer"):
    return engine_config(
        "mooncake_store",
        _store_extra(),
        enable_dwdp=dwdp,
        pd_kv_role=role,
    )


def _umbp_config(*, dwdp: bool):
    extra = {
        "address": "unix:///tmp/umbp-test/server.sock",
        "share_ratio": 0,
        "chunk_tokens": CHUNK,
    }
    return engine_config("umbp_pool", extra, enable_dwdp=dwdp, pd_kv_role="kv_producer")


@pytest.fixture
def validated(monkeypatch):
    """Whether the model under test is one side streams were run on."""
    state = SimpleNamespace(model=True, seen=[])

    def answer(config):
        state.seen.append(config)
        return state.model

    monkeypatch.setattr(store_worker_mod, "side_copies_validated", answer)
    return state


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
    "deployment,model,env,side",
    [
        ("dwdp_prefill", True, None, True),  # the default on M3.1-Flash
        ("dwdp_prefill", True, "1", True),
        ("dwdp_prefill", True, "0", False),  # an explicit 0 wins
        ("dwdp_prefill", False, None, False),  # another model: not by default
        ("dwdp_prefill", False, "1", True),  # ... but it may opt in
        ("dwdp_aggregated", True, None, False),  # aggregated DWDP: not validated
        ("dwdp_aggregated", True, "1", False),  # refused there
        ("no_dwdp", True, None, False),  # main's default
        ("no_dwdp", True, "1", False),  # refused outside DWDP
    ],
)
def test_in_place_copies_stage_on_side_streams_only_on_a_dwdp_prefill(
    monkeypatch, caplog, side_streams, validated, deployment, model, env, side
):
    if env is not None:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", env)
    validated.model = model
    dwdp, role = _DEPLOYMENTS[deployment]
    config = _store_config(dwdp=dwdp, role=role)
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
        # An opt-in on a model side streams were not run on warns.
        assert (_UNVALIDATED in caplog.text) is (side and not model)
        # The model is asked about the engine's own HF config, and only where
        # the deployment allows side streams.
        assert validated.seen == ([] if refused else [config])
        # A side-stream instance takes the step's producer fence; others none.
        assert worker._fences_kv_loads is side
        assert MooncakeStoreOffloadConnector.STAGES_ON_FORWARD_STREAM is True
    finally:
        worker.close()


@pytest.mark.parametrize("env", [None, "1"])
def test_umbp_never_stages_on_side_streams(monkeypatch, caplog, validated, env):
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
    finally:
        worker.close()


def _m3(hidden_size=6144, freq=(1, 1)):
    """A MiniMax-M3 config: M3.1-Flash's width by default (M3.1 Pro: 7168)."""
    return SimpleNamespace(
        model_type="minimax_m3",
        architectures=["MiniMaxM3SparseForCausalLM"],
        hidden_size=hidden_size,
        num_hidden_layers=len(freq),
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": list(freq),
        },
    )


_FLASH = _m3()
_PRO = _m3(hidden_size=7168)  # every layer indexed sparse too
_M3 = _m3(freq=(1, 0))  # M3's original checkpoints keep dense layers


@pytest.mark.parametrize(
    "hf_config,validated_model",
    [
        (_FLASH, True),
        # Named only in a nested text config, as the checkpoints are.
        (
            SimpleNamespace(
                model_type="minimax_m3_vl",
                architectures=["MiniMaxM3SparseForConditionalGeneration"],
                text_config=_FLASH,
            ),
            True,
        ),
        (_PRO, False),
        (_M3, False),
        # No architecture named, or None: nothing is declared for it.
        (SimpleNamespace(**{**vars(_FLASH), "architectures": None}), False),
        (
            SimpleNamespace(
                **{k: v for k, v in vars(_FLASH).items() if k != "architectures"}
            ),
            False,
        ),
        # An architecture that declares no check, Flash's shape or not.
        (
            SimpleNamespace(
                model_type="glm_moe_dsa",
                architectures=["GlmMoeDsaForCausalLM"],
                hidden_size=6144,
                num_hidden_layers=2,
                sparse_attention_config=_SPARSE,
            ),
            False,
        ),
    ],
)
def test_side_copies_are_validated_on_minimax_m31_flash_only(
    hf_config, validated_model
):
    """The model declares it (`registry.dwdp_side_copy_checks`)."""
    config = SimpleNamespace(hf_config=hf_config)
    assert side_copies_validated(config) is validated_model


@pytest.mark.parametrize(
    "hf_config,env,side",
    [
        (_FLASH, None, True),
        (_PRO, None, False),
        (_PRO, "1", True),  # with the warning
        (_M3, None, False),
    ],
)
def test_a_dwdp_prefill_store_worker_defaults_to_side_streams_on_flash_only(
    monkeypatch, caplog, hf_config, env, side
):
    """Through the real model check."""
    if env is not None:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", env)
    config = _store_config(dwdp=True)
    config.hf_config = hf_config
    worker = _build(MooncakeStoreOffloadConnector, config, caplog)
    try:
        assert worker.STAGES_ON_FORWARD_STREAM is (not side)
        assert (_UNVALIDATED in caplog.text) is (env == "1")
    finally:
        worker.close()


@pytest.mark.parametrize(
    "env,line",
    [
        (None, "copies stage on side streams"),
        ("0", "copies stay on the forward's stream (ATOM_STORE_SIDE_STREAM_COPY=0)"),
    ],
)
def test_a_dwdp_prefill_store_worker_logs_its_stream_choice(
    monkeypatch, caplog, validated, env, line
):
    """One INFO line either way, an explicit 0 included."""
    if env is not None:
        monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", env)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker = MooncakeStoreOffloadConnector(_store_config(dwdp=True))
    try:
        assert line in caplog.text
    finally:
        worker.close()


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
