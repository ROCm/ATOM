# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Core pipeline-parallel unit tests (GPU-free).

import argparse
import os
import sys
import tempfile
import types
from collections import deque, namedtuple
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
import torch
import zmq
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from torch import nn

# pp_comm binds `aiter.dist.parallel_state` and `aiter.ops.communication` names
# at import, which need a GPU build: import it against stand-ins so the
# wrapper logic can be tested on CPU.
with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
    from atom.config import Config
    from atom.distributed import pp_comm
    from atom.distributed.pp_transport import PPStageTransport
    from atom.model_engine.arg_utils import EngineArgs
    from atom.model_engine.dynamic_chunking import ChunkSizePredictor
    from atom.model_engine.scheduler import (
        ChunkKind,
        ScheduledBatch,
        ScheduledBatchOutput,
        Scheduler,
    )
    from atom.model_engine.sequence import Sequence, SequenceStatus, SequenceType
    from atom.models.utils import (
        IntermediateTensors,
        PPMissingLayer,
        get_pp_indices,
        make_layers,
        pp_holds_embedding,
    )

# ---------------------------------------------------------------------------
# Layer partition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "disabled,expected_enabled,device_communicators",
    [(False, True, True), (True, False, False)],
)
def test_pp_init_applies_custom_all_reduce_policy_before_dist_init(
    monkeypatch, disabled, expected_enabled, device_communicators
):
    events = []
    monkeypatch.setattr(
        pp_comm,
        "set_custom_all_reduce",
        lambda enabled: events.append(("custom_ar", enabled)),
    )
    monkeypatch.setattr(
        pp_comm,
        "init_distributed_environment",
        lambda **kwargs: events.append(("dist", kwargs["local_rank"])),
    )
    monkeypatch.setattr(
        pp_comm,
        "ensure_model_parallel_initialized",
        lambda *_args, **kwargs: events.append(
            ("model_parallel", kwargs["device_communicators"])
        ),
    )

    pp_comm.init_pp_aware_dist_env(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=1,
        global_rank=0,
        world_size=2,
        distributed_init_method="tcp://127.0.0.1:12345",
        local_rank=3,
        disable_custom_all_reduce=disabled,
        device_communicators=device_communicators,
    )

    assert events == [
        ("custom_ar", expected_enabled),
        ("dist", 3),
        ("model_parallel", device_communicators),
    ]


class _RealLayer(nn.Module):
    def __init__(self, layer_num):
        super().__init__()
        self._layer_num = layer_num


def _partitions(num_layers, pp_size):
    return [get_pp_indices(num_layers, r, pp_size) for r in range(pp_size)]


@pytest.mark.parametrize(
    "num_layers,pp_size",
    [(60, 8), (78, 8), (61, 4), (80, 3), (32, 1), (93, 8), (61, 2), (7, 7)],
)
def test_partition_covers_all_layers_contiguously(num_layers, pp_size):
    parts = _partitions(num_layers, pp_size)
    assert parts[0][0] == 0
    assert parts[-1][1] == num_layers
    for i in range(pp_size):
        start, end = parts[i]
        assert end > start, f"empty partition at rank {i}: {parts[i]}"
        if i > 0:
            assert start == parts[i - 1][1], f"gap/overlap at rank {i}: {parts}"
    assert sum(end - start for start, end in parts) == num_layers


@pytest.mark.parametrize("num_layers,pp_size", [(61, 4), (78, 8), (80, 3), (93, 8)])
def test_remainder_never_lands_on_last_partition(num_layers, pp_size):
    """Last partition holds the norm/lm_head; it must keep the base size."""
    base = num_layers // pp_size
    parts = _partitions(num_layers, pp_size)
    assert parts[-1][1] - parts[-1][0] == base


def test_layer_partition_env_override(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "15,15,15,16")
    assert get_pp_indices(61, 0, 4) == (0, 15)
    assert get_pp_indices(61, 1, 4) == (15, 30)
    assert get_pp_indices(61, 3, 4) == (45, 61)


def test_layer_partition_env_override_bad_count(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "15,15,31")
    with pytest.raises(ValueError):
        get_pp_indices(61, 0, 4)


def test_layer_partition_env_override_bad_sum(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "15,15,15,15")
    with pytest.raises(ValueError):
        get_pp_indices(61, 0, 4)


@pytest.mark.parametrize("pp_rank,pp_size", [(0, 4), (1, 4), (2, 4), (3, 4)])
def test_make_layers_places_real_and_missing(monkeypatch, pp_rank, pp_size):
    num_layers = 61
    grp = MagicMock()
    grp.rank_in_group = pp_rank
    grp.world_size = pp_size
    fake_ps = MagicMock()
    fake_ps.get_pp_group.return_value = grp
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", fake_ps)

    built = []

    def layer_fn(prefix, layer_num):
        built.append(layer_num)
        return _RealLayer(layer_num)

    start, end, modules = make_layers(num_layers, layer_fn, prefix="layers")

    assert (start, end) == get_pp_indices(num_layers, pp_rank, pp_size)
    assert len(modules) == num_layers
    for idx in range(num_layers):
        if start <= idx < end:
            assert not isinstance(modules[idx], PPMissingLayer)
            assert modules[idx]._layer_num == idx
        else:
            assert isinstance(modules[idx], PPMissingLayer)
    assert built == list(range(start, end))


# ---------------------------------------------------------------------------
# Inter-stage comm (pp_comm): proxy pack/unpack, routing, send-allgather
# ---------------------------------------------------------------------------


ROW_BOUND = 8


@pytest.fixture(autouse=True)
def _resident_buffers(monkeypatch):
    """A row bound for the resident PP buffers, and none left from a test."""
    monkeypatch.setattr(pp_comm, "_row_bound", lambda: ROW_BOUND)
    monkeypatch.setattr(pp_comm, "_RESIDENT", {})


def _fake_pp_group(monkeypatch, rank_in_group=0, world_size=2):
    grp = MagicMock()
    grp.rank_in_group = rank_in_group
    grp.world_size = world_size
    grp.ranks = list(range(world_size))
    sent = {}

    def send_tensor_dict(tensors, dst, all_gather_group=None):
        sent["tensors"] = tensors
        sent["dst"] = dst
        sent["all_gather_group"] = all_gather_group

    grp.send_tensor_dict.side_effect = send_tensor_dict
    monkeypatch.setattr(pp_comm, "get_pp_group", lambda: grp)
    # Default single-rank TP → pp_send_allgather_group() returns None, so send/recv
    # behave like full-tensor transfers. Allgather tests stub a wider TP group.
    tp = MagicMock()
    tp.world_size = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    return grp, sent


def test_send_packs_only_proxy_keys_to_group_relative_next(monkeypatch):
    _, sent = _fake_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    it = IntermediateTensors(
        {
            "hidden_states": torch.ones(3, 4),
            "residual": torch.zeros(3, 4),
            "extra": torch.arange(5),  # must be dropped
        }
    )
    pp_comm.send_intermediate_tensors(it)
    assert set(sent["tensors"].keys()) == {"hidden_states", "residual"}
    assert sent["dst"] == 1
    assert torch.equal(sent["tensors"]["hidden_states"], torch.ones(3, 4))


@pytest.mark.parametrize(
    "pp_rank,pp_size,arch,method,holds,producer",
    [
        (0, 2, "KimiK3ForConditionalGeneration", None, True, False),
        (1, 2, "KimiK3ForConditionalGeneration", None, False, False),
        # A declared PP method's drafter shares the target's embedding.
        (1, 2, "KimiK3ForConditionalGeneration", "dspark", True, False),
        (1, 4, "KimiK3ForConditionalGeneration", "dspark", False, False),
        (3, 4, "KimiK3ForConditionalGeneration", "dspark", True, False),
        # Undeclared: the drafter keeps its own, so build none for it.
        (1, 2, "KimiK3ForConditionalGeneration", "eagle", False, False),
        (1, 2, "MiniMaxM3SparseForCausalLM", "dspark", False, False),
        (0, 1, "KimiK3ForConditionalGeneration", "dspark", True, False),
        # A P/D producer's draft only writes context K/V: no last-stage copy.
        (1, 2, "KimiK3ForConditionalGeneration", "dspark", False, True),
        (0, 2, "KimiK3ForConditionalGeneration", "dspark", True, True),
    ],
)
def test_pp_holds_embedding(
    monkeypatch, pp_rank, pp_size, arch, method, holds, producer
):
    grp = MagicMock(is_first_rank=pp_rank == 0, is_last_rank=pp_rank == pp_size - 1)
    fake_ps = MagicMock()
    fake_ps.get_pp_group.return_value = grp
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", fake_ps)
    spec = method and types.SimpleNamespace(
        method=method, use_dspark=lambda: method == "dspark"
    )
    config = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(architectures=[arch]),
        speculative_config=spec,
        kv_transfer_config={"kv_role": "kv_producer"} if producer else {},
    )
    assert pp_holds_embedding(config) is holds


def test_send_tolerates_missing_residual(monkeypatch):
    _, sent = _fake_pp_group(monkeypatch)
    pp_comm.send_intermediate_tensors(
        IntermediateTensors({"hidden_states": torch.ones(2, 2)})
    )
    assert set(sent["tensors"].keys()) == {"hidden_states"}


def _serve_recv(monkeypatch, grp, payload):
    """The previous stage sends ``payload``: its metadata through recv_object,
    then each tensor through torch.distributed.recv. Returns the recv log."""
    # aiter's record, which the stand-in module does not define
    monkeypatch.setattr(pp_comm, "TensorMetadata", _TensorMetadata)
    meta = pp_comm.TensorMetadata
    grp.recv_object.return_value = [
        (k, meta(v.device.type, v.dtype, v.size())) for k, v in payload.items()
    ]
    order, log = iter(list(payload.values())), []

    def recv(tensor, src, group):
        log.append((tensor, src, group))
        tensor.copy_(next(order))

    monkeypatch.setattr(pp_comm.torch.distributed, "recv", recv)
    return log


def test_recv_wraps_from_group_relative_prev(monkeypatch):
    grp, _ = _fake_pp_group(monkeypatch, rank_in_group=1, world_size=2)
    payload = {"hidden_states": torch.ones(2, 2), "residual": torch.zeros(2, 2)}
    log = _serve_recv(monkeypatch, grp, payload)

    out = pp_comm.recv_intermediate_tensors()

    grp.recv_object.assert_called_once_with(src=0)
    assert [(src, group) for _, src, group in log] == [(0, grp.cpu_group)] * 2
    assert isinstance(out, IntermediateTensors)
    assert torch.equal(out["hidden_states"], torch.ones(2, 2))
    assert torch.equal(out["residual"], torch.zeros(2, 2))


def test_recv_lands_in_resident_buffers_unless_fresh(monkeypatch):
    # Every step's payload lands in the same row-bound buffer per key, so the
    # allocator never sees the chunk's row count; a key the caller keeps past
    # the step gets a tensor of its own.
    grp, _ = _fake_pp_group(monkeypatch, rank_in_group=1, world_size=2)
    ptrs = []
    for rows in (5, 8, 3):
        payload = {
            "hidden_states": torch.full((rows, 4), float(rows)),
            pp_comm.PP_AUX_KEY: torch.ones(rows, 6),
        }
        _serve_recv(monkeypatch, grp, payload)
        out = pp_comm.recv_intermediate_tensors(fresh=(pp_comm.PP_AUX_KEY,))
        hidden = out["hidden_states"]
        assert hidden.shape == (rows, 4) and torch.equal(
            hidden, payload["hidden_states"]
        )
        assert hidden.untyped_storage().nbytes() == ROW_BOUND * 4 * 4
        assert out[pp_comm.PP_AUX_KEY].untyped_storage().nbytes() == rows * 6 * 4
        ptrs.append(hidden.untyped_storage().data_ptr())
    assert len(set(ptrs)) == 1


def test_recv_past_the_bound_grows_the_buffer(monkeypatch):
    grp, _ = _fake_pp_group(monkeypatch, rank_in_group=1, world_size=2)
    _serve_recv(monkeypatch, grp, {"hidden_states": torch.ones(ROW_BOUND + 2, 4)})
    out = pp_comm.recv_intermediate_tensors()
    assert out["hidden_states"].shape == (ROW_BOUND + 2, 4)


def test_roundtrip_preserves_proxy_tensors(monkeypatch):
    grp, sent = _fake_pp_group(monkeypatch)
    it = IntermediateTensors(
        {"hidden_states": torch.randn(4, 8), "residual": torch.randn(4, 8)}
    )
    pp_comm.send_intermediate_tensors(it)
    _serve_recv(monkeypatch, grp, sent["tensors"])

    got = pp_comm.recv_intermediate_tensors()
    for k in ("hidden_states", "residual"):
        assert torch.equal(got[k], it[k])


def test_allgather_group_none_when_disabled(monkeypatch):
    tp = MagicMock()
    tp.world_size = 4
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", False)
    assert pp_comm.pp_send_allgather_group() is None


def test_allgather_group_none_when_tp_size_one(monkeypatch):
    tp = MagicMock()
    tp.world_size = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", True)
    assert pp_comm.pp_send_allgather_group() is None


def test_allgather_group_selected_when_enabled(monkeypatch):
    tp = MagicMock()
    tp.world_size = 4
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", True)
    assert pp_comm.pp_send_allgather_group() is tp


def test_recv_threads_allgather_group(monkeypatch):
    grp, _ = _fake_pp_group(monkeypatch, rank_in_group=1, world_size=2)
    tp = MagicMock()
    tp.world_size = 4
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", True)
    grp.recv_tensor_dict.return_value = {
        "hidden_states": torch.ones(2, 2),
        "residual": torch.zeros(2, 2),
    }
    pp_comm.recv_intermediate_tensors()
    grp.recv_tensor_dict.assert_called_once_with(src=0, all_gather_group=tp)


def _real_split_tensor_dict(tensor_dict):
    metadata_list = []
    tensor_list = []
    for key, value in tensor_dict.items():
        metadata_list.append(
            {"key": key, "dtype": value.dtype, "shape": list(value.shape)}
        )
        tensor_list.append(value)
    return metadata_list, tensor_list


def _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2):
    grp = MagicMock()
    grp.rank_in_group = rank_in_group
    grp.world_size = world_size
    grp.ranks = list(range(world_size))
    grp.cpu_group = MagicMock()
    grp.device_group = MagicMock()
    monkeypatch.setattr(pp_comm, "get_pp_group", lambda: grp)
    monkeypatch.setattr(pp_comm, "_split_tensor_dict", _real_split_tensor_dict)
    return grp


def _capture_isend(monkeypatch):
    """Record the numel of every isend the send path posts."""
    sent = []

    def isend(buf, dst, group):
        sent.append(buf.numel())
        return MagicMock()

    monkeypatch.setattr(pp_comm.torch.distributed, "isend", isend)
    return sent


def test_async_send_slices_payload_when_allgather_on(monkeypatch):
    _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    tp = MagicMock()
    tp.world_size = 4
    tp.rank_in_group = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", True)
    sent = _capture_isend(monkeypatch)

    # [4, 8] → 32 elems, 32 % 4 == 0 → each rank sends an 8-elem slice.
    it = IntermediateTensors(
        {"hidden_states": torch.randn(4, 8), "residual": torch.randn(4, 8)}
    )
    pp_comm.async_send_intermediate_tensors(it)
    # First two isends are metadata (size + pickled object); the rest are slices.
    assert sent[2:] == [8, 8]


def test_async_send_full_tensor_when_allgather_off(monkeypatch):
    _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    tp = MagicMock()
    tp.world_size = 4
    tp.rank_in_group = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", False)
    sent = _capture_isend(monkeypatch)

    it = IntermediateTensors(
        {"hidden_states": torch.randn(4, 8), "residual": torch.randn(4, 8)}
    )
    pp_comm.async_send_intermediate_tensors(it)
    assert sent[2:] == [32, 32]


def test_async_send_full_tensor_when_not_divisible(monkeypatch):
    _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    tp = MagicMock()
    tp.world_size = 4
    tp.rank_in_group = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", True)
    sent = _capture_isend(monkeypatch)

    # 5*7 == 35, 35 % 4 != 0 → guard fails, full tensor sent.
    pp_comm.async_send_intermediate_tensors(
        IntermediateTensors({"hidden_states": torch.randn(5, 7)})
    )
    assert sent[2:] == [35]


def test_async_send_hands_owned_tensors_over_uncloned(monkeypatch):
    _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", False)
    sent = []
    monkeypatch.setattr(
        pp_comm.torch.distributed,
        "isend",
        lambda buf, dst, group: sent.append(buf) or MagicMock(),
    )
    hidden, aux = torch.randn(4, 8), torch.randn(4, 16)
    pp_comm.async_send_intermediate_tensors(
        IntermediateTensors({"hidden_states": hidden, pp_comm.PP_AUX_KEY: aux}),
        owned=(pp_comm.PP_AUX_KEY,),
    )
    assert sent[2] is not hidden and torch.equal(sent[2], hidden)
    assert sent[3] is aux


def test_async_send_copies_into_one_resident_buffer_per_key(monkeypatch):
    # The send in flight lives through the next step's forward; at the chunk's
    # row count it would pin a block of a new size every step.
    _fake_async_pp_group(monkeypatch, rank_in_group=0, world_size=2)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", False)
    sent = []
    monkeypatch.setattr(
        pp_comm.torch.distributed,
        "isend",
        lambda buf, dst, group: sent.append(buf) or MagicMock(),
    )
    ptrs = set()
    for rows in (6, 2, 8):
        sent.clear()
        hidden, aux = torch.randn(rows, 4), torch.randn(rows, 6)
        pp_comm.async_send_intermediate_tensors(
            IntermediateTensors({"hidden_states": hidden, pp_comm.PP_AUX_KEY: aux})
        )
        assert torch.equal(sent[2], hidden) and torch.equal(sent[3], aux)
        assert sent[2].untyped_storage().nbytes() == ROW_BOUND * 4 * 4
        assert sent[3].untyped_storage().nbytes() == ROW_BOUND * 6 * 4
        ptrs.add((sent[2].data_ptr(), sent[3].data_ptr()))
    assert len(ptrs) == 1


# ---------------------------------------------------------------------------
# Inter-stage transport (PPStageTransport ZMQ)
# ---------------------------------------------------------------------------


@dataclass
class _FakeBatch:
    """Stand-in for ScheduledBatch — any picklable object works."""

    req_ids: tuple
    positions: list


def _transport_addrs(tmpdir, pp_size):
    meta = [f"ipc://{os.path.join(tmpdir, f'meta{s}')}" for s in range(pp_size)]
    return meta, f"ipc://{os.path.join(tmpdir, 'token')}"


def test_head_last_metadata_and_completion_roundtrip():
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta_addrs, token_addr = _transport_addrs(tmp, 2)
        last = PPStageTransport(1, 2, meta_addrs, token_addr, ctx=ctx)
        head = PPStageTransport(0, 2, meta_addrs, token_addr, ctx=ctx)

        batch = _FakeBatch(req_ids=(1, 2, 3), positions=[0, 1, 2])
        head.send_metadata(batch)
        assert last.recv_metadata(timeout_ms=2000) == batch

        tokens = {"req1": (42,), "req2": (7,)}
        last.send_completion(batch.req_ids)
        assert head.recv_completion(timeout_ms=2000) == (batch.req_ids, None)
        last.send_completion(batch.req_ids, tokens)
        assert head.recv_completion(timeout_ms=2000) == (batch.req_ids, tokens)

        head.close()
        last.close()
    ctx.term()


def test_metadata_fans_out_to_all_downstream():
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta_addrs, token_addr = _transport_addrs(tmp, 3)
        s1 = PPStageTransport(1, 3, meta_addrs, token_addr, ctx=ctx)
        s2 = PPStageTransport(2, 3, meta_addrs, token_addr, ctx=ctx)
        head = PPStageTransport(0, 3, meta_addrs, token_addr, ctx=ctx)

        batch = _FakeBatch(req_ids=(9,), positions=[5])
        head.send_metadata(batch)
        assert s1.recv_metadata(timeout_ms=2000) == batch
        assert s2.recv_metadata(timeout_ms=2000) == batch

        head.close()
        s1.close()
        s2.close()
    ctx.term()


def test_recv_timeout_returns_none():
    ctx = zmq.Context()
    with tempfile.TemporaryDirectory() as tmp:
        meta_addrs, token_addr = _transport_addrs(tmp, 2)
        last = PPStageTransport(1, 2, meta_addrs, token_addr, ctx=ctx)
        head = PPStageTransport(0, 2, meta_addrs, token_addr, ctx=ctx)
        assert last.recv_metadata(timeout_ms=200) is None
        assert head.recv_completion(timeout_ms=200) is None
        head.close()
        last.close()
    ctx.term()


# ---------------------------------------------------------------------------
# EngineArgs pipeline_parallel_size plumbing
# ---------------------------------------------------------------------------


def test_default_pp_is_one():
    assert EngineArgs().pipeline_parallel_size == 1


def test_pp_passthrough_to_engine_kwargs():
    kwargs = EngineArgs(pipeline_parallel_size=4)._get_engine_kwargs()
    assert kwargs["pipeline_parallel_size"] == 4


def test_pp_default_in_engine_kwargs():
    assert EngineArgs()._get_engine_kwargs()["pipeline_parallel_size"] == 1


def test_cli_parses_pp_short_and_long():
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    assert parser.parse_args(["-pp", "4"]).pipeline_parallel_size == 4
    assert (
        parser.parse_args(["--pipeline-parallel-size", "2"]).pipeline_parallel_size == 2
    )
    assert parser.parse_args([]).pipeline_parallel_size == 1


def test_cli_parses_dynamic_chunking_options():
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--enable-dynamic-chunking",
            "--dynamic-chunking-smooth-factor",
            "0.65",
            "--dynamic-chunking-min-chunk-size",
            "8192",
        ]
    )
    assert args.enable_dynamic_chunking is True
    assert args.dynamic_chunking_smooth_factor == pytest.approx(0.65)
    assert args.dynamic_chunking_min_chunk_size == 8192


def test_cli_does_not_read_the_smooth_factor_env(monkeypatch):
    # A stale value in a shared launch script must not break argument parsing
    # for a server that never asked for dynamic chunking.
    monkeypatch.setenv("ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR", "not-a-float")
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    assert parser.parse_args([]).dynamic_chunking_smooth_factor is None


def _resolved_dynamic_chunking(**overrides):
    fields = {
        "enable_dynamic_chunking": True,
        "dynamic_chunking_smooth_factor": None,
        "dynamic_chunking_min_chunk_size": 4096,
        "pipeline_parallel_size": 4,
        "enable_chunked_prefill": True,
        "enable_rapidserve": False,
        "kv_transfer_config": {},
    }
    fields.update(overrides)
    config = types.SimpleNamespace(**fields)
    Config._resolve_dynamic_chunking(config)
    return config


def test_smooth_factor_env_is_read_only_when_dynamic_chunking_is_on(monkeypatch):
    monkeypatch.setenv("ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR", "7")
    off = _resolved_dynamic_chunking(enable_dynamic_chunking=False)
    assert off.dynamic_chunking_smooth_factor is None
    with pytest.raises(ValueError, match="got 7.0"):
        _resolved_dynamic_chunking()

    monkeypatch.setenv("ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR", "0.8f")
    with pytest.raises(ValueError, match="ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR"):
        _resolved_dynamic_chunking()

    monkeypatch.setenv("ATOM_DYNAMIC_CHUNKING_SMOOTH_FACTOR", "0.6")
    assert _resolved_dynamic_chunking().dynamic_chunking_smooth_factor == 0.6
    explicit = _resolved_dynamic_chunking(dynamic_chunking_smooth_factor=0.9)
    assert explicit.dynamic_chunking_smooth_factor == 0.9


@pytest.mark.parametrize(
    "overrides",
    [
        {"pipeline_parallel_size": 1},
        {"enable_chunked_prefill": False},
        {"enable_rapidserve": True},
        {"kv_transfer_config": {"kv_role": "kv_consumer"}},
    ],
)
def test_dynamic_chunking_turns_off_where_it_cannot_size_a_chunk(overrides):
    assert _resolved_dynamic_chunking(**overrides).enable_dynamic_chunking is False


def test_dynamic_chunking_stays_on_for_a_pd_prefill_instance():
    config = _resolved_dynamic_chunking(kv_transfer_config={"kv_role": "kv_producer"})
    assert config.enable_dynamic_chunking is True


def test_dynamic_chunking_passthrough_to_engine_kwargs():
    kwargs = EngineArgs(
        enable_dynamic_chunking=True,
        dynamic_chunking_smooth_factor=0.8,
        dynamic_chunking_min_chunk_size=8192,
    )._get_engine_kwargs()
    assert kwargs["enable_dynamic_chunking"] is True
    assert kwargs["dynamic_chunking_smooth_factor"] == pytest.approx(0.8)
    assert kwargs["dynamic_chunking_min_chunk_size"] == 8192


def test_from_cli_args_roundtrip():
    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = EngineArgs.from_cli_args(parser.parse_args(["-pp", "8", "-tp", "8"]))
    assert args.pipeline_parallel_size == 8
    assert args.tensor_parallel_size == 8


# ---------------------------------------------------------------------------
# Schedule-time chunk advancement + page alignment (real Scheduler)
# ---------------------------------------------------------------------------


def _pp_config(**overrides):
    defaults = {
        "pipeline_parallel_size": 4,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 100,
        "max_model_len": 131072,
        "kv_cache_block_size": 16,
        "num_kvcache_blocks": 4096,
    }
    defaults.update(overrides)
    return MockConfig(**defaults)


def _make_seq(prompt_len, block_size=16):
    return Sequence(token_ids=list(range(prompt_len)), block_size=block_size)


def _dynamic_sched(coefficients=(1.0, 0.0, 0.0), **overrides):
    """Scheduler with a calibrated latency model already installed.

    Serving installs one only once the workers have fitted the attention terms
    from real prefills, which is what these tests stand in for.
    """
    sched = Scheduler(
        _pp_config(
            enable_dynamic_chunking=True,
            dynamic_chunking_smooth_factor=1.0,
            dynamic_chunking_min_chunk_size=64,
            **overrides,
        )
    )
    assert sched.install_chunk_latency_model(
        ChunkSizePredictor.from_coefficients(coefficients)
    )
    return _with_census(sched)


def _with_census(sched, partial=0, waiting=0):
    """Record one step's prefill census, as `_schedule` does before sizing."""
    sched._partial_prefill_count = partial
    sched.waiting.extend(_make_seq(64) for _ in range(waiting))
    sched._record_prefill_supply()
    return sched


def _chunk(sched, num_new, budget, *, history_len=0, kind=ChunkKind.FIRST):
    return sched._prefill_chunk_for_budget(
        num_new, budget, 0, history_len=history_len, kind=kind
    )


def test_advance_on_schedule_enabled_for_pp_gt1():
    assert Scheduler(_pp_config(pipeline_parallel_size=2)).advance_on_schedule is True


def test_advance_on_schedule_disabled_for_pp1():
    assert Scheduler(_pp_config(pipeline_parallel_size=1)).advance_on_schedule is False


def test_is_final_chunk_single_shot():
    cfg = _pp_config(max_num_batched_tokens=1000)
    sched = Scheduler(cfg)
    sched.add(_make_seq(50, block_size=cfg.kv_cache_block_size))
    batch, _ = sched.schedule()
    assert batch.is_final_chunk == [True]


def test_no_advancement_when_pp1():
    cfg = _pp_config(pipeline_parallel_size=1, max_num_batched_tokens=100)
    sched = Scheduler(cfg)
    seq = _make_seq(200, block_size=cfg.kv_cache_block_size)
    sched.add(seq)
    sched.schedule()
    # Legacy path: num_cached_tokens is not advanced at schedule time.
    assert seq.num_cached_tokens == 0


def test_decode_inflight_block():
    """A decode seq with an in-flight token is skipped by the next schedule()."""
    cfg = _pp_config(max_num_batched_tokens=1024)
    sched = Scheduler(cfg)
    seq = _make_seq(32, block_size=cfg.kv_cache_block_size)
    sched.add(seq)

    batch1, _ = sched.schedule()
    assert batch1.is_final_chunk == [True]
    sched.mark_pp_inflight(batch1)

    # Simulate postprocess: append token, transition to decode.
    seq.token_ids.append(42)
    seq.num_tokens += 1
    seq.type = SequenceType.DECODE

    batch2, _ = sched.schedule()
    assert len(batch2.req_ids) == 0  # blocked: token not yet received

    sched.release_pp_inflight(batch1)
    batch3, _ = sched.schedule()
    assert seq.id in batch3.req_ids


def test_mixed_batch_keeps_a_middle_chunk_out_of_flight():
    """A mixed batch is `[prefill | decode]`. Its decode rows and final-chunk
    prefill rows yield a token; a middle-chunk prefill row does not, so it is
    neither blocked nor released by this batch -- only by its final chunk's."""
    from types import SimpleNamespace

    batch = SimpleNamespace(
        req_ids=[1, 2, 3, 4],
        total_seqs_num_prefill=2,
        total_seqs_num_decode=2,
        is_final_chunk=[False, True, False, False],
    )
    assert list(Scheduler._pp_inflight_req_ids(batch)) == [2, 3, 4]

    sched = Scheduler(_pp_config())
    sched._pp_inflight_token_block.add(1)  # held by its final-chunk batch
    sched.release_pp_inflight(batch)
    assert 1 in sched._pp_inflight_token_block


def test_mixed_middle_chunk_completing_first_keeps_its_seq_blocked():
    """valarLip's PP + mixed case, end to end. Batch M carries A's middle chunk
    beside a decode, batch F A's final chunk. If M completes first, A must stay
    blocked until F's token is back: it was advanced past its prompt when F was
    scheduled, so decoding it now would read a stale token and position."""
    cfg = _pp_config(enable_mixed_prefill_decode=True, max_num_batched_tokens=64)
    sched = Scheduler(cfg)
    block = cfg.kv_cache_block_size
    d = _make_seq(16, block_size=block)
    sched.add(d)
    sched.schedule()  # d's whole prompt
    d.token_ids.append(42)  # its token came back: d now decodes
    d.num_tokens += 1
    d.type = SequenceType.DECODE

    a = _make_seq(100, block_size=block)
    sched.add(a)
    m, _ = sched.schedule()
    assert m.is_mixed and m.req_ids == [a.id, d.id]
    assert m.is_final_chunk[0] is False
    sched.mark_pp_inflight(m)

    f = None
    for _ in range(4):
        batch, _ = sched.schedule()
        sched.mark_pp_inflight(batch)
        if a.id in batch.req_ids and batch.is_final_chunk[batch.req_ids.index(a.id)]:
            f = batch
            break
    assert f is not None

    sched.release_pp_inflight(m)  # M completes before F
    assert a.id in sched._pp_inflight_token_block
    batch, _ = sched.schedule()
    assert a.id not in batch.req_ids

    sched.release_pp_inflight(f)
    assert a.id not in sched._pp_inflight_token_block


def test_multiple_seqs_partial_and_final():
    cfg = _pp_config(max_num_batched_tokens=200)
    sched = Scheduler(cfg)
    sched.add(_make_seq(50, block_size=cfg.kv_cache_block_size))
    sched.add(_make_seq(300, block_size=cfg.kv_cache_block_size))
    batch, _ = sched.schedule()
    assert len(batch.is_final_chunk) == 2
    assert batch.is_final_chunk[0] is True  # 50 tokens fit the budget
    assert batch.is_final_chunk[1] is False  # 300 tokens partial


def test_middle_chunk_output_discarded():
    """postprocess with advance_on_schedule discards a middle-chunk token."""
    import numpy as np

    cfg = _pp_config(max_num_batched_tokens=100)
    sched = Scheduler(cfg)
    seq = _make_seq(200, block_size=cfg.kv_cache_block_size)
    sched.add(seq)

    batch1, seqs1 = sched.schedule()
    assert batch1.is_final_chunk == [False]

    n = 1
    fwd_out = ScheduledBatchOutput(
        req_ids=[seq.id],
        token_ids=[(42,)],
        num_rejected=np.zeros(n, dtype=np.int32),
        num_bonus=np.zeros(n, dtype=np.int32),
        draft_token_ids=None,
        is_deferred_out=False,
    )
    initial_num_tokens = seq.num_tokens
    sched.postprocess(list(seqs1.values()), fwd_out, batch=batch1)
    assert seq.num_tokens == initial_num_tokens


def test_mixed_batch_keeps_the_decode_token_under_pp():
    """A mixed batch's decode rows are not middle chunks.

    `is_final_chunk` is padded with False for the decode rows that trail the
    prefill rows; the advance-on-schedule loop read those as middle chunks and
    dropped every decode row's sampled token on every mixed step.
    """
    import numpy as np

    cfg = _pp_config(max_num_batched_tokens=100, enable_mixed_prefill_decode=True)
    sched = Scheduler(cfg)

    def output(batch):
        n = len(batch.req_ids)
        return ScheduledBatchOutput(
            req_ids=list(batch.req_ids),
            token_ids=[(42,)] * n,
            num_rejected=np.zeros(n, dtype=np.int32),
            num_bonus=np.zeros(n, dtype=np.int32),
            draft_token_ids=None,
            is_deferred_out=False,
        )

    decoding = _make_seq(32, block_size=cfg.kv_cache_block_size)
    sched.add(decoding)
    batch1, seqs1 = sched.schedule()
    sched.postprocess(list(seqs1.values()), output(batch1), batch=batch1)

    prefilling = _make_seq(300, block_size=cfg.kv_cache_block_size)
    sched.add(prefilling)
    batch2, seqs2 = sched.schedule()
    assert batch2.is_mixed
    assert batch2.req_ids == [prefilling.id, decoding.id]
    assert batch2.is_final_chunk == [False, False]  # middle chunk + decode pad

    decode_tokens = decoding.num_tokens
    prompt_tokens = prefilling.num_tokens
    sched.postprocess(list(seqs2.values()), output(batch2), batch=batch2)
    assert decoding.num_tokens == decode_tokens + 1
    assert prefilling.num_tokens == prompt_tokens  # the middle chunk's is dropped


@pytest.mark.parametrize(
    "num_new,budget,block_size,expected",
    [
        (200, 100, 16, 64),  # middle chunk aligns down to max(block,64)
        (50, 200, 16, 50),  # final chunk (fits) not aligned
        (200, 100, 4, 64),  # align granularity is max(block,64)
        (500, 300, 128, 256),  # block>64 uses block as alignment
        (500, 64, 128, 64),  # budget<align → no underflow, fall back to budget
        (200, 128, 16, 128),  # exact multiple unchanged
        (100, 100, 16, 100),  # budget == remaining → treated as final
        (200, 100, 1, 64),  # block_size=1 → align 64
    ],
)
def test_prefill_chunk_page_alignment(num_new, budget, block_size, expected):
    sched = Scheduler(_pp_config(kv_cache_block_size=block_size))
    assert _chunk(sched, num_new, budget) == expected


def test_dynamic_prefill_chunk_uses_prefix_length():
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    assert _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 384


def test_an_atomic_prefill_is_never_dynamically_limited():
    # A prefill that must go whole would be requeued by any limit below its
    # length, every tick, head-of-line blocking everything behind it.
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    assert _chunk(sched, 1000, 1024, history_len=1024, kind=ChunkKind.WHOLE) == 1000

    calibrating = _with_census(_calibrating_sched(max_num_batched_tokens=1024))
    for _ in range(2):
        assert _chunk(calibrating, 1000, 1024, kind=ChunkKind.WHOLE) == 1000
        calibrating._commit_calibration_arm()
    # Neither whole prefill took an arm, so the next request starts the sweep.
    assert _chunk(calibrating, 10000, 1024) == 256


def _calibrating_sched(**kwargs):
    """A scheduler before any model has been calibrated, so the sweep is running."""
    return Scheduler(
        _pp_config(
            enable_dynamic_chunking=True,
            dynamic_chunking_min_chunk_size=64,
            **kwargs,
        )
    )


def test_the_calibration_sweep_alternates_between_two_fixed_chunk_sizes():
    # Startup profiling cannot supply a model - dummy forwards bypass attention -
    # and traffic cannot condition one either, because a single chunk size leaves
    # the terms unidentifiable. So requests alternate between the budget and a
    # quarter of it until a fit lands, each carried across a whole prompt.
    sched = _with_census(_calibrating_sched(max_num_batched_tokens=1024))

    assert sched.dynamic_chunk_predictor is None
    assert _chunk(sched, 10000, 1024) == 256
    # A sizing query that is not admitted does not burn the other arm.
    assert _chunk(sched, 10000, 1024) == 256
    sched._commit_calibration_arm()
    # Later chunks of the admitted request keep the size its first chunk used.
    assert _chunk(sched, 10000, 1024, history_len=256, kind=ChunkKind.NEXT) == 256
    assert _chunk(sched, 10000, 1024) == 1024
    sched._commit_calibration_arm()
    assert _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 1024
    assert _chunk(sched, 10000, 1024) == 256


def test_a_drawn_arm_that_is_never_admitted_does_not_pin_the_sweep():
    # A request sized onto the small arm and then aborted, or never allocated,
    # must not stop the next one from drawing. Only an admission moves the sweep.
    sched = _with_census(_calibrating_sched(max_num_batched_tokens=1024))

    assert _chunk(sched, 10000, 1024) == 256  # drawn, then abandoned
    assert _chunk(sched, 10000, 1024) == 256  # the next request draws again
    sched._commit_calibration_arm()
    assert _chunk(sched, 10000, 1024) == 1024


def test_the_fill_probe_sizes_a_waiting_request_as_admission_will():
    # PrefillDelayer's probe has to see the arm the request is admitted on, or
    # it misjudges forwardable work by the sweep ratio on every other request.
    sched = _calibrating_sched(max_num_batched_tokens=1024)
    sched.add(_make_seq(10000))
    _with_census(sched)

    assert sched._local_prefill_pending_work(limits=sched._prefill_limits()) == (
        True,
        256,
        1,
        False,
    )
    assert not sched._dynamic_chunking_counts
    batch, _ = sched.schedule()
    assert batch.total_tokens_num == 256
    assert sched._dynamic_chunking_counts == {"sweep": 1}


def test_the_ramps_own_probe_leaves_the_sizing_report_alone():
    # On a tick with no coalescer probe to reuse (DP>1) the ramp probes itself;
    # like the fill probe it sizes the request as admission will and must not
    # count in the sizing report.
    sched = _calibrating_sched(max_num_batched_tokens=1024)
    sched.add(_make_seq(10000))
    _with_census(sched)

    found = sched._prefill_probe(sched._prefill_limits(), None)
    assert found == (True, 256, 1, False) and found.fresh == 1
    assert not sched._dynamic_chunking_counts


def test_calibration_gives_up_when_the_sweep_arms_collapse():
    # min_chunk_size at the batch budget leaves one aligned size, so the fit
    # can never see two chunk sizes. Give up at init instead of sweeping.
    sched = Scheduler(
        _pp_config(
            enable_dynamic_chunking=True,
            dynamic_chunking_min_chunk_size=4096,
            max_num_batched_tokens=4096,
        )
    )

    assert sched._calibrating is False
    assert _chunk(_with_census(sched), 10000, 4096) == 4096


def test_the_calibration_sweep_ends_with_a_rejected_model():
    # The workers stop timing prefills once they have answered with a fit, so a
    # model that is not worth acting on still ends the sweep - otherwise chunk
    # sizes would keep alternating for a fit that is never coming.
    sched = _with_census(_calibrating_sched(max_num_batched_tokens=32768))

    sched.install_chunk_latency_model(
        ChunkSizePredictor(1.331e-10, 6.452e-03, 12.19, 2.345e-05)
    )

    assert sched.dynamic_chunk_predictor is None
    assert not sched.dynamic_chunking_active
    assert _chunk(sched, 10000, 32768, history_len=32768) == 10000


def test_the_calibration_sweep_ends_when_calibration_gives_up():
    # Calibration that never clears its quality gates must not sweep forever, or
    # every other request stays at the sweep size for the life of the process.
    sched = _with_census(_calibrating_sched(max_num_batched_tokens=32768))

    sched.abandon_chunk_latency_calibration()

    assert sched.dynamic_chunk_predictor is None
    assert not sched.dynamic_chunking_active
    assert _chunk(sched, 10000, 32768) == 10000


def test_a_failing_prediction_falls_back_to_fixed_chunking():
    # predict() validates its serving arguments; a ValueError on the per-step
    # sizing path must drop the model, not take the engine down.
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    sched.dynamic_chunking_smooth_factor = 2.0

    assert _chunk(sched, 10000, 1024, history_len=1024) == 1024
    assert sched.dynamic_chunk_predictor is None
    assert not sched.dynamic_chunking_active


def test_a_prefix_flat_calibration_is_not_installed():
    # What startup profiling used to produce: a model whose chunk cost barely
    # grows with the prefix. Acting on it only splits requests into more chunks.
    sched = Scheduler(
        _pp_config(
            max_num_batched_tokens=32768,
            enable_dynamic_chunking=True,
            dynamic_chunking_min_chunk_size=64,
        )
    )

    installed = sched.install_chunk_latency_model(
        ChunkSizePredictor(1.331e-10, 6.452e-03, 12.19, 2.345e-05)
    )

    assert installed is False
    assert sched.dynamic_chunk_predictor is None


def test_dynamic_prefill_chunk_yields_to_a_second_prefill():
    # One other request with prefill left to do is enough: it feeds the stages
    # its own chunks, so the budget refills whatever this request is given and
    # shrinking here only splits this request into more chunks.
    sched = _with_census(
        _dynamic_sched(max_num_batched_tokens=1024), partial=1, waiting=1
    )

    assert _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 1024
    assert sched._dynamic_chunking_counts["multi_prefill"] == 1


def test_dynamic_prefill_chunk_counts_a_request_once_wherever_it_waits():
    # The census is taken before admission, so the request being sized is one
    # source whether it is still waiting or already mid-prefill.
    waiting = _with_census(_dynamic_sched(max_num_batched_tokens=1024), waiting=1)
    assert _chunk(waiting, 10000, 1024, history_len=1024) == 384

    resumed = _with_census(_dynamic_sched(max_num_batched_tokens=1024), partial=1)
    assert _chunk(resumed, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 384


def test_the_prefill_census_skips_waiting_requests_that_cannot_prefill():
    # An aborted-but-unreaped request, or one parked on remote KV, is not a
    # second prefill: counting it would close the gate beside a sole prefill.
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    aborted, parked = _make_seq(64), _make_seq(64)
    aborted.status = SequenceStatus.ABORTED
    parked.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.waiting.extend([aborted, parked])
    _with_census(sched, partial=1)

    assert sched._recent_prefill_supply[-1] == 1
    assert _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 384


def test_dynamic_prefill_chunk_yields_after_a_recent_burst():
    # The queue has just drained, but chunks sized now run alongside whatever is
    # still prefilling behind them, so the lull alone does not reopen the solver.
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    sched._recent_prefill_supply.append(2)
    _with_census(sched, partial=1)

    assert _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT) == 1024


def test_dynamic_chunking_reports_its_sizing_outcomes():
    sched = _dynamic_sched(max_num_batched_tokens=1024)
    _chunk(sched, 10000, 1024, history_len=1024)
    _with_census(sched, partial=1, waiting=1)
    _chunk(sched, 10000, 1024, history_len=1024, kind=ChunkKind.NEXT)

    assert sched._dynamic_chunking_counts == {"solved": 1, "multi_prefill": 1}
    sched._log_dynamic_chunking_counts()
    assert not sched._dynamic_chunking_counts


def test_dynamic_prefill_chunk_equalizes_against_the_batch_budget():
    # The chunk the solver equalizes against is --max-num-batched-tokens, as in
    # SGLang and vLLM-Ascend: raising the budget is how the operator gives the
    # solver room to shrink into.
    def limit(budget):
        sched = _dynamic_sched(max_num_batched_tokens=budget)
        return sched._dynamic_chunk_limit(1024, ChunkKind.NEXT)

    assert limit(2048) == 1216
    assert limit(4096) == 3136


def test_prefill_chunk_not_aligned_when_chunked_prefill_disabled():
    # num_new (200) > budget (100): with chunked prefill enabled this would
    # align down to 64; disabled, the whole request is returned unaligned.
    sched = Scheduler(_pp_config(enable_chunked_prefill=False))
    assert _chunk(sched, 200, 100) == 200


# ---------------------------------------------------------------------------
# Output skip for pure middle-chunk batches (real ScheduledBatch.produces_output)
# ---------------------------------------------------------------------------


def _batch(total_seqs_num_decode=0, is_final_chunk=None):
    b = object.__new__(ScheduledBatch)
    b.total_seqs_num_decode = total_seqs_num_decode
    b.is_final_chunk = is_final_chunk
    return b


@pytest.mark.parametrize(
    "decode,final,expected",
    [
        (4, None, True),  # decode batch always produces output
        (2, [False], True),  # decode dominates even with middle-chunk prefill
        (0, None, True),  # prefill with no chunk info → produces output
        (0, [False, False, False], False),  # all middle chunks → no output
        (0, [False, True], True),  # one final chunk → produces output
        (0, [True, True], True),  # all final chunks → produces output
    ],
)
def test_produces_output(decode, final, expected):
    assert _batch(decode, final).produces_output() is expected


# ---------------------------------------------------------------------------
# PP chunked-prefill prefix-hash registration (register_prefill_hashes)
# ---------------------------------------------------------------------------


def _drive_pp_prefill(sched, prompt_len, block_size=16):
    """Run one seq's prefill through the head defer/flush loop and return it."""
    import numpy as np

    seq = _make_seq(prompt_len, block_size=block_size)
    sched.add(seq)
    pending = []
    for _ in range(400):
        res = sched.schedule()
        if res is None:
            break
        batch, seqs = res
        if not batch.req_ids:
            break
        if batch.produces_output():
            for b, b_seqs in pending:
                sched.register_prefill_hashes(b, b_seqs.values())
            pending.clear()
            n = len(batch.req_ids)
            fwd = ScheduledBatchOutput(
                req_ids=list(batch.req_ids),
                token_ids=[(0,)] * n,
                num_rejected=np.zeros(n, dtype=np.int32),
                num_bonus=np.zeros(n, dtype=np.int32),
                draft_token_ids=None,
                is_deferred_out=False,
            )
            sched.postprocess(list(seqs.values()), fwd, batch=batch)
        else:
            pending.append((batch, seqs))
        if (
            seq.num_cached_tokens >= seq.num_prompt_tokens
            and not seq.is_partial_prefill
        ):
            break
    return seq


def test_pp_chunked_prefill_registers_prefix_hashes():
    bs = 16
    cfg = _pp_config(
        enable_prefix_caching=True,
        max_num_batched_tokens=64,
        kv_cache_block_size=bs,
        long_prefill_token_threshold=0,
    )
    sched = Scheduler(cfg)
    prompt = 512  # 32 blocks, 8 chunks of 64 -> 7 middle chunks
    _drive_pp_prefill(sched, prompt, block_size=bs)
    # A fresh same-prefix request must hit the whole prompt minus the last block.
    hit = sched.block_manager.can_allocate(_make_seq(prompt, block_size=bs))
    assert hit == prompt // bs - 1


def _park(sched, seq):
    """Mimic Scheduler._park_ready_offload_partial_prefills for one sequence."""
    sched.running = deque(s for s in sched.running if s.id != seq.id)
    if seq.is_partial_prefill:
        seq.is_partial_prefill = False
        sched._partial_prefill_count -= 1
    seq.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    sched.waiting.appendleft(seq)


def _pp_prefill_until_parked(sched, prompt_len, block_size):
    """Schedule chunks until one is deferred, then park the seq mid-prefill."""
    seq = _make_seq(prompt_len, block_size=block_size)
    sched.add(seq)
    for _ in range(400):
        res = sched.schedule()
        assert res is not None
        batch, seqs = res
        if not batch.produces_output():
            _park(sched, seq)
            return seq, batch, seqs
    raise AssertionError("no deferred chunk produced")


def test_parked_seq_still_registers_prefix_hashes():
    bs = 16
    cfg = _pp_config(
        enable_prefix_caching=True,
        max_num_batched_tokens=64,
        kv_cache_block_size=bs,
        long_prefill_token_threshold=0,
    )
    sched = Scheduler(cfg)
    seq, batch, seqs = _pp_prefill_until_parked(sched, 512, bs)

    sched.register_prefill_hashes(batch, seqs.values())

    bm = sched.block_manager
    filled = seq.num_cached_tokens // bs
    assert filled > 0
    assert all(bm.kv.block(b).hash != -1 for b in seq.block_table[:filled])


def test_postprocess_hashes_parked_seq():
    import numpy as np

    bs = 16
    cfg = _pp_config(
        enable_prefix_caching=True,
        max_num_batched_tokens=64,
        kv_cache_block_size=bs,
        long_prefill_token_threshold=0,
    )
    sched = Scheduler(cfg)
    seq, batch, seqs = _pp_prefill_until_parked(sched, 512, bs)

    n = len(batch.req_ids)
    fwd = ScheduledBatchOutput(
        req_ids=list(batch.req_ids),
        token_ids=[(0,)] * n,
        num_rejected=np.zeros(n, dtype=np.int32),
        num_bonus=np.zeros(n, dtype=np.int32),
        draft_token_ids=None,
        is_deferred_out=False,
    )
    sched.postprocess(list(seqs.values()), fwd, batch=batch)

    bm = sched.block_manager
    filled = seq.num_cached_tokens // bs
    assert all(bm.kv.block(b).hash != -1 for b in seq.block_table[:filled])


def test_parked_seq_prefix_is_discoverable_after_load():
    """End-to-end shape of the offload promote path.

    Park mid-prefill, publish the "loaded" range on top, and check a fresh
    same-prefix request can find the whole thing.
    """
    bs = 16
    cfg = _pp_config(
        enable_prefix_caching=True,
        max_num_batched_tokens=64,
        kv_cache_block_size=bs,
        long_prefill_token_threshold=0,
    )
    sched = Scheduler(cfg)
    prompt = 512
    seq, batch, seqs = _pp_prefill_until_parked(sched, prompt, bs)
    sched.register_prefill_hashes(batch, seqs.values())

    boundary = seq.num_cached_tokens
    loaded = prompt - bs  # leave the tail block unpublished, as prefill would
    promoted = sched.block_manager.publish_loaded_prefix(
        seq, start_token=boundary, end_token=loaded
    )
    assert promoted == loaded - boundary
    hit = sched.block_manager.can_allocate(_make_seq(prompt, block_size=bs))
    assert hit == prompt // bs - 1


def test_dynamic_pp_prefill_registers_prefix_hashes():
    bs = 16
    sched = _dynamic_sched(
        enable_prefix_caching=True,
        max_num_batched_tokens=256,
        kv_cache_block_size=bs,
        num_kvcache_blocks=4096,
    )
    prompt = 4096
    seq = _drive_pp_prefill(sched, prompt, block_size=bs)
    assert seq.num_cached_tokens == prompt
    hit = sched.block_manager.can_allocate(_make_seq(prompt, block_size=bs))
    assert hit == prompt // bs - 1


# --- _checkpoint_holds: skipped while held, released when its batch files --


def _held_after_first_chunk(prompt=400, bs=16):
    """A PP seq with one middle chunk in flight, held as a rung would hold it."""
    # Prefix caching on: the hold is only ever taken with it (`_partial_prefill_chunk`).
    sched = Scheduler(
        _pp_config(
            max_num_batched_tokens=128,
            kv_cache_block_size=bs,
            enable_prefix_caching=True,
        )
    )
    seq = _make_seq(prompt, block_size=bs)
    sched.add(seq)
    batch, seqs = sched.schedule()
    assert seq.id in batch.req_ids and seq.is_partial_prefill
    sched._checkpoint_holds[seq.id] = _chunk_end(batch, seq.id)
    return sched, seq, batch, seqs


def _chunk_end(batch, req_id):
    i = list(batch.req_ids).index(req_id)
    return int(batch.num_cached_tokens[i]) + int(batch.num_scheduled_tokens[i])


def _prefill_ids(sched):
    res = sched.schedule()
    if res is None:
        return set()
    batch, _ = res
    return set(batch.req_ids[: batch.total_seqs_num_prefill])


def test_held_seq_is_skipped_by_both_prefill_scans():
    sched, seq, _, _ = _held_after_first_chunk()
    pending = sched._local_prefill_pending_work(limits=sched._prefill_limits())[0]
    assert not pending, "the probe counted a held chunk as pending work"
    assert seq.id not in _prefill_ids(sched)
    assert seq.id in sched._checkpoint_holds


def test_hold_is_released_when_its_batch_files_its_hashes():
    sched, seq, batch, seqs = _held_after_first_chunk()
    assert sched.carries_held_checkpoint(batch)
    sched.register_prefill_hashes(batch, seqs.values())
    assert seq.id not in sched._checkpoint_holds
    assert not sched.carries_held_checkpoint(batch)
    assert seq.id in _prefill_ids(sched)


def test_hold_is_released_only_by_the_chunk_that_holds_it():
    # An earlier chunk of the same seq, in flight when the held one was
    # scheduled, files first: the held chunk's checkpoint is not filed yet.
    sched, seq, first, first_seqs = _held_after_first_chunk()
    del sched._checkpoint_holds[seq.id]
    held, held_seqs = sched.schedule()
    assert seq.id in held.req_ids and seq.is_partial_prefill
    sched._checkpoint_holds[seq.id] = _chunk_end(held, seq.id)
    assert not sched.carries_held_checkpoint(first)
    sched.register_prefill_hashes(first, first_seqs.values())
    assert seq.id in sched._checkpoint_holds
    assert seq.id not in _prefill_ids(sched)
    assert sched.carries_held_checkpoint(held)
    sched.register_prefill_hashes(held, held_seqs.values())
    assert seq.id not in sched._checkpoint_holds


def test_head_flushes_a_held_chunk_when_its_ack_arrives():
    # Every middle chunk is acked: the ack must flush a hold, or the held seq
    # never re-enters the prefill scan and stalls.
    import queue

    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.pp_engine_core import PPEngineCoreProc

    sched, seq, batch, seqs = _held_after_first_chunk()
    batch.pp_completion_ack = True
    sched.mark_pp_inflight(batch)
    core = PPEngineCoreProc.__new__(PPEngineCoreProc)
    core.scheduler = sched
    # The in-flight chunk fills the window: schedule nothing.
    core.pp_size = core.pp_max_inflight = 1
    core._in_flight = deque([(batch, seqs, False)])
    core._pending_prefix_hash = deque()
    core._defer_prefix_hash = True
    core.output_queue = queue.Queue()
    core._poll_kv_transfer_progress = lambda: None
    core._poll_dynamic_chunking_calibration = lambda: None
    core.runner_mgr = types.SimpleNamespace(call_func=lambda *a, **k: None)
    completions = deque([(batch.req_ids, None)])
    core.pp_transport = types.SimpleNamespace(
        recv_completion=lambda **k: completions.popleft() if completions else None
    )
    core._pp_head_step()
    assert not core._in_flight and not core._pending_prefix_hash
    assert seq.id not in sched._checkpoint_holds
    assert seq.id in _prefill_ids(sched)


@pytest.mark.parametrize("filer", ["register_prefill_hashes", "postprocess"])
def test_hold_is_released_even_if_the_seq_left_running(filer):
    # Preempted, aborted or retired while its chunk was in flight: the batch
    # still files, and the hold must go with it or the id is held forever.
    import numpy as np

    sched, seq, batch, _ = _held_after_first_chunk()
    sched.running = deque(s for s in sched.running if s.id != seq.id)
    if filer == "register_prefill_hashes":
        sched.register_prefill_hashes(batch, [])
    else:
        n = len(batch.req_ids)
        out = ScheduledBatchOutput(
            req_ids=list(batch.req_ids),
            token_ids=[(0,)] * n,
            num_rejected=np.zeros(n, dtype=np.int32),
            num_bonus=np.zeros(n, dtype=np.int32),
            draft_token_ids=None,
            is_deferred_out=False,
        )
        sched.postprocess([], out, batch=batch)
    assert seq.id not in sched._checkpoint_holds


def test_hold_is_released_even_if_hashing_raises():
    # The head loop logs a failed filing and carries on; the seqs after the
    # one that raised must not stay out of the prefill scan forever.
    sched = Scheduler(
        _pp_config(
            max_num_batched_tokens=512,
            kv_cache_block_size=16,
            enable_prefix_caching=True,
        )
    )
    seqs = [_make_seq(400), _make_seq(400)]
    for seq in seqs:
        sched.add(seq)
    batch, by_id = sched.schedule()
    assert all(seq.id in batch.req_ids for seq in seqs)
    sched._checkpoint_holds.update(
        {req_id: _chunk_end(batch, req_id) for req_id in batch.req_ids}
    )
    sched.block_manager.hash_blocks = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        sched.register_prefill_hashes(batch, by_id.values())
    assert not sched._checkpoint_holds


_TensorMetadata = namedtuple("_TensorMetadata", ["device", "dtype", "size"])


def test_async_sends_pair_with_receives_over_a_pp4_prefill(monkeypatch):
    """Replay M3.1 PP4's chunk heights (the 20352-token budget, two-request
    batches, a short prefill) through every stage's async send and an
    aiter-style receive: each stage receives exactly what its predecessor
    posted, relayed aux columns included, and every payload stays referenced
    until it is committed."""
    import pickle

    def split(tensor_dict):
        meta, tensors = [], []
        for key, value in tensor_dict.items():
            meta.append(
                (key, _TensorMetadata(value.device.type, value.dtype, value.size()))
            )
            tensors.append(value)
        return meta, tensors

    pp_size, hidden = 4, 8
    aux_cols = [1, 3, 4]  # taps [3], [3, 17, 31], [3, 17, 31, 45] sent onward
    links = {s: deque() for s in range(1, pp_size)}  # dst -> posted buffers
    stage = {"rank": 0}

    def isend(buf, dst, group):
        assert dst == stage["rank"] + 1
        links[dst].append(buf)
        return MagicMock()

    def recv(rank):
        link = links[rank]
        (size,) = link.popleft().tolist()
        raw = link.popleft()
        assert raw.numel() == size
        out = {}
        for key, md in pickle.loads(raw.numpy().tobytes()):
            if md.size.numel() == 0:
                out[key] = torch.empty(md.size, dtype=md.dtype)
                continue
            buf = link.popleft()
            assert (buf.dtype, buf.shape) == (md.dtype, md.size), key
            out[key] = buf
        return out

    monkeypatch.setattr(pp_comm, "_split_tensor_dict", split)
    monkeypatch.setattr(pp_comm.torch.distributed, "isend", isend)
    monkeypatch.setattr(pp_comm.envs, "ATOM_PP_SEND_ALLGATHER", False)
    tp = MagicMock()
    tp.world_size = 1
    monkeypatch.setattr(pp_comm, "get_tp_group", lambda: tp)

    heights = [205, 303, 300] + [20352] * 6 + [20272, 20352, 20327, 20352, 1200]
    pending = {s: [] for s in range(pp_size - 1)}
    for step, rows in enumerate(heights):
        for s in range(pp_size):
            grp = MagicMock(rank_in_group=s, world_size=pp_size)
            grp.ranks = list(range(pp_size))
            monkeypatch.setattr(pp_comm, "get_pp_group", lambda grp=grp: grp)
            stage["rank"] = s
            if s:
                got = recv(s)
                assert got["hidden_states"].shape == (rows, hidden)
                assert got["residual"].shape == (rows, hidden)
                assert got[pp_comm.PP_AUX_KEY].shape == (rows, aux_cols[s - 1] * hidden)
                assert not links[s], "a stage received less than was posted"
            if s == pp_size - 1:
                continue
            out = IntermediateTensors(
                {
                    "hidden_states": torch.full((rows, hidden), float(step)),
                    "residual": torch.zeros(rows, hidden),
                    pp_comm.PP_AUX_KEY: torch.ones(rows, aux_cols[s] * hidden),
                }
            )
            # The previous step's payload is still held when it is committed.
            assert all(w.payload is not None for w in pending[s])
            pp_comm.commit_pp_send_work(pending[s])
            pending[s] = pp_comm.async_send_intermediate_tensors(
                out, owned=(pp_comm.PP_AUX_KEY,)
            )
    assert not any(links.values())
