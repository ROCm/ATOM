# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's NVFP4 KV and index pages through a MoRIIO push, byte by byte.

The pools are the attention backend's own (declared, bound and published by it), and
the ``WRITE_REQ``, both ends of the handshake and the push are the connectors' own,
over RDMA and over the fabric. Replaced are:

- the MoRI wrapper: descriptors name host buffers and a session copies between them;
  the ``WRITE_REQ`` it would send is handed to the prefill by the test, and the
  ``WRITE_DONE`` is read there;
- TCP under the handshake's sockets, which are joined in this process;
- the GPU that the pools name as their device.
"""

from __future__ import annotations

import contextlib
import ctypes
import struct
import unittest
from concurrent.futures import wait
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
import torch
import zmq
from aiter_stub import atom_without_aiter
from test_moriio_fabric import (
    MoRIIOConnector,
    MoRIIOConstants,
    MoRIIOFabricConnector,
    build_worker,
    make_config,
    moriio_connector,
    packed_desc,
)

from atom.kv_transfer.disaggregation.types import KVTransferTensors, ReqMeta
from atom.model_ops.minimax_m3.nvfp4_pages import (
    INDEX_PAGE_BYTES,
    Nvfp4KvLayout,
    kv_page_bytes,
)

with atom_without_aiter() as load:
    aiter_attention = load("atom.model_ops.attentions.aiter_attention")
    attention_mha = load("atom.model_ops.attention_mha")

NUM_LAYERS, BLOCK_SIZE, HEAD_DIM, NUM_KV_HEADS = 2, 128, 128, 4
# `kv_cache_torch_dtype` without aiter, which names fp8's.
DTYPES = {"nvfp4": torch.uint8, "fp8": torch.float8_e4m3fn}
HOST = "10.0.0.2"  # `build_worker`'s
CONNECTORS = {"rdma": MoRIIOConnector, "fabric": MoRIIOFabricConnector}
# Where a prefill compares the regions: at the push, or already in the handshake.
REFUSED_AT = {"rdma": "could not push KV", "fabric": "Handshake with consumer"}
STATUS_OK = SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)


class Layer:
    """An indexed sparse attention layer as the backend binds its caches."""

    base_attention, use_mla, head_dim = object(), False, HEAD_DIM
    k_scale = v_scale = None

    def __init__(self, layer_num, num_kv_heads, layout):
        self.layer_num, self.num_kv_heads = layer_num, num_kv_heads
        self.impl = object.__new__(attention_mha.SparseMHAPagedAttentionImpl)
        self.impl.kv_layout = layout


class Rank:
    """One rank of a pair: its caches, and its connector registered on them."""

    def __init__(self, case, backend, role, *, tp_size=1, dtype="nvfp4", blocks=6):
        self.conn, self.wrapper = build_worker(
            case,
            make_config(
                {
                    "kv_connector": "moriio",
                    "moriio_backend": backend,
                    "moriio_mode": "write",
                    "kv_role": role,
                    "handshake_port": 7301 if role == "kv_producer" else 7401,
                },
                tensor_parallel_size=tp_size,
                kv_cache_block_size=BLOCK_SIZE,
            ),
            cls=CONNECTORS[backend],
            # The descriptor names the buffer, so that a session can copy.
            reg_buf=lambda base, size, device: packed_desc(
                struct.pack("<QQ", base, size).ljust(64, b"\0")
            ),
        )
        self.wrapper.build_session.side_effect = lambda local, remote: tuple(
            struct.unpack_from("<QQ", mem.fabric_handle) for mem in (local, remote)
        )
        self.wrapper.write_remote_data_status.side_effect = self.copy
        if role == "kv_consumer":
            # The connector's own listener, which `build_worker` stubs out: it answers
            # the prefill's handshake. In write mode nobody shakes hands with a prefill.
            del self.conn._start_handshake_listener
        self.sent = []
        self.wrapper.send_message.side_effect = lambda frames, host, port: (
            self.sent.append((frames[0], msgpack.loads(frames[1])))
        )

        layout = Nvfp4KvLayout() if dtype == "nvfp4" else None
        self.layers = [
            Layer(n, NUM_KV_HEADS // tp_size, layout) for n in range(NUM_LAYERS)
        ]
        builder = object.__new__(aiter_attention.AiterAttentionMetadataBuilder)
        builder._has_sparse_attention, builder._swa_hybrid = True, False
        builder.block_size, builder.block_ratio = BLOCK_SIZE, 1
        # The layers' row in each row space: K / V, and the index keys.
        builder._pool_rows = {
            kind: {layer: row for row, layer in enumerate(self.layers)}
            for kind in builder._module_kinds(self.layers[0])
        }
        sparse = {"sparse_index_dim": HEAD_DIM}
        builder.model_runner = SimpleNamespace(
            device="cpu",
            config=SimpleNamespace(
                kv_cache_dtype=dtype,
                index_cache_dtype=dtype,
                max_model_len=1024,
                hf_config=SimpleNamespace(sparse_attention_config=sparse),
            ),
        )
        (pool,) = builder._declare_kv_pools().values()
        self.memory = torch.zeros(pool.pool_bytes(blocks), dtype=torch.uint8)
        builder.allocate_kv_cache_tensors(blocks=blocks, buf=self.memory)
        caches = {
            f"layer_{layer.layer_num}": builder.build_kv_cache_tensor(layer)
            for layer in self.layers
        }
        # The connectors read the pool's device off the views.
        cuda = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
        pages = builder.get_kv_transfer_tensors().pages
        self.conn.register_kv_caches(
            caches,
            KVTransferTensors(pages=[replace(page, view=cuda) for page in pages]),
            num_blocks=blocks,
        )

    @staticmethod
    def copy(sizes, local_offsets, remote_offsets, session):
        (src, src_size), (dst, dst_size) = session
        for n, lo, ro in zip(sizes, local_offsets, remote_offsets, strict=True):
            assert 0 <= lo <= src_size - n and 0 <= ro <= dst_size - n
            ctypes.memmove(dst + ro, src + lo, n)
        return STATUS_OK

    def reads(self, blocks):
        """The bytes a forward over `blocks` reads, off the caches bound to the layers."""
        return [
            cache[blocks]
            for layer in self.layers
            for cache in (layer.k_cache, layer.impl.index_cache)
        ]


def request_push(decode, *, tp_size, blocks, source):
    """The decode asks a TP `tp_size` prefill to push `source` into `blocks`; returns the
    request it sent, or None when it refused."""
    meta = ReqMeta(
        local_block_ids=blocks,
        remote_block_ids=source,
        remote_host=HOST,
        remote_port=0,
        remote_handshake_port=7301,
        remote_engine_id=f"{HOST}:7301",
        tp_size=tp_size,
        remote_dp_size=1,
        transfer_id=5,
    )
    decode.conn._request_write("req", meta)
    if not decode.sent:
        return None
    ((kind, request),) = decode.sent
    assert kind == MoRIIOConstants.WRITE_REQ
    return request


def push(prefill, request):
    """The prefill serves the request: it shakes hands with the decode that sent it,
    then pushes. Returns whether it reported the KV as arrived."""
    prefill.conn._write_requests.put(request)
    with mock.patch("torch.cuda.device"):
        prefill.conn._service_write_requests()
        # The handshake runs on a thread of its own; the next step finds it done.
        wait(prefill.conn._write_handshakes.values())
        prefill.conn._service_write_requests()
    ((kind, report),) = prefill.sent
    assert kind == MoRIIOConstants.WRITE_DONE and report["decode_req_id"] == "req"
    return report["ok"]


@pytest.fixture
def case(monkeypatch):
    """The connectors' owner; their handshake sockets are joined in this process."""
    context = zmq.Context()

    @contextlib.contextmanager
    def inproc(kind, path):
        path = path.replace("tcp://*", f"tcp://{HOST}").replace("tcp", "inproc")
        # A listener serves until its context ends.
        with contextlib.suppress(zmq.ContextTerminated), context.socket(kind) as sock:
            sock.linger = 0
            (sock.bind if kind == zmq.ROUTER else sock.connect)(path)
            yield sock

    monkeypatch.setattr(moriio_connector, "_zmq_ctx", inproc)
    case = unittest.TestCase()
    yield case
    case.doCleanups()
    context.term()


@pytest.mark.parametrize("backend", CONNECTORS)
@pytest.mark.parametrize("tp_size", [1, 4])
def test_a_push_moves_every_byte_of_the_kv_and_index_pages(case, backend, tp_size):
    prefill = Rank(case, backend, "kv_producer", tp_size=tp_size)
    decode = Rank(case, backend, "kv_consumer", tp_size=tp_size, blocks=8)
    prefill.memory.random_(1, 256)
    blocks, source = [7, 2, 3], [1, 4, 5]
    request = request_push(decode, tp_size=tp_size, blocks=blocks, source=source)
    assert push(prefill, request)
    page_bytes = kv_page_bytes(NUM_KV_HEADS // tp_size) + INDEX_PAGE_BYTES
    landed = decode.reads(blocks)
    assert sum(t.numel() for t in landed) == NUM_LAYERS * len(blocks) * page_bytes
    for got, want in zip(landed, prefill.reads(source), strict=True):
        assert torch.equal(got, want)
    # The source holds no zero byte: every other page is untouched.
    assert int(decode.memory.count_nonzero()) == NUM_LAYERS * len(blocks) * page_bytes


@pytest.mark.parametrize("backend", CONNECTORS)
@pytest.mark.parametrize("dtypes", [("nvfp4", "fp8"), ("fp8", "nvfp4")])
def test_a_decode_of_another_kv_dtype_is_refused(
    case, caplog, monkeypatch, backend, dtypes
):
    monkeypatch.setattr(aiter_attention, "kv_cache_torch_dtype", DTYPES.get)
    prefill, decode = (
        Rank(case, backend, role, dtype=dtype)
        for role, dtype in zip(("kv_producer", "kv_consumer"), dtypes)
    )
    prefill.memory.random_(1, 256)
    request = request_push(decode, tp_size=1, blocks=[2], source=[1])
    assert not push(prefill, request)
    assert REFUSED_AT[backend] in caplog.text
    assert "transfer regions differ" in caplog.text
    assert not decode.memory.any()


@pytest.mark.parametrize("backend", CONNECTORS)
@pytest.mark.parametrize("prefill_tp, decode_tp", [(1, 4), (4, 1)])
def test_a_page_is_not_cut_for_another_tp_size(
    case, caplog, backend, prefill_tp, decode_tp
):
    decode = Rank(case, backend, "kv_consumer", tp_size=decode_tp)
    assert request_push(decode, tp_size=prefill_tp, blocks=[2], source=[1]) is None
    assert decode.conn._failed_before_read == {"req"}
    assert "needs equal TP" in caplog.text
    # Nor does the prefill push for a decode that asks all the same.
    prefill = Rank(case, backend, "kv_producer", tp_size=prefill_tp)
    prefill.memory.random_(1, 256)
    request = request_push(decode, tp_size=decode_tp, blocks=[2], source=[1])
    assert not push(prefill, request)
    assert REFUSED_AT[backend] in caplog.text
    assert not decode.memory.any()
