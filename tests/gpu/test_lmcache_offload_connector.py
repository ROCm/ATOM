# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors
"""The LMCache connector's fused chunk-major fast path, which runs its copies
inside `torch.cuda.stream()` and so needs a device even though what it asserts
is a layout. The rest of the connector is tests/test_lmcache_offload_connector.py."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from test_lmcache_offload_connector import _install_fake_fused_chunk_major

from atom.config import KVCacheTensor
from atom.kv_transfer.offload._block_gpu_connector import BlockGPUConnector
from atom.kv_transfer.offload.dense.kv_byte_codec import DenseKVByteCodec


def test_lmcache_connector_fused_chunk_fastpath_uses_chunk_major(monkeypatch):
    # Force two physical pipeline groups so Dense must prepare all groups in
    # one metadata upload and launch each group by index.
    monkeypatch.setenv("OFFLOAD_GPU_STAGING_CHUNKS", "1")
    original = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=torch.arange(6 * 2, dtype=torch.uint8).reshape(6, 2),
            v_cache=(torch.arange(6 * 3, dtype=torch.uint8).reshape(6, 3) + 51),
            k_scale=None,
            v_scale=None,
        )
    }
    kv_caches = {
        "l0": KVCacheTensor(
            layer_num=0,
            k_cache=original["l0"].k_cache.clone(),
            v_cache=original["l0"].v_cache.clone(),
            k_scale=None,
            v_scale=None,
        )
    }
    codec = DenseKVByteCodec(kv_caches)
    connector = BlockGPUConnector(codec, block_size=4, chunk_size=8)
    _install_fake_fused_chunk_major(codec)
    fused = codec._fused_kv_staging
    monkeypatch.setattr(connector, "_assert_fused_chunk_major_available", lambda: None)

    buffer_requests = []
    orig_ensure_staging_buffer = connector._ensure_staging_buffer

    def _ensure_staging_buffer(staging_buffer, nbytes):
        device_buf = orig_ensure_staging_buffer(staging_buffer, nbytes)
        buffer_requests.append((nbytes, int(staging_buffer.tensor.numel())))
        return device_buf

    monkeypatch.setattr(connector, "_ensure_staging_buffer", _ensure_staging_buffer)

    class _FakeState:
        def begin_transfer(self):
            pass

        def __init__(self) -> None:
            # Real streams and events, not doubles: the connector hands these
            # to `torch.cuda.stream()` and to `Stream.wait_event`, which read a
            # good deal more of those protocols than a double is worth
            # reimplementing (device, stream_id, Event.wait ...). Nothing this
            # test asserts needs them recorded.
            self.pack_stream = torch.cuda.Stream()
            self.copy_stream = torch.cuda.Stream()
            self.staging_buffer = SimpleNamespace(
                tensor=None,
                ready_event=torch.cuda.Event(),
                free_event=torch.cuda.Event(),
                free_event_valid=False,
            )

        def stream_ctx(self, stream):
            return nullcontext()

    fake_state = _FakeState()
    monkeypatch.setattr(connector, "_thread_state", lambda: fake_state)
    memory_objs = [
        SimpleNamespace(
            tensor=torch.empty(2 * codec.bytes_per_block, dtype=torch.uint8)
        ),
        SimpleNamespace(
            tensor=torch.empty(1 * codec.bytes_per_block, dtype=torch.uint8)
        ),
    ]

    connector.batched_from_gpu(
        memory_objs,
        [4, 12],
        [12, 16],
        block_ids=[0, 1, 2, 3, 4, 5],
    )

    expected0 = torch.cat(
        [
            original["l0"].k_cache[[1, 2]].reshape(-1),
            original["l0"].v_cache[[1, 2]].reshape(-1),
        ]
    )
    expected1 = torch.cat(
        [
            original["l0"].k_cache[[3]].reshape(-1),
            original["l0"].v_cache[[3]].reshape(-1),
        ]
    )
    # Save staging is tail-to-head, but every MemoryObj still receives the
    # bytes for its original exact range.
    assert fused.prepared_groups == [(((1,), (3,)), ((2,), (1, 2)))]
    assert fused.prepared_pack_indices == [0, 1]
    assert all(nbytes <= 2 * codec.bytes_per_block for nbytes, _ in buffer_requests)
    assert all(capacity == 2 * codec.bytes_per_block for _, capacity in buffer_requests)
    assert torch.equal(memory_objs[0].tensor, expected0)
    assert torch.equal(memory_objs[1].tensor, expected1)

    kv_caches["l0"].k_cache.zero_()
    kv_caches["l0"].v_cache.zero_()
    connector.batched_to_gpu(
        memory_objs,
        [4, 12],
        [12, 16],
        block_ids=[0, 1, 2, 3, 4, 5],
    )

    # Load/retrieve remains in ordinary head-to-tail order.
    assert fused.prepared_groups == [
        (((1,), (3,)), ((2,), (1, 2))),
        (((2,), (1, 2)), ((1,), (3,))),
    ]
    assert fused.prepared_unpack_indices == [0, 1]
    for bid in [1, 2, 3]:
        assert torch.equal(kv_caches["l0"].k_cache[bid], original["l0"].k_cache[bid])
        assert torch.equal(kv_caches["l0"].v_cache[bid], original["l0"].v_cache[bid])
    assert torch.count_nonzero(kv_caches["l0"].k_cache[0]) == 0
    assert torch.count_nonzero(kv_caches["l0"].v_cache[0]) == 0
    stats = connector.last_transfer_stats()
    assert stats["batch_block_ids_enabled"] == 1
    assert stats["batch_id_groups"] == 2
    assert stats["batch_id_uploads"] == 1
