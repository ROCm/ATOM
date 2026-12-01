# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4's real transfer regions through MoRIIO fabric registration.

The attention builder of `test_deepseek_v4_transfer_regions` (real
`get_kv_transfer_tensors` and pool geometry, small CPU planes) registers on a
fabric connector, and a push between two CPU "ranks" is checked byte for byte:
the fake mori session copies at the offsets the connector computes and refuses
any segment outside a registered buffer.
"""

# Pytest discovers the imported fixture by its original name.
# ruff: noqa: F811

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from unittest import mock

import msgpack
import pytest
import test_moriio_fabric_slots as fs
import torch
from test_deepseek_v4_transfer_regions import (  # noqa: F401  (fixture)
    _prepare_cpu_allocation,
    _transfer_builder,
    v4_builder_cls,
)

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.model_engine.kv_block import STATE_SLOT_CLASS

FABRIC = {
    "kv_connector": "moriio",
    "moriio_backend": "fabric",
    "moriio_mode": "write",
    "kv_role": "kv_producer",
}


class CopyingWrapper(fs.FakeWrapper):
    """A session that copies the local bytes into the remote ones."""

    def build_session(self, local, remote):
        lf, rf = msgpack.unpackb(local, raw=True), msgpack.unpackb(remote, raw=True)
        self.sessions.append((local, remote))
        return (lf[4], lf[5], rf[4], rf[5])

    def write_remote_data_status(self, sizes, local_offsets, remote_offsets, session):
        lbase, lsize, rbase, rsize = session
        for n, lo, ro in zip(sizes, local_offsets, remote_offsets):
            assert 0 <= lo and lo + n <= lsize, ("local overrun", lo, n, lsize)
            assert 0 <= ro and ro + n <= rsize, ("remote overrun", ro, n, rsize)
            ctypes.memmove(rbase + ro, lbase + lo, n)
        self.writes.append(
            (list(sizes), list(local_offsets), list(remote_offsets), session)
        )
        return ("status", len(self.writes))


def _side(builder_cls, *, indexer_fp4: bool, seed: int, producer: bool):
    builder, geo, planes, widths = _transfer_builder(
        builder_cls,
        kv_dtype="fp8",
        transfer_config=dict(FABRIC),
        indexer_fp4=indexer_fp4,
    )
    tt = builder.get_kv_transfer_tensors()
    tt.set_block_count(builder.num_blocks)
    g = torch.Generator().manual_seed(seed)
    pools = list(planes) + [builder.model_runner.v4_csa_idx_kv]
    if indexer_fp4:
        pools.append(builder.model_runner.v4_csa_idx_kv_scale)
    for pool in pools:
        data = pool.view(torch.uint8)
        data.copy_(torch.randint(0, 256, data.shape, dtype=torch.uint8, generator=g))
    key = b"P" if producer else b"D"
    conn = fs.make_connector(producer=producer, key=key)
    conn.moriio_wrapper = CopyingWrapper(key)
    with mock.patch.object(torch.cuda, "current_device", return_value=0):
        conn.register_kv_caches({}, tt, num_blocks=builder.num_blocks)
    return conn, builder, geo, planes, widths, tt


@pytest.mark.parametrize("indexer_fp4", [False, True])
def test_real_builder_registers_and_moves_exact_bytes(v4_builder_cls, indexer_fp4):
    p, _, geo, p_planes, widths, p_tt = _side(
        v4_builder_cls, indexer_fp4=indexer_fp4, seed=1, producer=True
    )
    d, _, _, d_planes, _, d_tt = _side(
        v4_builder_cls, indexer_fp4=indexer_fp4, seed=2, producer=False
    )
    # Two separate plane tensors in this fixture plus the indexer pool(s).
    assert len(p._page_descs) == 2 + (2 if indexer_fp4 else 1)
    assert p._layout_id == "test.dsv4.unified-page-slot"
    assert len(p._slot_layout) == 2
    engine = fs.handshake(p, d)

    src_blocks, dst_blocks, src_slot, dst_slot = [2, 0], [1, 2], 1, 0
    before = [plane.clone() for plane in d_planes]
    statuses = p._write_blocks(
        {
            "transfer_id": 1,
            "src_block_ids": src_blocks,
            "dst_block_ids": dst_blocks,
            "src_slot_index": src_slot,
            "dst_slot_index": dst_slot,
            "decode_tp_size": 1,
        },
        engine,
    )
    assert len(statuses) == len(p._page_descs)
    # Every PAGE region: the consumer's blocks equal the producer's.
    for pp, dp in zip(p_tt.pages, d_tt.pages):
        for s, dd in zip(src_blocks, dst_blocks):
            assert torch.equal(dp.view[dd], pp.view[s]), pp.region.semantic_role
    for plane, ref, row in zip(d_planes, before, widths):
        unit = geo.block_bytes(row)
        assert torch.equal(plane[:unit], ref[:unit])  # block 0 is no destination

    # Every SLOT plane: the consumer's slot equals the producer's, addressed
    # the way the model addresses it.
    def rows(plane, slot, row):
        a, b = geo.slot_span(geo.physical_slot(slot))
        return plane[a * row : b * row]

    for ppl, dpl, ref, row in zip(p_planes, d_planes, before, widths):
        assert torch.equal(rows(dpl, dst_slot, row), rows(ppl, src_slot, row))
        assert torch.equal(rows(dpl, 1, row), rows(ref, 1, row))  # untouched
        assert not torch.equal(rows(dpl, dst_slot, row), rows(ref, dst_slot, row))


def test_real_builder_refuses_a_peer_with_another_index_layout(v4_builder_cls):
    p, *_ = _side(v4_builder_cls, indexer_fp4=True, seed=1, producer=True)
    d, *_ = _side(v4_builder_cls, indexer_fp4=False, seed=2, producer=False)
    engine = fs.handshake(p, d)
    with pytest.raises(ValueError, match="registered .* KV buffers|PAGE regions"):
        p._get_or_build_buffer_sessions(engine)


def test_indexer_pools_come_from_the_fabric_pool(v4_builder_cls, monkeypatch):
    builder, *_ = _transfer_builder(
        v4_builder_cls, kv_dtype="fp8", transfer_config=dict(FABRIC), indexer_fp4=True
    )
    builder.block_ratio = 1
    builder.model_runner.device = torch.device("cpu")
    entered = []

    @contextmanager
    def pool():
        entered.append("in")
        yield
        entered.append("out")

    def fake_state_pool(cls, config):
        assert config is builder.model_runner.config
        return pool()

    monkeypatch.setattr(
        KVConnectorFactory, "per_request_state_pool", classmethod(fake_state_pool)
    )
    out = builder.allocate_kv_cache_tensors(blocks=3, buf=None)
    assert entered == ["in", "out"]
    assert set(out) == {"v4_csa_idx_kv", "v4_csa_idx_kv_scale"}
    # Another connector: no fabric context.
    entered.clear()
    builder.model_runner.config.kv_transfer_config = {"kv_connector": "mooncake"}
    builder.allocate_kv_cache_tensors(blocks=3, buf=None)
    assert entered == []


def test_fabric_allocates_no_staging_pool(v4_builder_cls, monkeypatch):
    builder, _, _, widths = _transfer_builder(
        v4_builder_cls, kv_dtype="bf16", transfer_config=dict(FABRIC)
    )
    _prepare_cpu_allocation(builder, widths, monkeypatch)
    allocated = builder.allocate_per_req_cache({STATE_SLOT_CLASS: 2})
    assert allocated["v4_state_pool_size"] == 0
    assert allocated["v4_state_pool"].numel() == 0


def test_real_builder_publishes_what_fabric_registration_needs(v4_builder_cls):
    builder, *_ = _transfer_builder(
        v4_builder_cls, kv_dtype="fp8", transfer_config=dict(FABRIC), indexer_fp4=True
    )
    tt = builder.get_kv_transfer_tensors()
    assert tt.paged_state_checkpoint_spec.layout_id == "test.dsv4.unified-page-slot"
    assert tt.expected_full_slot_region_count == len(tt.swa_block_regions) == 2
    assert tt.block_region_consumer_indices is None
    assert tt.staging_region is None
