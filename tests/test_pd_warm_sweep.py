# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The D-to-D warm-up sweeps a peer's KV pool with small reads, on CPU."""

from types import SimpleNamespace

from test_mha_landing import mc  # the connector under the aiter stub


class Engine:
    def __init__(self):
        self.reads = []

    def batch_transfer_sync_read(self, target, bufs, addrs, lens):
        self.reads.append((target, list(addrs), list(lens)))
        return 0


def _connector():
    c = object.__new__(mc.MooncakeConnector)
    c.tp_rank = 0
    return c


def test_every_page_of_every_region_is_read_once(monkeypatch):
    monkeypatch.setenv("ATOM_PD_WARM_SWEEP_MIB", "2")
    page = 2 << 20
    meta = SimpleNamespace(
        block_base_addrs=[0, 1 << 30],
        block_bpb=[page, page // 2],  # 2 MiB and 1 MiB per block
        num_blocks=4,
    )
    eng, buf = Engine(), SimpleNamespace(data_ptr=lambda: 77)
    _connector()._sweep_peer_pool(eng, "peer", meta, buf)
    got = [a for _, addrs, _ in eng.reads for a in addrs]
    want = [i * page for i in range(4)] + [(1 << 30) + i * page for i in range(2)]
    assert got == want
    assert all(n == 64 for _, _, lens in eng.reads for n in lens)


def test_the_sweep_is_off_at_zero(monkeypatch):
    monkeypatch.setenv("ATOM_PD_WARM_SWEEP_MIB", "0")
    meta = SimpleNamespace(block_base_addrs=[0], block_bpb=[1 << 21], num_blocks=4)
    eng = Engine()
    _connector()._sweep_peer_pool(
        eng, "peer", meta, SimpleNamespace(data_ptr=lambda: 1)
    )
    assert eng.reads == []


def _rank(tp_rank, pp_rank=0, pp_size=1):
    c = _connector()
    c.tp_rank, c.pp_rank, c.pp_size = tp_rank, pp_rank, pp_size
    return c


def test_a_decode_rank_warms_every_stage_of_a_pipeline():
    # each PP stage writes this decode rank's share of its layers
    assert _rank(2)._warm_ranks({"tp_size": 1, "pp_size": 4}) == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]


def test_a_stage_warms_the_decode_rank_on_its_device_index():
    assert _rank(0, pp_rank=3, pp_size=4)._warm_ranks({"tp_size": 4}) == [(3, 0)]


def test_decode_ranks_pair_by_index():
    assert _rank(1)._warm_ranks({"tp_size": 4, "pp_size": 1}) == [(1, 0)]


def test_a_layer_per_region_pool_is_swept_base_to_base(monkeypatch):
    monkeypatch.setenv("ATOM_PD_WARM_SWEEP_MIB", "2")
    page = 2 << 20
    meta = SimpleNamespace(
        block_base_addrs=None,
        block_bpb=None,
        kv_caches_base_addr=[5 * page, page, 3 * page],  # 3 layers, 2 pages each
        num_blocks=8,
        block_len=0,
    )
    eng = Engine()
    _connector()._sweep_peer_pool(
        eng, "peer", meta, SimpleNamespace(data_ptr=lambda: 1)
    )
    assert [a for _, addrs, _ in eng.reads for a in addrs] == [
        page,
        2 * page,
        3 * page,
        4 * page,
    ]  # the last region's size is not told: left out


def test_a_rank_without_its_own_engine_does_not_warm():
    c = _connector()
    c._warm_lock = __import__("threading").Lock()
    c.transfer_engine = None
    assert c._warm_buffer() is None


def test_a_stride_in_kib_takes_the_place_of_the_mib_one(monkeypatch):
    monkeypatch.setenv("ATOM_PD_WARM_SWEEP_MIB", "2")
    monkeypatch.setenv("ATOM_PD_WARM_SWEEP_KIB", "64")
    meta = SimpleNamespace(block_base_addrs=[0], block_bpb=[1 << 20], num_blocks=1)
    eng = Engine()
    _connector()._sweep_peer_pool(
        eng, "peer", meta, SimpleNamespace(data_ptr=lambda: 1)
    )
    assert [a for _, addrs, _ in eng.reads for a in addrs] == [
        i << 16 for i in range(16)
    ]
