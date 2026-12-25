# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for canonical-order EPLB migration of #8728 IOD-local weights."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch


class _Aiter8728Locality:
    """Exact pure-CPU stand-in for ROCm/aiter#8728's ``iod_locality`` layout.

    Mirrors ``aiter.ops.flydsl.iod_locality`` constants and phase-table math
    (``Layout``, ``granule_bit``, ``table``, ``_scatter``, ``unit_offsets``,
    ``lookup``) so CPU tests validate byte-for-byte parity without a GPU or
    installed AITER build.
    """

    GRAN = 16384
    PAGE = 2 << 20
    PAIRS_PER_PAGE = PAGE // GRAN // 2
    UNIT_N = 256
    UNIT_K = 128
    ROWS = UNIT_N // 16
    SUPERS = UNIT_N // 32
    ROW_B = UNIT_K * 8
    SC_ROW_B = UNIT_K
    SC_UNIT = SUPERS * SC_ROW_B
    SC_PER_GRAN = GRAN // SC_UNIT
    GROUP = 4
    ENTRY = 16

    def __init__(self):
        self._placed = {}

    @classmethod
    def column_domains(cls, nc: int, group: int = GROUP):
        group = max(1, min(group, nc))
        dom = (np.arange(nc) // group) & 1
        full = nc // group
        tail0 = (full - 1) * group if full % 2 else full * group
        tail = nc - tail0
        if tail:
            half = tail // 2
            dom[tail0 : tail0 + half] = 0
            dom[tail0 + tail - half :] = 1
            if tail % 2:
                dom[tail0 + half] = -1
        return dom

    @classmethod
    def granule_bit(cls, d, g, phase, q0):
        q = np.asarray(g) + q0
        k = q % cls.PAIRS_PER_PAGE
        ph = phase[np.minimum(q // cls.PAIRS_PER_PAGE, phase.size - 1)]
        return (np.asarray(d) ^ ph ^ (k >> 2) ^ (k >> 5)) & 1

    @classmethod
    def _run_bits(cls, d, g0, n, phase, q0):
        j = np.arange(64)
        g0, n = np.asarray(g0)[..., None], np.asarray(n)[..., None]
        bits = cls.granule_bit(d, np.maximum(g0, 0) + j, phase, q0).astype(np.uint64)
        bits = np.where((j < n) & (g0 >= 0), bits, np.uint64(0))
        return (bits << j.astype(np.uint64)).sum(-1, dtype=np.uint64)

    @classmethod
    def _layout(cls, num_experts: int, num_rows: int, depth: int):
        nc = num_rows // cls.UNIT_N
        ka = depth // cls.UNIT_K
        cdom = cls.column_domains(nc, cls.GROUP)
        a = np.arange(ka)
        dom = np.where(cdom[:, None] >= 0, cdom[:, None], a[None, :] & 1)
        dom = np.broadcast_to(dom, (num_experts, nc, ka)).reshape(-1)
        lu = np.empty_like(dom)
        for d in range(2):
            sel = dom == d
            lu[sel] = np.arange(int(sel.sum()))
        dom = dom.reshape(num_experts, nc, ka)
        lu = lu.reshape(num_experts, nc, ka)
        per_domain = int((dom == 0).sum())
        order = np.empty((2, per_domain), dtype=np.int64)
        order[dom.reshape(-1), lu.reshape(-1)] = np.arange(dom.size)
        starts = np.full((num_experts, nc, 2), -1, dtype=np.int64)
        for d in range(2):
            m = dom == d
            first = np.take_along_axis(lu, np.argmax(m, 2)[..., None], 2)[..., 0]
            starts[..., d] = np.where(m.any(2), first, -1)
        return nc, ka, cdom, dom, order, starts

    def place(self, weight: torch.Tensor, scale: torch.Tensor, seed: int):
        rng = np.random.default_rng(seed)
        num_experts, num_rows, packed_cols = weight.shape
        depth = packed_cols * 2
        nc, ka, cdom, dom, order, starts = self._layout(num_experts, num_rows, depth)

        b_pages = weight.nbytes // self.PAGE + 2
        s_pages = scale.nbytes // self.PAGE + 2
        b_phase = rng.integers(0, 2, size=b_pages, dtype=np.int64)
        s_phase = rng.integers(0, 2, size=s_pages, dtype=np.int64)
        qb = int(rng.integers(0, self.PAIRS_PER_PAGE))
        qs = int(rng.integers(0, self.PAIRS_PER_PAGE))

        idx = [
            [torch.from_numpy(i) for i in np.unravel_index(o, dom.shape)] for o in order
        ]
        for tensor, rows, row_b, q0, ph in (
            (weight, self.ROWS, self.ROW_B, qb, b_phase),
            (scale, self.SUPERS, self.SC_ROW_B, qs, s_phase),
        ):
            view = tensor.view(num_experts, nc, rows, ka, row_b)
            units = tensor.new_empty((2, order.shape[1], rows, row_b))
            for d, (e, c, a) in enumerate(idx):
                units[d] = view[e, c, :, a, :]
            flat_units = units.view(2, -1, self.GRAN)
            g = np.arange(flat_units.shape[1])
            dg = tensor.view(-1, self.GRAN)
            for d in range(2):
                ids = torch.from_numpy(2 * g + self.granule_bit(d, g, ph, q0))
                dg[ids] = flat_units[d]

        tab = np.zeros((num_experts, nc, self.ENTRY), dtype=np.uint32)
        tab[..., 0:2] = starts.astype(np.uint32)
        tab[..., 2] = (cdom < 0).astype(np.uint32)[None, :]
        for d in range(2):
            n = (dom == d).sum(2)
            bm = self._run_bits(d, starts[..., d], n, b_phase, qb)
            tab[..., 4 + 2 * d] = (bm & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            tab[..., 5 + 2 * d] = (bm >> np.uint64(32)).astype(np.uint32)
            s0 = np.where(
                starts[..., d] >= 0, starts[..., d] * self.SC_UNIT // self.GRAN, -1
            )
            s1 = ((starts[..., d] + n) * self.SC_UNIT - 1) // self.GRAN
            sm = self._run_bits(d, s0, s1 - s0 + 1, s_phase, qs)
            tab[..., 8 + d] = sm.astype(np.uint32)

        table_tensor = torch.from_numpy(
            np.ascontiguousarray(tab.view(np.int32)).reshape(-1)
        )
        self._placed[weight.data_ptr()] = (table_tensor, scale, num_rows, depth)
        return table_tensor

    def is_placed(self, weight: torch.Tensor) -> bool:
        return weight.data_ptr() in self._placed

    def lookup(self, weight, scale, num_rows, depth, tile_n, tile_k):
        hit = self._placed.get(weight.data_ptr())
        if hit is None:
            return None, 0, 0
        tab, placed_scale, pn, pk = hit
        assert placed_scale.data_ptr() == scale.data_ptr()
        assert (pn, pk) == (num_rows, depth)
        return tab, 1, self.GROUP


@pytest.mark.parametrize(
    "num_experts,num_rows,depth",
    [
        # Even columns (NC=4, KA=4): balanced domain runs (E*NC*KA=64, fits 32).
        (4, 1024, 512),
        # Odd middle column (NC=5, KA=4 -> cdom=[0,0,-1,1,1]): exercises split column (E*NC*KA=160).
        (8, 1280, 512),
        # Real DeepSeek-V4.1-Flash W13 shape (NC=18 -> split tail) at E=2 (E*NC*KA=1440).
        (2, 4608, 5120),
        # Real DeepSeek-V4.1-Flash W2 shape (NC=20 -> balanced) at E=4 (E*NC*KA=1440).
        (4, 5120, 2304),
    ],
)
def test_iod_transfer_8728_layout(num_experts, num_rows, depth):
    from atom.model_ops import eplb_iod

    original = [
        torch.randint(256, (num_experts, num_rows, depth // 2), dtype=torch.uint8),
        torch.randint(256, (num_experts, num_rows // 32, depth), dtype=torch.uint8),
    ]
    permutation = [num_experts - 1 - i for i in range(num_experts)]

    src_loc = _Aiter8728Locality()
    dst_loc = _Aiter8728Locality()

    staged = []
    dst_pair = None
    dst_before = None
    for loc, seed in ((src_loc, 11), (dst_loc, 23)):
        pair = [tensor.clone() for tensor in original]
        loc.place(*pair, seed=seed)
        maps = eplb_iod.migration_maps(loc, *pair)
        for tensor in pair:
            tensor._eplb_iod_map = maps[tensor.data_ptr()]
        buffers = [torch.empty_like(tensor) for tensor in pair]
        before = [tensor.clone() for tensor in pair]
        eplb_iod.reorder(pair, buffers, restore=False, stream=None)
        # Unpacking must never mutate live serving weights.
        assert all(torch.equal(left, right) for left, right in zip(before, pair))
        staged.append(buffers)
        dst_pair = pair
        dst_before = before

    # Both ranks must produce byte-identical canonical staging buffers despite
    # independent physical page phases and page offsets.
    assert all(torch.equal(s, d) for s, d in zip(*staged))

    # Simulate cross-rank expert P2P transfer on canonical staging buffers.
    for src_buf, dst_buf in zip(*staged):
        dst_buf.copy_(src_buf[permutation])
    assert all(torch.equal(left, right) for left, right in zip(dst_before, dst_pair))

    # Republish into destination rank's IOD layout and compare byte-for-byte
    # against fresh #8728 placement on the permuted raw weights.
    eplb_iod.reorder(dst_pair, staged[1], restore=True, stream=None)
    actual = [tensor.clone() for tensor in dst_pair]

    expected = [raw[permutation].clone() for raw in original]
    _Aiter8728Locality().place(*expected, seed=23)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))


def test_reorder_rejects_aliased_staging():
    from atom.model_ops import eplb_iod

    tensor = torch.zeros((2, 256, 64), dtype=torch.uint8)
    with pytest.raises(ValueError, match="cannot alias"):
        eplb_iod.reorder([tensor], [tensor], restore=False, stream=None)


def test_migrate_and_commit_chunk_uses_iod_staging():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_ops import eplb, eplb_iod

    loc = _Aiter8728Locality()
    raw_w = torch.randint(256, (8, 1280, 256), dtype=torch.uint8)
    raw_s = torch.randint(256, (8, 1280 // 32, 512), dtype=torch.uint8)
    pair = [raw_w.clone(), raw_s.clone()]
    loc.place(*pair, seed=17)
    maps = eplb_iod.migration_maps(loc, *pair)
    for tensor in pair:
        tensor._eplb_iod_map = maps[tensor.data_ptr()]

    temp = [torch.empty_like(t) for t in pair]
    staging = [torch.empty_like(t) for t in pair]
    live_meta = SimpleNamespace(updated=[])
    live_meta.update = lambda new_meta, ids: live_meta.updated.append((new_meta, ids))
    perm = [7, 1, 0, 5, 3, 2, 6, 4]

    def fake_migrate(**kwargs):
        layer_id = kwargs["layer_ids"][0]
        src = kwargs["expert_weights_of_layer"][layer_id]
        for tb, sb in zip(kwargs["temp_buffers"], src):
            tb.copy_(sb[perm])
        return {layer_id: "fake_plan"}

    def fake_move_from_buffer(plan, temp_buffers, dest_weights):
        assert plan == "fake_plan"
        for dw, tb in zip(dest_weights, temp_buffers):
            dw.copy_(tb)

    with (
        mock.patch.object(eplb, "migrate_experts_chunk", side_effect=fake_migrate),
        mock.patch.object(eplb, "move_from_buffer", side_effect=fake_move_from_buffer),
    ):
        eplb.migrate_and_commit_chunk(
            layer_ids=[0],
            old_meta="old",
            new_meta="new",
            expert_weights_of_layer={0: pair},
            temp_buffers=temp,
            nnodes=1,
            rank=0,
            live_meta=live_meta,
            communicator=SimpleNamespace(),
            iod_staging=staging,
        )

    assert live_meta.updated == [("new", [0])]
    expected = [raw_w[perm].clone(), raw_s[perm].clone()]
    _Aiter8728Locality().place(*expected, seed=17)
    assert all(torch.equal(a, e) for a, e in zip(pair, expected))


def test_expert_weight_views_refuses_unmapped_iod_weight_and_accepts_mapped():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_ops import eplb, eplb_iod

    loc = _Aiter8728Locality()
    w13 = torch.randint(256, (4, 1024, 256), dtype=torch.uint8)
    s13 = torch.randint(256, (4, 1024 // 32, 512), dtype=torch.uint8)
    w2 = torch.randint(256, (4, 1024, 256), dtype=torch.uint8)
    s2 = torch.randint(256, (4, 1024 // 32, 512), dtype=torch.uint8)
    loc.place(w13, s13, seed=5)
    loc.place(w2, s2, seed=7)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
            self.w13_weight_scale = torch.nn.Parameter(s13, requires_grad=False)
            self.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
            self.w2_weight_scale = torch.nn.Parameter(s2, requires_grad=False)

    layer = _Layer()
    # ATOM#3882 compatibility: placed weights without migration maps must be refused.
    with mock.patch.object(eplb_iod, "is_iod_placed", side_effect=loc.is_placed):
        with pytest.raises(RuntimeError, match="cannot migrate IOD-placed"):
            eplb.EPLBManager.expert_weight_views(layer, 4)

        # Once migration maps are registered, views are returned with maps attached.
        layer._eplb_iod_maps = {}
        layer._eplb_iod_maps.update(eplb_iod.migration_maps(loc, w13, s13))
        layer._eplb_iod_maps.update(eplb_iod.migration_maps(loc, w2, s2))
        views = eplb.EPLBManager.expert_weight_views(layer, 4)
        assert len(views) == 4
        assert all(hasattr(v, "_eplb_iod_map") for v in views)


def test_allow_flydsl_relayout_policy_guards():
    from atom.model_ops.eplb_iod import allow_flydsl_relayout

    def check(
        *,
        triton=False,
        inplace=False,
        preload="off",
        rapid=False,
        eplb=False,
        mori_v2=True,
        use_async=False,
    ):
        return allow_flydsl_relayout(
            use_triton_decode=triton,
            has_inplace_expert_reader=inplace,
            preload_mode=preload,
            enable_rapidserve=rapid,
            eplb_enable=eplb,
            mori_v2=mori_v2,
            eplb_use_async=use_async,
        )

    assert check() is True
    assert check(triton=True) is False
    assert check(inplace=True) is False
    assert check(preload="daemon") is False
    assert check(rapid=True) is False
    # EPLB: allowed with synchronous MoRI v2, denied without MoRI v2 or with async worker.
    assert check(eplb=True, mori_v2=True, use_async=False) is True
    assert check(eplb=True, mori_v2=False, use_async=False) is False
    assert check(eplb=True, mori_v2=True, use_async=True) is False
