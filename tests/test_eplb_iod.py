# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for canonical-order EPLB migration of #8728 IOD-local weights."""

from types import SimpleNamespace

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


SHAPES = [
    # Even columns (NC=4, KA=4): balanced domain runs.
    (4, 1024, 512),
    # Odd middle column (NC=5, KA=4 -> cdom=[0,0,-1,1,1]): split column.
    (8, 1280, 512),
    # DeepSeek-V4.1-Flash W13 shape (NC=18 -> split tail).
    (2, 4608, 5120),
    # DeepSeek-V4.1-Flash W2 shape (NC=20 -> balanced).
    (4, 5120, 2304),
]


def _modules():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_ops import eplb, eplb_iod
    return eplb, eplb_iod


def _raw(num_experts, num_rows, depth, seed=0):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randint(
        256, (num_experts, num_rows, depth // 2), dtype=torch.uint8, generator=gen
    )
    scale = torch.randint(
        256, (num_experts, num_rows // 32, depth), dtype=torch.uint8, generator=gen
    )
    return weight, scale


def _layer(raw, loc, seed):
    """A layer whose W13 is IOD-placed by ``loc``; W2 stays a plain layout."""
    w13, s13 = (t.clone() for t in raw)
    loc.place(w13, s13, seed=seed)
    w2 = torch.arange(raw[0].shape[0] * 64, dtype=torch.float32).view(-1, 8, 8)
    return SimpleNamespace(
        w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=None
    )


def _placed(raw, perm, seed):
    expected = [t[perm].clone() for t in raw]
    _Aiter8728Locality().place(*expected, seed=seed)
    return expected


@pytest.mark.parametrize("num_experts,num_rows,depth", SHAPES)
def test_iod_slots_move_experts_between_placements(num_experts, num_rows, depth):
    _, eplb_iod = _modules()
    raw = _raw(num_experts, num_rows, depth)
    src_loc, dst_loc = _Aiter8728Locality(), _Aiter8728Locality()
    src_layer, dst_layer = _layer(raw, src_loc, 11), _layer(raw, dst_loc, 23)
    src = eplb_iod.iod_expert_slots(src_layer, num_experts, src_loc)
    dst = eplb_iod.iod_expert_slots(dst_layer, num_experts, dst_loc)
    before = [t.clone() for t in src]

    # Both placements read every expert in the same canonical form.
    for slot in range(num_experts):
        for a, b in zip(src.read(slot), dst.read(slot)):
            assert torch.equal(a, b)
    assert all(torch.equal(a, b) for a, b in zip(before, src))

    perm = [num_experts - 1 - i for i in range(num_experts)]
    for slot, peer in enumerate(perm):
        dst.write(slice(slot, slot + 1), [t.unsqueeze(0) for t in src.read(peer)])

    w13, s13 = _placed(raw, perm, seed=23)
    assert torch.equal(dst_layer.w13_weight, w13)
    assert torch.equal(dst_layer.w13_weight_scale, s13)
    assert torch.equal(dst_layer.w2_weight, src_layer.w2_weight[perm])


def test_iod_slots_write_touches_only_written_slots():
    _, eplb_iod = _modules()
    raw = _raw(8, 1280, 512, seed=1)
    loc = _Aiter8728Locality()
    layer = _layer(raw, loc, 5)
    slots = eplb_iod.iod_expert_slots(layer, 8, loc)
    new = _raw(8, 1280, 512, seed=2)
    new_loc = _Aiter8728Locality()
    new_slots = eplb_iod.iod_expert_slots(_layer(new, new_loc, 9), 8, new_loc)

    slots.write(
        slice(2, 4), [torch.stack(t) for t in zip(*map(new_slots.read, (2, 3)))]
    )

    mixed = [t.clone() for t in raw]
    for t, n in zip(mixed, new):
        t[2:4] = n[2:4]
    _Aiter8728Locality().place(*mixed, seed=5)
    assert torch.equal(layer.w13_weight, mixed[0])
    assert torch.equal(layer.w13_weight_scale, mixed[1])


class _LocalOnlyCommunicator:
    needs_recv_rows = False

    def set_stream(self, stream):
        pass

    def set_transfer_context(self, **kwargs):
        pass

    def add_send(self, *args):
        raise AssertionError("single-rank migration must not send")

    def add_recv(self, *args):
        raise AssertionError("single-rank migration must not receive")

    def execute(self):
        pass


def test_migrate_and_commit_chunk_moves_iod_slots():
    eplb, eplb_iod = _modules()
    raw = _raw(8, 1280, 512, seed=3)
    loc = _Aiter8728Locality()
    layer = _layer(raw, loc, 17)
    slots = eplb_iod.iod_expert_slots(layer, 8, loc)
    w2_before = layer.w2_weight.clone()
    perm = [7, 1, 0, 5, 3, 2, 6, 4]
    meta = lambda p2l: SimpleNamespace(
        num_logical_experts=8, physical_to_logical_map=torch.tensor([p2l])
    )
    updated = []
    live_meta = SimpleNamespace(update=lambda new_meta, ids, **kw: updated.append(ids))

    eplb.migrate_and_commit_chunk(
        layer_ids=[0],
        old_meta=meta(list(range(8))),
        new_meta=meta(perm),
        expert_weights_of_layer={0: slots},
        temp_buffers=[torch.empty_like(t) for t in slots],
        nnodes=1,
        rank=0,
        live_meta=live_meta,
        communicator=_LocalOnlyCommunicator(),
    )

    assert updated == [[0]]
    w13, s13 = _placed(raw, perm, seed=17)
    assert torch.equal(layer.w13_weight, w13)
    assert torch.equal(layer.w13_weight_scale, s13)
    assert torch.equal(layer.w2_weight, w2_before[perm])


def test_iod_expert_slots_none_when_not_placed():
    _, eplb_iod = _modules()
    w13, s13 = _raw(4, 1024, 512)
    layer = SimpleNamespace(
        w13_weight=w13, w13_weight_scale=s13, w2_weight=w13, w2_weight_scale=s13
    )
    assert eplb_iod.iod_expert_slots(layer, 4, _Aiter8728Locality()) is None


def test_expert_weight_views_keeps_method_slots():
    eplb, eplb_iod = _modules()
    raw = _raw(4, 1024, 512)
    loc = _Aiter8728Locality()
    layer = _layer(raw, loc, 7)
    slots = eplb_iod.iod_expert_slots(layer, 4, loc)
    layer.quant_method = SimpleNamespace(get_eplb_weight_views=lambda _: slots)
    assert eplb.EPLBManager.expert_weight_views(layer, 4) is slots


def test_allow_flydsl_relayout_policy_guards():
    _, eplb_iod = _modules()

    def check(*, triton=False, inplace=False, preload="off", rapid=False):
        return eplb_iod.allow_flydsl_relayout(
            use_triton_decode=triton,
            has_inplace_expert_reader=inplace,
            preload_mode=preload,
            enable_rapidserve=rapid,
        )

    assert check() is True
    assert check(triton=True) is False
    assert check(inplace=True) is False
    assert check(preload="daemon") is False
    assert check(rapid=True) is False
