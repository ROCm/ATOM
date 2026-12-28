# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`dspark_fused_prep` writes what the torch chains it replaced write, bit for
bit, a NaN's payload aside: the block pass's ring metadata against
`dspark_ring_reference`, the context tag write against its `index_copy_`, the
K/V saturation against two clamps (NaN where they give NaN)."""

from __future__ import annotations

import dspark_ring_reference as ring_ref
import pytest
import torch

from atom.spec_decode.dspark_fused_prep import (
    ring_block_launch,
    ring_block_meta,
    saturate_kv,
    saturate_kv_block,
    write_ring_tags,
)
from atom.spec_decode.dspark_window_ring import window_table_cols

DEV = "cuda"

W, E = 2048, 64


def _ring(T, slots_total, row_slots, anchors, seed, holes):
    R = -(-(W + E + 2 * T) // E) * E  # `DraftWindow.ring_tokens`'s bound
    g = torch.Generator().manual_seed(seed)
    # other slots hold other requests' tags; -1 is "never written"
    tags = torch.randint(-1, 400_000, (slots_total, R), generator=g, dtype=torch.int32)
    for j, (s, a) in enumerate(zip(row_slots.tolist(), anchors.tolist())):
        if s < 0:
            continue
        p = torch.arange(max(0, a + 1 - R), a + 1)
        tags[s, p % R] = p.to(torch.int32)
        if holes and j % 2 == 0:
            h = torch.arange(max(0, a + 2 - W) + 5, max(0, a + 2 - W) + 140)
            tags[s, h % R] = -1
        if holes and j % 3 == 1:
            tags[s, a % R] = -1  # the anchor's own key
    store = torch.cat([tags.view(-1), torch.tensor([-5], dtype=torch.int32)])
    return R, store


def _torch_chain(row_slots, anchors, positions, sched, store, tags, slots, tb, ln):
    """`KimiK3DSparkGQASWA.prepare_ring_block` as it ran unfused."""
    R = tags.shape[1]
    ring_ref.ring_block_slots(row_slots, positions, sched, R, slots)
    dump = store.shape[0] - 1
    store.index_fill_(0, torch.where(slots >= 0, slots, dump).view(-1), -1)
    avail = ring_ref.ring_window_avail(tags, row_slots, anchors, W)
    ring_ref.fill_ring_rows(row_slots, positions, avail, sched, W, E, R // E, tb, ln)


def _meta(row_slots, anchors, positions, slots, sched, tags, store, w, e, tb, ln):
    """`ring_block_meta` as a read runs it: the launch decided at the bind."""
    T = positions.shape[1]
    launch = ring_block_launch(T, tags, store, w, e, tb, ln)
    ring_block_meta(row_slots, anchors, positions, slots, sched, store, tb, ln, launch)


@pytest.mark.parametrize("T", [5, 8])
@pytest.mark.parametrize("mode", ["long", "short", "hole", "pads"])
def test_ring_block_meta_matches_the_torch_chain(T, mode):
    seed = T * 10 + len(mode)
    g = torch.Generator().manual_seed(seed)
    slots_total, bs = 9, 6
    row_slots = torch.randperm(slots_total, generator=g)[:bs].to(torch.int32)
    if mode == "short":
        anchors = torch.randint(0, 3 * W // 2, (bs,), generator=g)
        anchors[0] = 0
    else:
        anchors = torch.randint(4 * W, 300_000, (bs,), generator=g)
    sched = bs
    if mode == "pads":
        sched = 3
        row_slots[1] = -1  # a real row without a slot
        row_slots[3:] = -1  # pad rows
        row_slots[5] = row_slots[0]  # a pad row that reads a live ring
        anchors[3:] = 0
    R, store0 = _ring(T, slots_total, row_slots, anchors, seed, mode == "hole")
    ncol = window_table_cols(W, E)
    anchors = anchors.to(DEV)
    row_slots = row_slots.to(DEV)
    positions = anchors.view(-1, 1) + 1 + torch.arange(T, device=DEV).view(1, T)

    def bufs():
        store = store0.clone().to(DEV)
        tags = store[: slots_total * R].view(slots_total, R)
        i32 = {"dtype": torch.int32, "device": DEV}
        return (
            store,
            tags,
            torch.full((bs, T), 77, dtype=torch.int64, device=DEV),
            torch.full(((bs + 2) * T, ncol), 77, **i32),  # rows past bs untouched
            torch.full(((bs + 2) * T,), 77, **i32),
        )

    want = bufs()
    _torch_chain(row_slots, anchors, positions, sched, *want)
    got = bufs()
    store, tags, slots, tb, ln = got
    _meta(row_slots, anchors, positions, slots, sched, tags, store, W, E, tb, ln)
    for name, w, x in zip(("tag_store", "tags", "slots", "tables", "lens"), want, got):
        if name == "tag_store":  # the dump element is write-only
            w, x = w[:-1], x[:-1]
        assert torch.equal(w.cpu(), x.cpu()), name
    if mode == "hole":  # the holes reach the read: some row starts past its window
        first = (positions - W + 1).clamp(min=0)
        assert (
            want[4][: bs * T].view(bs, T).cpu() < (positions - first + 1).cpu()
        ).any()


@pytest.mark.parametrize("seed", range(20))
def test_ring_block_meta_at_the_tightest_ring(seed):
    """R = W + T - 1 with one-token pages: the window's keys and the block rows
    fill the ring exactly, so a read-before-clear reorder would show here."""
    w, T, R, slots_total, bs = 10, 3, 12, 4, 4
    g = torch.Generator().manual_seed(seed)
    row_slots = torch.randperm(slots_total, generator=g)[:bs].to(torch.int32)
    row_slots[3] = -1
    anchors = torch.randint(0, 40, (bs,), generator=g)
    tags0 = torch.randint(-1, 40, (slots_total, R), generator=g, dtype=torch.int32)
    for s, a in zip(row_slots.tolist(), anchors.tolist()):
        if s >= 0:
            p = torch.arange(max(0, a + 1 - R), a + 1)
            keep = torch.rand(p.shape, generator=g) > 0.2  # holes
            tags0[s, p[keep] % R] = p[keep].to(torch.int32)
    store0 = torch.cat([tags0.view(-1), torch.tensor([-5], dtype=torch.int32)])
    anchors, row_slots = anchors.to(DEV), row_slots.to(DEV)
    positions = anchors.view(-1, 1) + 1 + torch.arange(T, device=DEV).view(1, T)
    ncol = window_table_cols(w, 1)
    out = []
    for fused in (False, True):
        store = store0.clone().to(DEV)
        tags = store[:-1].view(slots_total, R)
        slots = torch.full((bs, T), 77, dtype=torch.int64, device=DEV)
        tb = torch.full((bs * T, ncol), 77, dtype=torch.int32, device=DEV)
        ln = torch.full((bs * T,), 77, dtype=torch.int32, device=DEV)
        if fused:
            _meta(row_slots, anchors, positions, slots, 3, tags, store, w, 1, tb, ln)
        else:
            ring_ref.ring_block_slots(row_slots, positions, 3, R, slots)
            store.index_fill_(
                0, torch.where(slots >= 0, slots, R * slots_total).view(-1), -1
            )
            avail = ring_ref.ring_window_avail(tags, row_slots, anchors, w)
            ring_ref.fill_ring_rows(row_slots, positions, avail, 3, w, 1, R, tb, ln)
        out.append([x.cpu() for x in (store[:-1], slots, tb, ln)])
    for name, a, b in zip(("tags", "slots", "tables", "lens"), *out):
        assert torch.equal(a, b), name


def _ring_case(T=5, R=W + 64, rows=1, page=E):
    """A ring of ``R`` tokens over one slot, and a block of ``rows`` x ``T``."""
    store = torch.full((R + 1,), -1, dtype=torch.int32, device=DEV)
    i32 = {"dtype": torch.int32, "device": DEV}
    i64 = {"dtype": torch.int64, "device": DEV}
    return {
        "row_slots": torch.zeros(rows, **i32),
        "anchors": torch.zeros(rows, **i64),
        "positions": torch.zeros(rows, T, **i64),
        "slots": torch.zeros(rows, T, **i64),
        "tags": store[:R].view(1, R),
        "store": store,
        "tb": torch.zeros(rows * T, window_table_cols(W, page), **i32),
        "ln": torch.zeros(rows * T, **i32),
    }


@pytest.mark.parametrize(
    "case, match",
    [
        ({"R": W}, "ring of"),  # whole pages, shorter than W + T - 1
        ({"R": W + 65}, "ring of"),  # not a whole number of pages
        ({"tags": "offset"}, "head of tag_store"),
        ({"tags": "whole store"}, "head of tag_store"),  # no dump element
        ({"tags": "strided", "R": 2 * (W + 64)}, "head of tag_store"),
        ({"tb": "strided"}, "row_tables and row_lens"),
        ({"ln": "strided"}, "row_tables and row_lens"),
    ],
)
def test_ring_block_launch_refuses_a_ring_or_buffers_it_cannot_serve(case, match):
    c = _ring_case(R=case.get("R", W + 64))
    R = c["tags"].shape[1]
    if case.get("tags") == "offset":
        c["tags"] = c["store"][1 : R + 1].view(1, R)
    elif case.get("tags") == "whole store":
        c["store"] = c["store"][:R]
        c["tags"] = c["store"].view(1, R)
    elif case.get("tags") == "strided":  # two slots of R / 2, read across
        c["tags"] = c["store"][:R].view(R // 2, 2).t()
    if case.get("tb") == "strided":
        c["tb"] = c["tb"].t().contiguous().t()
    if case.get("ln") == "strided":
        c["ln"] = torch.zeros(2 * c["ln"].numel(), dtype=torch.int32, device=DEV)[::2]
    with pytest.raises(ValueError, match=match):
        ring_block_launch(5, c["tags"], c["store"], W, E, c["tb"], c["ln"])


@pytest.mark.parametrize(
    "bad, match",
    [
        ("anchors", "ring block of 2 x 5"),  # one anchor for two rows
        ("row_slots", "ring block of 2 x 5"),
        ("slots", "ring block of 2 x 5"),
        ("tb", "ring block of 2 x 5"),  # a table short of the block's rows
        ("ln", "ring block of 2 x 5"),
        ("T", "ring block of 2 x 4"),  # not the rows the launch was decided for
        ("strided row_slots", "row_slots must be contiguous"),
        ("strided anchors", "anchors must be contiguous"),
        ("strided positions", "block_positions must be contiguous"),
        ("strided slots", "slots must be contiguous"),
    ],
)
def test_ring_block_meta_refuses_rows_it_cannot_serve(bad, match):
    c = _ring_case(rows=2)
    launch = ring_block_launch(5, c["tags"], c["store"], W, E, c["tb"], c["ln"])
    if bad in ("anchors", "row_slots"):
        c[bad] = c[bad][:1]
    elif bad == "slots":
        c["slots"] = c["slots"][:, :4]
    elif bad in ("tb", "ln"):
        c[bad] = c[bad][:-1]
    elif bad == "T":
        c["positions"], c["slots"] = c["positions"][:, :4], c["slots"][:, :4]
    elif bad in ("strided row_slots", "strided anchors"):  # 1-D, stride 2
        name = bad.split()[1]
        c[name] = torch.zeros(4, dtype=c[name].dtype, device=DEV)[::2]
    else:  # 2-D, column-major
        name = {"strided positions": "positions", "strided slots": "slots"}[bad]
        c[name] = c[name].t().contiguous().t()
    with pytest.raises(ValueError, match=match):
        ring_block_meta(
            c["row_slots"],
            c["anchors"],
            c["positions"],
            c["slots"],
            2,
            c["store"],
            c["tb"],
            c["ln"],
            launch,
        )


def test_tag_write_matches_index_copy():
    g = torch.Generator().manual_seed(7)
    n, size = 300, 5000
    slots = torch.randperm(size - 1, generator=g)[:n].to(torch.int64)
    slots[::7] = -1
    positions = torch.randint(0, 2**31 - 1, (n,), generator=g, dtype=torch.int64)
    store0 = torch.randint(-1, 1000, (size,), generator=g, dtype=torch.int32)
    want = store0.clone()
    ring_ref.write_ring_tags(want, slots, positions)
    got = store0.clone().to(DEV)
    write_ring_tags(got, slots.to(DEV), positions.to(DEV))
    assert torch.equal(want[:-1], got[:-1].cpu())
    write_ring_tags(got, slots[:0].to(DEV), positions[:0].to(DEV))  # no rows


@pytest.mark.parametrize("fmax", [448.0, 240.0])
def test_saturate_kv_matches_two_clamps(fmax):
    g = torch.Generator().manual_seed(int(fmax))
    n, q, kv = 13, 96, 128
    qkv = (torch.randn(n, q + 2 * kv, generator=g) * 400).to(torch.bfloat16)
    qkv[0, q] = 0.0
    qkv[1, q + 1] = -0.0
    qkv[2, q + kv + 2] = fmax
    qkv[3, q + kv + 3] = float("-inf")
    qkv[4, q + 4] = float("nan")
    qkv = qkv.to(DEV)
    _, k, v = qkv.split([q, kv, kv], dim=-1)
    k = k.contiguous().view(n, 2, kv // 2)  # [N, H, D], as a rope may leave it
    wk, wv = k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)
    gk, gv = saturate_kv(k, v, fmax, saturate_kv_block(kv))
    assert gk.shape == wk.shape and gv.shape == wv.shape
    assert gk.is_contiguous() and gv.is_contiguous()
    assert torch.equal(torch.isnan(gk), torch.isnan(wk))
    for w, x in ((wk, gk), (wv, gv)):
        w, x = w.cpu(), x.cpu()
        ok = ~torch.isnan(w)
        assert torch.equal(w[ok].view(torch.int16), x[ok].view(torch.int16))


def test_tag_write_refuses_positions_short_of_its_slots():
    slots = torch.zeros(3, dtype=torch.int64, device=DEV)
    store = torch.zeros(8, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="positions"):
        write_ring_tags(store, slots, slots[:2])


@pytest.mark.parametrize("bad", ["stride", "wide"])
def test_saturate_kv_refuses_rows_it_cannot_read(bad):
    kv = 128
    k = torch.zeros(4, 2 * kv, dtype=torch.bfloat16, device=DEV)
    v = k[:, :kv]
    if bad == "stride":
        k, match = k[:, ::2], "unit last stride"  # [4, kv], last stride 2
    else:
        match = "past"  # a 2 * kv row past a kv-wide block
    with pytest.raises(ValueError, match=match):
        saturate_kv(k, v, 448.0, saturate_kv_block(kv))
