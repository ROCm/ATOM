# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`dspark_fused_prep` writes what the torch chains it replaced write, bit for
bit: the block pass's ring metadata against `dspark_ring_reference`, the
context tag write against its `index_copy_`, the K/V saturation against two
clamps. Needs a GPU, or a CPU run under ``TRITON_INTERPRET=1`` (set before
import)."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if torch.cuda.is_available():
    DEV = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEV = "cpu"
else:
    pytest.skip("needs a GPU or TRITON_INTERPRET=1", allow_module_level=True)

import dspark_ring_reference as ring_ref

from atom.spec_decode.dspark_fused_prep import (
    ring_block_meta,
    saturate_kv,
    write_ring_tags,
)
from atom.spec_decode.dspark_window_ring import window_table_cols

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
    ring_block_meta(
        row_slots, anchors, positions, slots, sched, tags, store, W, E, tb, ln
    )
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
            ring_block_meta(
                row_slots, anchors, positions, slots, 3, tags, store, w, 1, tb, ln
            )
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


def test_ring_block_meta_refuses_a_ring_the_window_overlaps():
    T, R = 5, W + 3  # < W + T - 1
    store = torch.full((R + 1,), -1, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="ring of"):
        ring_block_meta(
            torch.zeros(1, dtype=torch.int32, device=DEV),
            torch.zeros(1, dtype=torch.int64, device=DEV),
            torch.zeros(1, T, dtype=torch.int64, device=DEV),
            torch.zeros(1, T, dtype=torch.int64, device=DEV),
            1,
            store[:R].view(1, R),
            store,
            W,
            1,
            torch.zeros(T, 4, dtype=torch.int32, device=DEV),
            torch.zeros(T, dtype=torch.int32, device=DEV),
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
    gk, gv = saturate_kv(k, v, fmax)
    assert gk.shape == wk.shape and gv.shape == wv.shape
    assert gk.is_contiguous() and gv.is_contiguous()
    assert torch.equal(torch.isnan(gk), torch.isnan(wk))
    for w, x in ((wk, gk), (wv, gv)):
        w, x = w.cpu(), x.cpu()
        ok = ~torch.isnan(w)
        assert torch.equal(w[ok].view(torch.int16), x[ok].view(torch.int16))


def test_ring_block_meta_refuses_mismatched_rows():
    T, R = 5, W + 64
    store = torch.full((R + 1,), -1, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="ring block of 2 x 5"):
        ring_block_meta(
            torch.zeros(2, dtype=torch.int32, device=DEV),
            torch.zeros(1, dtype=torch.int64, device=DEV),  # one anchor for two rows
            torch.zeros(2, T, dtype=torch.int64, device=DEV),
            torch.zeros(2, T, dtype=torch.int64, device=DEV),
            2,
            store[:R].view(1, R),
            store,
            W,
            E,
            torch.zeros(2 * T, window_table_cols(W, E), dtype=torch.int32, device=DEV),
            torch.zeros(2 * T, dtype=torch.int32, device=DEV),
        )
