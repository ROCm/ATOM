# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the SWA window checkpoint on Muse Spark's hybrid KV (the unified pool): the windows a finished request leaves for its
conversation's next turn are PAGE units of the paged pool, not retained tails.

The oracle is a fake device with flat memory.  The SWA pool is two regions (a token plane and a derived plane, so that a copy that lands one
of them in the wrong place is caught), the paged pool's units are three regions of other sizes, and the copies the runner issues run as the
real planner and descriptor builder cut them (`swa_window_copy.window_image_geometry`, `window_descriptor`), executed as `memcpy` over the
descriptor rows.  Every forward the test drives checks, for queries of its range, that each position of the window reads the right token
from the page the map points at, which is what a restored page has to satisfy.

Geometry is a parameter (`Geo`): a small one (block 4, window 16) that checks every read, and the two Muse shapes with the block size derived,
not assumed: block 64 (window 2048 = 32 blocks, an image of 92 units, 2.875 units a block's worth of SWA pages) and block 256 (8 blocks, 23
units).  The strides of the fake device keep those ratios (SWA page : PAGE unit), so unit counts, admission and eviction behave as on the node.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig

from atom.model_engine.block_manager import BlockManager
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.swa_window import (
    ADMIT_MULTIPLE,
    HOLD_SLOTS,
    SWA_POOL_CLASS,
    SwaPoolExhausted,
    SwaWindowManager,
    swa_pool_plan,
    window_checkpoint_floor,
)
from atom.model_engine.swa_window_checkpoint import (
    SwaWindowCheckpoints,
    WindowRestoreOp,
    WindowStoreOp,
)
from atom.model_ops.attentions.swa_window_copy import (
    window_descriptor,
    window_image_geometry,
)

NULL = SwaWindowManager.NULL_PAGE


@dataclass(frozen=True)
class Geo:
    name: str
    bs: int  # scheduler block, tokens
    w: int  # window, tokens
    plane: int  # bytes of one SWA page plane (>= bs * 4: an int32 a slot)
    unit: tuple  # the three region strides of a PAGE unit
    plen: int  # prompt tokens of the test conversations
    gen: int  # generated tokens
    chunk: int  # prefill chunk
    read_stride: int  # check every n-th query of a forward (1: all)

    @property
    def back(self):
        return -(-(self.w - 1) // self.bs)

    @property
    def swa_strides(self):
        return np.array([self.plane, self.plane], dtype=np.int64)

    @property
    def unit_strides(self):
        return np.array(self.unit, dtype=np.int64)

    @property
    def image(self):
        return self.back * 2 * self.plane

    @property
    def units(self):
        return -(-self.image // int(self.unit_strides.sum()))

    @property
    def spec(self):
        return PagedStateCheckpointSpec(
            page_unit_bytes=int(self.unit_strides.sum()),
            slot_bytes=self.image,
            image_bytes=self.image,
            layout_id=f"swa-window-test-{self.name}",
        )

    def blocks(self, n):
        """`n` blocks of the small geometry's pool, scaled by the unit count of an image (3 there)."""
        return max(n, n * self.units // 3)

    def pages(self, times_back):
        return times_back * self.back


TINY = Geo("tiny", 4, 16, 16, (24, 8, 16), 50, 23, 16, 1)
B64 = Geo("b64", 64, 2048, 256, (100, 50, 29), 150 * 64 + 2, 10 * 64 + 7, 4096, 32)
B256 = Geo(
    "b256", 256, 2048, 1024, (400, 200, 113), 40 * 256 + 2, 4 * 256 + 7, 4096, 32
)
GEOS = [TINY, B64, B256]


@pytest.fixture(params=GEOS, ids=[g.name for g in GEOS])
def geo(request):
    return request.param


class _Hf:
    model_type = "muse_spark"

    def __init__(self, w):
        self.architectures = ["MuseSparkForConditionalGeneration"]
        self.layer_types = ["sliding_attention", "full_attention"]
        self.sliding_window = w


def make_bm(
    geo, blocks=200, swa_pages=64, ckpt=True, max_num_seqs=4, raw_blocks=None, **kw
) -> BlockManager:
    cfg = MockConfig(
        num_kvcache_blocks=raw_blocks or geo.blocks(blocks),
        kv_cache_block_size=geo.bs,
        enable_prefix_caching=True,
        max_model_len=geo.plen * 4,
        max_num_seqs=max_num_seqs,
        hf_config=_Hf(geo.w),
        kv_cache_dtype="fp8",
        pool_entries={SWA_POOL_CLASS: geo.pages(swa_pages // 4)},
        muse_swa_hybrid_kv=True,
        swa_window_checkpoint_spec=geo.spec if ckpt else None,
        **kw,
    )
    return BlockManager(cfg)


class Device:
    """Fake runner and device memory, flat: SWA pool regions, then the paged pool's unit regions."""

    def __init__(self, geo, swa_pages, units_blocks, raw_blocks=None):
        self.g = geo
        self.swa_pages = geo.pages(swa_pages // 4)
        self.units_blocks = raw_blocks or geo.blocks(units_blocks)
        swa_base = np.zeros(2, dtype=np.int64)
        swa_base[1] = self.swa_pages * geo.plane
        unit_base = np.zeros(3, dtype=np.int64)
        start = int(self.swa_pages * geo.plane * 2)
        for i in range(3):
            unit_base[i] = start
            start += self.units_blocks * int(geo.unit_strides[i])
        self.swa_regions = (swa_base, geo.swa_strides)
        self.page_regions = (unit_base, geo.unit_strides)
        self.mem = np.zeros(start, dtype=np.uint8)
        self.plan = window_image_geometry(
            self.swa_regions, self.page_regions, geo.back, geo.units, geo.image
        )
        self.full = {}
        self.map = {}
        self.reads = 0
        self.copies = 0

    # -- window pool
    def _plane(self, page, plane, slot):
        return int(self.swa_regions[0][plane] + page * self.g.plane + slot * 4)

    def put(self, page, slot, tok):
        a, b = self._plane(page, 0, slot), self._plane(page, 1, slot)
        self.mem[a : a + 4] = np.frombuffer(np.int32(tok).tobytes(), np.uint8)
        self.mem[b : b + 4] = np.frombuffer(np.int32(tok * 3 + 1).tobytes(), np.uint8)

    def get(self, page, slot):
        a, b = self._plane(page, 0, slot), self._plane(page, 1, slot)
        return int(self.mem[a : a + 4].view(np.int32)[0]), int(
            self.mem[b : b + 4].view(np.int32)[0]
        )

    def apply(self, assign):
        if assign is None:
            return
        for b, p in zip(*assign):
            self.map[int(b)] = int(p)

    def write(self, seq, start, end):
        bs = self.g.bs
        toks = seq.token_ids
        for p in range(start, end):
            b = seq.block_table[p // bs]
            self.full.setdefault(b, [None] * bs)[p % bs] = toks[p]
            page = self.map.get(b, 0)
            assert page != 0, f"write of position {p} (block {b}) hit the scratch page"
            self.put(page, p % bs, toks[p])

    def read(self, seq, start, end):
        bs, w = self.g.bs, self.g.w
        toks = seq.token_ids
        queries = list(range(start, end, self.g.read_stride))
        if queries and queries[-1] != end - 1:
            queries.append(end - 1)
        for q in queries:
            for k in range(max(0, q - w + 1), q + 1):
                b = seq.block_table[k // bs]
                page = self.map.get(b, 0)
                assert page != 0, f"query {q}: window position {k} has no page"
                got = self.get(page, k % bs)
                assert got == (
                    toks[k],
                    toks[k] * 3 + 1,
                ), f"query {q}: SWA read of position {k} got {got} want {toks[k]}"
                self.reads += 1

    def forward(self, seq, start, end):
        self.write(seq, start, end)
        self.read(seq, start, end)

    # -- the copies of a batch
    def run(self, ops):
        for group, storing in ((ops.window_stores, True), (ops.window_restores, False)):
            if not group:
                continue
            rows = np.zeros((len(group) * self.plan.num_spans, 3), dtype=np.int64)
            window_descriptor(
                self.plan, self.swa_regions, self.page_regions, group, storing, rows
            )
            for src, dst, length in rows:
                self.mem[dst : dst + length] = self.mem[src : src + length].copy()
            self.copies += len(group)

    def begin(self, bm):
        """A scheduling pass starts: the batch before it has been issued."""
        bm.complete_previous_checkpoint_batch()

    def drain(self, bm):
        """The batch is being built: the ops queued since the last one ride it."""
        ops = bm.take_state_maintenance_ops()
        self.run(ops)
        return ops


def prefill(bm, dev, seq, chunk=None):
    chunk = chunk or dev.g.chunk
    dev.begin(bm)
    n = bm.can_allocate(seq)
    assert n >= 0, "does not fit"
    bm.allocate(seq, n)
    start = seq.num_cached_tokens
    hit = start
    while start < seq.num_prompt_tokens:
        end = min(seq.num_prompt_tokens, start + chunk)
        dev.drain(bm)
        dev.apply(bm.swa_prepare([(seq, start, end)]))
        dev.forward(seq, start, end)
        bm.hash_blocks(seq, end - start, start_tokens=start)
        start = end
        dev.begin(bm)
    return hit


def decode(bm, dev, seq, tokens):
    for t in tokens:
        dev.begin(bm)
        seq.append_token(t)
        bm.may_append(seq)
        n = seq.num_tokens
        dev.drain(bm)
        dev.apply(bm.swa_prepare([(seq, max(0, n - 1 - 8), n + 8)]))
        dev.write(seq, n - 1, n)
        if (n - 1) % max(1, dev.g.read_stride) == 0 or t == tokens[-1]:
            dev.read(seq, n - 1, n)
    bm.hash_decode_blocks(seq, seq.num_tokens, snapshot_step=0)


def turn(bm, dev, seq_factory, tokens, gen, chunk=None):
    seq = seq_factory(tokens, block_size=dev.g.bs)
    hit = prefill(bm, dev, seq, chunk)
    decode(bm, dev, seq, gen)
    # the table goes with the request: what a boundary was filed under is read here
    seq.hashes = [bm.kv.block(b).hash for b in seq.block_table]
    bm.deallocate(seq)
    return seq, hit


def unit_accounting(bm):
    """Every unit is in exactly one place: free, a KV block some request holds, or a checkpoint's."""
    kv = bm.kv
    store = bm.swa_checkpoints.store
    held = [u for r in store.records.values() for u in r.unit_ids]
    assert len(held) == len(set(held)), "a unit belongs to two checkpoints"
    assert set(held) == set(
        kv._raw_unit_owner
    ), "a raw unit has no checkpoint, or the other way round"
    assert not set(held) & kv._free, "a checkpoint's unit is on the free list"
    assert set(held) <= kv._used
    assert all(kv.block(u).ref_count <= 1 for u in held)
    assert len(kv._free) + len(kv._used) == kv.num_usable_blocks


def toks(g, base, n=None):
    return list(range(base, base + (g.plen if n is None else n)))


def gen_of(g, base=2000):
    return list(range(base, base + g.gen))


# --------------------------------------------------------------------------------------------------------------------------------
# new and old behave alike while nothing is evicted
# --------------------------------------------------------------------------------------------------------------------------------
def conversation(bm, dev, seq_factory, turns=3, base=1000):
    """A conversation of `turns` turns, each prompt the previous prompt, its output and some new text: the hits each turn got."""
    g = dev.g
    prompt = toks(g, base)
    hits = []
    for t in range(turns):
        gen = gen_of(g, base + 5000 + 100 * t)
        _, hit = turn(bm, dev, seq_factory, prompt, gen)
        hits.append(hit)
        prompt = prompt + gen + list(range(base + 9000 + 10 * t, base + 9006 + 10 * t))
    return hits


def test_old_and_new_hit_alike_when_the_pool_is_large(seq_factory, geo):
    old, new = make_bm(geo, blocks=400, swa_pages=320, ckpt=False), make_bm(
        geo, blocks=400, swa_pages=320, ckpt=True
    )
    d_old, d_new = Device(geo, 320, 400), Device(geo, 320, 400)
    h_old = conversation(old, d_old, seq_factory)
    h_new = conversation(new, d_new, seq_factory)
    assert h_old == h_new
    assert h_new[1] > 0 and h_new[2] > h_new[1]
    # nothing was evicted, so the windows were found in the pool and nothing was restored
    assert new.swa.window_restores == 0
    assert new.swa.gate_zero == old.swa.gate_zero
    assert d_old.reads == d_new.reads
    unit_accounting(new)


def test_a_finished_request_files_two_checkpoints_and_keeps_no_tail(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=400), Device(geo, 64, 400)
    s, _ = turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    assert bm.swa.num_retained == 0 and bm.swa.stats()["retained_groups"] == 0
    # begun by the drain of the next batch, findable one batch after that
    assert bm.swa_checkpoints.store.hash_to_checkpoint == {}
    ops = dev.drain(bm)
    assert len(ops.window_stores) == 2 and not ops.window_restores
    for op in ops.window_stores:
        assert len(op.unit_ids) == geo.units and len(op.pages) == geo.back
        assert op.total_bytes == geo.image
    assert bm.swa_checkpoints.store.hash_to_checkpoint == {}
    dev.begin(bm)
    st = bm.swa_checkpoints.stats()
    assert (
        st["ckpt_ready"] == 2
        and st["ckpt_kept"] == 2
        and st["ckpt_units"] == 2 * geo.units
    )
    unit_accounting(bm)
    pb = geo.plen // geo.bs
    n_pub = (geo.plen + geo.gen) // geo.bs
    assert pb != n_pub
    assert bm.swa_checkpoints.contains(s.hashes[pb - 1])
    assert bm.swa_checkpoints.contains(s.hashes[n_pub - 1])


def test_duplicate_boundary_is_not_stored_twice(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=400), Device(geo, 64, 400)
    p = toks(geo, 1000)
    turn(bm, dev, seq_factory, p, [])
    dev.drain(bm)
    dev.begin(bm)
    assert bm.swa_checkpoints.stats()["ckpt_ready"] == 1
    turn(bm, dev, seq_factory, p, [])
    dev.drain(bm)
    dev.begin(bm)
    st = bm.swa_checkpoints.stats()
    assert st["ckpt_ready"] == 1 and st["ckpt_duplicate"] >= 1
    unit_accounting(bm)


# --------------------------------------------------------------------------------------------------------------------------------
# a hit whose window left the pool restores it
# --------------------------------------------------------------------------------------------------------------------------------
def churn(bm, dev, seq_factory, n, base=50000):
    """`n` unrelated requests: they take every page the pool can spare, and the cold ones are the first to go."""
    g = dev.g
    for i in range(n):
        turn(
            bm,
            dev,
            seq_factory,
            toks(g, base + 1000 * i, g.plen + 10),
            list(range(7, 12)),
        )


def test_a_window_the_pool_gave_up_comes_back_from_its_checkpoint(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    p1, g1 = toks(geo, 1000), gen_of(geo)
    turn(bm, dev, seq_factory, p1, g1)
    dev.drain(bm)
    dev.begin(bm)
    churn(bm, dev, seq_factory, 6)
    # the first conversation's pages are gone from the pool ...
    assert bm.swa.cold_evicted > 0
    s2 = seq_factory(p1 + g1 + [3000 + i for i in range(6)], block_size=geo.bs)
    before = bm.swa.window_restores
    hit = prefill(bm, dev, s2)
    # ... its hit is the output end, restored; every read of the window checked the bytes (`Device.read`)
    assert hit == ((geo.plen + geo.gen) // geo.bs) * geo.bs
    assert bm.swa.window_restores == before + 1
    assert dev.copies >= 3
    decode(bm, dev, s2, [4000, 4001, 4002])
    bm.deallocate(s2)
    dev.drain(bm)
    dev.begin(bm)
    unit_accounting(bm)


def test_restored_window_is_byte_exact(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    p1 = toks(geo, 1000)
    s1, _ = turn(bm, dev, seq_factory, p1, [])
    k = geo.plen // geo.bs
    nb = geo.back
    ids = list(s1.block_table[:k])
    pages = [bm.swa._page_of.get(b) for b in ids[k - nb : k]]
    assert all(p is not None for p in pages)
    plane = geo.plane
    original = [
        dev.mem[dev._plane(p, 0, 0) : dev._plane(p, 0, 0) + plane].copy() for p in pages
    ]
    original_b = [
        dev.mem[dev._plane(p, 1, 0) : dev._plane(p, 1, 0) + plane].copy() for p in pages
    ]
    dev.drain(bm)
    dev.begin(bm)
    churn(bm, dev, seq_factory, 6)
    assert all(b not in bm.swa._page_of for b in ids[k - nb : k])
    s2 = seq_factory(p1 + [9, 8, 7, 6], block_size=geo.bs)
    dev.begin(bm)
    n = bm.can_allocate(s2)
    bm.allocate(s2, n)
    assert s2.num_cached_tokens == k * geo.bs
    dev.drain(bm)
    new_pages = [bm.swa._page_of[s2.block_table[i]] for i in range(k - nb, k)]
    for old, new, o, ob in zip(pages, new_pages, original, original_b):
        got = dev.mem[dev._plane(new, 0, 0) : dev._plane(new, 0, 0) + plane]
        got_b = dev.mem[dev._plane(new, 1, 0) : dev._plane(new, 1, 0) + plane]
        assert (got == o).all() and (got_b == ob).all()


def test_restore_keeps_the_pages_the_pool_still_has(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    s1, _ = turn(bm, dev, seq_factory, toks(geo, 1000), [])
    dev.drain(bm)
    dev.begin(bm)
    swa = bm.swa
    k, nb = geo.plen // geo.bs, geo.back
    ids = [bm.kv.lookup(h) for h in s1.hashes[:k]]
    window = ids[k - nb : k]
    assert all(b in swa._page_of for b in window)
    # the pool gave up the page of the window's oldest block, and only that one
    gone = swa._page_of[window[0]]
    swa._free_page(gone)
    kept = [swa._page_of[b] for b in window[1:]]
    assert swa.attach_hit(7, ids, k, s1.hashes[k - 1])
    ops = bm.take_state_maintenance_ops()
    (restore,) = ops.window_restores
    # the blocks that kept their pages are pinned, and the copy leaves them alone (the scratch page stands in for them)
    assert restore.pages[1:] == (NULL,) * (nb - 1)
    assert restore.pages[0] not in (NULL, *kept)
    assert [swa.held_pages(7)[i] for i in range(k - nb + 1, k)] == kept
    assert swa.restore_pages == 1


def test_a_failed_restore_takes_nothing(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    s1, _ = turn(bm, dev, seq_factory, toks(geo, 1000), [])
    dev.drain(bm)
    dev.begin(bm)
    churn(bm, dev, seq_factory, 6)
    swa = bm.swa
    k, nb = geo.plen // geo.bs, geo.back
    ids = [bm.kv.lookup(h) for h in s1.hashes[:k]]
    assert all(i >= 0 for i in ids) and not any(
        b in swa._page_of for b in ids[k - nb :]
    )
    # pin every page the pool has so that the restore has nowhere to put the window
    hog = []
    while swa.num_free or swa._cold:
        p = swa._take_page()
        swa._pin(p)
        hog.append(p)
    pinned = swa.num_pinned
    assert swa.attach_hit(99, ids, k, s1.hashes[k - 1]) is False
    assert swa.restore_refused == 1
    assert swa.num_pinned == pinned
    assert not swa.held_pages(99)
    assert bm.swa_checkpoints.store._queued_restores == []
    assert bm.swa_checkpoints.contains(s1.hashes[k - 1])
    for p in hog:
        swa._unpin(p)
    # with room again the same call restores
    assert swa.attach_hit(99, ids, k, s1.hashes[k - 1]) is True
    assert swa.held_pages(99) and len(bm.swa_checkpoints.store._queued_restores) == 1


def test_a_request_that_leaves_before_its_restore_is_drained_keeps_the_pages_pinned(
    seq_factory, geo
):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    p1 = toks(geo, 1000)
    turn(bm, dev, seq_factory, p1, [])
    dev.drain(bm)
    dev.begin(bm)
    churn(bm, dev, seq_factory, 6)
    swa = bm.swa
    s2 = seq_factory(p1 + [9, 8, 7], block_size=geo.bs)
    dev.begin(bm)
    n = bm.can_allocate(s2)
    bm.allocate(s2, n)
    assert len(bm.swa_checkpoints.store._queued_restores) == 1
    filling = list(swa._restoring[s2.id])
    assert filling and swa.restore_pages == len(filling)
    # aborted before the batch that carries the copy is built: the pages the copy fills must not be given to anyone else
    bm.deallocate(s2)
    assert all(swa._ref[p] == 1 for p in filling)
    taken = []
    while swa.num_free or swa._cold:
        taken.append(swa._take_page())
    assert not set(taken) & set(filling)
    for p in taken:
        swa._free.append(p)
    # the drain lets them go: cold, still bound to their blocks, still pages the copy has filled
    ops = dev.drain(bm)
    assert len(ops.window_restores) == 1
    assert all(swa._ref[p] == 0 for p in filling)
    assert not swa._restoring and not swa._orphan_restores


def test_a_connectors_load_is_not_given_a_page_a_queued_copy_still_reads(
    seq_factory, geo
):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=24), Device(geo, 24, 1200)
    swa = bm.swa
    nb = geo.back
    turn(bm, dev, seq_factory, toks(geo, 1000), [])
    # the finished request's window pages are cold now, and the copy out of them rides the next batch
    saving = set(swa._saving)
    assert saving and all(swa._ref[p] == 0 for p in saving)
    # everything else is pinned: the only pages left to give are the ones the copy still has to read
    hog = []
    while swa.num_free or any(p not in saving for p in swa._cold):
        hog.append(swa._take_page(saving))
        swa._pin(hog[-1])
    fresh = [900000 + i for i in range(nb)]
    with pytest.raises(SwaPoolExhausted):
        swa.reserve_for_load(77, fresh, nb)
    assert not swa.held_pages(77) and saving <= set(swa._cold) | set(swa._free)
    # drained: the copy is in the batch, the pages are anyone's
    dev.drain(bm)
    pages = swa.reserve_for_load(77, fresh, nb)
    assert len(pages) == nb and set(pages) <= saving


def test_the_gate_and_window_complete_count_a_checkpoint_as_the_window(
    seq_factory, geo
):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=40), Device(geo, 40, 1200)
    s1, _ = turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    dev.drain(bm)
    dev.begin(bm)
    churn(bm, dev, seq_factory, 6)
    swa, nb = bm.swa, geo.back
    k_prompt, k_out = geo.plen // geo.bs, (geo.plen + geo.gen) // geo.bs
    ids = [bm.kv.lookup(h) for h in s1.hashes[:k_out]]
    assert all(i >= 0 for i in ids) and not any(
        b in swa._page_of for b in ids[k_prompt - nb : k_prompt]
    )
    # no page of either window is left; only the checkpoints say they are there
    assert not swa.window_complete(ids, k_out) and not swa.window_complete(
        ids, k_prompt
    )
    assert swa.window_complete(ids, k_out, s1.hashes) and swa.window_complete(
        ids, k_prompt, s1.hashes
    )
    gated_before = swa.ckpt_gate_hits
    # the gate answers the rightmost boundary a checkpoint holds, and for a hit that ends between them the prompt-end one
    assert swa.gate(ids, k_out, s1.hashes) == k_out
    assert swa.gate(ids, k_out - 1, s1.hashes) == k_prompt
    assert swa.gate(ids, k_prompt - 1, s1.hashes) == 0
    assert swa.ckpt_gate_hits == gated_before + 2
    # without the hashes a checkpoint is not consulted: the flag-off answer
    assert swa.gate(ids, k_out) == 0
    # a hit asks for nothing it cannot restore: the plain question counts and refreshes nothing
    stats = dict(bm.swa_checkpoints.stats())
    swa.window_complete(ids, k_out, s1.hashes)
    assert bm.swa_checkpoints.stats()["ckpt_restores"] == stats["ckpt_restores"]


# --------------------------------------------------------------------------------------------------------------------------------
# the checkpoints and the prefix cache are one LRU
# --------------------------------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    import atom.model_engine.block_pool as bp
    import atom.model_engine.page_unit_checkpoint as pu

    monkeypatch.setattr(bp, "monotonic", c)
    monkeypatch.setattr(pu, "monotonic", c)
    return c


def deep_len(geo):
    """Prompt tokens deep enough for a window image to be admitted (`ADMIT_MULTIPLE` times the capacity the image takes)."""
    return max(geo.plen, int(ADMIT_MULTIPLE * geo.units * geo.bs) + geo.bs)


def _two_conversations(bm, dev, seq_factory, geo):
    n = deep_len(geo)
    first, _ = turn(bm, dev, seq_factory, toks(geo, 1000, n), [])
    dev.drain(bm)
    dev.begin(bm)
    second, _ = turn(bm, dev, seq_factory, toks(geo, 500000, n), [])
    dev.drain(bm)
    dev.begin(bm)
    k = n // geo.bs
    return first, second, first.hashes[k - 1], second.hashes[k - 1]


def _tight_blocks(geo):
    # about two conversations' blocks and two images (the floor of lanes + 4 images in a quarter of the pool is what sets the size at the
    # small geometry): further allocations spend the coldest content
    k = deep_len(geo) // geo.bs + 1
    return max(20 * geo.units + 20, 2 * k + 2 * geo.units + 6)


def test_the_colder_of_a_checkpoint_and_a_cached_block_goes_first(
    seq_factory, geo, clock
):
    blocks = _tight_blocks(geo)
    bm = make_bm(geo, raw_blocks=blocks, swa_pages=64, max_num_seqs=1)
    dev = Device(geo, 64, 0, raw_blocks=blocks)
    ck = bm.swa_checkpoints
    assert ck is not None
    _, _, ha, hb = _two_conversations(bm, dev, seq_factory, geo)
    assert ck.contains(ha) and ck.contains(hb)
    # a request that needs the rest of the pool: what goes is the oldest content, whichever kind it is
    for _ in range(bm.kv.num_usable_blocks + 5):
        if not ck.contains(ha):
            break
        bm._ensure_page_units(bm.kv.num_free + 1)
        bm.kv.allocate(bm.kv.pop())
    assert not ck.contains(ha), "the older image was not the one to go"
    assert ck.contains(hb), "the newer image went with it"
    assert ck.stats()["ckpt_evicted"] == 1


def test_a_hit_makes_its_checkpoint_the_warmer_one(seq_factory, geo, clock):
    blocks = _tight_blocks(geo)
    bm = make_bm(geo, raw_blocks=blocks, swa_pages=64, max_num_seqs=1)
    dev = Device(geo, 64, 0, raw_blocks=blocks)
    ck = bm.swa_checkpoints
    assert ck is not None
    first, _, ha, hb = _two_conversations(bm, dev, seq_factory, geo)
    k = deep_len(geo) // geo.bs
    # a hit on A: its blocks are claimed and freed again, and its checkpoint is touched (`SwaWindowManager.gate`)
    chain = [bm.kv.lookup(h) for h in first.hashes[:k]]
    assert all(b >= 0 for b in chain)
    bm.kv.claim_many(chain)
    for b in reversed(chain):
        bm.kv.free(b)
    ck.touch(ha)
    for _ in range(bm.kv.num_usable_blocks + 5):
        if not (ck.contains(ha) and ck.contains(hb)):
            break
        if not bm._ensure_page_units(1) or not bm.kv.num_free:
            break
        bm.kv.allocate(bm.kv.pop())
    assert ck.contains(ha) and not ck.contains(hb)


def test_a_restoring_or_copying_checkpoint_is_not_evicted(seq_factory, clock):
    geo = TINY
    bm, dev = make_bm(geo, blocks=64, swa_pages=64, max_num_seqs=1), Device(geo, 64, 64)
    ck = bm.swa_checkpoints
    turn(bm, dev, seq_factory, toks(geo, 1000, 30), [])
    # copying: begun by the drain, not yet READY
    dev.drain(bm)
    assert ck.store._inflight_stores
    cid = ck.store._inflight_stores[0]
    assert not ck.store._is_evictable(cid)
    assert ck.store._next_victim() == -1
    dev.begin(bm)
    assert ck.store._is_evictable(cid)
    # referenced: a restore pins it until the batch that carries it is issued
    h = next(iter(ck.store.hash_to_checkpoint))
    assert ck.restore(h, [NULL] * geo.back)
    assert not ck.store._is_evictable(cid)
    assert ck.store.ensure_free_units(bm.kv.num_free + 1) is False or ck.contains(h)
    assert ck.contains(h)
    ops = bm.take_state_maintenance_ops()
    assert len(ops.window_restores) == 1
    assert not ck.store._is_evictable(cid)  # still pinned: the batch is not issued
    dev.begin(bm)
    assert ck.store._is_evictable(cid)


def test_a_checkpoint_whose_block_was_evicted_is_unindexed(seq_factory, geo, clock):
    bm, dev = make_bm(geo, blocks=1200, swa_pages=64, max_num_seqs=1), Device(
        geo, 64, 1200
    )
    ck = bm.swa_checkpoints
    s, _ = turn(bm, dev, seq_factory, toks(geo, 1000), [])
    dev.drain(bm)
    dev.begin(bm)
    h = s.hashes[geo.plen // geo.bs - 1]
    assert ck.contains(h)
    block_id = bm.kv.lookup(h)
    assert block_id >= 0
    bm.kv.allocate(
        block_id
    )  # the boundary's block is spent for other content: no hit reaches the boundary any more
    assert not ck.contains(h)
    assert ck.stats()["ckpt_orphaned"] == 1
    unit_accounting(bm)


def test_clear_cache_drops_the_checkpoints(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=400), Device(geo, 64, 400)
    turn(bm, dev, seq_factory, toks(geo, 1000), [])
    dev.drain(bm)
    dev.begin(bm)
    assert bm.swa_checkpoints.stats()["ckpt_ready"] == 1
    bm.clear_cache()
    assert bm.swa_checkpoints.stats()["ckpt_ready"] == 0
    assert not bm.kv._raw_unit_owner
    unit_accounting(bm)


# --------------------------------------------------------------------------------------------------------------------------------
# admission: a window is filed only where it is worth the units
# --------------------------------------------------------------------------------------------------------------------------------
def test_a_short_prompts_window_is_not_filed(seq_factory, geo):
    bm, dev = make_bm(geo, blocks=1200), Device(geo, 64, 1200)
    admit = int(ADMIT_MULTIPLE * geo.units * geo.bs)
    # one block short of what the image's own capacity asks: refused, and nothing taken from the pool
    short = admit - 2 * geo.bs
    assert short >= 2 * geo.bs
    turn(bm, dev, seq_factory, toks(geo, 1000, short), [])
    dev.drain(bm)
    dev.begin(bm)
    st = bm.swa_checkpoints.stats()
    assert (
        st["ckpt_ready"] == 0
        and st["ckpt_admitted"] == 0
        and st["ckpt_admit_refused"] >= 1
        and st["ckpt_units"] == 0
    )
    # and the same boundary reaches no hit later: the window is simply not there
    unit_accounting(bm)
    # a deep one is filed
    turn(bm, dev, seq_factory, toks(geo, 70000, admit + 2 * geo.bs), [])
    dev.drain(bm)
    dev.begin(bm)
    st = bm.swa_checkpoints.stats()
    assert st["ckpt_ready"] == 1 and st["ckpt_admitted"] == 1


def test_muses_admission_depth_is_the_quoted_one_and_does_not_move_with_the_images_share():
    # block 64 and 256 alike: 92 / 23 units of 64 / 256 tokens, 5,888 tokens of capacity an image, admitted from 1.5 times that
    assert ADMIT_MULTIPLE == 1.5
    for units, bs in ((92, 64), (23, 256)):
        assert units * bs == 5888
        assert int(ADMIT_MULTIPLE * units * bs) == 8832


def _conversations(bm, dev, seq_factory, geo, count):
    """`count` independent conversations, each leaving one admitted image; their prompt-end hashes."""
    n = deep_len(geo)
    made = []
    for i in range(count):
        s, _ = turn(bm, dev, seq_factory, toks(geo, 1000 + 100_000 * i, n), [])
        dev.drain(bm)
        dev.begin(bm)
        made.append(s.hashes[n // geo.bs - 1])
    return made, n


def test_the_images_are_not_capped_by_a_quota(seq_factory, geo, clock):
    """There is no share of the pool the images may not pass: with room, every admitted image stays (the old quota was a tenth of the pool)."""
    bm = make_bm(geo, blocks=3000, swa_pages=40, max_num_seqs=1)
    dev = Device(geo, 40, 3000)
    ck = bm.swa_checkpoints
    tenth = int(0.10 * bm.kv.num_usable_blocks)
    made = []
    n = deep_len(geo)
    for i in range(1000):
        if ck.units_held() > tenth + 2 * geo.units:
            break
        s, _ = turn(bm, dev, seq_factory, toks(geo, 1000 + 100_000 * i, n), [])
        dev.drain(bm)
        dev.begin(bm)
        made.append(s.hashes[n // geo.bs - 1])
    assert len(made) >= 2 and ck.units_held() > tenth
    assert all(ck.contains(h) for h in made)
    st = ck.stats()
    assert st["ckpt_admit_refused"] == 0
    assert "ckpt_quota_evicted" not in st and "ckpt_admit_refused_full" not in st
    unit_accounting(bm)


def test_a_full_pool_gives_up_the_oldest_conversations_image_not_the_newest(
    seq_factory, geo, clock
):
    """When the pool is out of units the oldest conversation goes (its blocks, and with the block the image is keyed by, the image: `unindex`, or the
    shared LRU's ranking), the newest image is filed, and no admission rule refuses it for the pool being full.
    """
    bm = make_bm(geo, blocks=400, swa_pages=40, max_num_seqs=1)
    dev = Device(geo, 40, 400)
    ck = bm.swa_checkpoints
    made, n = _conversations(bm, dev, seq_factory, geo, 1)
    for i in range(1, 400):
        s, _ = turn(bm, dev, seq_factory, toks(geo, 1000 + 100_000 * i, n), [])
        dev.drain(bm)
        dev.begin(bm)
        made.append(s.hashes[n // geo.bs - 1])
        if not ck.contains(made[0]):
            break
    st = ck.stats()
    assert not ck.contains(made[0]) and ck.contains(made[-1])
    assert st["ckpt_admit_refused"] == 0
    unit_accounting(bm)


def test_a_request_with_state_files_only_the_anchor_or_a_stated_boundary(seq_factory):
    geo = TINY
    bm = make_bm(geo, blocks=400)

    class Ring:
        def __init__(self):
            self.held = set()

        def contains_or_pending(self, h):
            return h in self.held

    ring = SimpleNamespace(store=Ring())
    bm.paged_state_checkpoints = ring  # only `.store.contains_or_pending` is asked
    seq = seq_factory(toks(geo, 1000), block_size=geo.bs, has_per_req_cache=True)
    keep = bm._swa_window_keep(seq, 12)
    assert keep(12, 111) is True  # the prompt-end anchor
    assert keep(18, 222) is False  # the output end: the state has no checkpoint there
    ring.store.held.add(222)
    assert keep(18, 222) is True  # the state class filed one there
    # and without state every boundary is asked for its value alone
    plain = seq_factory(toks(geo, 1000), block_size=geo.bs)
    assert bm._swa_window_keep(plain, 12)(18, 333) is True


# --------------------------------------------------------------------------------------------------------------------------------
# geometry, floors and the validations a unit release is held to
# --------------------------------------------------------------------------------------------------------------------------------
def test_the_plan_reserves_no_tails_with_the_checkpoint():
    per_req, extra_old = swa_pool_plan(28, 24576, 2048, 64)
    per_req_new, extra_new = swa_pool_plan(28, 24576, 2048, 64, checkpoint=True)
    assert per_req == per_req_new
    # 64 tails of a window and 16 blocks of generated text, and nothing else, is what went
    assert extra_old - extra_new == 64 * (32 + 16)
    # the pool shrinks by the tails and by nothing else; the 28-sequence Muse plan loses 3,072 of its pages (4.4 GiB a rank at 1,507,328 B a page)
    assert (28 * per_req + extra_old) - (28 * per_req_new + extra_new) == 3_072


def test_the_plan_follows_the_block_size():
    for bs, back in ((64, 32), (256, 8)):
        per_req, extra = swa_pool_plan(28, 24576, 2048, bs, checkpoint=True)
        chunk_blocks = -(-24576 // bs)
        assert per_req == 2 * back + 3 + 3
        assert extra == 2 * chunk_blocks + 4 * per_req + HOLD_SLOTS * back


def test_the_retained_window_floor_is_lanes_plus_four():
    assert window_checkpoint_floor(28) == 32
    assert window_checkpoint_floor(1) == 5
    assert window_checkpoint_floor(0) == 5


def test_a_pool_too_small_for_the_floor_keeps_no_checkpoints():
    geo = TINY
    # 4 lanes + 4 = 8 images of 3 units need 24 units in a quarter of the pool: 96 blocks at the least
    assert make_bm(geo, blocks=200).swa_checkpoints is not None
    assert make_bm(geo, blocks=90).swa_checkpoints is None
    assert make_bm(geo, blocks=200, max_num_seqs=30).swa_checkpoints is None


def test_without_the_spec_the_pool_retains_tails(seq_factory):
    geo = TINY
    bm, dev = make_bm(geo, ckpt=False), Device(geo, 64, 200)
    assert bm.swa_checkpoints is None and bm.swa.checkpoints is None
    turn(bm, dev, seq_factory, toks(geo, 1000), gen_of(geo))
    assert bm.swa.num_retained > 0 and not bm.swa._cold
    assert bm.take_state_maintenance_ops().empty


def test_release_units_refuses_the_wrong_owner():
    geo = TINY
    bm = make_bm(geo)
    pool = bm.kv
    units = pool.reserve_units(geo.units, ("window-checkpoint", 1))
    with pytest.raises(AssertionError):
        pool.release_units(units, ("window-checkpoint", 2))
    with pytest.raises(AssertionError):
        pool.release_units(list(reversed(units)), ("window-checkpoint", 1))
    with pytest.raises(ValueError):
        pool.release_units([units[0], units[0], units[1]], ("window-checkpoint", 1))
    # a raw unit is not a block anyone may free
    with pytest.raises(AssertionError):
        pool.free(units[0])
    pool.release_units(units, ("window-checkpoint", 1))


def test_spec_units_and_a_wrong_image_are_refused(geo):
    assert geo.spec.units_per_checkpoint == geo.units
    swa = (np.zeros(2, np.int64), geo.swa_strides)
    page = (np.zeros(3, np.int64), geo.unit_strides)
    with pytest.raises(ValueError):
        window_image_geometry(swa, page, geo.back, geo.units, geo.image - 1)
    with pytest.raises(ValueError):
        window_image_geometry(swa, page, geo.back, geo.units - 1, geo.image)


def test_store_and_restore_ops_name_whole_images():
    ck = SwaWindowCheckpoints.__new__(SwaWindowCheckpoints)  # the type only
    assert WindowStoreOp((1, 2), (3,), 8, "x").pages == (1, 2)
    assert WindowRestoreOp((1, 2), (3,), 8, "x").unit_ids == (3,)
    assert ck is not None


def test_muse_unit_counts_follow_the_block_size():
    # Muse Spark layout: 46 sliding layers x 32,768 B a 64-token block = 1,507,328 B a SWA page; 16 full layers = 524,288 B a PAGE unit
    for bs in (64, 256):
        swa_page = 46 * 512 * bs
        unit = 16 * 512 * bs
        back = -(-2047 // bs)
        image = back * swa_page
        assert swa_page == (1_507_328 if bs == 64 else 6_029_312)
        assert unit == (524_288 if bs == 64 else 2_097_152)
        assert swa_page / unit == 2.875
        assert -(-image // unit) == (92 if bs == 64 else 23)


# --------------------------------------------------------------------------------------------------------------------------------
# a random workload keeps every invariant
# --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_random_conversations_keep_units_and_pages(seq_factory, seed):
    geo = TINY
    rng = random.Random(seed)
    bm, dev = make_bm(geo, blocks=160, swa_pages=48, max_num_seqs=4), Device(
        geo, 48, 160
    )
    prompts = {
        c: list(range(1000 * (c + 1), 1000 * (c + 1) + rng.randint(30, 70)))
        for c in range(6)
    }
    for step in range(30):
        c = rng.randrange(6)
        gen = [rng.randrange(100, 900) for _ in range(rng.randint(0, 20))]
        turn(bm, dev, seq_factory, prompts[c], gen, chunk=rng.choice([8, 16, 32]))
        prompts[c] = (
            prompts[c]
            + gen
            + [rng.randrange(100, 900) for _ in range(rng.randint(2, 8))]
        )
        dev.drain(bm)
        dev.begin(bm)
        unit_accounting(bm)
        assert bm.swa.num_pinned == 0
    assert dev.reads > 0


def test_a_lost_hits_reason_names_what_became_of_its_window(geo):
    """`miss_reason`: never filed / filed and given up / filed and not READY yet (the counters that tell a cut hit from a hit nobody kept a window for)."""
    bm = make_bm(geo, blocks=400)
    ck = bm.swa_checkpoints
    hashes = list(range(1000, 1040))
    pages = [1] * ck.window_blocks
    assert ck.miss_reason(hashes, 30, 0) == "never"
    assert ck.save(hashes[19], pages)
    assert ck.miss_reason(hashes, 30, 0) == "pending"  # asked, no units taken yet
    assert (
        ck.miss_reason(hashes, 18, 0) == "never"
    )  # the boundary above the range is not looked at
    ck.take_ops()
    ck.complete_previous_batch()
    assert ck.contains(hashes[19])
    ck.unindex(hashes[19])  # the block the image is keyed by left the index
    assert not ck.contains(hashes[19])
    assert ck.miss_reason(hashes, 30, 0) == "dropped"
    assert ck.miss_reason(hashes, 30, 20) == "never"  # nothing was filed above 20
