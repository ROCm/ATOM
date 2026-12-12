# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The DSpark window ring (`atom/spec_decode/dspark_window_ring.py`).

The ring's arithmetic runs on CPU: geometry, which rows a forward writes, a
midstep image's window, the block read's per-row tables, and the planner the
Kimi builder owns (staging, midstep plans, slot copies, plane order). A
simulation drives a request's whole life through those functions -- chunked
prefill with an interior checkpoint, decode with rejected drafts and block
rows, a restore into another slot, slot reuse -- and checks that every block
row reads exactly the keys the speculators mask gives it, and never another
request's. The read itself (aiter `unified_attention` over the ring's pages)
and the cache store need a GPU.
"""

import sys
import types

import dspark_ring_reference as ring_ref
import numpy as np
import pytest
from conftest import gpu_stack_import

torch = pytest.importorskip("torch")


def _ring_mod():
    from atom.spec_decode import dspark_window_ring

    return dspark_window_ring


def _window(window, k, page):
    """The ring's geometry as `dspark_window_ring` builds it: `DraftWindow`
    for a draft reading `page`-token pages with `k` draft tokens, one ring
    entry a page."""
    from atom.spec_decode.draft_window import DraftWindow

    return DraftWindow(window=window, read_page=page, lookahead=2 * k, block_size=page)


def _flat(R):
    """A `DraftWindow` whose ring is exactly `R` positions (1-token pages)."""
    from atom.spec_decode.draft_window import DraftWindow

    return DraftWindow(window=R - 2, read_page=1, lookahead=1, block_size=1)


def _ring(window=10, k=3, page=4, kv_heads=1, head_dim=1, layers=1, dtype=None):
    return _ring_mod().DSparkWindowRing(
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        draft_window=_window(window, k, page),
        kv_dtype=dtype or torch.float32,
    )


# --------------------------------------------------------------------------
# Geometry and which draft gets a ring
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k,tokens", [(4, 2176), (7, 2176), (32, 2176), (33, 2240)])
def test_released_draft_ring_at_tp8(k, tokens):
    """5 layers, 2 KV heads a rank, head_dim 64, window 2048, fp8: the ring
    is `DraftWindow`'s W + page + 2 * mtp_k, in whole 64-token pages."""
    ring = _ring(2048, k, 64, 2, 64, 5, torch.float8_e4m3fn)
    assert ring.ring_tokens == tokens
    assert ring.ring_tokens % ring.page_tokens == 0
    assert ring.pages * ring.page_tokens == tokens
    if k == 4:
        assert ring.kv_plane_bytes == 2176 * 2 * 64
        assert ring.slot_bytes == 2 * 5 * 2176 * 128 + 2176 * 4 == 2_793_984
        assert ring.plane_shapes() == [(278_528, 10), (8_704, 1)]
        assert ring.layout().startswith(":dspark-ring=layers:10,tokens:2176,")


@pytest.mark.parametrize("k", [3, 12, 16])
def test_the_ring_outlasts_a_decode_time_image(k):
    """A decode-time image copies the live ring as the last verify window left
    it, so the ring must hold W + 2k positions even with pages smaller than k."""
    ring = _ring(window=10, k=k, page=4)
    assert ring.ring_tokens >= 10 + 2 * k
    assert ring.ring_tokens >= 10 + (k + 1) + 4


def _config(arch="K3DSparkGQASWAModel", target="kimi_linear", tp=8, k=4, state=False):
    hf = types.SimpleNamespace(
        architectures=[arch],
        num_hidden_layers=5,
        num_key_value_heads=16,
        num_attention_heads=96,
        hidden_size=7168,
        head_dim=64,
        sliding_window=2048,
    )
    spec = types.SimpleNamespace(
        method="dspark",
        draft_model_hf_config=hf,
        num_speculative_tokens=k,
        draft_kv_dtype="fp8",
    )
    return types.SimpleNamespace(
        speculative_config=spec,
        tensor_parallel_size=tp,
        hf_config=types.SimpleNamespace(model_type=target),
        kv_cache_block_size=64,
        dspark=types.SimpleNamespace(draft_window_state=state),
    )


def test_only_the_released_draft_gets_a_ring(monkeypatch):
    import atom.config

    # aiter's fp8 dtype, without aiter.
    monkeypatch.setattr(
        atom.config, "kv_cache_torch_dtype", lambda d: torch.float8_e4m3fn
    )
    m = _ring_mod()
    ring = m.dspark_window_ring(_config())
    assert (ring.layers, ring.kv_heads, ring.head_dim, ring.window) == (5, 2, 64, 2048)
    assert ring.ring_tokens == 2176
    assert ring.kv_dtype.itemsize == 1
    # 16 KV heads over TP32: replicated, one a rank.
    assert m.dspark_window_ring(_config(tp=32)).kv_heads == 1
    # The preview (MLA) draft and the RadixArk GQA draft read no window.
    assert m.dspark_window_ring(_config(arch="K3DSparkModel")) is None
    assert m.dspark_window_ring(_config(arch="K3DSparkGQAModel")) is None
    # Only a KDA state slot hosts it; a draft owning its window has none.
    assert m.dspark_window_ring(_config(target="minimax_m3")) is None
    assert m.dspark_window_ring(_config(state=True)) is None
    assert m.dspark_window_ring(types.SimpleNamespace(speculative_config=None)) is None


# --------------------------------------------------------------------------
# Which rows a forward writes
# --------------------------------------------------------------------------


def test_a_forward_writes_each_requests_last_ring_positions_only():
    m = _ring_mod()
    R = 8
    # Request 0: a 13-token prefill chunk from 20; request 1: 3 verify rows
    # at 40; request 2 has no slot.
    positions = np.concatenate([np.arange(20, 33), np.arange(40, 43), np.arange(5, 7)])
    seqlens = np.array([13, 3, 2])
    out = np.full(positions.shape[0] + 3, 99, dtype=np.int64)
    rows = m.ring_ctx_slots(positions, seqlens, np.array([2, 0, -1]), _flat(R), out)
    want = [-1] * 5 + [2 * R + p % R for p in range(25, 33)]
    want += [p % R for p in range(40, 43)] + [-1, -1]
    assert out[: positions.shape[0]].tolist() == want
    assert out[positions.shape[0] :].tolist() == [99] * 3
    assert rows.tolist() == [i for i, s in enumerate(want) if s >= 0]
    # Every token in-window (each decode): no gather.
    assert (
        m.ring_ctx_slots(np.arange(40, 43), np.array([3]), np.array([1]), _flat(R), out)
        is None
    )
    assert out[:3].tolist() == [R + p % R for p in range(40, 43)]


def test_a_midstep_image_gets_its_own_window_and_the_runtime_ring_first():
    m = _ring_mod()
    R = 8
    cu = np.array([0, 30, 34])
    starts = np.array([100, 7])
    targets = [
        (0, 9, 20, False, 2),  # interior, P = 120: rows [112, 120)
        (0, 10, 30, True, 2),  # the chunk's end, P = 130: rows [122, 130)
        (1, 11, 3, False, 4),  # P = 10, the row starts at 7: rows [7, 10)
        (1, 4, 4, True, 4),  # written in place: nothing to do
    ]
    toks, slots, pairs = m.ring_checkpoint_rows(targets, cu, starts, R)
    want_pos = list(range(112, 120)) + list(range(122, 130)) + list(range(7, 10))
    want_tok = [p - 100 for p in range(112, 120)] + [p - 100 for p in range(122, 130)]
    want_tok += [30 + p - 7 for p in range(7, 10)]
    dst = [9] * 8 + [10] * 8 + [11] * 3
    assert toks.tolist() == want_tok
    assert slots.tolist() == [d * R + p % R for d, p in zip(dst, want_pos)]
    assert pairs == [(2, 9), (2, 10), (4, 11)]
    empty = m.ring_checkpoint_rows([], cu, starts, R)
    assert empty[0].size == 0 and empty[2] == []


# --------------------------------------------------------------------------
# The block read's metadata
# --------------------------------------------------------------------------


def _visible(row_tables, row_lens, r, W, E):
    """Flat ring indices aiter's window mask lets one-query sequence ``r``
    read: keys ``[max(0, n - W), n)`` of its table, ``n = row_lens[r]``."""
    n = int(row_lens[r])
    return [int(row_tables[r, k // E]) * E + k % E for k in range(max(0, n - W), n)]


class _Sim:
    """Rings of `slots` requests over the real ring functions, holding a
    value per ring slot that names whose key it is."""

    def __init__(self, ring, slots, T):
        self.ring, self.T = ring, T
        R = ring.ring_tokens
        self.kv = torch.full((slots * R,), float("nan"), dtype=torch.float64)
        self.store = torch.full((slots * R + 1,), -1, dtype=torch.int32)
        self.tags = self.store[: slots * R].view(slots, R)
        self.parent = {}

    def value(self, req, p):
        parent = self.parent.get(req)
        if parent is not None and p < parent[1]:
            return self.value(parent[0], p)
        return req * 1_000_000 + p

    def block_value(self, req, p):
        return -(req * 1_000_000 + p) - 0.5

    def copy(self, src, dst):
        R = self.ring.ring_tokens
        self.kv[dst * R : (dst + 1) * R] = self.kv[src * R : (src + 1) * R]
        self.tags[dst] = self.tags[src]

    def _write(self, slots, values, positions):
        slots = torch.as_tensor(slots, dtype=torch.int64)
        ok = slots >= 0
        self.kv[slots[ok]] = torch.as_tensor(values, dtype=torch.float64)[ok]
        dump = self.store.shape[0] - 1
        self.store.index_copy_(
            0,
            torch.where(ok, slots, dump),
            torch.as_tensor(positions, dtype=torch.int32),
        )

    def forward(self, req, slot, start, end, ckpts=(), wrong_from=None):
        """One target forward of ``[start, end)``: copy the runtime ring into
        each midstep image ``(P, dst)``, then write the planned rows. Rows at
        or past ``wrong_from`` are rejected drafts: tagged, with a value no
        reader may see."""
        m, R = _ring_mod(), self.ring.ring_tokens
        pos = np.arange(start, end)
        out = np.empty(pos.shape[0], dtype=np.int64)
        rows = m.ring_ctx_slots(
            pos, np.array([len(pos)]), np.array([slot]), self.ring.draft_window, out
        )
        targets = [(0, dst, P - start, P == end, slot) for P, dst in ckpts]
        toks, cslots, pairs = m.ring_checkpoint_rows(
            targets, np.array([0, len(pos)]), np.array([start]), R
        )
        for src, dst in pairs:
            self.copy(src, dst)
        idx = np.arange(len(pos)) if rows is None else rows
        all_idx = np.concatenate([idx, toks])
        all_slots = np.concatenate([out[idx], cslots])
        vals = [
            (
                -7.0
                if wrong_from is not None and pos[i] >= wrong_from
                else self.value(req, pos[i])
            )
            for i in all_idx
        ]
        self._write(all_slots, vals, pos[all_idx])

    def block(self, reqs, slots, anchors, scheduled_bs=None):
        """One block pass: write the rows, clear their tags, cut each row's
        window. Returns the tables, lengths and avail."""
        m, ring, T = _ring_mod(), self.ring, self.T
        bs = len(reqs)
        scheduled_bs = bs if scheduled_bs is None else scheduled_bs
        row_slots = torch.tensor(slots, dtype=torch.int32)
        anchors_t = torch.tensor(anchors, dtype=torch.int64)
        positions = anchors_t.view(-1, 1) + 1 + torch.arange(T).view(1, T)
        bslots = torch.empty(bs, T, dtype=torch.int64)
        ring_ref.ring_block_slots(
            row_slots, positions, scheduled_bs, ring.ring_tokens, bslots
        )
        for b in range(scheduled_bs):
            for i in range(T):
                if int(bslots[b, i]) >= 0:
                    self.kv[bslots[b, i]] = self.block_value(
                        reqs[b], int(positions[b, i])
                    )
        dump = self.store.shape[0] - 1
        self.store.index_fill_(0, torch.where(bslots >= 0, bslots, dump).view(-1), -1)
        avail = ring_ref.ring_window_avail(self.tags, row_slots, anchors_t, ring.window)
        ncol = m.window_table_cols(ring.window, ring.page_tokens)
        tables = torch.full((bs * T, ncol), -9, dtype=torch.int32)
        lens = torch.zeros(bs * T, dtype=torch.int32)
        ring_ref.fill_ring_rows(
            row_slots,
            positions,
            avail,
            scheduled_bs,
            ring.window,
            ring.page_tokens,
            ring.pages,
            tables,
            lens,
        )
        return tables, lens, avail, bslots

    def check_block(self, reqs, slots, anchors):
        """Every row reads exactly its speculators window, and nothing cut."""
        W, E, T = self.ring.window, self.ring.page_tokens, self.T
        tables, lens, avail, _ = self.block(reqs, slots, anchors)
        for b, (req, a) in enumerate(zip(reqs, anchors)):
            assert int(avail[b]) == max(0, a + 2 - W), (req, a)
            for i in range(T):
                P = a + 1 + i
                want = [self.value(req, p) for p in range(max(0, P - W + 1), a + 1)]
                want += [self.block_value(req, p) for p in range(a + 1, P + 1)]
                got = self.kv[_visible(tables, lens, b * T + i, W, E)].tolist()
                assert sorted(got) == sorted(want), (req, a, i)
                assert int(lens[b * T + i]) <= W + E - 1

    def decode(self, req, slot, anchor, accepted):
        """A verify step from ``anchor``: the bonus and K drafts, ``accepted``
        of them right. Returns the new anchor."""
        K = self.T
        new_anchor = anchor + 1 + accepted
        self.forward(req, slot, anchor + 1, anchor + 2 + K, wrong_from=new_anchor + 1)
        return new_anchor


@pytest.mark.parametrize("T", [3, 4])
def test_a_requests_life_reads_exact_windows_through_every_path(T):
    """Small geometry (W 10, pages of 4, ring 20) so every path wraps the
    ring many times: chunked prefill, a midstep image far from its chunk's
    end, decode with rejections, a restore of that image into another slot,
    a restore from a decode-time image, and a slot's next tenant."""
    ring = _ring(window=10, k=T, page=4)
    assert ring.ring_tokens == {3: 20, 4: 24}[T]
    sim = _Sim(ring, slots=6, T=T)
    rng = np.random.default_rng(0)

    # Request 1 in slot 0: chunks [0, 7) [7, 60) [60, 64), an image at 25
    # (35 positions before its chunk's end) in slot 4 and one at the
    # prompt's end in slot 5.
    sim.forward(1, 0, 0, 7)
    sim.forward(1, 0, 7, 60, ckpts=[(25, 4)])
    sim.forward(1, 0, 60, 64, ckpts=[(64, 5)])
    a = 63
    sim.check_block([1], [0], [a])
    for _ in range(25):
        a = sim.decode(1, 0, a, int(rng.integers(0, T + 1)))
        sim.check_block([1], [0], [a])

    # Request 2 shares request 1's first 25 tokens: restored from slot 4
    # into slot 1, then prefills its own [25, 41).
    sim.parent[2] = (1, 25)
    sim.copy(4, 1)
    sim.forward(2, 1, 25, 41)
    a2 = 40
    # Request 3 shares the whole 64-token prompt: restored from slot 5 into
    # slot 2, recomputes only its last token.
    sim.parent[3] = (1, 64)
    sim.copy(5, 2)
    sim.forward(3, 2, 63, 64)
    a3 = 63
    sim.check_block([2, 3], [1, 2], [a2, a3])
    for _ in range(10):
        a2 = sim.decode(2, 1, a2, int(rng.integers(0, T + 1)))
        a3 = sim.decode(3, 2, a3, int(rng.integers(0, T + 1)))
        sim.check_block([2, 3], [1, 2], [a2, a3])

    # A decode-time image: request 1's slot copied at its anchor + 1 (the
    # committed tokens), restored for request 4 sharing them.
    sim.copy(0, 3)
    sim.parent[4] = (1, a + 1)
    sim.forward(4, 3, a + 1, a + 6)
    sim.check_block([4], [3], [a + 5])

    # Request 5 takes slot 0 after request 1, with no hit: nothing of
    # request 1's is read.
    sim.forward(5, 0, 0, 3)
    sim.check_block([5], [0], [2])
    sim.forward(5, 0, 3, 31)
    sim.check_block([5], [0], [30])


def test_keys_the_ring_does_not_hold_are_cut_never_read():
    """An image whose ring misses part of the window (tags cleared over it),
    outside the anchor's own page: each row starts at the first page whose
    run up to the anchor is whole, so a row may lose up to a page of keys but
    never reads a wrong one. (A hole inside the anchor's own page is still
    read; see the shortcut in `ring_block_meta`.)"""
    ring = _ring(window=10, k=3, page=4)
    sim = _Sim(ring, slots=2, T=3)
    sim.forward(1, 0, 0, 40)
    R = ring.ring_tokens
    a = 39
    for p in (33, 34):  # missing context inside every row's window
        sim.tags[0, p % R] = -1
        sim.kv[p % R] = -99.0
    tables, lens, avail, _ = sim.block([1], [0], [a])
    assert int(avail[0]) == 35
    for i in range(3):
        P = a + 1 + i
        got = sim.kv[_visible(tables, lens, i, ring.window, ring.page_tokens)].tolist()
        assert -99.0 not in got
        # From the first whole page at or past 35: 36.
        want = [sim.value(1, p) for p in range(36, a + 1)]
        want += [sim.block_value(1, p) for p in range(a + 1, P + 1)]
        assert sorted(got) == sorted(want), i


def test_block_rows_drop_for_pads_and_slotless_rows_and_pads_read_page_0():
    ring = _ring(window=10, k=3, page=4)
    sim = _Sim(ring, slots=3, T=3)
    sim.forward(1, 2, 0, 12)
    tables, lens, _, bslots = sim.block(
        [1, 0, 0], [2, -1, 1], [11, 5, 0], scheduled_bs=2
    )
    R = ring.ring_tokens
    assert bslots[0].tolist() == [2 * R + p % R for p in (12, 13, 14)]
    assert bslots[1:].eq(-1).all()
    assert tables[3:].eq(0).all() and lens[3:].eq(1).all()
    # Pad tags untouched; the block rows' cleared.
    assert all(int(sim.tags[2, p % R]) == -1 for p in (12, 13, 14))
    assert all(int(sim.tags[2, p % R]) == p for p in range(12))
    assert (
        int(
            ring_ref.ring_window_avail(
                sim.tags, torch.tensor([2]), torch.tensor([11]), 10
            )[0]
        )
        == 3
    )


# --------------------------------------------------------------------------
# The planner the Kimi builder owns
# --------------------------------------------------------------------------


def test_the_planner_stages_ring_slots_and_a_midstep_plan():
    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4)
    R = ring.ring_tokens
    planner = m.WindowRingPlanner(ring)
    positions = np.concatenate([np.arange(0, 30), np.arange(50, 54)])
    ctx = np.full(40, 99, dtype=np.int64)
    rows = np.full(8, 77, dtype=np.int32)
    batch = types.SimpleNamespace(state_rows=[0, 1], state_slots_committed=[3, 1])
    with pytest.raises(RuntimeError, match="no staged write plan"):
        planner.plan_checkpoints([(0, 5, 12, False, 3)])
    planner.stage(batch, positions, np.array([30, 4]), ctx, rows, 38, 6)
    assert ctx[:10].tolist() == [-1] * 10
    assert ctx[10:30].tolist() == [3 * R + p % R for p in range(10, 30)]
    assert ctx[30:34].tolist() == [R + p % R for p in range(50, 54)]
    assert ctx[34:].tolist() == [-1] * 4 + [99] * 2  # padded out to `rows`
    assert rows.tolist() == [3, 1, -1, -1, -1, -1, 77, 77]  # and to `width`
    # An interior image at 12 of request 0 into slot 5.
    planner.plan_checkpoints([(0, 5, 12, False, 3)])
    plan = planner.take()
    assert plan["rows"].tolist() == list(range(10, 34))
    assert plan["ckpt_pairs"] == [(3, 5)]
    assert plan["ckpt_toks"].tolist() == list(range(12))
    assert plan["ckpt_slots"].tolist() == [5 * R + p for p in range(12)]
    with pytest.raises(RuntimeError, match="no staged write plan"):
        planner.take()


def test_entry_views_stream_the_planes_in_checkpoint_order():
    """The offload tier loads what `state_entry_views` names in the order the
    checkpoint planes (`planes`, `plane_shapes`) store it: K/V layer by layer,
    then the tags, one slot's bytes."""
    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4, kv_heads=2, head_dim=3, layers=2)
    planner = m.WindowRingPlanner(ring)
    t = planner.allocate(3, "cpu")
    kv, tag = t["dspark_ring_kv"], t["dspark_ring_tag"]
    kv.copy_(torch.arange(kv.numel(), dtype=kv.dtype).view_as(kv))
    tag.copy_(torch.arange(tag.numel(), dtype=tag.dtype).view_as(tag))
    planes = planner.planes(kv, tag)
    assert [(p.shape[0], p[0, 0].numel() * p.element_size()) for p in planes] == [
        (n, b) for b, n in ring.plane_shapes()
    ]
    views = planner.entry_views(kv, tag, 1)
    want = [p[layer, 1:2] for p in planes for layer in range(p.shape[0])]
    assert len(views) == len(want)
    for got, ref in zip(views, want):
        assert got.data_ptr() == ref.data_ptr() and torch.equal(got, ref)
    assert sum(v.numel() * v.element_size() for v in views) == ring.slot_bytes
    # The scatter dump sits one past the tag plane, and starts empty.
    assert t["dspark_ring_tag_store"].numel() == tag.numel() + 1
    assert int(t["dspark_ring_tag_store"][-1]) == -1


def test_the_kimi_builders_entry_views_follow_its_checkpoint_planes():
    """The builder's `state_entry_views` (what the offload tier gathers and
    scatters) walks `_checkpoint_plane_tensors` (what a PAGE image stores) in
    the same order, KDA planes first, then the ring's."""
    from aiter_stub import atom_without_aiter

    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4, kv_heads=2, head_dim=3, layers=2)
    planner = m.WindowRingPlanner(ring)
    with atom_without_aiter() as load:
        K3 = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
        b = object.__new__(K3.KimiAiterMLAGDNMetadataBuilder)
    t = planner.allocate(3, "cpu")
    b.model_runner = types.SimpleNamespace(
        mamba_k_cache=torch.randn(4, 3, 5),
        mamba_v_cache=torch.randn(4, 3, 2, 2),
        **t,
    )
    b.window_ring, b.ring_planner = ring, planner
    b._kpool_tail_plane_shape = lambda: None
    planes = b._checkpoint_plane_tensors()
    assert planes[-2:] == [t["dspark_ring_kv"], t["dspark_ring_tag"]]
    views = b.state_entry_views(2)
    want = [p[layer, 2:3] for p in planes for layer in range(p.shape[0])]
    assert [(v.data_ptr(), v.shape) for v in views] == [
        (w.data_ptr(), w.shape) for w in want
    ]


def test_a_staged_step_writes_the_ring_through_the_kv_builder(monkeypatch):
    """One step on the host, end to end: the Kimi builder stages it
    (`_stage_draft_ctx_slots`, then a midstep image through
    `_checkpoint_targets`), and `DraftRingKvBuilder.write_context` copies the
    image's runtime ring first, then writes each row's ring slot and tags it
    with its position; a decode step then writes through the uploaded slots,
    its pad row's tag landing in the dump."""
    from aiter_stub import atom_without_aiter

    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4)
    R = ring.ring_tokens
    planner = m.WindowRingPlanner(ring)
    t = planner.allocate(6, "cpu")
    kv, tag, store = (
        t["dspark_ring_kv"],
        t["dspark_ring_tag"],
        t["dspark_ring_tag_store"],
    )
    kv[:, 3], tag[:, 3] = -7.0, -7  # request 0's ring before this step
    with atom_without_aiter() as load:
        K3 = load("atom.model_ops.attentions.kimi_mla_gdn_attn")
        draft_kv = load("atom.spec_decode.draft_kv")

    def upload(n, dtype):  # a CpuGpuBuffer whose device half is its upload
        a = np.full(n, 99, dtype=dtype)
        return types.SimpleNamespace(np=a, gpu=torch.from_numpy(a))

    ctx, row_slots = upload(40, np.int64), upload(8, np.int32)
    counts = []
    group = types.SimpleNamespace(set_count=lambda buf, n: counts.append((id(buf), n)))
    b = object.__new__(K3.KimiAiterMLAGDNMetadataBuilder)
    b.window_ring, b.ring_planner, b.device = ring, planner, "cpu"
    runner = types.SimpleNamespace(attn_metadata_builder=b, **t)
    b.model_runner = runner

    def stage(positions, batch, rows, running_bs):
        runner.forward_vars = {
            "draft_ctx_slots": ctx,
            "draft_window_ring_rows": row_slots,
            "positions": types.SimpleNamespace(np=positions),
        }
        counts.clear()
        b._stage_draft_ctx_slots(
            batch, np.asarray(batch.num_scheduled_tokens), rows, group, running_bs
        )

    writes = []
    flat = kv.view(2, -1)  # one layer, one head, head_dim 1: the store's slot index

    def write_context_kv(taps, positions, slots):
        writes.append((positions.tolist(), slots.tolist()))
        keep = slots >= 0
        flat[:, slots[keep]] = positions[keep].to(flat.dtype)

    model = types.SimpleNamespace(write_context_kv=write_context_kv)
    kvb = object.__new__(draft_kv.DraftRingKvBuilder)
    kvb.model_runner = runner
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    # The tag write's Triton kernel needs a GPU; its reference writes the same
    # values (test_dspark_fused_prep.py).
    monkeypatch.setitem(
        sys.modules,
        "atom.spec_decode.dspark_fused_prep",
        types.SimpleNamespace(write_ring_tags=ring_ref.write_ring_tags),
    )

    def write(positions, scheduled_bs):
        n = len(positions)
        taps = [torch.zeros(n, 1)]
        fc = types.SimpleNamespace(
            context=types.SimpleNamespace(scheduled_bs=scheduled_bs)
        )
        kvb.write_context(model, taps, torch.from_numpy(positions), None, fc, n)

    # Request 0: a 30-token prefill chunk from 0 in slot 3, keeping an interior
    # image at 12 in slot 5; request 1: 4 verify rows at 50 in slot 1.
    positions = np.concatenate([np.arange(0, 30), np.arange(50, 54)])
    batch = types.SimpleNamespace(
        is_dummy_run=False,
        state_rows=[0, 1],
        state_slots_committed=[3, 1],
        state_save_all=[True, False],
        num_scheduled_tokens=[30, 4],
    )
    stage(positions, batch, 38, 4)
    assert ctx.np[34:].tolist() == [-1] * 4 + [99] * 2
    assert row_slots.np.tolist() == [3, 1, -1, -1, 99, 99, 99, 99]
    assert counts == [(id(ctx), 38), (id(row_slots), 4)]
    b._midstep_targets = lambda batch, grid: [(0, 5, 12, False, 3)]
    b._checkpoint_targets(batch)
    write(positions, 2)
    live = list(range(10, 30)) + list(range(50, 54))
    image = list(range(12))
    assert writes == [
        (
            live + image,
            [3 * R + p % R for p in range(10, 30)]
            + [R + p % R for p in range(50, 54)]
            + [5 * R + p for p in image],
        )
    ]
    for slot, pos in ((3, range(10, 30)), (1, range(50, 54)), (5, image)):
        for p in pos:
            assert kv[0, slot, p % R].item() == p and tag[0, slot, p % R].item() == p
    # The image's other rows are its runtime ring's, copied before the write.
    assert kv[:, 5, 12:].eq(-7).all() and tag[:, 5, 12:].eq(-7).all()
    assert store[-1].item() == -1
    with pytest.raises(RuntimeError, match="no staged write plan"):
        write(positions, 2)

    # A decode step: 3 rows at 54 in slot 1, one pad row; no gather.
    batch = types.SimpleNamespace(
        is_dummy_run=False,
        state_rows=[0],
        state_slots_committed=[1],
        num_scheduled_tokens=[3],
    )
    stage(np.array([54, 55, 56, 0]), batch, 4, 2)
    assert row_slots.np[:2].tolist() == [1, -1]
    assert counts == [(id(ctx), 4), (id(row_slots), 2)]
    writes.clear()
    write(np.array([54, 55, 56, 0]), 1)
    assert writes == [([54, 55, 56, 0], [R + p % R for p in (54, 55, 56)] + [-1])]
    assert [tag[0, 1, p % R].item() for p in (54, 55, 56)] == [54, 55, 56]
    assert store[-1].item() == 0  # the pad row's tag went to the dump


def test_copy_slots_moves_a_slots_ring_and_tags_only():
    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4, layers=2)
    planner = m.WindowRingPlanner(ring)
    t = planner.allocate(4, "cpu")
    kv, tag = t["dspark_ring_kv"], t["dspark_ring_tag"]
    kv.normal_()
    tag.copy_(torch.randint(0, 99, tag.shape, dtype=tag.dtype))
    before_kv, before_tag = kv.clone(), tag.clone()
    planner.copy_slots(kv, tag, [(2, 0), (1, 1)])
    assert torch.equal(kv[:, 0], before_kv[:, 2]) and torch.equal(
        tag[:, 0], before_tag[:, 2]
    )
    assert torch.equal(kv[:, 1:], before_kv[:, 1:]) and torch.equal(
        tag[:, 1:], before_tag[:, 1:]
    )


def test_kv_page_view_pages_a_layers_k_and_v_planes():
    """Layer l's K is plane 2l and its V plane 2l + 1, paged slot-major."""
    m = _ring_mod()
    ring = _ring(window=10, k=3, page=4, kv_heads=2, head_dim=3, layers=2)
    kv = m.WindowRingPlanner(ring).allocate(3, "cpu")["dspark_ring_kv"]
    for plane in range(kv.shape[0]):
        kv[plane].fill_(plane)
    for layer in range(2):
        k, v = ring.kv_page_view(kv, layer)
        assert k.shape == (3 * ring.pages, ring.page_tokens, 2, 3) == v.shape
        assert k.eq(2 * layer).all() and v.eq(2 * layer + 1).all()


def test_a_row_always_reads_its_own_page():
    """With the ring missing every key up to the anchor's own (avail past the
    anchor's page start), each block row still starts its table at its own
    page and reads its own key; nothing before avail's page."""
    W, E, T, pages = 10, 4, 3, 6
    anchor = 20  # page 5 holds 20..23
    positions = torch.tensor([[anchor + 1 + i for i in range(T)]])
    avail = torch.tensor([anchor + 1])
    tables = torch.full((T, 3), -9, dtype=torch.int32)
    lens = torch.zeros(T, dtype=torch.int32)
    ring_ref.fill_ring_rows(
        torch.tensor([0]), positions, avail, 1, W, E, pages, tables, lens
    )
    for i in range(T):
        P = anchor + 1 + i
        assert int(tables[i, 0]) == (P // E) % pages, i
        assert 1 <= int(lens[i]) <= E and int(lens[i]) == P - (P // E) * E + 1, i


def test_the_ring_is_whole_read_pages_at_any_block_size(monkeypatch):
    """`dspark_window_ring` pages its ring at the draft's read page whatever the
    scheduler's block: 16-token blocks would give `DraftWindow` 2128 rows."""
    import atom.config

    monkeypatch.setattr(
        atom.config, "kv_cache_torch_dtype", lambda d: torch.float8_e4m3fn
    )
    config = _config()
    config.kv_cache_block_size = 16
    ring = _ring_mod().dspark_window_ring(config)
    assert ring.ring_tokens == 2176 == ring.pages * ring.page_tokens
    assert ring.page_tokens == 64


# --------------------------------------------------------------------------
# The read and the store over the ring (GPU)
# --------------------------------------------------------------------------


def _ring_reference(q, k_seq, v_seq, starts, anchors, T, W, scale, hkv):
    """fp32 attention of each block row over keys ``[start, P]`` of the
    window ``(P - W, P]``, from each request's own key sequence."""
    rows, hq, d = q.shape
    g = hq // hkv
    out = torch.empty(rows, hq, d, dtype=torch.float32, device=q.device)
    for b, anchor in enumerate(anchors):
        for i in range(T):
            P = anchor + 1 + i
            lo = max(P - W + 1, starts[b])
            k = k_seq[b][lo : P + 1].float()
            v = v_seq[b][lo : P + 1].float()
            r = b * T + i
            s = torch.einsum("hgd,nhd->hgn", q[r].float().view(hkv, g, d), k) * scale
            out[r] = torch.einsum("hgn,nhd->hgd", torch.softmax(s, -1), v).reshape(
                hq, d
            )
    return out


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("T", [4, 7])
def test_ring_read_matches_the_window_mask(kv_dtype, T):
    """`DSparkGQAWindowBlockAttention.prepare_ring` + the read IS the trained
    mask over the ring: TP8 shape (12 q / 2 kv heads, head_dim 64), W 2048,
    the ring of 2176 in 64-token pages. Anchors before the window, one whose
    window wraps the ring's end, one far past it, one whose ring misses keys
    (cut at a page boundary), and a pad row."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("aiter")
    dba = gpu_stack_import("atom.model_ops.attentions.dspark_block_attn")
    m = _ring_mod()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    hkv, g, d, W = 2, 6, 64, 2048
    hq = hkv * g
    ring = m.DSparkWindowRing(
        layers=1,
        kv_heads=hkv,
        head_dim=d,
        draft_window=_window(W, T, 64),
        kv_dtype=torch.bfloat16,
    )
    R, E = ring.ring_tokens, ring.page_tokens
    anchors = [5, R * 3 + 30, 9000, 5000]
    slots = [3, 0, 2, 1]
    bs = len(anchors)
    n_slots = 5
    k_seq = [
        torch.randn(a + 1 + T, hkv, d, device=dev, dtype=torch.bfloat16)
        for a in anchors
    ]
    v_seq = [torch.randn_like(k) for k in k_seq]
    q = torch.randn((bs + 1) * T, hq, d, device=dev, dtype=torch.bfloat16)
    q[..., 0] += 4
    k_ring = torch.randn(n_slots, R, hkv, d, device=dev, dtype=torch.bfloat16) * 3
    v_ring = torch.randn_like(k_ring) * 3
    store = torch.full((n_slots * R + 1,), -1, dtype=torch.int32, device=dev)
    tags = store[: n_slots * R].view(n_slots, R)
    for b, (a, s) in enumerate(zip(anchors, slots)):
        k_seq[b][..., 0] -= 4
        hot = list(range(a + 1, a + 1 + T))
        hot += [p for p in range(a + 1 - W - 2, a + 1 + T - W + 2) if p >= 0]
        k_seq[b][hot, :, 0] += 8
        lo = max(0, a + 1 + T - R)
        pos = torch.arange(lo, a + 1 + T, device=dev)
        k_ring[s, pos % R] = k_seq[b][lo:]
        v_ring[s, pos % R] = v_seq[b][lo:]
        ctx = pos[pos <= a]
        tags[s, ctx % R] = ctx.to(torch.int32)
    # Request 3's ring lost everything before 4500 (inside its window).
    lost = torch.arange(5000 - W, 4500, device=dev)
    tags[slots[3], lost % R] = -1
    if kv_dtype == "fp8":
        from aiter import dtypes

        k_ring, v_ring = k_ring.to(dtypes.fp8), v_ring.to(dtypes.fp8)
        k_seq = [k.to(dtypes.fp8) for k in k_seq]
        v_seq = [v.to(dtypes.fp8) for v in v_seq]
    read = dba.DSparkGQAWindowBlockAttention(
        dev,
        max_bs=8,
        num_kv_heads=hkv,
        block_rows=T,
        head_size=d,
        page_tokens=E,
        kv_dtype=k_ring.dtype,
        softmax_scale=d**-0.5,
        window=W,
    )
    row_slots = torch.tensor(slots + [4], dtype=torch.int32, device=dev)
    anchors_t = torch.tensor(anchors + [0], device=dev)
    positions = anchors_t.view(-1, 1) + 1 + torch.arange(T, device=dev).view(1, T)
    avail = ring_ref.ring_window_avail(tags, row_slots, anchors_t, W)
    assert avail.tolist()[:bs] == [0, anchors[1] + 2 - W, 9002 - W, 4500]
    bslots = torch.empty(bs + 1, T, dtype=torch.int64, device=dev)
    read.prepare_ring(row_slots, anchors_t, positions, bslots, bs, tags, store)
    want = torch.tensor(slots, device=dev).view(-1, 1) * R + positions[:bs] % R
    assert torch.equal(bslots[:bs], want) and (bslots[bs] == -1).all()
    k_pages = k_ring.view(n_slots * ring.pages, E, hkv, d)
    v_pages = v_ring.view(n_slots * ring.pages, E, hkv, d)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    q_ref = q.clone()
    o = read(q, k_pages, v_pages, one, one)
    # q is never quantized: the output stays bf16 and q is left as given.
    assert o.dtype == torch.bfloat16 and torch.equal(q, q_ref)
    o = o[: bs * T].float()
    assert torch.isfinite(o).all()
    starts = [0, 0, 0, -(-4500 // E) * E]
    ref = _ring_reference(
        q_ref[: bs * T], k_seq, v_seq, starts, anchors, T, W, d**-0.5, hkv
    )
    tol = 6e-2 if kv_dtype == "fp8" else 2.5e-2
    torch.testing.assert_close(o, ref, atol=tol, rtol=5e-2)


def test_the_cache_store_lands_each_row_at_its_ring_slot():
    """The layers' `reshape_and_cache_flash` over the ring's page view puts
    position p of slot s at ring row ``p % R`` of slot s."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    aiter = pytest.importorskip("aiter")
    m = _ring_mod()
    dev = torch.device("cuda")
    ring = m.DSparkWindowRing(
        layers=2,
        kv_heads=2,
        head_dim=64,
        draft_window=_window(2048, 4, 64),
        kv_dtype=torch.bfloat16,
    )
    R, n_slots = ring.ring_tokens, 3
    kv = torch.zeros(4, n_slots, R, 2, 64, device=dev, dtype=torch.bfloat16)
    k_cache, v_cache = ring.kv_page_view(kv, 1)
    pos = torch.tensor([0, 63, 64, R - 1, R, 3 * R + 7], device=dev)
    slot = torch.tensor([1, 1, 2, 0, 0, 2], device=dev)
    k = torch.randn(len(pos), 2, 64, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    aiter.reshape_and_cache_flash(
        k, v, k_cache, v_cache, slot * R + pos % R, "auto", one, one
    )
    for i in range(len(pos)):
        s, r = int(slot[i]), int(pos[i]) % R
        assert torch.equal(kv[2, s, r], k[i]), i
        assert torch.equal(kv[3, s, r], v[i]), i
    # Layer 0's planes and the untouched rows stay zero.
    assert kv[:2].eq(0).all()
    assert int(kv[2].ne(0).any(-1).any(-1).sum()) == len(pos)
