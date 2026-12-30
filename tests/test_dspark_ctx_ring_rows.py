# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_DSPARK_CTX_RING_ROWS (CPU): a prefill computes the DSpark draft's context K/V of the rows its rings keep.

* the rows `DraftWindowStateBuilder.stage_step` names: those with a slot, their padding, the steps it leaves alone;
* the rings after a served sequence of steps -- prompts in several, resumed from an image and rebuilt without one,
  longer and shorter than a ring, several a step, a token-graph bucket's padding -- against the every-row write's,
  the model's own `write_context_kv` over reference GEMMs whose result depends on the row count they were picked for;
* the same bytes in the draft's own pool over the turns of a conversation, in each ring and in each snapshot as the
  target's blocks hold it: turns shorter than a ring, whose window is in part a snapshot's, and longer ones;
* what stays an every-row write, and what the start logs.

The kernels are ``test_dspark_ctx_ring_rows_gpu.py``'s, the join of the taps ``test_dspark_tap_join_launch.py``'s.
"""

import ctypes
import logging
import re
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    m3 = _load("atom.models.minimax_m3.dspark")
    base = _load("atom.models.dspark_draft")
    join = _load("atom.model_ops.join_columns")
    draft_kv = _load("atom.spec_decode.draft_kv")
    dws = _load("atom.spec_decode.draft_window_state")
    dw = _load("atom.spec_decode.draft_window")
    proposer = _load("atom.spec_decode.dspark_proposer")
    fc = _load("atom.utils.forward_context")
    CpuGpuBuffer = _load("atom.utils").CpuGpuBuffer
    query_layout = _load("atom.model_ops.attentions.token_layout.batch_ids")
    kv_pool = _load("atom.model_ops.attentions.mha_kv_pool")
    arena = _load("atom.model_ops.attentions.pool_layout.entry_arena")
    kv_block = _load("atom.model_engine.kv_block")
    transfer = _load("atom.kv_transfer.disaggregation.types")

SWITCH = "ATOM_DSPARK_CTX_RING_ROWS"
# The M3.1 draft's ring: 33 blocks, 4224 rows.
WINDOW = dw.DraftWindow(window=4096, read_page=16, lookahead=14, block_size=128)
RING, TILE = WINDOW.ring_tokens, dws._ROW_TILE
TOKENS, MAX_BS, SLOTS = 16384, 6, 6


# ------------------------------------------------------------------ the builder


class _Group:
    """An H2D group: `publish` copies each counted member up and forgets the counts."""

    def __init__(self):
        self.counts = {}

    def set_count(self, buffer, count):
        self.counts[id(buffer)] = (buffer, count)

    def publish(self):
        for buffer, count in self.counts.values():
            buffer.gpu[:count].copy_(buffer.cpu[:count])
        self.published, self.counts = self.counts, {}


def _builder(window=WINDOW):
    def buffer(*shape, dtype=torch.int64):
        return CpuGpuBuffer(*shape, dtype=dtype, device="cpu", pin_memory=False)

    forward_vars = {
        "block_tables": buffer(MAX_BS, 4, dtype=torch.int32),
        "slot_mapping": buffer(TOKENS),
        "positions": buffer(TOKENS),
        "batch_id_per_q_token": buffer(TOKENS, dtype=torch.int32),
        "cu_seqlens_q": buffer(MAX_BS + 1, dtype=torch.int32),
    }
    runner = SimpleNamespace(
        config=SimpleNamespace(decode_context_parallel_size=1, max_num_seqs=MAX_BS),
        device=torch.device("cpu"),
        block_size=window.block_size,
        forward_vars=forward_vars,
        h2d_groups={dws.DRAFT_STATE_GROUP: _Group()},
    )
    builder = dws.DraftWindowStateBuilder(runner, lambda **_: None, window)
    builder.declare_step_buffers(forward_vars)
    return builder


def _stage(builder, chunks, pad=0, slots=None):
    """`stage_step` for a prefill of ``chunks`` (request, first token, one past the last), request r in state slot
    ``slots[r]`` (r itself; None: none), its rows padded by ``pad``; the step's positions and ring slots.
    """
    var = builder.model_runner.forward_vars
    lengths = np.array([end - start for _, start, end in chunks], dtype=np.int32)
    rows = int(lengths.sum())
    query_layout.build_query_layout(
        lengths,
        len(chunks) + 1,
        rows + pad,
        cu_seqlens_q=var["cu_seqlens_q"].np,
        batch_ids=var["batch_id_per_q_token"].np,
    )
    positions = np.concatenate([np.arange(start, end) for _, start, end in chunks])
    var["positions"].np[:rows] = positions
    var["positions"].np[rows : rows + pad] = 0
    var["positions"].copy_to_gpu(rows + pad)
    held = [r if slots is None else slots[r] for r, _, _ in chunks]
    batch = SimpleNamespace(
        state_rows=[i for i, slot in enumerate(held) if slot is not None],
        state_slots_committed=[slot for slot in held if slot is not None],
    )
    builder.stage_step(batch, len(chunks) + 1, rows + pad)
    return var["positions"].gpu[: rows + pad], var["draft_ring_slots"].gpu[: rows + pad]


@pytest.fixture(autouse=True)
def _late_imports(monkeypatch):
    # what the code under test imports when it runs, after the stand-ins are gone
    for module in (join, draft_kv, dws, fc, arena, transfer):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")


def test_a_steps_ring_rows_are_those_with_a_slot(on):
    builder, rng = _builder(), np.random.default_rng(0)
    taken = 0
    for _ in range(200):
        lengths = rng.integers(1, 9000, size=rng.integers(1, 5))
        lengths = lengths[np.cumsum(lengths) <= TOKENS - 512]
        starts = rng.integers(0, 50_000, size=len(lengths))
        chunks = [
            (r, int(s), int(s + n)) for r, (s, n) in enumerate(zip(starts, lengths))
        ]
        if not chunks:
            continue
        pad = int(rng.integers(0, 512))
        positions, slots = _stage(builder, chunks, pad)
        got = builder.ring_rows(len(slots))
        kept = torch.nonzero(slots >= 0).flatten()
        whole = -(-len(kept) // TILE) * TILE
        if len(positions) - pad <= RING or whole >= len(slots):
            assert got is None
            continue
        taken += 1
        n = len(kept)
        assert got.step_rows == len(slots) and len(got.index) == whole < len(slots)
        assert torch.equal(got.index[:n], kept)
        assert torch.equal(got.positions[:n], positions[kept])
        assert torch.equal(got.slots[:n], slots[kept])
        # the padding reads a row of the step and writes none
        assert (got.index[n:] == kept[-1]).all() and (got.slots[n:] == -1).all()
        assert all(t.dtype == torch.int64 for t in got[:3])
    assert taken > 50


@pytest.mark.parametrize(
    "chunks, pad, slots",
    [
        ([(0, 90_000, 90_008), (1, 7, 15)], 0, None),  # a decode's verify windows
        ([(0, 0, RING)], 0, None),  # exactly a ring
        ([(0, 0, RING + 1)], 0, None),  # one row dropped, no tile saved
        ([(0, 0, RING + TILE // 2)], 0, None),  # the ring's rows end the same tile
        ([(0, 0, RING // 2), (1, 0, RING // 2 + 500)], 100, None),  # all kept
        # as many rows as the step before, all kept
        ([(0, 0, 4000), (1, 0, 4000), (2, 0, 1000)], 0, None),
        ([(0, 0, 6000), (1, 0, 900)], 0, [None, 1]),  # under a ring's rows kept
        ([(0, 0, 6000)], 0, [None]),  # none kept
    ],
)
def test_a_step_that_saves_nothing_takes_every_row(on, chunks, pad, slots):
    builder = _builder()
    _stage(builder, [(0, 0, 9000)])
    assert builder.ring_rows(9000) is not None
    _, step_slots = _stage(builder, chunks, pad, slots)
    assert builder.ring_rows(len(step_slots)) is None
    group = builder.model_runner.h2d_groups[dws.DRAFT_STATE_GROUP]
    staged = builder.model_runner.forward_vars["draft_ring_rows"]
    assert id(staged) not in group.published  # and uploads nothing for it


def test_the_rows_are_of_the_step_that_staged_them(on):
    builder = _builder()
    assert builder.ring_rows(9000) is None  # no step yet
    _stage(builder, [(0, 0, 9000)])
    assert builder.ring_rows(9001) is None and builder.ring_rows(9000) is not None


def test_without_the_switch_nothing_is_staged(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    builder = _builder()
    _, slots = _stage(builder, [(0, 0, 9000)])
    assert "draft_ring_rows" not in builder.model_runner.forward_vars
    assert builder.ring_rows(len(slots)) is None


# ------------------------------------------------------------------ the rings after a sequence of steps

HIDDEN, TAPS, LAYERS, KV = 6, 5, 3, 4
PROMPTS = {0: 23_000, 1: 5_000, 2: 700, 3: 12_000, 4: 9_000, 5: 24_500}
TEXT = {
    r: torch.randn(n, TAPS * HIDDEN, generator=torch.Generator().manual_seed(r))
    for r, n in PROMPTS.items()
}
TEXT[5][: PROMPTS[0]] = TEXT[0]  # request 5 goes on from request 0's prompt


def _gemm(x, weight, picked_for):
    """A GEMM whose last bits say which row count its kernel was picked for."""
    return (x @ weight.T) * (1 + picked_for * 2.0**-20)


class _Rings:
    """What `LayersKvNormRopeCache.write` stores: each slot's K/V row and position."""

    def __init__(self):
        entries = WINDOW.first_entry(SLOTS) * WINDOW.block_size
        self.kv = torch.full((entries, 2 * LAYERS * KV), torch.nan)
        self.position = torch.full((entries,), -1)

    def write(self, kv, positions, slots):
        assert kv.shape[0] == positions.shape[0] == slots.shape[0]
        self.written = kv.shape[0]
        self.kv[slots[slots >= 0]] = kv[slots >= 0]
        self.position[slots[slots >= 0]] = positions[slots >= 0]

    def of(self, slot):
        first = WINDOW.first_entry(slot) * WINDOW.block_size
        return slice(first, first + RING)

    def restore(self, slot, image):
        self.kv[self.of(slot)], self.position[self.of(slot)] = image

    def image(self, slot):
        return self.kv[self.of(slot)].clone(), self.position[self.of(slot)].clone()


@pytest.fixture
def references(monkeypatch):
    """The model's two GEMMs and its norm as row-wise references, and a served step's forward context."""
    monkeypatch.setitem(
        sys.modules,
        "aiter.tuned_gemm",
        SimpleNamespace(gemm_a16w16_rows_of=_gemm),
    )
    monkeypatch.setattr(
        m3, "gemma_rmsnorm_mxfp8", lambda x, w, eps: (x.tanh(), x, None)
    )
    monkeypatch.setattr(
        m3, "native_quant_linear", lambda x, weight, scale, **kw: x @ weight.T
    )
    ctx = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=False, scheduled_bs=1),
        attn_metadata=SimpleNamespace(served_by_round=False),
    )
    monkeypatch.setattr(m3, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(proposer, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(proposer, "pcp_aux_rows", lambda n: None)


def _model(one_gemm=True):
    model = object.__new__(m3.MiniMaxM3DSpark)
    torch.nn.Module.__init__(model)
    g = torch.Generator().manual_seed(1)
    weight = torch.randn(HIDDEN, TAPS * HIDDEN, generator=g)
    model.fc = torch.nn.Module()
    model.fc.weight = weight
    model.fc.forward = lambda x: _gemm(x, weight, x.shape[0])
    model.fc_column_parallel, model._ctx_fc_shard, model._ctx_kv_tail = (
        False,
        None,
        None,
    )
    model.hidden_norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    layer = SimpleNamespace(self_attn=SimpleNamespace(kv=SimpleNamespace(bound=True)))
    model.__dict__["layers"] = [layer]
    kv = torch.randn(2 * LAYERS * KV, HIDDEN, generator=g)
    kv.is_shuffled = False
    model._ctx_kv = (kv, None, 1, None) if one_gemm else ()
    model.rings = _Rings()
    model._context_kv_write = lambda: model.rings
    return model


def _drafter(builder, model, taps):
    """A proposer holding ``builder`` and ``model``, whose last target forward captured ``taps``."""
    p = object.__new__(proposer.DSparkProposer)
    p.runner, p.model, p._captures_aux = builder.model_runner, model, True
    p._aux_buffers, p._relayed_aux = taps, None
    p._bind_kv_writers(builder, model)
    return p


def _taps(chunks, pad, layout="apart"):
    """The step's five taps in capture buffers longer than it."""
    rows = torch.cat(
        [TEXT[r][start:end] for r, start, end in chunks]
        + [torch.full((pad + 9, TAPS * HIDDEN), 1e3)]
    )
    taps = list(rows.split(HIDDEN, dim=1))
    if layout == "adjacent":  # ATOM_DSPARK_JOINED_TAPS: columns of one buffer
        return taps
    taps = [t.contiguous() for t in taps]
    if layout == "relayed":  # an earlier PP stage's taps come as one block
        return [torch.cat(taps[:3], dim=1), *taps[3:]]
    return taps


def _serve(steps, switch, monkeypatch, layout="apart"):
    """The rings after each of ``steps``, and the rows each one's write took: a step is chunks and padding, or
    (request, request to resume its image from)."""
    monkeypatch.setenv(SWITCH, str(int(switch)))
    builder, model, images, seen = _builder(), _model(), {}, []
    for step, pad in steps:
        if isinstance(step, tuple):
            to, source = step
            model.rings.restore(to, images[source])
            continue
        positions, _ = _stage(builder, step, pad)
        drafter = _drafter(builder, model, _taps(step, pad, layout))
        drafter.compute_draft_kv(positions, torch.empty(len(positions), 1), None)
        rings = model.rings
        seen.append((rings.written, rings.kv.clone(), rings.position.clone()))
        for r, _, end in step:
            images[r] = rings.image(r)
    return seen


# A prompt of three steps, others whole beside it; two prompts longer than their rings at once, one of them in the
# slot request 5 then takes with request 0's image; and request 3, a prefix hit whose image is gone, computed again
# from a ring's rows before its end. Most with a token-graph bucket's padding.
STEPS = [
    ([(0, 0, 9_000)], 0),
    ([(0, 9_000, 18_000), (2, 0, 700)], 40),
    ([(0, 18_000, 23_000), (1, 0, 5_000)], 240),
    ([(4, 0, 9_000), (5, 0, 7_000)], 384),
    ((5, 0), None),
    ([(5, 23_000, 24_500), (3, 12_000 - RING - 77, 12_000)], 500),
]


@pytest.mark.parametrize("layout", ["apart", "adjacent", "relayed"])
def test_the_rings_hold_what_the_every_row_write_stores(
    references, monkeypatch, layout
):
    every = _serve(STEPS, False, monkeypatch)
    ring = _serve(STEPS, True, monkeypatch, layout)
    for (_, *want), (_, *got) in zip(every, ring):
        for a, b in zip(got, want):
            assert torch.equal(a.nan_to_num(7), b.nan_to_num(7))
    # each step of a request longer than its ring computed the ring's rows, whole tiles of them, and no others
    rows = [9_000, 9_740, 10_240, 16_384, 6_301]
    assert [n for n, *_ in every] == rows
    tiles = [RING, RING + 700, 2 * RING, 2 * RING, 1_500 + RING]
    assert [n for n, *_ in ring] == [-(-n // TILE) * TILE for n in tiles]
    # what a draft block reads back from each prompt's end is there, at its own positions
    _, kv, position = ring[-1]
    for r, end in PROMPTS.items():
        at = torch.arange(max(0, end - WINDOW.window), end)
        slots = torch.from_numpy(
            WINDOW.context_slots(at.numpy(), np.zeros(len(at), int), [end], [r])
        )
        assert torch.equal(position[slots], at) and not kv[slots].isnan().any()


def test_the_references_tell_a_kernel_picked_for_other_rows(references, monkeypatch):
    """The comparison above would see an fc picked for the rows it computes, not the step's."""
    monkeypatch.setitem(
        sys.modules,
        "aiter.tuned_gemm",
        SimpleNamespace(gemm_a16w16_rows_of=lambda x, w, rows: _gemm(x, w, len(x))),
    )
    (_, want, _), *_ = _serve(STEPS[:1], False, monkeypatch)
    (_, got, _), *_ = _serve(STEPS[:1], True, monkeypatch)
    assert not torch.equal(got.nan_to_num(7), want.nan_to_num(7))


# ------------------------------------------------------------------ the turns of a conversation: rings and snapshots

LONG = 30_000  # tokens of the prompt they go on from
# New tokens of each turn: some shorter than a ring, whose window comes in part from the snapshot, some longer.
TURNS = (100, 1_000, 3_000, 6_000, 20_000, 100, 1_000)
ROW = 8 * KV  # bytes of a row's K or V below: KV float64


class _PoolRings:
    """The write into the draft's own pool: a ring slot's bytes are its row's K or V, times the row's position."""

    def __init__(self, pool):
        self.pool = pool

    def write(self, kv, positions, slots):
        self.written, keep = kv.shape[0], slots >= 0
        kv = kv[keep].double() * (1 + positions[keep, None])
        # K of every layer, then V
        for i, (_, region) in enumerate(self.pool.region_tensors()):
            at = (2 * (i % LAYERS) + i // LAYERS) * KV
            row = kv[:, at : at + KV].contiguous().view(torch.uint8)
            region.view(-1, ROW)[slots[keep]] = row


class _Binding:
    """A draft layer's cache as the pool walk sees it."""

    page_tokens = WINDOW.read_page


def _pooled(monkeypatch, images):
    """A builder with the draft's pool and a target's blocks for ``images`` snapshots of two blocks each, the second
    partly filled; a model that writes into the pool; the blocks."""
    builder, model = _builder(), _model()
    pool = builder._kv_pool = kv_pool.MhaKvPool(
        layers=LAYERS,
        block_size=WINDOW.block_size,
        num_kv_heads=1,
        head_dim=ROW // 2,
        kv_dtype=torch.bfloat16,
    )
    rows = {_Binding(): layer for layer in range(LAYERS)}
    builder._pool_rows = {draft_kv.DRAFT_KV_ROWS: rows}
    builder.allocate_per_req_cache({kv_block.STATE_SLOT_CLASS: SLOTS})
    for region in builder._region_tensors():
        region.fill_(0xEE)
    size = builder.checkpoint_image_bytes()
    blocks = torch.zeros(2 * images, size * 2 // 3, dtype=torch.uint8)
    unit = blocks.shape[1]
    builder._target_regions_cache = [
        transfer.KVTransferRegion(blocks.data_ptr(), blocks.numel(), unit)
    ]
    spec = SimpleNamespace(
        image_bytes=size, page_unit_bytes=unit, op_bytes=2 * unit, layout_id="ring"
    )
    builder.model_runner.state_runtime = SimpleNamespace(checkpoint_spec=spec)
    monkeypatch.setattr(
        dws,
        "launch_copy_descriptor",
        lambda rows, plan: [ctypes.memmove(d, s, n) for s, d, n in rows.tolist()],
    )
    model.rings = _PoolRings(pool)
    return builder, model, blocks.view(images, -1)


def _converse(switch, monkeypatch):
    """The long prompt and its turns, each in the next state slot, which first takes the last snapshot; a pass stops
    where the prompt's last whole block does, for the snapshot, and has 9,000 rows of another prompt beside it. The
    bytes of both rings after each pass and of each snapshot, in regions of ring slots, by (turn, what, tokens so far);
    the rows of each pass and those it wrote; and by turn, the tokens and the turn of the snapshot it went on from.
    """
    monkeypatch.setenv(SWITCH, str(int(switch)))
    g = torch.Generator().manual_seed(9)
    text = torch.randn(LONG + sum(TURNS), TAPS * HIDDEN, generator=g)
    builder, model, images = _pooled(monkeypatch, 1 + len(TURNS))
    spec = builder.model_runner.state_runtime.checkpoint_spec
    held, written, resumed = {}, [], {}

    def copy(slot, turn):
        return SimpleNamespace(
            layout_id=spec.layout_id,
            total_bytes=spec.op_bytes,
            unit_ids=(2 * turn, 2 * turn + 1),
            src_slot=slot,
            dst_slot=slot,
            prefix_hash=-1,
        )

    def slots(raw):
        return raw[: spec.image_bytes].view(2 * LAYERS, RING, ROW).clone()

    end, done, image = 0, 0, None
    for turn, new in enumerate((LONG, *TURNS)):
        slot, end = turn % (SLOTS - 1), end + new
        monkeypatch.setitem(TEXT, slot, text)
        if image is not None:
            builder.execute_paged_state_copies([], [copy(slot, image)])
        resumed[turn], last = (done, image), (end - 1) // 128 * 128
        while done < end:
            to = min(done + 7_000, last if done < last else end)
            step, pad = [(slot, done, to), (SLOTS - 1, 0, 9_000)], -(to - done) % 256
            positions, _ = _stage(builder, step, pad)
            drafter = _drafter(builder, model, _taps(step, pad))
            drafter.compute_draft_kv(positions, torch.empty(len(positions), 1), None)
            written.append((len(positions), model.rings.written))
            for what, ring in (("ring", slot), ("beside", SLOTS - 1)):
                raw = torch.cat(builder.state_entry_views(ring))
                held[turn, what, to] = slots(raw)
            done = to
            if done == last:
                builder.execute_paged_state_copies([copy(slot, turn)], [])
                held[turn, "image", to], image = slots(images[turn]), turn
        done = last
    return held, written, resumed


def test_a_conversations_rings_and_snapshots_are_the_every_row_writes(
    references, monkeypatch
):
    (every, whole, _), (some, fewer, resumed) = (
        _converse(switch, monkeypatch) for switch in (False, True)
    )
    assert list(some) == list(every)
    for name, want in every.items():
        assert torch.equal(some[name], want), name
    assert all(rows == step for step, rows in whole)
    # beside 9,000 rows of another prompt every pass leaves some out
    assert all(rows <= 2 * RING + TILE and rows < step for step, rows in fewer)
    # a turn shorter than a ring ends with rows of the snapshot it went on from, at their positions
    end, short = LONG, 0
    for turn, new in enumerate(TURNS, 1):
        end += new
        done, image = resumed[turn]
        at = (end - RING + torch.arange(max(0, RING - (end - done)))) % RING
        ring = some[turn, "ring", end]
        assert torch.equal(ring[:, at], some[image, "image", done][:, at])
        assert (ring != 0xEE).any(dim=-1).all()
        short += len(at) > 0
    assert short == 5


# ------------------------------------------------------------------ who computes every row


class _Recorder:
    takes_ring_rows = True

    def write_context_kv(self, taps, positions, slots, **kw):
        self.got = [t.shape[0] for t in taps], positions, slots, kw


def test_a_pcp_ranks_stripe_is_gathered_whole(on, references, monkeypatch):
    builder, model = _builder(), _Recorder()
    chunks = [(0, 0, 9_000)]
    positions, slots = _stage(builder, chunks)
    drafter = _drafter(builder, model, _taps(chunks, 0))
    monkeypatch.setattr(proposer, "pcp_aux_rows", lambda n: n // 2)
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    taps, at, to, kw = model.got
    assert kw == {"pcp_num_tokens": 9_000} and taps == [4_500] * TAPS
    assert torch.equal(at, positions) and torch.equal(to, slots)
    # the step it did not split takes the ring's rows
    monkeypatch.setattr(proposer, "pcp_aux_rows", lambda n: None)
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    assert model.got[3]["ring_rows"].step_rows == 9_000


def test_layers_without_the_one_gemm_project_every_row(on, references, monkeypatch):
    builder, model, seen = _builder(), _model(one_gemm=False), []
    monkeypatch.setattr(fc, "get_forward_context", m3.get_forward_context)
    layer = SimpleNamespace(write_context_kv=lambda *args: seen.append(args))
    model.__dict__["layers"].append(layer)
    model.__dict__["layers"][0].write_context_kv = layer.write_context_kv
    model.hidden_norm = lambda x: x
    chunks = [(0, 0, 9_000)]
    positions, slots = _stage(builder, chunks)
    drafter = _drafter(builder, model, _taps(chunks, 0))
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    assert len(seen) == 2 and all(
        x.shape[0] == 9_000 and torch.equal(at, positions) and torch.equal(to, slots)
        for x, at, to in seen
    )


def test_the_gather_runs_on_the_fcs_stream(on, references, monkeypatch):
    """ATOM_DSPARK_CTX_FC_FIRST runs the fc on the forward's stream: the gather it reads is there too."""
    builder, model = _builder(), _model()
    streams, ran = ["side"], []

    @contextmanager
    def stream(name):
        streams.append(name)
        yield
        streams.pop()

    side = SimpleNamespace(wait_stream=lambda main: ran.append(("wait", main)))
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: side)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: None)
    gather = join.join_rows
    monkeypatch.setattr(
        join, "join_rows", lambda *a: ran.append(("gather", streams[-1])) or gather(*a)
    )
    model.ctx_fc_stream = "main"
    chunks = [(0, 0, 9_000)]
    positions, _ = _stage(builder, chunks)
    drafter = _drafter(builder, model, _taps(chunks, 0))
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    assert ran == [("gather", "main"), ("wait", "main")]


def test_a_block_sized_launch_is_not_asked_for_ring_rows(on, references):
    """ATOM_DSPARK_CTX_KV_TAIL and ATOM_DSPARK_CTX_FC_SHARD serve one verified block."""
    builder, model = _builder(), _model()
    model._ctx_kv_tail = model._ctx_fc_shard = SimpleNamespace(rows=8)
    model._context_kv_tail = None  # not callable
    chunks = [(0, 0, 9_000)]
    positions, _ = _stage(builder, chunks)
    drafter = _drafter(builder, model, _taps(chunks, 0))
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    assert model.rings.written == -(-RING // TILE) * TILE


def test_the_columns_of_a_split_fc_are_gathered(on, references, monkeypatch):
    """ATOM_DSPARK_FC_TP: this rank's columns of the ring's rows, then the all-gather."""
    builder, model, seen = _builder(), _model(), []
    model.fc_column_parallel = True
    monkeypatch.setattr(
        m3,
        "tensor_model_parallel_all_gather",
        lambda x, **kw: seen.append((x.shape, kw)) or x,
    )
    chunks = [(0, 0, 9_000)]
    positions, _ = _stage(builder, chunks)
    drafter = _drafter(builder, model, _taps(chunks, 0))
    drafter.compute_draft_kv(positions, torch.empty(9_000, 1), None)
    rows = -(-RING // TILE) * TILE
    assert seen == [((rows, HIDDEN), {"use_custom": False, "dim": -1})]


# ------------------------------------------------------------------ the start


@pytest.mark.parametrize(
    "switch, state, takes, said",
    [
        ("1", True, True, f"armed: .* each request's last {RING} rows"),
        ("1", False, True, "declined: every context row .*draft_window_state"),
        ("1", True, False, "declined: every context row .*takes no subset"),
        ("0", True, True, None),
    ],
)
def test_the_start_says_whether_it_serves(
    monkeypatch, caplog, switch, state, takes, said
):
    monkeypatch.setenv(SWITCH, switch)
    p = object.__new__(proposer.DSparkProposer)
    model = SimpleNamespace(takes_ring_rows=takes)
    with caplog.at_level(logging.INFO, logger="atom"):
        p._bind_kv_writers(_builder() if state else object(), model)
    lines = [r.getMessage() for r in caplog.records if SWITCH in r.getMessage()]
    assert (p._ring_rows is not None) == (said is not None and "armed" in said)
    if said is None:
        assert not lines
    else:
        [line] = lines
        assert re.search(said, line), line


def test_only_the_m31_draft_takes_ring_rows():
    assert m3.MiniMaxM3DSpark.takes_ring_rows
    assert not base.DSparkDraftModel.takes_ring_rows
