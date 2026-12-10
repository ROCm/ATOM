# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A producer / consumer FP8 GEMV of one CTA: weight rows (MX, the (16, 16)
preshuffle) against up to a few token tiles, one ``mfma_scaled`` a 128-column
K step, no cross-wave reduce.

Consumer waves (the first ``consumers``) each own a 16-row group and run the
whole K in order over every token tile, their weight rows straight into
registers some K steps ahead (NT). Producer waves (the rest) copy the token
rows of each K step by async LDS DMA (``ops.lds_dma``) into a ring of
``RingGeometry.ring`` stages, a barrier every ``sync`` steps: a producer's
side publishes its copies by its own vmcnt (``ops.ring_publish``; the copies
are issued under a wave's branch: ``wait_asyncmark``'s count is lost at the
join, so each group of copies is closed in issue order,
``ops.close_dma_group``), a consumer's side releases the stages it read
(``ops.ring_release``: its LDS reads returned before the producers copy into
them again). Ring depth
``RESIDENT``: every K step's rows resident, filled once before one barrier --
there every wave may own a row group (``consumers`` == ``waves``): each then
copies a share of the rows itself, past its weights' issue.

The E8M0 codes: the weights' of the whole K into LDS panels first, every wave
a share; the token rows' either a whole-K panel (``CODES_PANEL``: ready at
launch, every wave a share, or the producers' after the readiness hook) or
copied with each stage's rows (``CODES_STEP``: written in the same kernel, a
K step's four a word, or a code a word: ``RingGeometry.code_bytes``). A
consumer hands each token tile's C quad to the caller (``out``).
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from atom.mono.device.mx import mfma_scaled
from atom.mono.device.ops import (
    CM_NT,
    close_dma_group,
    lds_dma,
    ordered_barrier,
    pin_v,
    ring_copies_landed,
    ring_publish,
    ring_release,
    traced,
    uniform,
)
from atom.mono.plan.execution import WAVES

# one MFMA's K: a ring stage's columns
STEP_K = 128
# token rows an MFMA's B operand takes (its N): a token tile
TILE = 16
# ring depth of a GEMV whose token rows of the whole K stay in LDS
RESIDENT = 0
# where the token rows' codes come from (``RingGeometry.token_codes``)
CODES_PANEL = "panel"
CODES_STEP = "step"
# the s_waitcnt vmcnt field's largest count (gfx9)
VMCNT_MAX = 63
# a lane's piece of a token row a copy (8 pieces a K step)
_PIECE = 16
# words of a stage's 8-row block: 64 lanes' pieces
_BLOCK_WORDS = 64 * _PIECE // 4


@dataclass(frozen=True)
class RingGeometry:
    """A ``ring_gemv``'s shape. ``k``: the columns every consumer's rows run
    over (a multiple of STEP_K); ``rows``: the token rows S (in TILE-row tiles,
    rows past S read zero); ``consumers``: the waves owning a row group (the
    rest produce); ``ring``: stages, or RESIDENT; ``sync``: K steps a barrier
    (a ring's); ``w_ahead``: K steps of weights in flight ahead of the MFMA
    (None: the whole K, issued before any wait); ``w_panels``: weight-code
    panels (consumer c reads panel c // (consumers // w_panels): row groups of
    one 32-row MX block share one); ``code_bytes``: bytes a token code takes
    in memory under CODES_STEP -- 1 (a K step's four E8M0 codes a word) or 4
    (a code a word, as a writer storing a code at a time leaves them: the
    word's low byte); ``lds``: the GEMV's first LDS word from the caller's
    pointer; ``out_words``: words the caller takes past the GEMV's regions
    (``RingLayout.out``); ``groups``: row groups a consumer runs in turn over
    the resident rows (RESIDENT alone: the rows stay, each group its own
    weights and code panels), consumer c's g-th row group c + g consumers."""

    k: int
    rows: int
    consumers: int
    ring: int
    sync: int
    w_ahead: int | None
    w_panels: int = 1
    token_codes: str = CODES_PANEL
    code_bytes: int = 1
    lds: int = 0
    out_words: int = 0
    waves: int = WAVES
    groups: int = 1

    def __post_init__(self):
        assert self.k % STEP_K == 0 and 0 < self.consumers <= self.waves
        # no producer wave: the rows resident, copied by the consumers
        assert self.consumers < self.waves or self.ring == RESIDENT
        # several row groups: resident rows, and weights a window ahead (a
        # later group's whole K would be held beside the previous group's
        # epilogue)
        assert self.groups == 1 or (self.ring == RESIDENT and self.w_ahead)
        assert self.consumers % self.w_panels == 0
        assert self.token_codes in (CODES_PANEL, CODES_STEP)
        assert self.code_bytes == 1 or (
            self.code_bytes == 4 and self.token_codes == CODES_STEP
        )
        assert self.w_steps <= self.steps and 2 * self.w_steps <= VMCNT_MAX
        if self.ring != RESIDENT:
            assert self.steps % self.sync == 0 and self.ring >= 2 * self.sync

    @property
    def steps(self) -> int:
        return self.k // STEP_K

    @property
    def panels(self) -> int:
        """Weight-code panels in LDS: every row group's ``w_panels``."""
        return self.w_panels * self.groups

    @property
    def producers(self) -> int:
        return self.waves - self.consumers

    @property
    def copiers(self) -> int:
        """Waves copying the token rows: the producers, or every wave."""
        return self.producers or self.waves

    @property
    def copier0(self) -> int:
        """The first copying wave."""
        return self.waves - self.copiers

    @property
    def tiles(self) -> int:
        return -(-self.rows // TILE)

    @property
    def ring_rows(self) -> int:
        """Token rows a stage holds: S rounded up to 8, so a copy block (64
        lanes' 16-byte pieces) is whole rows of a K step."""
        return -(-self.rows // 8) * 8

    @property
    def stages(self) -> int:
        return self.steps if self.ring == RESIDENT else self.ring

    @property
    def sync_steps(self) -> int:
        """K steps the consumers read a barrier: a ring's ``sync``, the whole K
        resident."""
        return self.steps if self.ring == RESIDENT else self.sync

    @property
    def w_steps(self) -> int:
        return self.steps if self.w_ahead is None else self.w_ahead

    @property
    def code_words(self) -> int:
        """Code words of a row over the whole K: one a K step (4 E8M0 bytes)."""
        return self.steps

    @property
    def step_codes(self) -> int:
        """Code words a stage holds (CODES_STEP): its rows' ``code_bytes``
        each, a row's words together."""
        if self.token_codes != CODES_STEP:
            return 0
        return self.ring_rows * self.code_bytes


@dataclass(frozen=True)
class RingLayout:
    """``ring_gemv``'s LDS regions, words from the caller's pointer: ``stages``
    the ring's first stage, ``pitch`` apart (a stage: its rows' 128 bytes each,
    16-byte pieces XOR-swizzled by the row, then under CODES_STEP a row's
    ``code_bytes`` code words); ``tsc`` the token codes panel (CODES_PANEL: a
    row's ``code_words`` rotated by the row, so a K step's 16 rows read 16
    banks); ``wsc`` the
    weight codes panels; ``out`` the caller's ``out_words``; ``words`` the
    regions' size from ``RingGeometry.lds``."""

    pitch: int
    stages: int
    tsc: int
    wsc: int
    out: int
    words: int


def ring_layout(geo: RingGeometry) -> RingLayout:
    rows = geo.ring_rows
    pitch = -(-(rows * STEP_K // 4 + geo.step_codes) // 256) * 256
    tsc = geo.lds + geo.stages * pitch
    panel = rows * geo.code_words if geo.token_codes == CODES_PANEL else 0
    wsc = tsc + panel
    out = wsc + geo.panels * geo.code_words
    return RingLayout(pitch, geo.lds, tsc, wsc, out, out + geo.out_words - geo.lds)


@dataclass(frozen=True)
class RingTokens:
    """The token rows: ``rows`` a resource whose bound ends at row S (past it
    reads zero), ``stride`` bytes a row, the GEMV's K from byte ``k0``; their
    codes ``codes`` (bounded the same), ``code_stride`` bytes a row, K from
    byte ``code_k0`` (``RingGeometry.code_bytes`` a code). ``aux``: the
    copies' cache policy (``lds_dma``; CM_DEV for rows another CTA wrote with
    ``st_dev``)."""

    rows: object
    stride: int
    k0: object
    codes: object
    code_stride: int
    code_k0: object
    aux: int = 0


@dataclass(frozen=True)
class RingWeights:
    """The weight rows: ``rows`` a resource of the (16, 16)-preshuffled FP8
    rows (a K step's two 64-column chunks at a row group's word base + st 512
    and + 256, lane 4 within), ``row_base(row group)`` the word base of a
    row group (consumer c's g-th: c + g consumers) at the GEMV's first
    column; ``codes`` a resource of the E8M0 codes, ``code_base(panel)`` the
    byte of a weight-code panel's first (its whole K contiguous; row group
    g's panels from g ``w_panels``)."""

    rows: object
    row_base: Callable
    codes: object
    code_base: Callable


def producer_copies(geo: RingGeometry, p: int) -> int:
    """Copier ``p``'s copies a stage (``_issue_step``: 8-row blocks p, p +
    copiers, ..; under CODES_STEP the 64-word code blocks after them,
    continuing the turn)."""
    blocks, n = geo.ring_rows // 8, geo.copiers
    copies = -(-(blocks - p) // n)
    if geo.token_codes == CODES_STEP:
        code_blocks = -(-geo.step_codes // 64)
        copies += sum((blocks + j) % n == p for j in range(code_blocks))
    return copies


@traced
def _copy_token_codes(geo, tokens, lay, lds, lane, idx, count):
    """The token codes panel (CODES_PANEL), wave ``idx`` of ``count`` copying
    an equal share: row r's word of K step st at ``tsc`` + r code_words +
    (r + st) % code_words."""
    if const_expr(geo.token_codes == CODES_PANEL):
        words = geo.code_words
        total = geo.ring_rows * words
        share = -(-total // count)
        for i in range_constexpr(-(-share // 64)):
            u = idx * share + i * 64 + lane
            r, p = u // words, u % words
            src = (p + words - r % words) % words
            byte = r * tokens.code_stride + tokens.code_k0 + src * 4
            live = i * 64 + lane < share
            if const_expr(total % count):
                live = live & (u < total)
            if live:
                at = lay.tsc + idx * share + i * 64
                lds_dma(tokens.codes, byte, lds + uniform(at), 4, tokens.aux)
        close_dma_group()


@traced
def _copy_weight_codes(geo, weights, lay, lds, lane, wave, live_group=None):
    """The weight codes panels (every row group's: ``RingGeometry.panels``),
    every wave an equal share; a dead row group's skipped (``live_group``:
    ``ring_gemv``'s ``live``, the K loop's own test, on the panel's first row
    group)."""
    words = geo.code_words
    total = geo.panels * words
    share = -(-total // geo.waves)
    assert share <= 64
    u = wave * share + lane
    if const_expr(geo.panels == 1):
        byte = weights.code_base(0) + u * 4
    else:
        byte = weights.code_base(u // words) + u % words * 4
    live = lane < share
    if const_expr(total % geo.waves):
        live = live & (u < total)
    if const_expr(live_group is not None):
        panel = u // words
        per = geo.consumers // geo.w_panels
        first = panel // geo.w_panels * geo.consumers + panel % geo.w_panels * per
        live = live & live_group(first)
    if live:
        lds_dma(weights.codes, byte, lds + uniform(lay.wsc + wave * share), 4)
    close_dma_group()


@traced
def _issue_step(geo, tokens, lay, lds, lane, wave, st, buf):
    """K step ``st``'s token rows (and CODES_STEP codes) into stage ``buf``,
    copier p's 8-row blocks p, p + copiers, .. (lane l: row l // 8's piece
    l % 8, landing at piece (l % 8) ^ (row % 8))."""
    n = geo.copiers
    p = wave - geo.copier0
    base = lay.stages + buf * lay.pitch
    k0 = tokens.k0 + st * STEP_K
    blocks = geo.ring_rows // 8
    for i in range_constexpr(-(-blocks // n)):
        b = p + n * i
        if b < blocks:
            u = b * 64 + lane
            r, q = u // 8, u % 8
            byte = r * tokens.stride + k0 + (q ^ (r % 8)) * _PIECE
            at = base + b * _BLOCK_WORDS
            lds_dma(tokens.rows, byte, lds + uniform(at), _PIECE, tokens.aux)
    if const_expr(geo.token_codes == CODES_STEP):
        # word u of the stage's codes: row u // code_bytes's code u % code_bytes
        # (its K step's word under code_bytes 1)
        code0 = base + geo.ring_rows * STEP_K // 4
        w = geo.code_bytes
        for j in range_constexpr(-(-geo.step_codes // 64)):
            u = j * 64 + lane
            if (p == (blocks + j) % n) & (u < geo.step_codes):
                byte = u // w * tokens.code_stride + tokens.code_k0 + st * 4 * w
                if const_expr(w > 1):
                    byte = byte + u % w * 4
                lds_dma(
                    tokens.codes, byte, lds + uniform(code0 + j * 64), 4, tokens.aux
                )


@traced
def _produce(geo, tokens, lay, lds, lane, wave):
    """A copying wave's copies. A ring: the first ``ring - sync`` steps',
    then a ``sync`` group's a barrier, each into the group before's stages
    once every consumer read them; before a barrier, the wave's copies of the
    group the consumers read next landed (``ring_publish``: they retire in
    order, each group closed before the next, ``close_dma_group``: only its
    copies of the later steps may stay in flight). RESIDENT: every step's,
    then one barrier."""
    steps, sync = geo.steps, geo.sync_steps
    # RESIDENT: every step ahead, one group
    ahead = steps if geo.ring == RESIDENT else min(geo.ring - sync, steps)
    for st in range_constexpr(ahead):
        if const_expr(st > 0 and st % sync == 0):
            close_dma_group()
        _issue_step(geo, tokens, lay, lds, lane, wave, st, st)
    for k in range_constexpr(steps // sync):
        issued = min(k * sync + ahead, steps)
        later = issued - (k + 1) * sync  # steps issued past the group
        counts = [producer_copies(geo, p) * later for p in range(geo.copiers)]
        assert max(counts) <= VMCNT_MAX
        if const_expr(len(set(counts)) == 1):
            # every copier's count alike: no branch a copier
            ring_publish(counts[0])
        else:
            # a copier's own count in its branch, the one barrier after them
            for p in range_constexpr(geo.copiers):
                if wave == geo.copier0 + p:
                    ring_copies_landed(counts[p])
            ordered_barrier()
        for st in range_constexpr(issued, min(issued + sync, steps)):
            _issue_step(geo, tokens, lay, lds, lane, wave, st, st % geo.ring)


def _weight_step(r_w, base, lane, st):
    """K step ``st``'s weight rows from word ``base`` (its two 64-column
    chunks): this lane's MFMA A operand."""
    at = base + st * 512 + lane * 4
    lo, hi = [
        fx.Vector(
            bo.buffer_load(r_w, w, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
        )
        for w in (at, at + 256)
    ]
    return fx.Vector.from_elements(
        [lo[e] for e in range(4)] + [hi[e] for e in range(4)], fx.Int32
    )


def _lds_code(lds, at, lane):
    """Byte ``lane // 16`` of LDS word ``at``: the E8M0 code of this lane's
    32-column group of a K step."""
    return (fx.Int32(fx.ptr_load(lds + at)) >> (8 * (lane // 16))) & 0xFF


def _token_operand(geo, lay, lds, lane, st, row):
    """K step ``st``'s MFMA B operand out of its stage: this lane's token row
    ``row`` (pieces lane // 16 and 4 + lane // 16) and its code."""
    j = lane // 16
    stage = lay.stages + st % geo.stages * lay.pitch
    base = lds + stage
    vec4 = fx.Vector.make_type(4, fx.Int32)

    def piece(p):
        at = row * (STEP_K // 4) + ((row % 8) ^ p) * 4
        return fx.Vector(fx.ptr_load(base + at, result_type=vec4))

    xlo, xhi = piece(j), piece(4 + j)
    xv = fx.Vector.from_elements(
        [xlo[e] for e in range(4)] + [xhi[e] for e in range(4)], fx.Int32
    )
    if const_expr(geo.token_codes == CODES_STEP):
        codes = stage + geo.ring_rows * STEP_K // 4
        if const_expr(geo.code_bytes == 1):
            return xv, _lds_code(lds, codes + row, lane)
        # a code a word: the MFMA reads its low byte
        return xv, fx.Int32(fx.ptr_load(lds + (codes + row * 4 + j)))
    words = geo.code_words
    return xv, _lds_code(lds, lay.tsc + row * words + (row + st) % words, lane)


def resident_operand(geo, lds, lane, st, row):
    """A RESIDENT ring's K step ``st`` of token row ``row``, read after
    ``ring_gemv`` returned (every step's rows stay in LDS): this lane's MFMA B
    operand and its code, for another GEMV of the same rows."""
    assert geo.ring == RESIDENT
    return _token_operand(geo, ring_layout(geo), lds, lane, st, row)


@traced
def _copy_resident(geo, tokens, lay, lds, lane, wave, ready):
    """A wave's share of the resident token rows where every wave consumes:
    past ``ready``, the token codes, then every step's rows, landed before
    the one barrier (``_produce``)."""
    if const_expr(ready is not None):
        ready()
        _copy_token_codes(geo, tokens, lay, lds, lane, wave, geo.waves)
    _produce(geo, tokens, lay, lds, lane, wave)


@traced
def _consume(geo, weights, lay, lds, lane, wave, out, copy=None, live=None):
    """A consumer wave: its row group on every token tile, the whole K in
    order, the weights ``w_steps`` ahead, the token rows a ``sync_steps``
    group a barrier out of the stages; then ``out(tile, wave, C)``.
    ``copy()``: the wave's own copies of the rows past its weights' issue,
    ending in the first group's barrier (``_copy_resident``). Then its later
    row groups (``RingGeometry.groups``) over the rows already resident, each
    where ``live(row group)`` (default every one)."""
    _first_group(geo, weights, lay, lds, lane, wave, out, copy)
    for g in range_constexpr(1, geo.groups):
        r = wave + g * geo.consumers
        if const_expr(live is None):
            _later_group(geo, weights, lay, lds, lane, wave, g, out)
        else:
            if live(r):
                _later_group(geo, weights, lay, lds, lane, wave, g, out)


@traced
def _later_group(geo, weights, lay, lds, lane, wave, g, out):
    """Consumer ``wave``'s g-th row group (g > 0): the resident rows past the
    first group's barrier, its weights ``w_ahead`` K steps ahead, its code
    panels the g-th group's (``_copy_weight_codes`` landed them before that
    barrier); then ``out(tile, row group, C)``. No barrier: a row group may
    be dead on some waves. Its token operands read again from LDS, their rows
    off a pinned lane (``pin_v``): the earlier group's reads of the same rows,
    CSE'd, would be held through that group's whole K."""
    r = wave + g * geo.consumers
    base = weights.row_base(r)
    ahead = geo.w_steps
    ws = [_weight_step(weights.rows, base, lane, st) for st in range(ahead)]
    ln = pin_v(lane)
    rows = [fx.min(j * TILE + ln % TILE, geo.rows - 1) for j in range(geo.tiles)]
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in rows]
    words = geo.code_words
    panel = g * geo.w_panels
    if const_expr(geo.w_panels > 1):
        panel = panel + wave // (geo.consumers // geo.w_panels)
    wsc = lay.wsc + panel * words
    for st in range_constexpr(geo.steps):
        sa = _lds_code(lds, wsc + st, lane)
        xs = [_token_operand(geo, lay, lds, lane, st, row) for row in rows]
        if const_expr(st + ahead < geo.steps):
            ws.append(_weight_step(weights.rows, base, lane, st + ahead))
        accs = [mfma_scaled(ws[st], xv, acc, sa, sb) for (xv, sb), acc in zip(xs, accs)]
    for j in range_constexpr(geo.tiles):
        out(j, r, accs[j])


@traced
def _first_group(geo, weights, lay, lds, lane, wave, out, copy):
    """``_consume``'s first row group: the consumer's own (``wave``). Its
    first barrier publishes its code copies (``ring_publish``; ``copy``'s:
    the rows' too), each later one releases the group it read
    (``ring_release``)."""
    steps, sync, ahead = geo.steps, geo.sync_steps, geo.w_steps
    base = weights.row_base(wave)
    ws = [_weight_step(weights.rows, base, lane, st) for st in range(ahead)]
    if const_expr(copy is not None):
        copy()
    rows = [fx.min(j * TILE + lane % TILE, geo.rows - 1) for j in range(geo.tiles)]
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in rows]
    words = geo.code_words
    if const_expr(geo.w_panels == 1):
        wsc = lay.wsc
    else:
        wsc = lay.wsc + wave // (geo.consumers // geo.w_panels) * words
    for k in range_constexpr(steps // sync):
        if const_expr(k > 0):
            ring_release()
        elif const_expr(copy is None):
            # this wave's code copies, issued before the weights (two loads a
            # step): the weights stay in flight
            ring_publish(2 * ahead)
        for st in range_constexpr(k * sync, (k + 1) * sync):
            sa = _lds_code(lds, wsc + st, lane)
            xs = [_token_operand(geo, lay, lds, lane, st, row) for row in rows]
            if const_expr(st + ahead < steps):
                ws.append(_weight_step(weights.rows, base, lane, st + ahead))
            accs = [
                mfma_scaled(ws[st], xv, acc, sa, sb) for (xv, sb), acc in zip(xs, accs)
            ]
    for j in range_constexpr(geo.tiles):
        out(j, wave, accs[j])


@traced
def _idle_consumer(geo):
    """A consumer wave without a row group: the consumers' barriers, the
    first publishing its code copies (``ring_publish``), the later ones with
    nothing of its own in flight (no stage read)."""
    for _ in range_constexpr(geo.steps // geo.sync_steps):
        ring_publish()


@traced
def ring_gemv(
    geo, tokens, weights, lds, tid, lane, out, ready=None, active=None, live=None
):  # fmt: skip
    """The GEMV of ``geo`` (``RingGeometry``) over ``tokens`` (``RingTokens``)
    and ``weights`` (``RingWeights``), its LDS at ``lds`` (``ring_layout``).
    ``out(tile, row group, C)``: a row group's C quad of a token tile in its
    lanes (row 4 (lane // 16) + i, token lane % 16 of the tile), stored or
    finished by the caller; nothing waits after it (a row group: consumer c's
    g-th, c + g consumers; ``RingWeights`` indexes its rows and panels the
    same). ``ready()``: run by the copying waves before their first copy of
    a token row or code (one poll of every flag the rows need; every wave
    consuming, past its weights' issue). ``active``: consumers 0 .. active -
    1 own a row group, the others only keep the barriers (default all; not
    where every wave consumes). ``live(row group)``: whether a row group
    runs (``RingGeometry.groups``: its code panels copied and its K loop;
    each consumer's first always does; default every one)."""
    lay = ring_layout(geo)
    wave = uniform(tid // 64)
    if const_expr(ready is None):
        _copy_token_codes(geo, tokens, lay, lds, lane, wave, geo.waves)
    _copy_weight_codes(geo, weights, lay, lds, lane, wave, live)
    if const_expr(geo.producers == 0):
        assert active is None
        copy = functools.partial(
            _copy_resident, geo, tokens, lay, lds, lane, wave, ready
        )
        _consume(geo, weights, lay, lds, lane, wave, out, copy, live)
    elif wave < geo.consumers:
        if const_expr(active is None):
            _consume(geo, weights, lay, lds, lane, wave, out)
        else:
            if wave < active:
                _consume(geo, weights, lay, lds, lane, wave, out)
            else:
                _idle_consumer(geo)
    else:
        if const_expr(ready is not None):
            ready()
            idx = wave - geo.consumers
            _copy_token_codes(geo, tokens, lay, lds, lane, idx, geo.producers)
        _produce(geo, tokens, lay, lds, lane, wave)
