# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's second launch (`dspark_markov_sample`), a
FlyDSL kernel of 1024-thread CTAs: from `markov_logits_and_tile_stats`' key
and low planes and tile statistics, each token's q -- its top ids by bf16
key, cut by the request's top-k and top-p -- stored (`SparseQStore`), and
the token's draft sampled from exactly what was stored. Its host side, the
forms a batch takes and their buffers, is in `dspark_markov_sample`
(`sample_args`).

1. The token's max M, its lowest id, and ``Z = sum_t S_t exp2((m_t - M)
   log2(e) / T)`` from the tile statistics: a wave's head of each block of
   `BLOCK_IDS` ids, the blocks' merged in id order
   (`q_sample_device`).
2. A deterministic token -- greedy, no store row, or M not finite -- drafts
   that id and, with a store row, stores the point mass on it.
3. n = min(num_q_candidates, top-k, ids within `MAX_GAP` nats of M by key): the n largest
   keys, equal keys lowest id first (`top_k_radix_select`), into slots in
   id order. A token of one CTA (``fused``) first selects its cap runs
   (`RUN_IDS` ids each) of the largest run maxima the same way
   (`markov_logits_and_tile_stats`' ``run_max_keys``), then the n largest
   keys of those runs alone, read from the key plane a thread a run: the
   same n keys in the same order as over the whole plane. Every key above
   the n-th largest key c lies in a run whose max is above the cap-th
   largest run max c' (c >= c': the cap runs above or at c' hold a key at
   or above c' each), and the keys at c that the n take, the first in id
   order, lie in the first runs at c' or in runs above it.
4. Each selected id's weight ``exp(l / T - M / T)`` from its full fp32 logit
   (key and low half), the dense op's fp32 score; top-p over them by key,
   ties kept whole, on fixed-point masses (integer sums) against ``top_p
   Z``; q the kept weights over their one fixed-order sum. Steps 1, 2, 4
   and 5 are `q_sample_device`'s.
5. The sampling: the exponential race (``argmax w / -log u`` over the kept
   weights w, q's law, ``u`` Triton's `tl.rand` at the dense op's counter
   for the id, lowest id on a tie). A token whose sampling finds nothing stores
   its max's point mass.

Every count is an integer and every float sum one fixed order: a token's
stored q and sample do not depend on the rest of the batch.

A token runs in one launch (``fused``, a CTA a token) or split over units, a
CTA a unit. A unit holds whole head blocks: it reads only its own
statistics, and its waves' first pass counts under their blocks' maxima,
before the token's is known (`top_k_radix_select.high_byte_cut` reads the
counts under the token's). Each unit runs the first radix pass, then the
second under the token's high digit, then stages its share of the n at its
slots of the token with each entry's low half; steps 4 and 5 run over the n
staged entries. In one launch (``split``) each unit reads every block's
head of the token and merges them itself, the units hand each pass's
histograms over as arrival-count words in the token's own buffer
(`top_k_radix_select.hist_arrive`), and the unit that stages last (the
token's counter) samples and zeroes the counter and the words. On one GPU a
batch whose units one launch cannot hold at once runs a CTA a token: its
selection reads the run maxima and its candidate runs, not the whole plane,
so a CTA holds any token: past `ONE_LAUNCH_LIMITS` (its build's
``max_head_blocks``) it merges its heads a wave's blocks a trip and reads its
run maxima a segment a trip (`top_k_radix_select.PlaneSegments`), holding
none of either. Over TP ranks each token is sampled on its owner
rank in `markov_sample_across_ranks`, which reads the fused form's pieces
from here (`wave_head`, `lds_heads`, `selected_entry`, ...).

The file runs past the 800-line soft ceiling: every launch form
(`kernel_symbols.STAGES`) is one build of this one kernel, so its stages
stay together.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.kernel_symbols import (
    STAGES,
    q_sample_symbol,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
    RUN_IDS,
    STAT_WORDS,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    MASS_WORDS,
    MAX_BLOCKS,
    RACE_SLOTS,
    block_head,
    block_tiles,
    head_block_tiles,
    is_finite,
    key16,
    merge_heads,
    step_row_stores,
    store_point_mass,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    ARRIVAL_PASS_WORDS,
    MAX_UNITS,
    MIN_COPIES,
    PART_STRIDE,
    SPLIT_COPIES,
    THREADS,
    UNIT_HIST_WORDS,
    PlaneSegments,
    RadixHist,
    arrived_unit_hists,
    at_or_above,
    clear_arrival_words,
    count_parts,
    cta_waves,
    high_byte_cut,
    high_pass,
    hist_arrive,
    hist_words,
    kept_unit_hists,
    low_byte_cut,
    low_span,
    max_copies,
    pass_part_words,
    plane_words,
    radix_digit_of_rank,
    select_top_n,
    summed_hist,
    unit_first,
    unit_word,
    within,
    write_selected_slots,
)
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_HEADS_OFFSET
from atom.mono.device import target
from atom.mono.device.ops import (
    CM_DEV,
    launcher,
    lds_bytes,
    rsrc,
    traced,
    uniform,
    uniform_below,
    wave_of,
)
from atom.mono.device.pointers import ld_inv_i32, waitcnt_vm
from atom.mono.device.queue import take, word
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.sampling_params import SAMPLER_EPS

#: How far below the token's max, in nats of l / T, a stored id may lie.
MAX_GAP = 19.0
#: A split launch's token counters: a word a token, each in its own 128-byte line.
COUNT_STRIDE = 32
#: A split token's arrival-count words
#: (`dspark_markov_sample.QSampleWork.counts`): its counter's
#: line, then its units' `hist_arrive` words of the two passes.
ARRIVAL_TOKEN_WORDS = COUNT_STRIDE + 2 * ARRIVAL_PASS_WORDS
#: TP ranks a build's token limits step by (`TokenLimits.max_tp_size`).
TP_SIZE_STEP = 8
#: The staging header's words but the ranks' first slots: the token's M bits,
#: its lowest id, Z bits and n.
_HEAD_WORDS = 4


class TokenLimits(NamedTuple):
    """The most TP ranks, units (ranks x shards) and head blocks a build's
    token has, multiples of `TP_SIZE_STEP`, `MAX_UNITS` and `MAX_BLOCKS`: what
    its loops over them reach, its staging header's size and its LDS. A
    ``split`` token has at most `ONE_LAUNCH_LIMITS`; a ``fused`` one its
    head blocks' (`token_limits`)."""

    max_tp_size: int
    max_units: int
    max_head_blocks: int


ONE_LAUNCH_LIMITS = TokenLimits(TP_SIZE_STEP, MAX_UNITS, MAX_BLOCKS)


def token_limits(tp_size: int, num_units: int, num_head_blocks: int) -> TokenLimits:
    """The least `TokenLimits` holding a token of ``tp_size``, ``num_units`` and
    ``num_head_blocks``."""

    def round_up(count: int, step: int) -> int:
        return max(step, -(-count // step) * step)

    return TokenLimits(
        round_up(tp_size, TP_SIZE_STEP),
        round_up(num_units, MAX_UNITS),
        round_up(num_head_blocks, MAX_BLOCKS),
    )


def staging_header_entries(max_tp_size: int) -> int:
    """A token's leading staging entries (two words each, whole quads): the
    token's M bits, its lowest id, Z bits, n, and each of ``max_tp_size`` ranks'
    first slot and the token's end (``max_tp_size`` + 1)."""
    return -(-(_HEAD_WORDS + max_tp_size + 1) // 4) * 2


#: A timeline build's stamps a CTA (`atom.mono.device.stamps`): 0 start, 1
#: every block's head, 2 the first pass and its digit (a split launch's:
#: past the units' words), 3 the second, 4 the cut counts scanned, 5 the
#: walk (a fused token's: of its ids, past its runs');
#: the CTA that samples, 6 the weights, top-p's 7 offset pass, 8 its floor
#: and 9 radix passes, 10 the kept ids scanned; a split launch's hand-offs,
#: 11 the first's words added (`hist_arrive`) and 12 every unit's in
#: (`arrived_unit_hists`), 13 / 14 the second's; 15 the end.
TIMELINE_STAMPS = 16
#: `TIMELINE_STAMPS`' split hand-off stamps: (words added, every unit's in) of the
#: first pass, the second.
HANDOFF_STAMPS = ((11, 12), (13, 14))
_CURRENT_STREAM = fx.Stream(None)


@traced
def clear_words(ptr, num_words: int, tid):
    """Zero ``num_words`` LDS words from ``ptr``, the CTA's threads striding."""
    for i in range_constexpr(-(-num_words // THREADS)):
        if tid + THREADS * i < num_words:
            fx.ptr_store(Int32(0), ptr + (tid + THREADS * i))


def uniform_words(src, offset, num_quads: int):
    """``4 num_quads`` words from ``offset`` of resource ``src``, uniform."""
    words = []
    for quad_index in range(num_quads):
        quad_words = fx.Vector(
            bo.buffer_load(src, offset + 4 * quad_index, vec_width=4, dtype=T.i32)
        )
        words += [uniform(quad_words[word_index]) for word_index in range(4)]
    return words


def _logit_low_half(low_plane, token_idx, plane_ids, local_id):
    """The low half of the logit of the token's id ``local_id`` (of the plane)."""
    low_plane_rsrc = rsrc(
        low_plane + Int64(token_idx) * Int64(plane_ids) * 2, plane_ids * 2
    )
    halves_word = Int32(
        bo.buffer_load(low_plane_rsrc, local_id >> 1, vec_width=1, dtype=T.i32)
    )
    return ((local_id & 1) == 0).select(
        halves_word & 0xFFFF, (halves_word >> 16) & 0xFFFF
    )


def selected_entry(lds, tid, mine, low_plane_context):
    """Thread ``tid``'s entry of the CTA's selection (LDS slot ``tid``;
    ``mine``: it holds one): (global id, key, low half)."""
    low_plane, token_idx, plane_ids, vocab_start = low_plane_context
    global_id = fx.ptr_load(lds.ids.ptr + tid)
    key = fx.ptr_load(lds.keys.ptr + tid)
    low_half = _logit_low_half(
        low_plane, token_idx, plane_ids, mine.select(global_id - vocab_start, 0)
    )
    return global_id, key, low_half


@traced
def stage_out(
    lds,
    tid,
    taken,
    first,
    low_plane_context,
    token_staging_rsrc,
    header: int,
    cache_modifier: int,
):
    """A unit's ``taken`` selected entries, its LDS slots, into its rank's
    staging entries of the token ``token_staging_rsrc`` at their slots of the token (from ``first``, past the
    ``header`` entries), under cache policy ``cache_modifier``: (global id, key << 16 |
    low half) each."""
    if tid < taken:
        global_id, key, low_half = selected_entry(
            lds, tid, tid < taken, low_plane_context
        )
        packed = fx.Vector.from_elements([global_id, (key << 16) | low_half], fx.Int32)
        bo.buffer_store(
            packed,
            token_staging_rsrc,
            2 * (header + first + tid),
            cache_modifier=cache_modifier,
        )


@traced
def meta_out(head, num_selected, starts, dst, tid, header: int, cache_modifier: int):
    """The token's head, num_selected and each rank's first slot into the
    leading ``header`` entries (`staging_header_entries`) of the staging row
    ``dst``, under cache policy ``cache_modifier``."""
    max_logit, argmax, z = head
    words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32), num_selected, *starts]
    words += [Int32(0)] * (2 * header - len(words))
    if tid == 0:
        for quad_index in range_constexpr(2 * header // 4):
            quad = fx.Vector.from_elements(
                words[4 * quad_index : 4 * quad_index + 4], fx.Int32
            )
            bo.buffer_store(quad, dst, 4 * quad_index, cache_modifier=cache_modifier)


@traced
def _arrive(counter, slot, tid):
    """This unit's device-scope stores done, then its arrival at the token
    counter ``counter``: the count before it, in every thread (through the LDS
    word ``slot``)."""
    waitcnt_vm(0)
    gpu.barrier()
    if tid == 0:
        fx.ptr_store(Int32(take(word(counter))), slot)
    gpu.barrier()
    return uniform(fx.ptr_load(slot))


def staged_entry(
    staging_rsrc,
    starts,
    place,
    tid,
    mine,
    limits: TokenLimits,
    cache_modifier: int = 0,
):
    """Entry ``tid`` of the token's n from the gathered staging ``staging_rsrc`` (read
    under cache policy ``cache_modifier``): at its slot in the token of its rank, the last
    of the build's ``limits.max_tp_size`` whose first slot (``starts``) is at or
    below it (a rank taking none has the next one's first slot)."""
    token_idx, num_tokens, staging_entries_per_token, tp_size = place
    header = staging_header_entries(limits.max_tp_size)
    owner = Int32(0)
    for tp_rank in range_constexpr(1, limits.max_tp_size):
        owner = ((tp_rank < tp_size) & (tid >= starts[tp_rank])).select(tp_rank, owner)
    word_offset = (
        (owner * num_tokens + token_idx) * staging_entries_per_token + header + tid
    ) * 2
    entry = fx.Vector(
        bo.buffer_load(
            staging_rsrc,
            mine.select(word_offset, 0),
            vec_width=2,
            dtype=T.i32,
            cache_modifier=cache_modifier,
        )
    )
    return entry[0], (entry[1] >> 16) & 0xFFFF, entry[1] & 0xFFFF


def rank_starts(before, unit_layout, need, limits: TokenLimits):
    """Each rank's first slot of the token, ``limits.max_tp_size`` + 1 (past
    the last rank, the token's num_selected): its first unit's (`unit_first`
    of ``before``)."""
    _, shard_bits, num_units = unit_layout
    return [
        unit_first(before, fx.min(Int32(rank_index) << shard_bits, num_units), need)[1]
        for rank_index in range(limits.max_tp_size + 1)
    ]


@traced
def radix_cut(
    src_hists, token_idx, unit_layout, reach, cap, lds, lane, tid, max_units: int
):
    """A token's (cut, need, (high_digit, low_digit), num_selected) from its
    units' summed histograms (``src_hists`` the first and second pass's rows,
    a build's ``max_units`` units): as `select` takes them."""
    first_pass_rsrc, second_pass_rsrc = src_hists
    sums = lds.sums.ptr
    summed_hist(first_pass_rsrc, token_idx, unit_layout, sums, tid, max_units)
    high_digit, high_need = high_byte_cut(sums, 1, reach, cap, lane)
    summed_hist(
        second_pass_rsrc, token_idx, unit_layout, sums + UNIT_HIST_WORDS, tid, max_units
    )
    low_got, low_total = radix_digit_of_rank(sums + UNIT_HIST_WORDS, 1, high_need, lane)
    cut, need, low_digit, num_selected = low_byte_cut(
        high_digit, high_need, low_got, low_total, reach, cap
    )
    return cut, need, (high_digit, low_digit), num_selected


def lowest_storable_key(max_logit, temperature):
    """The least key in reach of a max ``max_logit``: never below a live key, so
    -inf's (and NaN's) key is out of reach."""
    return fx.max(
        key16(max_logit - Float32(MAX_GAP) * temperature), Int32(MASKED_KEY + 1)
    )


def token_stats(stats, token_idx, num_local_tiles):
    """The resource of the token's tile statistics on this rank (``[num_tokens,
    num_local_tiles, STAT_WORDS]``)."""
    words = num_local_tiles * STAT_WORDS
    return rsrc(stats + Int64(token_idx) * Int64(words) * 4, words * 4)


@traced
def wave_head(stats_rsrc, block, num_local_tiles, temperature, lane):
    """`block_head` of the rank's block ``block`` (wave uniform)."""
    first_tile, num_tiles = block_tiles(num_local_tiles, block)
    return block_head(stats_rsrc, first_tile * STAT_WORDS, num_tiles, temperature, lane)


@traced
def head_out(head, dst, offset, cache_modifier: int):
    """A block's head words (max_logit, id, Z, 0) at word ``offset`` of the
    resource ``dst`` (lane 0's), under cache policy ``cache_modifier``."""
    max_logit, argmax, z = head
    words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32), Int32(0)]
    bo.buffer_store(
        fx.Vector.from_elements(words, fx.Int32),
        dst,
        offset,
        cache_modifier=cache_modifier,
    )


@traced
def lds_head_out(head, heads, block):
    max_logit, argmax, z = head
    words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32), Int32(0)]
    fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), heads + 4 * block)


def lds_heads(heads):
    """`merge_heads`' reader of the blocks' heads at LDS ``heads``."""

    def head_of(block):
        head_words = fx.Vector(
            fx.ptr_load(heads + 4 * block, result_type=fx.Vector.make_type(4, Int32))
        )
        return head_words[0], head_words[1], head_words[2]

    return head_of


def unit_heads(src, token_idx, unit_layout, blocks_per_unit: int):
    """`merge_heads`' reader of the token's blocks' heads from its units'
    first-pass rows (resource ``src``): block ``block_index`` unit
    ``block_index / blocks_per_unit``'s, its own
    ``block_index % blocks_per_unit``-th."""

    def head_of(block_index):
        offset = (
            unit_word(token_idx, block_index // blocks_per_unit, unit_layout)
            + BLOCK_HEADS_OFFSET
            + 4 * (block_index % blocks_per_unit)
        )
        head_words = fx.Vector(bo.buffer_load(src, offset, vec_width=4, dtype=T.i32))
        return head_words[0], head_words[1], head_words[2]

    return head_of


@traced
def _heads_out(
    stats_rsrc,
    num_local_tiles,
    num_blocks,
    temperature,
    heads,
    lane,
    wave,
    max_head_blocks: int = MAX_BLOCKS,
):
    """Every block's head of the token, of the build's ``max_head_blocks``,
    into LDS ``heads`` (`lds_heads`), wave w blocks w, w + waves, ... (waves
    the `cta_waves`), for the caller's barrier."""
    waves = cta_waves()
    for i in range_constexpr(max_head_blocks // waves):
        block = wave + waves * i
        if block < num_blocks:
            head = wave_head(stats_rsrc, block, num_local_tiles, temperature, lane)
            if lane == 0:
                lds_head_out(head, heads, block)


def hist_copies(lds_layout, most: int, fewest: int, lds_budget: int = 0) -> int:
    """The histogram copies a stage counts into: ``most``, halved until
    ``lds_layout(copies)`` fits ``lds_budget`` bytes (0: the target's LDS
    of a CTA), not below ``fewest``."""
    lds_budget = lds_budget or target.cta_lds_bytes()
    copies = most
    while lds_bytes(lds_layout(copies)) > lds_budget:
        copies //= 2
        assert copies >= fewest, "the stage's LDS does not fit the target"
    return copies


#: The CTAs of a ``fused`` build a CU holds at once, its LDS a share each: a
#: CTA a token, its chain of passes and barriers one token's latency, so two
#: tokens on a CU run each other's under it.
FUSED_CTAS_PER_CU = 2
#: A ``fused`` token's run maxima past `ONE_LAUNCH_LIMITS` a segment of this
#: many keys a thread (`top_k_radix_select.PlaneSegments`): a segment a trip,
#: its words the most a thread holds, so its registers those of the
#: narrowest held build.
FUSED_SEGMENT_KEYS = 16


@functools.cache
def build_stage(
    stage: str,
    int64_out: bool,
    keys_per_thread: int,
    timeline: bool = False,
    limits: TokenLimits = ONE_LAUNCH_LIMITS,
):
    """The launcher of ``stage`` (`STAGES`), int64 output ids where
    ``int64_out``, ``keys_per_thread`` keys a thread of its first pass (a
    ``split`` unit's shard of the key plane, a ``fused`` token's run maxima,
    a segment's of them past `ONE_LAUNCH_LIMITS`); ``timeline``: the
    `TIMELINE_STAMPS` stamps a CTA. Its token has at most ``limits``, a
    ``split`` one's `ONE_LAUNCH_LIMITS`; a ``fused`` token past them merges
    its heads and reads its run maxima a segment a trip
    (`top_k_radix_select.PlaneSegments`)."""
    assert stage in STAGES, stage
    assert keys_per_thread > 0 and keys_per_thread % 8 == 0, (stage, keys_per_thread)
    assert stage == "fused" or limits == ONE_LAUNCH_LIMITS, (stage, limits)
    is_segmented = limits != ONE_LAUNCH_LIMITS
    header = staging_header_entries(limits.max_tp_size)
    blocks_per_unit = keys_per_thread // 8
    # the LDS a stage counts in: the radix passes' and top-p's histograms (a
    # split unit's two passes straight into their partial histograms), in
    # as many copies as its share of the target's LDS holds (`hist_copies`)
    if stage == "split":
        most, fewest, lds_budget = SPLIT_COPIES, 1, 0

        def stage_hist_words(copies: int) -> int:
            return 2 * pass_part_words(copies)

    else:
        most, fewest = max_copies(), MIN_COPIES
        lds_budget = target.cta_lds_bytes() // FUSED_CTAS_PER_CU
        stage_hist_words = hist_words
    # a split launch's units' histogram rows (`kept_unit_hists`), the
    # passes' token sums and its units' counts at the cut
    # (`write_selected_slots`)
    is_split = stage == "split"
    kept_words = 2 * MAX_UNITS * 256 if is_split else 4
    sums_words = 2 * UNIT_HIST_WORDS if is_split else 4
    counts_words = 2 * limits.max_units if is_split else 4

    lanes, waves = wave_of(None), cta_waves()

    def lds_layout(copies: int):
        @fx.struct
        class LdsLayout:
            red: fx.Array[Int32, RACE_SLOTS * waves, 16]
            scan: fx.Array[Int32, 2 * waves, 16]
            hist: fx.Array[Int32, stage_hist_words(copies), 16]
            mass: fx.Array[Int32, MASS_WORDS, 16]
            ids: fx.Array[Int32, THREADS, 16]
            keys: fx.Array[Int32, THREADS, 16]
            sums: fx.Array[Int32, sums_words, 16]
            cnt: fx.Array[Int32, counts_words, 16]
            kept: fx.Array[Int32, kept_words, 16]
            heads: fx.Array[Int32, 4 * limits.max_head_blocks, 16]
            # a split launch's count before its unit's arrival, read by
            # every thread (`_arrive`)
            arrival: fx.Array[Int32, 4, 16]
            # last: every other field at one offset with and without a
            # timeline
            tls: fx.Array[Int64, TIMELINE_STAMPS if timeline else 1, 16]

        return LdsLayout

    copies = hist_copies(lds_layout, most, fewest, lds_budget)
    LdsLayout = lds_layout(copies)
    name = q_sample_symbol(stage, int64_out, keys_per_thread, limits, timeline)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        run_max_keys: Int64,
        tp_size: Int32,
        tp_rank: Int32,
        num_tokens: Int32,
        shard_bits: Int32,
        staging: Int64,
        stage_output: Int64,
        counts: Int64,
        temperatures: Int64,
        top_k: Int64,
        top_p: Int64,
        q_row_base: Int64,
        seed: Int64,
        out: Int64,
        out_stride: Int32,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        num_q_candidates: Int32,
        position: Int32,
        noise_offset: Int64,
        vocab_size: Int32,
        vocab_start: Int32,
        stamps: Int64,
    ):
        token_idx = fx.block_idx.x
        plane_shard = uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform_below(tid // lanes, waves)
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
        tls = lds.tls.ptr
        stamp_begin(timeline, tls, tid, TIMELINE_STAMPS)

        def mark(k: int):
            stamp(timeline, tls, tid, k)

        # the first pass's keys first, nothing they wait on: a split unit's
        # shard of the key plane, a fused token's run maxima (a segment a
        # trip of each pass where they are too many to hold)
        first = plane_shard * (keys_per_thread * THREADS)
        if const_expr(stage == "split"):
            words = plane_words(
                key_plane, token_idx, plane_ids, first, keys_per_thread, tid
            )
        elif const_expr(is_segmented):
            words = PlaneSegments(
                run_max_keys,
                token_idx,
                plane_ids // RUN_IDS,
                first,
                keys_per_thread,
                tid,
            )
        else:
            words = plane_words(
                run_max_keys,
                token_idx,
                plane_ids // RUN_IDS,
                first,
                keys_per_thread,
                tid,
            )
        q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
        clear_words(lds.hist.ptr, stage_hist_words(copies), tid)
        radix = RadixHist(lds.hist.ptr, copies)
        clear_words(lds.mass.ptr, MASS_WORDS, tid)
        if const_expr(stage == "split"):
            # the passes' token sums, added into as the units' words come in
            clear_words(lds.sums.ptr, 2 * UNIT_HIST_WORDS, tid)

        num_units = tp_size << shard_bits
        unit = (tp_rank << shard_bits) + plane_shard
        # a split token's staging entries (gathered, every rank's), and its
        # rank's own of the token
        staging_entries_per_token = header + num_q_candidates
        staging_rsrc = rsrc(
            staging, tp_size * num_tokens * staging_entries_per_token * 8
        )
        token_staging_rsrc = rsrc(
            stage_output + Int64(token_idx) * Int64(staging_entries_per_token) * 8,
            staging_entries_per_token * 8,
        )

        top_k_limit = ld_inv_i32(top_k + Int64(token_idx) * 4)
        cap = (top_k_limit > 0).select(
            fx.min(top_k_limit, num_q_candidates), num_q_candidates
        )
        # 1. the token's head: every block of the token, a wave a block
        # (`_heads_out`), merged by each CTA itself. A split unit's first
        # pass counts under its wave's block's max (`high_byte_cut`) while
        # the merge and the units' counts are in flight; a fused token's
        # under the token's, past the merge.
        stats_rsrc = token_stats(stats, token_idx, num_local_tiles)
        # the temperature past the statistics' resource and read first past
        # a block's loads (its exp2 scale, `block_head`): its wait behind
        # them, not ahead
        temperature = ld_inv_i32(temperatures + Int64(token_idx) * 4).bitcast(Float32)
        if const_expr(stage == "split"):
            num_token_blocks = num_units * blocks_per_unit
        else:
            tiles_per_block = head_block_tiles()
            num_token_blocks = (num_local_tiles + (tiles_per_block - 1)) // (
                tiles_per_block
            )
        _heads_out(
            stats_rsrc,
            num_local_tiles,
            num_token_blocks,
            temperature,
            lds.heads.ptr,
            lane,
            wave,
            limits.max_head_blocks,
        )
        # the LDS cleared above before any wave counts into it: past the
        # head's loads, which this barrier waits behind
        gpu.barrier()
        if const_expr(stage == "split"):
            # the block of the wave's first id
            block = wave * (lanes * keys_per_thread) // (8 * THREADS)
            max_logit_bits = lds_heads(lds.heads.ptr)(
                plane_shard * blocks_per_unit + block
            )[0]
            wave_reach = lowest_storable_key(
                max_logit_bits.bitcast(Float32), temperature
            )
        sampled = (q_base >= 0) & (temperature > Float32(SAMPLER_EPS))
        mark(1)

        low_plane_context = (low_plane, token_idx, plane_ids, vocab_start)
        outs = (
            step_row_stores(
                (q_ids, q_probs, q_meta, num_q_candidates),
                out,
                out_stride,
                q_base,
                position,
                token_idx,
                int64_out,
            ),
        )
        sampling_inputs = (
            ld_inv_i32(seed),
            noise_offset + Int64(token_idx) * Int64(vocab_size),
            top_p,
        )
        finish_context = (lane, wave, lds, tid, mark)
        if const_expr(stage == "fused"):
            max_logit, argmax, z = merge_heads(
                lds_heads(lds.heads.ptr),
                num_token_blocks,
                temperature,
                lane,
                limits.max_head_blocks,
            )
            token_context = (max_logit, z, temperature, argmax, q_base, token_idx)
            if sampled & is_finite(max_logit):
                # 3. the cap runs of the largest run maxima in reach (every
                # segment of them), a thread a run in id order, then the n
                # largest keys of their ids; then 4 and 5
                reach = lowest_storable_key(max_logit, temperature)
                high_pass(words, reach, radix, lane, tid)
                run_context = (lane, wave, lds, keys_per_thread * tid, mark)
                num_runs = select_top_n(words, reach, cap, radix, run_context)
                # past the run plane's end where the thread holds no run:
                # its keys read 0, below reach
                run = (tid < num_runs).select(
                    fx.ptr_load(lds.ids.ptr + tid), plane_ids // RUN_IDS
                )
                run_words = plane_words(
                    key_plane, token_idx, plane_ids, Int32(0), RUN_IDS, run
                )
                high_pass(run_words, reach, radix, lane, tid)
                id_context = (lane, wave, lds, vocab_start + run * RUN_IDS, mark)
                num_selected = select_top_n(run_words, reach, cap, radix, id_context)
                entry = selected_entry(lds, tid, tid < num_selected, low_plane_context)
                weigh_cut_store_and_sample(
                    entry,
                    num_selected,
                    token_context,
                    sampling_inputs,
                    outs,
                    int64_out,
                    finish_context,
                )
            else:
                # 2. a deterministic token
                store_point_mass(argmax, q_base, outs, int64_out, tid)
        elif const_expr(stage == "split"):
            # the token's units hand each pass's histograms over as
            # arrival-count words past the token's counter (`hist_arrive`),
            # each unit waiting on its bins' words themselves; the unit that
            # stages last (the token's counter) runs steps 4 and 5 (or 2), then
            # zeroes the counter and the words: every unit is past its reads
            # of them there
            heads = lds_heads(lds.heads.ptr)
            select_context = (
                lane,
                wave,
                lds,
                vocab_start + first + keys_per_thread * tid,
                mark,
            )
            if sampled:
                counter = counts + Int64(token_idx) * (ARRIVAL_TOKEN_WORDS * 4)
                arrivals = counter + COUNT_STRIDE * 4
                arrivals_rsrc = rsrc(arrivals, 2 * ARRIVAL_PASS_WORDS * 4)
                # each pass counted straight into its own partial
                # histograms, and the units' histograms summed as they come in
                parts_high = lds.hist.ptr
                parts_low = parts_high + pass_part_words(copies)
                kept = lds.kept.ptr
                sums = lds.sums.ptr
                count_parts(words, at_or_above(wave_reach), 1, parts_high, copies, lane)
                hist_arrive(parts_high, copies, arrivals, unit, tid, PART_STRIDE)
                mark(HANDOFF_STAMPS[0][0])
                # the merge while the units' words are in flight
                token_head = merge_heads(heads, num_token_blocks, temperature, lane)
                arrived_unit_hists(arrivals_rsrc, 0, num_units, kept, sums, lane, wave)
                mark(HANDOFF_STAMPS[0][1])
                live = is_finite(token_head[0])
                num_selected = Int32(0)
                if live:
                    reach = lowest_storable_key(token_head[0], temperature)
                    high_digit, high_need = high_byte_cut(sums, 1, reach, cap, lane)
                    mark(2)
                    span_start, span = low_span(high_digit, reach)
                    count_parts(
                        words, within(span_start, span), 0, parts_low, copies, lane
                    )
                    second_pass_arrivals = arrivals + ARRIVAL_PASS_WORDS * 4
                    hist_arrive(
                        parts_low,
                        copies,
                        second_pass_arrivals,
                        unit,
                        tid,
                        PART_STRIDE,
                    )
                    mark(HANDOFF_STAMPS[1][0])
                    second_pass_kept = kept + MAX_UNITS * 256
                    second_pass_sums = sums + UNIT_HIST_WORDS
                    arrived_unit_hists(
                        arrivals_rsrc,
                        ARRIVAL_PASS_WORDS,
                        num_units,
                        second_pass_kept,
                        second_pass_sums,
                        lane,
                        wave,
                    )
                    mark(HANDOFF_STAMPS[1][1])
                    low_got, low_total = radix_digit_of_rank(
                        second_pass_sums, 1, high_need, lane
                    )
                    cut, need, low_digit, num_selected = low_byte_cut(
                        high_digit, high_need, low_got, low_total, reach, cap
                    )
                    mark(3)
                    split = (
                        kept_unit_hists(kept, lane),
                        num_units,
                        (high_digit, low_digit),
                        unit,
                        MAX_UNITS,
                    )
                    taken, first_slot, _ = write_selected_slots(
                        words, cut, need, select_context, split
                    )
                    stage_out(
                        lds,
                        tid,
                        taken,
                        first_slot,
                        low_plane_context,
                        token_staging_rsrc,
                        header,
                        CM_DEV,
                    )
                if _arrive(counter, lds.arrival.ptr, tid) == num_units - 1:
                    token_max_logit, token_argmax, token_z = token_head
                    if live:
                        place = (
                            token_idx,
                            num_tokens,
                            staging_entries_per_token,
                            Int32(1),
                        )
                        starts = [Int32(0)] * limits.max_tp_size
                        staged = staged_entry(
                            staging_rsrc,
                            starts,
                            place,
                            tid,
                            tid < num_selected,
                            limits,
                            CM_DEV,
                        )
                        weigh_cut_store_and_sample(
                            staged,
                            num_selected,
                            (
                                token_max_logit,
                                token_z,
                                temperature,
                                token_argmax,
                                q_base,
                                token_idx,
                            ),
                            sampling_inputs,
                            outs,
                            int64_out,
                            finish_context,
                        )
                    else:
                        store_point_mass(token_argmax, q_base, outs, int64_out, tid)
                    # past the sampling: nothing of the token waits on these
                    if tid == 0:
                        bo.buffer_store(
                            Int32(0), rsrc(counter, 4), 0, cache_modifier=CM_DEV
                        )
                    clear_arrival_words(arrivals_rsrc, 2, num_units, lane, wave)
            elif plane_shard == 0:
                # 2. a deterministic token
                greedy_head = merge_heads(heads, num_token_blocks, temperature, lane)
                store_point_mass(greedy_head[1], q_base, outs, int64_out, tid)
        mark(TIMELINE_STAMPS - 1)
        stamp_flush(
            timeline,
            tls,
            stamps,
            tid,
            (token_idx << shard_bits) + plane_shard,
            TIMELINE_STAMPS,
        )

    @launcher(name)
    def launch(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        run_max_keys: Int64,
        tp_size: Int32,
        tp_rank: Int32,
        num_tokens: Int32,
        shard_bits: Int32,
        staging: Int64,
        stage_output: Int64,
        counts: Int64,
        temperatures: Int64,
        top_k: Int64,
        top_p: Int64,
        q_row_base: Int64,
        seed: Int64,
        out: Int64,
        out_stride: Int32,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        num_q_candidates: Int32,
        position: Int32,
        noise_offset: Int64,
        vocab_size: Int32,
        vocab_start: Int32,
        stamps: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            key_plane,
            low_plane,
            plane_ids,
            stats,
            num_local_tiles,
            run_max_keys,
            tp_size,
            tp_rank,
            num_tokens,
            shard_bits,
            staging,
            stage_output,
            counts,
            temperatures,
            top_k,
            top_p,
            q_row_base,
            seed,
            out,
            out_stride,
            q_ids,
            q_probs,
            q_meta,
            num_q_candidates,
            position,
            noise_offset,
            vocab_size,
            vocab_start,
            stamps,
        ).launch(grid=(num_tokens, 1 << shard_bits, 1), block=(THREADS,), stream=stream)

    return launch
