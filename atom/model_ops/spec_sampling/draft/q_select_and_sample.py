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
(`top_k_radix_select.hist_arrive`), and the CTA that stages the last unit
(the token's counter) samples and zeroes the words.

A split CTA runs the units it holds (`queue.claim_unit`, the token's
claim words, tag `CLAIMED`): its own, claimed past its first block's loads
(`_heads_out`), unless another CTA claimed it first; then, as a rescue, any
unit whose words its first pass finds short and no CTA holding
(`top_k_radix_select.arrived_unit_hists`), claimed and its first pass
handed over before it waits again. So a CTA waits only on a unit some running CTA holds
and puts each held unit's pass before its next wait: every wait ends
whatever the GPU keeps resident, and a CTA whose unit was claimed from
under it does nothing but finish. Each CTA adds its units and one
`CTA_FINISH` to the token's counter once (`_finish`); the last to finish
zeroes the counter and the claims, past every claim and read of them. A
token not sampled waits on nothing: its CTAs give their claims back. On one
GPU a batch whose units one launch cannot hold at once runs a CTA a token: its
selection reads the run maxima and its candidate runs, not the whole plane,
so a CTA holds any token: past `MAX_BLOCKS` head blocks (its build's
``max_head_blocks``, `head_block_limit`) it merges its heads a wave's blocks a trip and reads its
run maxima a segment a trip (`top_k_radix_select.PlaneSegments`), holding
none of either. Over TP ranks each token is sampled on its owner
rank, or on every rank for a batch the launch replicates, in
`markov_sample_across_ranks`, which reads the fused form's pieces
from here (`wave_head`, `lds_heads`, `selected_entry`, ...).

The file runs past the 800-line soft ceiling: every launch form
(`kernel_symbols.STAGES`) is one build of this one kernel, so its stages
stay together.
"""

import functools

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
    token_cap,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    ARRIVAL_PASS_WORDS,
    MIN_COPIES,
    PART_STRIDE,
    SPLIT_COPIES,
    PlaneSegments,
    RadixHist,
    arrived_rescued_hists,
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
    unit_counts_out,
    within,
    write_selected_slots,
)
from atom.model_ops.spec_sampling.draft.unit_plan import (
    BLOCK_IDS,
    MAX_UNITS,
    THREADS,
    UNIT_HIST_WORDS,
)
from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    WITHIN_LAUNCH,
    HandOffAccess,
    store_hand_off,
)
from atom.mono.device import target
from atom.mono.device.ops import (
    launcher,
    lds_bytes,
    popcount,
    rsrc,
    traced,
    uniform,
    uniform_below,
    unlikely,
    vector_memory_landed,
    wave_of,
)
from atom.mono.device.pointers import ld_inv_i32
from atom.mono.device.queue import claim_unit, word
from atom.sampling_params import SAMPLER_EPS

#: How far below the token's max, in nats of l / T, a stored id may lie.
MAX_GAP = 19.0
#: A split launch's token counters: a word a token, each in its own 128-byte line.
COUNT_STRIDE = 32
#: A split token counter's high half counts the CTAs finished, its low half
#: the units staged: a CTA adds its units and one `CTA_FINISH`, once
#: (`_finish`).
_CTA_FINISH_SHIFT = 16
CTA_FINISH = 1 << _CTA_FINISH_SHIFT
#: The tag a split token's units are claimed with (`queue.claim_unit`): a
#: constant, the token's last CTA to finish putting the words back to 0.
CLAIMED = 1
#: A split token's claims' 32-bit words: an Int64 claim a unit.
TOKEN_CLAIM_WORDS = 2 * MAX_UNITS
#: A split token's first claim word: past its counter's line and its units'
#: `hist_arrive` words of the two passes.
CLAIMS_WORD = COUNT_STRIDE + 2 * ARRIVAL_PASS_WORDS
#: A split token's words (`dspark_markov_sample.QSampleWork.counts`): its
#: counter's line, its units' `hist_arrive` words, its units' claims.
ARRIVAL_TOKEN_WORDS = CLAIMS_WORD + TOKEN_CLAIM_WORDS
# The words of a split CTA's LDS ``token_sync``: the token counter before
# its finish (`_finish`), whether it holds its own unit, the units its first
# pass found no CTA holding (`arrived_unit_hists`), and a rescue's claim
# (`_claim_shared`).
_FINISH_WORD, _OWN_CLAIM_WORD, _RESCUE_UNITS_WORD, _RESCUE_CLAIM_WORD = range(4)
_CURRENT_STREAM = fx.Stream(None)


def fits_one_launch(num_units: int, num_head_blocks: int) -> bool:
    """Whether a token of ``num_units`` units and ``num_head_blocks`` head
    blocks fits a ``split`` launch: its LDS keeps `MAX_UNITS` units'
    histograms and `MAX_BLOCKS` blocks' heads."""
    return num_units <= MAX_UNITS and num_head_blocks <= MAX_BLOCKS


def head_block_limit(num_head_blocks: int) -> int:
    """The least multiple of `MAX_BLOCKS` holding ``num_head_blocks``: a
    ``fused`` build's ``max_head_blocks``."""
    return max(MAX_BLOCKS, -(-num_head_blocks // MAX_BLOCKS) * MAX_BLOCKS)


@traced
def clear_words(ptr, num_words: int, tid):
    """Zero ``num_words`` LDS words from ``ptr``, the CTA's threads striding."""
    for i in range_constexpr(-(-num_words // THREADS)):
        if tid + THREADS * i < num_words:
            fx.ptr_store(Int32(0), ptr + (tid + THREADS * i))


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
    access: HandOffAccess,
):
    """A unit's ``taken`` selected entries, its LDS slots, into the token's
    staging entries ``token_staging_rsrc`` at their slots of the token (from
    ``first``), a hand-off to ``access``'s reader: (global id, key << 16 |
    low half) each."""
    if tid < taken:
        global_id, key, low_half = selected_entry(
            lds, tid, tid < taken, low_plane_context
        )
        packed = fx.Vector.from_elements([global_id, (key << 16) | low_half], fx.Int32)
        store_hand_off(access, packed, token_staging_rsrc, 2 * (first + tid))


@traced
def _finish(counter, num_units_held, slot, tid):
    """This CTA's device-scope stores and reads done, then its one add to the
    token counter ``counter``: its ``num_units_held`` units staged and one
    `CTA_FINISH` -> the count before it, in every thread (through the LDS
    word ``slot``)."""
    vector_memory_landed()
    gpu.barrier()
    if tid == 0:
        count_before = fx.llvm.atomic_add(
            word(counter), num_units_held + CTA_FINISH, syncscope="agent"
        )
        fx.ptr_store(Int32(count_before), slot)
    gpu.barrier()
    return uniform(fx.ptr_load(slot))


def _is_sampler(count_before, num_units_held, num_units):
    """Whether the CTA whose `_finish` read ``count_before`` staged the
    token's last units: it samples the token and zeroes its `hist_arrive`
    words, every holder past its reads of them."""
    units_staged = count_before & (CTA_FINISH - 1)
    return (num_units_held > 0) & (units_staged + num_units_held == num_units)


def _is_last_to_finish(count_before, num_units):
    """Whether the CTA whose `_finish` read ``count_before`` is the token's
    last to finish: it zeroes the counter and the claims, every CTA past its
    claim and reads of them, a CTA whose unit was claimed from under it among
    them."""
    return (count_before >> _CTA_FINISH_SHIFT) + 1 == num_units


@traced
def _claim_shared(claims, unit, slot, tid):
    """Unit ``unit`` claimed (`queue.claim_unit`, `CLAIMED`) by thread 0:
    whether it won, in every thread (through the LDS word ``slot``). A
    barrier first: every thread past its read of the slot's previous
    claim."""
    gpu.barrier()
    if tid == 0:
        is_won = claim_unit(claims, unit, CLAIMED) != Int64(CLAIMED)
        fx.ptr_store(is_won.select(Int32(1), Int32(0)), slot)
    gpu.barrier()
    return uniform(fx.ptr_load(slot)) != 0


def _release_claim(claims, unit):
    """Unit ``unit``'s claim word back to 0, read next past the launch
    boundary (a plain store)."""
    zero = fx.Vector.from_elements([Int32(0), Int32(0)], fx.Int32)
    bo.buffer_store(
        zero,
        rsrc(claims, TOKEN_CLAIM_WORDS * 4),
        2 * unit,
        cache_modifier=ACROSS_LAUNCHES.cache,
    )


def staged_entry(token_staging_rsrc, tid, mine, access: HandOffAccess):
    """Entry ``tid`` of the token's n from its staging entries
    ``token_staging_rsrc`` (read as ``access`` says)."""
    entry = fx.Vector(
        bo.buffer_load(
            token_staging_rsrc,
            mine.select(2 * tid, 0),
            vec_width=2,
            dtype=T.i32,
            cache_modifier=access.cache,
        )
    )
    return entry[0], (entry[1] >> 16) & 0xFFFF, entry[1] & 0xFFFF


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
def wave_head(stats_rsrc, block, num_local_tiles, temperature, lane, between=None):
    """`block_head` of the rank's block ``block`` (wave uniform), ``between``
    past its loads as `block_head` takes it."""
    first_tile, num_tiles = block_tiles(num_local_tiles, block)
    return block_head(
        stats_rsrc, first_tile * STAT_WORDS, num_tiles, temperature, lane, between
    )


@traced
def lds_head_out(head, heads, block):
    """``head`` (`block_head`'s max, lowest id at it, Z) into block
    ``block``'s quad of LDS ``heads`` (`lds_heads`)."""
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


@traced
def _first_head_out(
    stats_rsrc, num_local_tiles, num_blocks, temperature, heads, lane, wave, between
):
    """`_heads_out`' first block of the wave (block ``wave``), ``between``
    past its loads (`block_head`): -> its Int64 result, 0 in a wave without
    a block."""
    between_result = Int64(0)
    if wave < num_blocks:
        head, between_result = wave_head(
            stats_rsrc, wave, num_local_tiles, temperature, lane, between
        )
        if lane == 0:
            lds_head_out(head, heads, wave)
    return between_result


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
    between=None,
):
    """Every block's head of the token, of the build's ``max_head_blocks``,
    into LDS ``heads`` (`lds_heads`), wave w blocks w, w + waves, ... (waves
    the `cta_waves`), for the caller's barrier. With ``between`` (a callable
    returning an Int64): called past the loads of each wave's first block
    (`_first_head_out`); -> its result, else None."""
    waves = cta_waves()
    between_result = None
    for i in range_constexpr(max_head_blocks // waves):
        block = wave + waves * i
        if const_expr(i == 0 and between is not None):
            between_result = _first_head_out(
                stats_rsrc,
                num_local_tiles,
                num_blocks,
                temperature,
                heads,
                lane,
                wave,
                between,
            )
        else:
            if block < num_blocks:
                head = wave_head(stats_rsrc, block, num_local_tiles, temperature, lane)
                if lane == 0:
                    lds_head_out(head, heads, block)
    return between_result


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
#: A ``fused`` token's run maxima past `MAX_BLOCKS` head blocks a segment of
#: this many keys a thread (`top_k_radix_select.PlaneSegments`): a segment a
#: trip, its words the most a thread holds, so its registers those of the
#: narrowest held build.
FUSED_SEGMENT_KEYS = 16


@functools.cache
def build_stage(
    stage: str,
    int64_out: bool,
    keys_per_thread: int,
    max_head_blocks: int = MAX_BLOCKS,
):
    """The launcher of ``stage`` (`STAGES`), int64 output ids where
    ``int64_out``, ``keys_per_thread`` keys a thread of its first pass (a
    ``split`` unit's shard of the key plane, a ``fused`` token's run maxima,
    a segment's of them past `MAX_BLOCKS` head blocks). Its token has at
    most ``max_head_blocks`` head blocks (`head_block_limit`), a ``split``
    one `MAX_BLOCKS` (`fits_one_launch`); a ``fused`` token past them merges
    its heads and reads its run maxima a segment a trip
    (`top_k_radix_select.PlaneSegments`)."""
    assert stage in STAGES, stage
    assert keys_per_thread > 0 and keys_per_thread % 8 == 0, (stage, keys_per_thread)
    assert stage == "fused" or max_head_blocks == MAX_BLOCKS, (stage, max_head_blocks)
    is_segmented = max_head_blocks != MAX_BLOCKS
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
    counts_words = 2 * MAX_UNITS if is_split else 4

    lanes, waves = wave_of(None), cta_waves()
    # a split token's claims given back a lane of wave 0 each
    assert MAX_UNITS <= lanes, lanes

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
            unit_counts: fx.Array[Int32, counts_words, 16]
            kept: fx.Array[Int32, kept_words, 16]
            heads: fx.Array[Int32, 4 * max_head_blocks, 16]
            # a split CTA's words every thread reads past a barrier, its
            # token's claims and counter (`_FINISH_WORD` ..)
            token_sync: fx.Array[Int32, 4, 16]

        return LdsLayout

    copies = hist_copies(lds_layout, most, fewest, lds_budget)
    LdsLayout = lds_layout(copies)
    name = q_sample_symbol(stage, int64_out, keys_per_thread, max_head_blocks)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        run_max_keys: Int64,
        shard_bits: Int32,
        staging: Int64,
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
    ):
        token_idx = fx.block_idx.x
        plane_shard = uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform_below(tid // lanes, waves)
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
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

        num_units = 1 << shard_bits
        # a split token's staging entries
        token_staging_rsrc = rsrc(
            staging + Int64(token_idx) * Int64(num_q_candidates) * 8,
            num_q_candidates * 8,
        )

        cap = token_cap(top_k, token_idx, num_q_candidates)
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
        between = None
        if const_expr(stage == "split"):
            # the token's counter, its units' arrival-count words and claims
            counter = counts + Int64(token_idx) * (ARRIVAL_TOKEN_WORDS * 4)
            claims = counter + CLAIMS_WORD * 4

            def claim_own_unit():
                # this CTA's unit claimed past a block's loads, before the
                # token is known sampled (its temperature): its round trip
                # behind theirs, the claim word given back below where the
                # token is not sampled
                own_claim = Int64(CLAIMED)
                if tid == 0:
                    own_claim = claim_unit(claims, plane_shard, CLAIMED)
                return own_claim

            between = claim_own_unit
        own_claim = _heads_out(
            stats_rsrc,
            num_local_tiles,
            num_token_blocks,
            temperature,
            lds.heads.ptr,
            lane,
            wave,
            max_head_blocks,
            between,
        )
        if const_expr(stage == "split"):
            token_sync = lds.token_sync.ptr
            holds_own_unit = own_claim != Int64(CLAIMED)
            if tid == 0:
                fx.ptr_store(
                    holds_own_unit.select(Int32(1), Int32(0)),
                    token_sync + _OWN_CLAIM_WORD,
                )
                fx.ptr_store(Int32(0), token_sync + _RESCUE_UNITS_WORD)
        # the LDS cleared above before any wave counts into it: past the
        # head's loads, which this barrier waits behind
        gpu.barrier()
        if const_expr(stage == "split"):

            def unit_wave_reach(unit):
                # the reach of the wave's block of unit ``unit`` (the block
                # of the wave's first id), its first pass's count under it
                block = wave * (lanes * keys_per_thread) // BLOCK_IDS
                max_logit_bits = lds_heads(lds.heads.ptr)(
                    unit * blocks_per_unit + block
                )[0]
                return lowest_storable_key(max_logit_bits.bitcast(Float32), temperature)

            wave_reach = unit_wave_reach(plane_shard)
        sampled = (q_base >= 0) & (temperature > Float32(SAMPLER_EPS))

        low_plane_context = (low_plane, token_idx, plane_ids, vocab_start)
        q_row_stores = (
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
        finish_context = (lane, wave, lds, tid)
        if const_expr(stage == "fused"):
            max_logit, argmax, z = merge_heads(
                lds_heads(lds.heads.ptr),
                num_token_blocks,
                temperature,
                lane,
                max_head_blocks,
            )
            token_context = (max_logit, z, temperature, argmax, q_base, token_idx)
            if sampled & is_finite(max_logit):
                # 3. the cap runs of the largest run maxima in reach (every
                # segment of them), a thread a run in id order, then the n
                # largest keys of their ids; then 4 and 5
                reach = lowest_storable_key(max_logit, temperature)
                high_pass(words, reach, radix, lane, tid)
                run_context = (lane, wave, lds, keys_per_thread * tid)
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
                id_context = (lane, wave, lds, vocab_start + run * RUN_IDS)
                num_selected = select_top_n(run_words, reach, cap, radix, id_context)
                entry = selected_entry(lds, tid, tid < num_selected, low_plane_context)
                weigh_cut_store_and_sample(
                    entry,
                    num_selected,
                    token_context,
                    sampling_inputs,
                    q_row_stores,
                    int64_out,
                    finish_context,
                )
            else:
                # 2. a deterministic token
                store_point_mass(argmax, q_base, q_row_stores, int64_out, tid)
        elif const_expr(stage == "split"):
            # the token's units hand each pass's histograms over as
            # arrival-count words past the token's counter (`hist_arrive`),
            # each unit waiting on its bins' words themselves. A CTA runs the
            # units it holds (module doc): its own where its claim won, and
            # any its first pass's wait finds no CTA holding. The CTA that
            # stages the last unit runs steps 4 and 5 (or 2) and zeroes the
            # words, every holder past its reads of them; the last to finish
            # zeroes the counter and the claims.
            heads = lds_heads(lds.heads.ptr)
            if sampled:
                arrivals = counter + COUNT_STRIDE * 4
                arrivals_rsrc = rsrc(arrivals, 2 * ARRIVAL_PASS_WORDS * 4)
                second_pass_arrivals = arrivals + ARRIVAL_PASS_WORDS * 4
                # each pass counted straight into its own partial
                # histograms, and the units' histograms summed as they come in
                parts_high = lds.hist.ptr
                parts_low = parts_high + pass_part_words(copies)
                kept = lds.kept.ptr
                sums = lds.sums.ptr

                def unit_keys(unit):
                    # a held unit's keys on the rescue path, read where its
                    # pass needs them: one unit's keys held at a time
                    return plane_words(
                        key_plane,
                        token_idx,
                        plane_ids,
                        unit * (keys_per_thread * THREADS),
                        keys_per_thread,
                        tid,
                    )

                def hand_over_pass(keys, inside_of, byte, parts, pass_arrivals, unit):
                    count_parts(keys, inside_of, byte, parts, copies, lane)
                    hist_arrive(parts, copies, pass_arrivals, unit, tid, PART_STRIDE)

                def publish_unit_counts(digits):
                    # every unit's keys above the cut and at it, whichever
                    # unit stages (`unit_counts_out`)
                    unit_counts_out(
                        kept_unit_hists(kept, lane),
                        num_units,
                        digits,
                        lds.unit_counts.ptr,
                        lane,
                        wave,
                    )

                def stage_unit(keys, unit, cut_info, publish_counts):
                    # ``publish_counts``: `write_selected_slots`' (None: the
                    # units' counts written ahead)
                    cut, need, _ = cut_info
                    unit_first = unit * (keys_per_thread * THREADS)
                    select_context = (
                        lane,
                        wave,
                        lds,
                        vocab_start + unit_first + keys_per_thread * tid,
                    )
                    split = (publish_counts, num_units, unit)
                    taken, first_slot, _ = write_selected_slots(
                        keys, cut, need, select_context, split
                    )
                    stage_out(
                        lds,
                        tid,
                        taken,
                        first_slot,
                        low_plane_context,
                        token_staging_rsrc,
                        WITHIN_LAUNCH,
                    )

                def select_and_stage(
                    token_max_logit, hand_over_second_pass, stage_units
                ):
                    # past the first pass's wait: the second pass of the
                    # held units (``hand_over_second_pass``) and its wait, then
                    # their staging (``stage_units``) -> n
                    num_selected = Int32(0)
                    if is_finite(token_max_logit):
                        reach = lowest_storable_key(token_max_logit, temperature)
                        high_digit, high_need = high_byte_cut(sums, 1, reach, cap, lane)
                        span_start, span = low_span(high_digit, reach)
                        hand_over_second_pass(within(span_start, span))
                        second_pass_sums = sums + UNIT_HIST_WORDS
                        arrived_unit_hists(
                            arrivals_rsrc,
                            ARRIVAL_PASS_WORDS,
                            num_units,
                            kept + MAX_UNITS * 256,
                            second_pass_sums,
                            lane,
                            wave,
                        )
                        low_got, low_total = radix_digit_of_rank(
                            second_pass_sums, 1, high_need, lane
                        )
                        cut, need, low_digit, num_selected = low_byte_cut(
                            high_digit, high_need, low_got, low_total, reach, cap
                        )
                        stage_units((cut, need, (high_digit, low_digit)))
                    return num_selected

                def hand_over_own_second_pass(inside_of):
                    hand_over_pass(
                        words,
                        inside_of,
                        0,
                        parts_low,
                        second_pass_arrivals,
                        plane_shard,
                    )

                def stage_own_unit(cut_info):
                    # the units' counts in the LDS phase of its scans
                    stage_unit(
                        words,
                        plane_shard,
                        cut_info,
                        lambda: publish_unit_counts(cut_info[2]),
                    )

                def rescue_and_select(token_max_logit, rescue_units):
                    # the cold path: each of ``rescue_units`` claimed and,
                    # where won, its first pass handed over before any
                    # further wait;
                    # then every unit held (its keys read again: none held
                    # from the entry) through the second pass and the staging
                    # -> (units held, n)
                    held_units = Int32(1) << plane_shard
                    pending = rescue_units
                    while pending != 0:
                        unit = Int32(fx.cttz(pending))
                        pending = pending & (pending - 1)
                        rescue_claim = token_sync + _RESCUE_CLAIM_WORD
                        if _claim_shared(claims, unit, rescue_claim, tid):
                            held_units = held_units | (Int32(1) << unit)
                            # the partial histograms zero again, past the
                            # last pass's reads of them (the claim's barrier)
                            clear_words(parts_high, pass_part_words(copies), tid)
                            gpu.barrier()
                            hand_over_pass(
                                unit_keys(unit),
                                at_or_above(unit_wave_reach(unit)),
                                1,
                                parts_high,
                                arrivals,
                                unit,
                            )
                    arrived_rescued_hists(
                        arrivals_rsrc, rescue_units, kept, sums, lane, wave
                    )

                    def each_held_unit(run_unit):
                        units = held_units
                        while units != 0:
                            unit = Int32(fx.cttz(units))
                            units = units & (units - 1)
                            # the previous unit's LDS reads done
                            gpu.barrier()
                            run_unit(unit)

                    def hand_over_held_second_pass(inside_of):
                        def hand_over_unit(unit):
                            clear_words(parts_low, pass_part_words(copies), tid)
                            gpu.barrier()
                            hand_over_pass(
                                unit_keys(unit),
                                inside_of,
                                0,
                                parts_low,
                                second_pass_arrivals,
                                unit,
                            )

                        each_held_unit(hand_over_unit)

                    def stage_held_units(cut_info):
                        # the units' counts once, ahead of every held unit's
                        # staging (`each_held_unit`'s barrier past them)
                        publish_unit_counts(cut_info[2])

                        def stage_held_unit(unit):
                            stage_unit(unit_keys(unit), unit, cut_info, None)

                        each_held_unit(stage_held_unit)

                    return popcount(held_units), select_and_stage(
                        token_max_logit, hand_over_held_second_pass, stage_held_units
                    )

                num_units_held = Int32(0)
                num_selected = Int32(0)
                token_head = (Float32(0.0), Int32(0), Float32(0.0))
                if uniform(fx.ptr_load(token_sync + _OWN_CLAIM_WORD)) != 0:
                    num_units_held = Int32(1)
                    hand_over_pass(
                        words,
                        at_or_above(wave_reach),
                        1,
                        parts_high,
                        arrivals,
                        plane_shard,
                    )
                    # the merge while the units' words are in flight
                    token_head = merge_heads(heads, num_token_blocks, temperature, lane)
                    rescue_units_word = token_sync + _RESCUE_UNITS_WORD
                    arrived_unit_hists(
                        arrivals_rsrc,
                        0,
                        num_units,
                        kept,
                        sums,
                        lane,
                        wave,
                        (claims, CLAIMED, rescue_units_word),
                    )
                    rescue_units = uniform(fx.ptr_load(rescue_units_word))
                    if unlikely(rescue_units != 0):
                        num_units_held, num_selected = rescue_and_select(
                            token_head[0], rescue_units
                        )
                    else:
                        num_selected = select_and_stage(
                            token_head[0], hand_over_own_second_pass, stage_own_unit
                        )
                count_before = _finish(
                    counter, num_units_held, token_sync + _FINISH_WORD, tid
                )
                if _is_sampler(count_before, num_units_held, num_units):
                    token_max_logit, token_argmax, token_z = token_head
                    if is_finite(token_max_logit):
                        staged = staged_entry(
                            token_staging_rsrc,
                            tid,
                            tid < num_selected,
                            WITHIN_LAUNCH,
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
                            q_row_stores,
                            int64_out,
                            finish_context,
                        )
                    else:
                        store_point_mass(
                            token_argmax, q_base, q_row_stores, int64_out, tid
                        )
                    # past the sampling: nothing of the token waits on these
                    clear_arrival_words(arrivals_rsrc, 2, num_units, lane, wave)
                if _is_last_to_finish(count_before, num_units):
                    # the counter's and the claims' next reader the next
                    # launch
                    if tid == 0:
                        bo.buffer_store(
                            Int32(0),
                            rsrc(counter, 4),
                            0,
                            cache_modifier=ACROSS_LAUNCHES.cache,
                        )
                    # a unit a lane of wave 0 (`MAX_UNITS` within a wave):
                    # nothing held through the sampling for it
                    if (wave == 0) & (lane < num_units):
                        _release_claim(claims, lane)
            else:
                # a token not sampled waits on nothing, so no CTA claims
                # another's unit: each claim won here, given back once its
                # swap is in
                if (tid == 0) & holds_own_unit:
                    _release_claim(claims, plane_shard)
                if plane_shard == 0:
                    # 2. a deterministic token
                    greedy_head = merge_heads(
                        heads, num_token_blocks, temperature, lane
                    )
                    store_point_mass(
                        greedy_head[1], q_base, q_row_stores, int64_out, tid
                    )

    @launcher(name)
    def launch(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        run_max_keys: Int64,
        num_tokens: Int32,
        shard_bits: Int32,
        staging: Int64,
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
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            key_plane,
            low_plane,
            plane_ids,
            stats,
            num_local_tiles,
            run_max_keys,
            shard_bits,
            staging,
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
        ).launch(grid=(num_tokens, 1 << shard_bits, 1), block=(THREADS,), stream=stream)

    return launch
