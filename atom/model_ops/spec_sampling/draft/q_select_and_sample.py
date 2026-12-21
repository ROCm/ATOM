# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's second launch (`dspark_markov_sample`), a
FlyDSL kernel of 1024-thread CTAs: from `markov_logits_and_tile_stats`' key
and low planes and tile statistics, each token's q -- its top ids by bf16
key, cut by the request's top-k and top-p -- stored (`SparseQStore`), and
the token's draft sampled from exactly what was stored. Its host side, the
forms a batch takes and their buffers, is in `markov_sample_plan`
(`sample_args`).

1. The token's max M, its lowest id, and ``Z = sum_t S_t exp2((m_t - M)
   log2(e) / T)`` from the tile statistics: a wave's head of each block of
   `BLOCK_IDS` ids, the blocks' merged in id order
   (`q_sample_device`).
2. A deterministic token -- greedy, no store row, or M not finite -- drafts
   that id and, with a store row, stores the point mass on it.
3. n = min(num_q_candidates, top-k, ids within `q_sample_device.MAX_GAP`
   nats of M by key): the n largest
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
second under the token's high digit, then hands its share of the n over at
its slots of the token with each entry's low half; steps 4 and 5 run over
the n entries. In one launch (``split``) each unit reads every block's
head of the token and merges them itself, the units hand each pass's
histograms over as arrival-count words in the token's own buffer
(`top_k_radix_select.hist_arrive`), each stages its entries as `sync.Mailbox`
pairs of the launch's staging tag (the token's own, kept in its counter's
line, `STAGING_TAG_WORD`), and the CTA that holds unit 0 samples the token
from the n entries, each staged one polled by its own thread until it
carries the tag (`token_entry`). Unit 0's entries are the token's first:
where its own CTA holds it, that CTA, the sampler, keeps them in its threads
and stages none (a rescue stages every unit it holds).

A split CTA runs the units it holds (`queue.claim_unit`, the token's
claim words, tag `CLAIMED`): its own, claimed past its first block's loads
(`heads_out`), unless another CTA claimed it first; then, as a rescue, any
unit whose words its first pass finds short and no CTA holding
(`top_k_radix_select.arrived_unit_hists`), claimed and its first pass
handed over before it waits again. So a CTA waits only on a unit some running CTA holds
and puts each held unit's pass before its next wait: every wait ends
whatever the GPU keeps resident, and a CTA whose unit was claimed from
under it does nothing but finish. The sampler's poll waits on entries
alone, past its own wait on every unit's second pass: each unit's holder is
then past its last wait and stages without another, so the poll ends too.
Each CTA adds one to the token's counter once it is past every read of the
token's words and its staging tag (`_finish`; the sampler's add issued past
top-p, its return handed to every thread ahead of the q stores); the last
to finish zeroes the counter, the claims and the arrival-count words
and writes the tag back, every CTA past its reads of them: the sampler
cannot zero the arrival-count words, a unit that stages no entry may
still be reading them. A token not sampled waits on nothing and stages
nothing: its CTAs give their claims back, its tag unmoved. On one
GPU a batch whose units one launch cannot hold at once runs a CTA a token: its
selection reads the run maxima and its candidate runs, not the whole plane,
so a CTA holds any token: past `MAX_BLOCKS` head blocks (its build's
``max_head_blocks``, `q_sample_device.head_block_limit`) it merges its heads
a wave's blocks a trip and reads its run maxima a segment a trip
(`top_k_radix_select.PlaneSegments`), holding none of either. Over TP ranks
each token is sampled on its owner rank or, for a replicated launch, on
every rank in `markov_sample_across_ranks`, through the same shared
CTA-level steps (`q_sample_device`).

The file runs past the 800-line soft ceiling: every launch form
(`kernel_symbols.STAGES`) is one build of this one kernel, so its stages
stay together.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.kernel_symbols import (
    STAGES,
    q_sample_symbol,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    RUN_IDS,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    LAUNCH_TAG_MASK,
    MASS_WORDS,
    MAX_BLOCKS,
    RACE_SLOTS,
    clear_selection_lds,
    clear_words,
    entry_words,
    fused_lds_share,
    head_block_tiles,
    heads_out,
    hist_copies,
    is_finite,
    issue_top_p_limit,
    lds_heads,
    lowest_storable_key,
    merge_heads,
    selected_entry,
    step_row_stores,
    store_point_mass,
    token_cap,
    token_sampling_inputs,
    token_stats,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    ARRIVAL_PASS_WORDS,
    MIN_COPIES,
    PART_STRIDE,
    SPLIT_COPIES,
    PlaneSegments,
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
    selected_id,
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
)
from atom.mono.device.ops import (
    launcher,
    rsrc,
    traced,
    uniform,
    uniform_below,
    uniform_f32,
    unlikely,
    vector_memory_landed,
    wave_of,
)
from atom.mono.device.pointers import g_ptr, ld_inv_i32
from atom.mono.device.queue import claim_unit
from atom.mono.device.sync import Mailbox, sreg
from atom.sampling_params import SAMPLER_EPS

#: A split launch's token counters, the CTAs finished (`_finish`), each in
#: its own 128-byte line with the token's staging tag (`STAGING_TAG_WORD`).
COUNT_STRIDE = 32
#: `_add_to_counter`'s increment bound, every bit set: as an unsigned word
#: past any count of a token's CTAs, so the increment never wraps.
_COUNTER_INC_BOUND = -1
#: The word of a split token's counter line that holds the tag its last
#: sampled launch staged with (0 at allocation): this launch's is the next
#: (`_staging_tag`), which the token's last CTA to finish writes back.
STAGING_TAG_WORD = 1
#: A staged entry's `Mailbox` pairs, one store: (global id, tag), (key << 16
#: | low half, tag).
PAIRS_PER_STAGED_ENTRY = 2
#: The tag a split token's units are claimed with (`queue.claim_unit`): a
#: constant, the token's last CTA to finish putting the words back to 0.
CLAIMED = 1
#: A split token's claims' 32-bit words: an Int64 claim a unit.
TOKEN_CLAIM_WORDS = 2 * MAX_UNITS
#: A split token's first claim word: past its counter's line and its units'
#: `hist_arrive` words of the two passes.
CLAIMS_WORD = COUNT_STRIDE + 2 * ARRIVAL_PASS_WORDS
#: A split token's words (`markov_sample_plan.QSampleWork.counts`): its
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


@traced
def stage_out(words, tid, num_selected, first, mailbox, staging):
    """A unit's first ``num_selected`` selected entries, thread j's ``words``
    (`entry_words`) for j < num_selected, into the token's staging entries
    ``staging`` (an `Addr`) at their slots of the token (from ``first``),
    each as `PAIRS_PER_STAGED_ENTRY` pairs of ``mailbox``'s tag."""
    if tid < num_selected:
        _put_entry(mailbox, staging, first + tid, list(words))


def _put_entry(mailbox, staging, entry_idx, words):
    """Staging entry ``entry_idx`` of ``staging`` (an `Addr`), its ``words``
    as `PAIRS_PER_STAGED_ENTRY` pairs of ``mailbox``'s tag. A function, not
    a method: inside a traced ``if`` FlyDSL takes a method call's object for
    state the body changes."""
    mailbox.put_words(staging, PAIRS_PER_STAGED_ENTRY * entry_idx, words)


def _staging_tag_word(counter):
    """The word of a split token's counter line at device address ``counter``
    that holds the tag its last sampled launch staged with
    (`STAGING_TAG_WORD`), a vector load issued here and held unread: issued
    ahead of the token's heads' loads (`heads_out`), its round trip runs under
    theirs, and `_staging_tag` reads it past them. A load of memory that may
    change stays in its block: its use is past blocks of several
    predecessors (the heads' branch), which LLVM sinks no such load into."""
    return bo.buffer_load(
        rsrc(counter, COUNT_STRIDE * 4),
        STAGING_TAG_WORD,
        vec_width=1,
        dtype=T.i32,
        cache_modifier=ACROSS_LAUNCHES.cache,
    )


def _staging_tag(tag_word):
    """The tag this launch stages a split token's entries with
    (`sync.Mailbox.of_launch`), from ``tag_word`` (`_staging_tag_word`): the
    one after its last sampled launch's. Launches on a stream run one after
    another and a token's staging entries are its own, so no entry an earlier
    launch left carries it. Read here, before the CTA's add to the counter, so
    before the last CTA to finish writes the tag back. Every lane read the one
    word, so the tag is taken as a scalar (`uniform`): held through the
    sampling to the write-back, it takes no VGPR across the sampling's
    peak."""
    return (uniform(tag_word) & Int32(LAUNCH_TAG_MASK)) + Int32(1)


@traced
def _add_to_counter(counter, tid):
    """Thread 0's one add of one to the token counter at device address
    ``counter``, nothing waiting on its return here -> the count before it
    in thread 0 (poison in every other thread, never read), for
    `_count_in_every_thread`. An increment (``atomicrmw uinc_wrap``, bound
    `_COUNTER_INC_BOUND`), not an add: the AMDGPU atomic optimizer rewrites
    an add of a uniform value at a uniform address into one lane's add and a
    broadcast of its return, which waits for the add where it is issued; it
    leaves an increment as it is, its return waited for at its first use."""
    count_before = Int32(llvm.mlir_poison(T.i32))
    if tid == 0:
        count_before = Int32(
            llvm.atomicrmw(
                llvm.AtomicBinOp.uinc_wrap,
                g_ptr(counter),
                Int32(_COUNTER_INC_BOUND).ir_value(),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )
        )
    return count_before


@traced
def _count_in_every_thread(count_before, slot, tid):
    """Thread 0's ``count_before`` (`_add_to_counter`) in every thread,
    through the LDS word ``slot``."""
    if tid == 0:
        fx.ptr_store(Int32(count_before), slot)
    gpu.barrier()
    return uniform(fx.ptr_load(slot))


@traced
def _finish(counter, slot, tid):
    """This CTA's device-scope stores and reads done, then its one add to the
    token counter ``counter`` -> the count before it, in every thread
    (through the LDS word ``slot``)."""
    vector_memory_landed()
    gpu.barrier()
    return _count_in_every_thread(_add_to_counter(counter, tid), slot, tid)


def _is_last_to_finish(count_before, num_units):
    """Whether the CTA whose `_finish` read ``count_before`` is the token's
    last to finish (a CTA a unit): it zeroes the counter, the claims and the
    `hist_arrive` words, every CTA past its claim and reads of them, a CTA
    whose unit was claimed from under it among them."""
    return count_before + 1 == num_units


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


def _no_own_entries():
    """`token_entry`'s ``own`` where the CTA holds none of the token's entries
    in its threads: every entry it selected staged, or none selected."""
    return Int32(0), (Int32(0), Int32(0))


def _polled_words(mailbox, staging, tid, is_polled):
    """The token's entry ``tid`` from the staging entries ``staging`` (an
    `Addr`), polled where ``is_polled`` until both its pairs carry
    ``mailbox``'s tag (`Mailbox.each_lane_poll`) -> its `entry_words`. A
    function, not a method, for `_put_entry`'s reason: `token_entry` calls
    it inside a traced ``if``."""
    index = PAIRS_PER_STAGED_ENTRY * tid
    load_all, pending = mailbox.each_lane_poll(
        staging, index, is_polled, PAIRS_PER_STAGED_ENTRY
    )
    entry = mailbox.intrinsic_spin(staging, index, load_all, pending)
    return entry[0], entry[2]


@traced
def token_entry(mailbox, staging, tid, num_selected, own):
    """Entry ``tid`` of the token's n (``num_selected``) -> (global id, key,
    low half). Of the sampler's own unit (``own``: (its entries, thread
    tid's `entry_words`), `select_and_hand_off`'s; its slots the token's
    first), thread tid's own words; any other polled by its thread alone
    (`_polled_words`), so a wave of own entries reads no memory. The two
    join where the poll's branch ends, not where the id is used: from there
    a thread holds one entry. A thread past the n keeps its own words, an
    entry of none of the n."""
    num_own, words = own
    is_polled = (tid < num_selected) & (tid >= num_own)
    if is_polled:
        words = _polled_words(mailbox, staging, tid, is_polled)
    global_id, word = words
    return global_id, (word >> 16) & 0xFFFF, word & 0xFFFF


@functools.cache
def build_stage(
    stage: str,
    int64_out: bool,
    keys_per_thread: int,
    max_head_blocks: int = MAX_BLOCKS,
    is_unit_0_unclaimed: bool = False,
):
    """The launcher of ``stage`` (`STAGES`), int64 output ids where
    ``int64_out``, ``keys_per_thread`` keys a thread of its first pass (a
    ``split`` unit's shard of the key plane, a ``fused`` token's run maxima,
    a segment's of them past `MAX_BLOCKS` head blocks). Its token has at
    most ``max_head_blocks`` head blocks (`q_sample_device.head_block_limit`), a ``split``
    one `MAX_BLOCKS` (`fits_one_launch`); a ``fused`` token past them merges
    its heads and reads its run maxima a segment a trip
    (`top_k_radix_select.PlaneSegments`). ``is_unit_0_unclaimed``, a test's
    ``split`` build alone, forces the rescue path: unit 0's own CTA claims
    nothing, so another CTA's first pass rescues unit 0 and samples the
    token. False is the deployment's build (`markov_sample_plan.stage_args`
    never passes it)."""
    assert stage in STAGES, stage
    assert keys_per_thread > 0 and keys_per_thread % 8 == 0, (stage, keys_per_thread)
    assert stage == "fused" or max_head_blocks == MAX_BLOCKS, (stage, max_head_blocks)
    assert stage == "split" or not is_unit_0_unclaimed, stage
    is_segmented = max_head_blocks != MAX_BLOCKS
    blocks_per_unit = keys_per_thread // 8
    # the LDS a stage counts in: the radix passes' and top-p's histograms (a
    # split unit's two passes straight into their partial histograms), in
    # as many copies as its share of the target's LDS holds (`hist_copies`;
    # a fused CTA's `fused_lds_share`)
    if stage == "split":
        most, fewest, lds_budget = SPLIT_COPIES, 1, 0

        def stage_hist_words(copies: int) -> int:
            return 2 * pass_part_words(copies)

    else:
        most, fewest = max_copies(), MIN_COPIES
        lds_budget = fused_lds_share()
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
            entries: fx.Array[Int32, THREADS, 16]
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
    name = q_sample_symbol(
        stage, int64_out, keys_per_thread, max_head_blocks, is_unit_0_unclaimed
    )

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
        radix = clear_selection_lds(lds, stage_hist_words(copies), copies, tid)
        if const_expr(stage == "split"):
            # the passes' token sums, added into as the units' words come in
            clear_words(lds.sums.ptr, 2 * UNIT_HIST_WORDS, tid)

        num_units = 1 << shard_bits

        cap = token_cap(top_k, token_idx, num_q_candidates)
        # 1. the token's head: every block of the token, a wave a block
        # (`heads_out`), merged by each CTA itself. A split unit's first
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
            staging_tag_word = _staging_tag_word(counter)

            def claim_own_unit():
                # this CTA's unit claimed past a block's loads, before the
                # token is known sampled (its temperature): its round trip
                # behind theirs, the claim word given back below where the
                # token is not sampled
                own_claim = Int64(CLAIMED)
                claims_own_unit = tid == 0
                if const_expr(is_unit_0_unclaimed):
                    # harness only: unit 0 left to another CTA's rescue
                    claims_own_unit = claims_own_unit & (plane_shard != 0)
                if claims_own_unit:
                    own_claim = claim_unit(claims, plane_shard, CLAIMED)
                return own_claim

            between = claim_own_unit
        own_claim = heads_out(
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
        sampling_inputs = token_sampling_inputs(
            seed, noise_offset, vocab_size, top_p, token_idx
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
                num_runs = select_top_n(words, reach, cap, radix, run_context, None)
                # past the run plane's end where the thread holds no run:
                # its keys read 0, below reach
                run = (tid < num_runs).select(
                    selected_id(lds.ids.ptr, tid), plane_ids // RUN_IDS
                )
                run_words = plane_words(
                    key_plane, token_idx, plane_ids, Int32(0), RUN_IDS, run
                )
                high_pass(run_words, reach, radix, lane, tid)
                id_context = (lane, wave, lds, vocab_start + run * RUN_IDS)
                num_selected = select_top_n(
                    run_words, reach, cap, radix, id_context, None
                )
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
            # any its first pass's wait finds no CTA holding, and stages
            # their entries as pairs of the launch's staging tag, but for
            # unit 0's held by its own CTA, which keeps them in its threads.
            # The CTA that holds unit 0 runs steps 4 and 5 (or 2) from the
            # entries; the last to finish zeroes the words, the counter and
            # the claims, and writes the tag back.
            heads = lds_heads(lds.heads.ptr)
            if sampled:
                staging_tag = _staging_tag(staging_tag_word)
                mailbox = Mailbox.of_launch(staging_tag)
                staged_entries = sreg(
                    staging
                    + Int64(token_idx)
                    * Int64(num_q_candidates)
                    * (8 * PAIRS_PER_STAGED_ENTRY),
                    0,
                    "staging",
                )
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

                def select_unit(keys, unit, cut_info, publish_counts):
                    # unit ``unit``'s share of the n into the CTA's selection
                    # slots -> (its entries, its first slot of the token).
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
                        keys, cut, need, select_context, low_plane_context, split
                    )
                    return taken, first_slot

                def select_and_hand_off(
                    token_max_logit, hand_over_second_pass, hand_off_units
                ):
                    # past the first pass's wait: the second pass of the
                    # held units (``hand_over_second_pass``) and its wait, then
                    # their entries handed off (``hand_off_units``) -> (n, the
                    # CTA's own entries, `token_entry`'s ``own``)
                    num_selected = Int32(0)
                    own = _no_own_entries()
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
                        own = hand_off_units((cut, need, (high_digit, low_digit)))
                    return num_selected, own

                def hand_over_own_second_pass(inside_of):
                    hand_over_pass(
                        words,
                        inside_of,
                        0,
                        parts_low,
                        second_pass_arrivals,
                        plane_shard,
                    )

                def hand_off_own_unit(cut_info):
                    # the units' counts in the LDS phase of its scans. Unit
                    # 0's entries, the token's first slots, stay in its
                    # threads for the sampler, this CTA (`token_entry`),
                    # which stages none; any other unit's staged
                    taken, first_slot = select_unit(
                        words,
                        plane_shard,
                        cut_info,
                        lambda: publish_unit_counts(cut_info[2]),
                    )
                    own_words = entry_words(selected_entry(lds, tid))
                    if plane_shard != 0:
                        stage_out(
                            own_words, tid, taken, first_slot, mailbox, staged_entries
                        )
                    return (plane_shard == 0).select(taken, Int32(0)), own_words

                def rescue_and_select(token_max_logit, rescue_units):
                    # the cold path: each of ``rescue_units`` claimed and,
                    # where won, its first pass handed over before any
                    # further wait;
                    # then every unit held (its keys read again: none held
                    # from the entry) through the second pass and the staging
                    # -> (the units held, a bit a unit; `select_and_hand_off`'s)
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
                        # staging (`each_held_unit`'s barrier past them); every
                        # held unit's entries staged, unit 0's among them
                        publish_unit_counts(cut_info[2])

                        def stage_held_unit(unit):
                            taken, first_slot = select_unit(
                                unit_keys(unit), unit, cut_info, None
                            )
                            stage_out(
                                entry_words(selected_entry(lds, tid)),
                                tid,
                                taken,
                                first_slot,
                                mailbox,
                                staged_entries,
                            )

                        each_held_unit(stage_held_unit)
                        return _no_own_entries()

                    return held_units, select_and_hand_off(
                        token_max_logit, hand_over_held_second_pass, stage_held_units
                    )

                held_units = Int32(0)
                num_selected = Int32(0)
                own = _no_own_entries()
                token_head = (Float32(0.0), Int32(0), Float32(0.0))
                if uniform(fx.ptr_load(token_sync + _OWN_CLAIM_WORD)) != 0:
                    held_units = Int32(1) << plane_shard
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
                        held_units, (num_selected, own) = rescue_and_select(
                            token_head[0], rescue_units
                        )
                    else:
                        num_selected, own = select_and_hand_off(
                            token_head[0], hand_over_own_second_pass, hand_off_own_unit
                        )
                token_max_logit, token_argmax, token_z = token_head
                finish_word = token_sync + _FINISH_WORD
                is_sampler = (held_units & 1) != 0
                count_before = Int32(0)
                if is_sampler & is_finite(token_max_logit):
                    # the sampler, unit 0's holder, past its own wait on
                    # every unit's second pass: each unit's holder, a
                    # running CTA, has handed its second pass over, so its
                    # own wait on them ends and it stages with no other --
                    # this poll ends whatever the GPU keeps resident. The
                    # token's top-p loaded as it starts, its round trip
                    # under the poll's first wait.
                    top_p_word = issue_top_p_limit(sampling_inputs, token_idx)
                    selected = token_entry(
                        mailbox, staged_entries, tid, num_selected, own
                    )
                    # no barrier ahead of the add: the CTA's reads of the
                    # token's words and of its staging tag returned ahead of
                    # its selection's barriers, and the staging entries the
                    # poll reads are not written again in the launch. The
                    # add issued past top-p (`between`'s first), not held
                    # through top-p's registers; its return in every thread
                    # past the race, ahead of the q stores (its second): no
                    # wait on it past them
                    count_before = weigh_cut_store_and_sample(
                        selected,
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
                        between=(
                            functools.partial(_add_to_counter, counter, tid),
                            functools.partial(
                                _count_in_every_thread, slot=finish_word, tid=tid
                            ),
                        ),
                        top_p_limit=uniform_f32(top_p_word),
                    )
                else:
                    if is_sampler:
                        store_point_mass(
                            token_argmax, q_base, q_row_stores, int64_out, tid
                        )
                    count_before = _finish(counter, finish_word, tid)
                if _is_last_to_finish(count_before, num_units):
                    # every CTA of the token past its reads of the token's
                    # words and of the staging tag (its add past them): the
                    # counter, the tag, the arrival-count words and the
                    # claims, each read next by the next launch. Not the
                    # sampler's to zero the arrival-count words: the holder
                    # of a unit that stages no entry may still be in its
                    # wait on them as the sampler samples.
                    if tid == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements([Int32(0), staging_tag], fx.Int32),
                            rsrc(counter, 8),
                            0,
                            cache_modifier=ACROSS_LAUNCHES.cache,
                        )
                    clear_arrival_words(arrivals_rsrc, 2, num_units, lane, wave)
                    # a unit a lane of wave 0 (`MAX_UNITS` within a wave)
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
