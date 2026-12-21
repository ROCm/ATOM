# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's sampling over every TP rank's plane row of a
token (``tp_size``, more than one), in one launch: each token selected and
sampled once, on its owner rank (``token_idx % tp_size``), from the
candidates every rank sends it, and its q row sent back to every rank,
through the sampling's peer buffer (`sample_peer_buffer`).

The launch holds a CTA a token up to the CTAs every CU holds at once (for
speed), each CTA taking the tokens ``grid`` apart. Three phases, each run
for every token of the CTA before the next; a phase pushes its rows into a
rank's buffer (plain words, stored and loaded at the hand-off's policy,
`hand_off.ACROSS_RANKS`) and flags them there (`publish`, a `Mailbox`
pair), and the phase past it waits on the flags.

A rank's tasks -- a token's candidates, an owned token's sampling -- are
claimed in the buffer's claims (`sample_peer_buffer.task_claims`,
`queue.claim_unit`, tagged by launch). A token's CTA claims its candidates
past the loads of its first block and its keys and reads the claim past its
head; where another CTA claimed the task first, it skips the rest (its heads
are then stored twice, with the same bytes). An owner CTA claims its token's
sampling with its first poll and samples only where it won. A wait is wave
0's: while its poll is pending, each round reads the claims of one segment
of the rank's tasks, once around from the CTA's own segment, and claims and
runs a task no CTA holds before it polls again (a sampling's wait a token's
candidates, a store's wait any task). Every wait is thus on a task some
running CTA holds, so the launch finishes whatever the GPU keeps resident.
Thread 0 writes a task's outcome (`LOST`: its wait's or its claim's) into the
task's LDS word, which every thread reads past one of the task's barriers. A
task claimed in a wait reads the kernel arguments it needs at its start
(`kernargs.read_stage_args`, `CANDIDATE_ARGS` ..: the rank's index among
them), none held through the CTA's own tasks for it, and every rank's peer
buffer base off the lane table the launch builds once at its entry; every
task builds its lane math at its start from a pinned thread index
(`ops.dpp_pin_tid`), none of it hoisted out of the task loop or a wait.

1. Candidates: the rank's plane row of the token read once (its keys in
   registers), each of its head blocks' head, and -- a sampled token -- its
   n largest keys in reach of the rank's own max (n = min(cap,
   num_q_candidates), equal keys lowest id first, `select_top_n`), into the
   owner's candidate row of this rank: the count, the heads, and each
   candidate's (global id, key << 16 | low half) in id order.
2. Owner: under every rank's flag, the token's head from every block's
   (`merge_heads` in id order, as one rank's sampling merges them); a
   sampled token's n largest candidates in reach of the token's max, the
   candidates in rank order and id order within a rank (so id order), then
   the weights, top-p, q and the sampling (`weigh_cut_store_and_sample`),
   the q row stored into every rank's q row of the token; else the point
   mass.
3. Store: under the owner's flag, the token's q row into this rank's store
   and drafted id.

The token's selection is the unsharded selection's: restricted to a rank,
its n largest keys in reach of the token's max are that rank's largest
(equal keys lowest id first), so within the rank's n largest in reach of
its own max (at most the token's); where a rank holds more than n in reach,
so does the token, and both take n. Every count is an integer and every
float sum the order of the one-rank sampling: the stored q and the sampled
id are its, bit for bit. The hand-offs are tagged with the launch
(`Mailbox.of_launch`, the launch count + 1); the last CTA to finish moves
the count on.

A replicated build (``replicated``, a batch of at most
`sample_peer_buffer.REPLICATED_MAX_TOKENS` tokens) has no owner: phase 1
pushes a rank's candidates of a token into every rank's buffer (the
replicated regions' half of the launch count's parity), and phase 2, on
every rank and for every token, selects and samples them as the owner
would, storing the q row and the drafted id straight into the rank's own
store. The same candidates in the same order, so the same bits as the
owner's q row; what goes is the owner's push of the q row into every rank,
its flags' round trip and phase 3."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.draft.kernel_symbols import across_ranks_symbol
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    LAUNCH_TAG_MASK,
    MASS_WORDS,
    MAX_BLOCKS,
    RACE_SLOTS,
    QRowStores,
    clear_words,
    entry_words,
    hist_copies,
    is_finite,
    lds_head_out,
    lds_heads,
    lowest_storable_key,
    merge_heads,
    selected_entry,
    step_row_stores,
    store_id,
    store_point_mass,
    store_row_field,
    token_cap,
    token_sampling_inputs,
    token_stats,
    wave_head,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    HEAD_WORDS,
    MAX_NUM_Q_CANDIDATES,
    Q_ROW_IDS_WORD,
    Q_ROW_META_WORD,
    Q_ROW_OUT_WORD,
    Q_ROW_PROBS_WORD,
    Q_ROW_WORDS,
    REPLICATED_MAX_TOKENS,
    candidate_header_words,
    candidate_row_words,
    replicated_index,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    MIN_COPIES,
    RadixHist,
    cta_waves,
    high_pass,
    hist_words,
    max_copies,
    plane_words,
    select_top_n,
    selected_id,
)
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_IDS, THREADS
from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    ACROSS_RANKS,
    load_hand_off,
    store_hand_off,
)
from atom.mono.device.kernargs import arg_fields, read_stage_args
from atom.mono.device.ops import (
    ballot,
    dpp_pin_tid,
    i64_words,
    keep_issued,
    launcher,
    pin_v,
    rsrc,
    traced,
    uniform,
    uniform_below,
    unlikely,
    wave_of,
)
from atom.mono.device.pointers import ld_inv_i32
from atom.mono.device.queue import (
    claim_unit,
    first_unheld,
    load_unit_claims,
    take,
    word,
)
from atom.mono.device.ranks import IntrinsicPeerBases
from atom.mono.device.sync import Mailbox, preg, publish, shift
from atom.mono.plan.layout import PeerLayout, Writers
from atom.mono.polling import POLL_SLEEP_UNITS
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.sampling_params import SAMPLER_EPS

_CURRENT_STREAM = fx.Stream(None)


def _flags_layout(tp_size: int) -> PeerLayout:
    """The flags' region, every rank's put into by ``tp_size`` ranks (its
    scope: `sync.preg`); the candidate flags from its start, the q-row flags
    where the kernel's arguments say."""
    return PeerLayout([("flags", 1, Writers.GROUP)], {Writers.GROUP: tp_size})


#: A task's outcome in its LDS word (module doc). A wait's: 0 the flags in,
#: `LOST` the owner's own task claimed first by another CTA, else the
#: position + 1 of the task the CTA claimed to run before it waits again. A
#: token's candidates' claim's: 0 won, `LOST` claimed first by another CTA.
LOST = -1
#: A token's candidates (`send_candidates`) where a wait claimed them: the
#: arguments read at the task's start (`kernargs.read_stage_args`), none held
#: through the CTA's own tasks for it.
CANDIDATE_ARGS = (
    "key_plane",
    "low_plane",
    "plane_ids",
    "stats",
    "num_local_tiles",
    "temperatures",
    "top_k",
    "q_row_base",
    "num_q_candidates",
    "vocab_start",
    "local_base",
    "tp_rank",
    "candidates_offset",
)
#: A replicated build's `CANDIDATE_ARGS`: its candidates go to the
#: replicated regions, whose offsets ride the q rows' arguments.
REPLICATED_CANDIDATE_ARGS = CANDIDATE_ARGS + ("q_row_flags_offset", "q_rows_offset")
#: An owned token's sampling where a wait claimed it (`sample_claimed`), read
#: as `CANDIDATE_ARGS`: its wait's arguments, at its start.
SAMPLE_WAIT_ARGS = ("local_base",)
#: `sample_claimed`'s sampling's arguments, past its wait (`sample_and_push`).
SAMPLE_ARGS = (
    "temperatures",
    "top_k",
    "q_row_base",
    "num_q_candidates",
    "seed",
    "noise_offset",
    "vocab_size",
    "top_p",
    "local_base",
    "tp_rank",
    "candidates_offset",
    "q_rows_offset",
    "q_row_flags_offset",
)


@traced
def _claim_by_lane_0(claims, position, launch_tag, lane):
    """Task ``position`` claimed (`claim_unit`) by the wave's lane 0: whether
    it won, alike in every lane."""
    before = Int64(launch_tag)
    if lane == 0:
        before = claim_unit(claims, position, launch_tag)
    return ballot(before != Int64(launch_tag)) != 0


@traced
def _claim_by_thread_0(claims, position, launch_tag, tid):
    """Task ``position`` claimed (`claim_unit`) by thread 0, its swap not
    waited on here: -> the claim's word before it in thread 0, 0 in the
    others."""
    before = Int64(0)
    if tid == 0:
        before = claim_unit(claims, position, launch_tag)
    return before


@traced
def _store_claim_outcome(before, launch_tag, outcome_slot, tid):
    """Thread 0's claim's outcome into the LDS word ``outcome_slot``: `LOST`
    where its word ``before`` was the launch's tag (claimed first by another
    CTA), else 0.

    Every thread reads the swap here (``before`` is 0 outside thread 0), so it
    has landed on every path past here. Read in thread 0's branch alone, it
    would stay in flight past the branch, and a later write of its registers
    would wait on every operation issued before it, a head's store too. Its
    words go through `pin_v`, an asm with side effects that LLVM keeps here:
    LLVM would hoist a bare compare of ``before`` into the claim's branch,
    with a wait on the swap -- and on every load issued before it -- right
    past the claim."""
    low, high = (pin_v(w) for w in i64_words(before))
    lost = (low == launch_tag) & (high == 0)
    if tid == 0:
        fx.ptr_store(lost.select(Int32(LOST), Int32(0)), outcome_slot)


@traced
def _spin_or_claim(flags, first_words, claims, num_units, launch_tag, cta, lane):
    """Wave 0's wait on ``flags`` (`Mailbox.each_lane_poll`) past a pending
    first poll ``first_words``, re-polled until the flags are in. Until it has
    gone once around the task positions ``[0, num_units)``, starting from the
    CTA's own segment, each round also reads, ahead of the poll, the claims
    of one segment (a wave's lanes' worth) and claims a task there no CTA
    holds, else moves to the next segment. -> 0 once the flags are in, else
    the position + 1 of the task it won."""
    load_flags, pending = flags
    wave_size = wave_of(None)
    num_segments = (num_units + (wave_size - 1)) // wave_size
    segment = cta % num_segments
    num_checked = Int32(0)
    status = Int32(0)
    words = first_words
    while pending(words) & (status == 0):
        rocdl.s_sleep(POLL_SLEEP_UNITS)
        if num_checked < num_segments:
            first_position = segment * wave_size
            unit_claims = load_unit_claims(
                claims,
                first_position,
                fx.min(num_units - first_position, wave_size),
                wave_size,
                lane,
            )
            words = load_flags()
            unheld = first_unheld(unit_claims, launch_tag)
            if unheld < 0:
                next_segment = segment + 1
                segment = (next_segment < num_segments).select(next_segment, Int32(0))
                num_checked = num_checked + 1
            else:
                position = first_position + unheld
                if _claim_by_lane_0(claims, position, launch_tag, lane):
                    status = position + 1
        else:
            words = load_flags()
    return status


@functools.cache
def build_across_ranks(
    int64_out: bool, keys_per_thread: int, tp_size: int, replicated: bool = False
):
    """The launcher of the sampling over ``tp_size`` ranks, int64 output ids
    where ``int64_out``, ``keys_per_thread`` the keys a thread of a rank's
    plane row (8 a head block); ``replicated``: every rank samples every
    token (module doc), its launch's tokens at most
    `REPLICATED_MAX_TOKENS` and the q rows' offsets the replicated
    regions'."""
    assert keys_per_thread > 0 and keys_per_thread % 8 == 0, keys_per_thread
    # the owner's candidates, `MAX_NUM_Q_CANDIDATES` a rank: whole words a
    # thread, a thread's within one rank's row
    candidates_per_thread = tp_size * MAX_NUM_Q_CANDIDATES // THREADS
    assert 1 < tp_size and candidates_per_thread % 2 == 0, tp_size
    assert MAX_NUM_Q_CANDIDATES % candidates_per_thread == 0, tp_size
    num_rank_blocks = keys_per_thread // 8
    num_token_blocks = tp_size * num_rank_blocks
    assert num_token_blocks <= MAX_BLOCKS, (tp_size, keys_per_thread)
    header_words = candidate_header_words(num_rank_blocks)
    row_words = candidate_row_words(num_rank_blocks)
    blocks_on_waves = num_rank_blocks & (num_rank_blocks - 1) == 0
    lanes, waves = wave_of(None), cta_waves()
    # a token's ranks' flags awaited a lane each
    assert tp_size <= lanes, tp_size
    flags_layout = _flags_layout(tp_size)

    def lds_layout(copies: int):
        @fx.struct
        class LdsLayout:
            red: fx.Array[Int32, RACE_SLOTS * waves, 16]
            scan: fx.Array[Int32, 2 * waves, 16]
            hist: fx.Array[Int32, hist_words(copies), 16]
            mass: fx.Array[Int32, MASS_WORDS, 16]
            ids: fx.Array[Int32, THREADS, 16]
            entries: fx.Array[Int32, THREADS, 16]
            heads: fx.Array[Int32, HEAD_WORDS * MAX_BLOCKS, 16]
            # a task's outcome (`LOST`: its wait's or its claim's); each task
            # takes the word the previous one did not
            task_outcomes: fx.Array[Int32, 2, 16]

        return LdsLayout

    copies = hist_copies(lds_layout, max_copies(), MIN_COPIES)
    LdsLayout = lds_layout(copies)
    name = across_ranks_symbol(
        int64_out,
        keys_per_thread,
        tp_size,
        REPLICATED_MAX_TOKENS if replicated else 0,
    )
    candidate_args = REPLICATED_CANDIDATE_ARGS if replicated else CANDIDATE_ARGS
    # the sampling's drafted id: an owner's into the q rows (int32), a
    # replicated build's straight into the step's out
    stores_int64 = int64_out if replicated else False
    num_phases = 2 if replicated else 3

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        num_tokens: Int32,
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
        local_base: Int64,
        peer_bases: Int64,
        tp_rank: Int32,
        launch_counts: Int64,
        q_row_flags_offset: Int32,
        candidates_offset: Int32,
        q_rows_offset: Int32,
        claims_offset: Int32,
    ):
        # every argument by name, before any other local: a task a wait
        # claims reads its own at its start (`CANDIDATE_ARGS` ..)
        got = locals()
        fields = kernarg_fields(python_signature(kernel))
        params = {field: got[field] for field in fields}
        kernel_context = {
            "args": params,
            "arg_fields": arg_fields(fields, params, params),
        }
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()

        def thread_view(tid):
            """The thread's values a task's lane math is built on, off
            ``tid``: (``tid``, its lane, its wave, the LDS, the radix
            histograms). A task's pinned at its start
            (`pinned_thread_view`), the waits' off the entry's index."""
            lane = tid % lanes
            wave = uniform_below(tid // lanes, waves)
            return tid, lane, wave, lds, RadixHist(lds.hist.ptr, copies)

        def pinned_thread_view():
            """`thread_view` of a task, at its start: the index pinned there
            (`dpp_pin_tid`), so none of the task's lane math is hoisted out of
            the task loop or the wait it runs in and held through the other
            tasks."""
            return thread_view(dpp_pin_tid(fx.thread_idx.x, THREADS))

        # the thread of the waits and the launch's tail, off the entry's index
        tid, lane, wave, _, _ = thread_view(fx.thread_idx.x)
        cta, grid = fx.block_idx.x, fx.grid_dim.x
        # the launch's tag (its count + 1, nonzero)
        launch_count = ld_inv_i32(launch_counts)
        launch_tag = (launch_count & Int32(LAUNCH_TAG_MASK)) + Int32(1)
        mailbox = Mailbox.of_launch(launch_tag)

        # every rank's peer buffer base, their lane table built once a
        # launch: every task's are the launch's
        group_bases = IntrinsicPeerBases(peer_bases, tp_size)

        def rank_view(args):
            """A task's view off the kernel's arguments ``args`` (by name):
            (``args``, every rank's peer buffer base, this rank's index in
            the group), the bases the launch's, the index ``args``' own
            ``tp_rank`` (a task a wait claims reads it with its other
            arguments at its start, `CANDIDATE_ARGS` ..)."""
            return args, group_bases, args["tp_rank"]

        # the view of the CTA's own tasks, off the entry's arguments
        entry_view = rank_view(params)
        group_rank = entry_view[2]
        local_flags = preg(local_base, flags_layout, "flags")
        # the rank's task claims (`sample_peer_buffer.task_claims`): token t's
        # candidates at position t, its owned token k's sampling at
        # ``num_tokens + k``
        claims = local_base + Int64(claims_offset)
        # a replicated build: every rank samples every token
        num_owned = (
            num_tokens
            if replicated
            else (num_tokens - group_rank + (tp_size - 1)) // tp_size
        )
        # the launch count's parity: the replicated regions' half (module doc)
        parity = (launch_tag - Int32(1)) & Int32(1)
        # the histogram copies zero once: every pass zeroes them past its fold
        # (`top_k_radix_select`), the barrier ahead of each token's work
        clear_words(lds.hist.ptr, hist_words(copies), tid)

        def candidate_row(owned_index, source_rank, args):
            """The byte offset of ``source_rank``'s candidate row of the
            owner's ``owned_index``-th token; a replicated build's of token
            ``owned_index`` in the launch's half of the replicated rows."""
            if const_expr(replicated):
                row = replicated_index(parity, owned_index, source_rank, tp_size)
                first = Int64(args["q_rows_offset"])
            else:
                row = owned_index * tp_size + source_rank
                first = Int64(args["candidates_offset"])
            return first + Int64(row) * Int64(row_words * 4)

        def candidate_flag(owned_index, source_rank):
            """The pair of ``source_rank``'s candidate flag of the owner's
            ``owned_index``-th token (a replicated build's: of token
            ``owned_index``, in the launch's half)."""
            if const_expr(replicated):
                return replicated_index(parity, owned_index, source_rank, tp_size)
            return owned_index * tp_size + source_rank

        def candidate_flags_region(base, args):
            """The region of a rank's buffer at ``base`` its candidate flags
            are put into: the flags' (an owner build's), or the replicated
            flags' (``q_row_flags_offset`` there)."""
            flags = preg(base, flags_layout, "flags")
            if const_expr(replicated):
                return shift(flags, Int64(args["q_row_flags_offset"]))
            return flags

        def q_row(token_idx, args):
            """The byte offset of the token's q row."""
            return Int64(args["q_rows_offset"]) + Int64(token_idx) * Int64(
                Q_ROW_WORDS * 4
            )

        def token_inputs(token_idx, args):
            """A token's per-token inputs: (q_base, cap, temperature,
            sampled)."""
            q_base = ld_inv_i32(args["q_row_base"] + Int64(token_idx) * 4)
            cap = token_cap(args["top_k"], token_idx, args["num_q_candidates"])
            temperature = ld_inv_i32(
                args["temperatures"] + Int64(token_idx) * 4
            ).bitcast(Float32)
            sampled = (q_base >= 0) & (temperature > Float32(SAMPLER_EPS))
            return q_base, cap, temperature, sampled

        def spin_if_pending(flags, words, num_units):
            """Wave 0's outcome of a first poll ``words`` of ``flags``: 0 where
            the flags are in, else `_spin_or_claim`'s."""
            _, pending = flags
            status = Int32(0)
            if pending(words):
                status = _spin_or_claim(
                    flags, words, claims, num_units, launch_tag, cta, lane
                )
            return status

        def await_or_claim(flags, num_units, slot, own_position):
            """One wait on ``flags`` (`Mailbox.each_lane_poll`), wave 0's: the
            owner's claim of its task at ``own_position`` (None: the task
            already this CTA's) issued ahead of the first poll, its outcome
            back with it; a lost task not waited on, a pending poll spun on
            while claiming a task of ``[0, num_units)`` no CTA holds
            (`_spin_or_claim`). -> the outcome (`LOST`), in every thread
            through LDS ``slot`` past the barrier."""
            load_flags, _ = flags
            if wave == 0:
                status = Int32(0)
                if const_expr(own_position is None):
                    status = spin_if_pending(flags, load_flags(), num_units)
                else:
                    own_claim = Int64(0)
                    if lane == 0:
                        own_claim = claim_unit(claims, own_position, launch_tag)
                    words = load_flags()
                    keep_issued()
                    # lane 0's swap read as scalars past the poll's issue,
                    # the swap and the poll in flight together, one wait for
                    # both. keep_issued orders memory operations alone and a
                    # readfirstlane is none: the words go through pin_v first,
                    # an asm with side effects, which stays past the poll's load
                    claim_low, claim_high = (pin_v(w) for w in i64_words(own_claim))
                    if (uniform(claim_low) == launch_tag) & (uniform(claim_high) == 0):
                        status = Int32(LOST)
                    else:
                        status = spin_if_pending(flags, words, num_units)
                if lane == 0:
                    fx.ptr_store(status, slot)
            gpu.barrier()
            return uniform(fx.ptr_load(slot))

        def await_flags(flags, num_units, slot, run_claimed, own_position=None):
            """A task's wait on ``flags`` (`await_or_claim`): each task it
            claims run past a barrier (every read of ``slot`` ahead of its
            next write) by ``run_claimed(position, slot)``, which ends with
            its push's barrier (`publish`), then the flags awaited again ->
            whether the task is this CTA's to run (not `LOST`)."""
            status = await_or_claim(flags, num_units, slot, own_position)
            is_runner = status != LOST
            while unlikely(status > 0):
                gpu.barrier()
                run_claimed(status - 1, slot)
                status = await_or_claim(flags, num_units, slot, None)
            return is_runner

        def run_claimed_candidates(position, slot):
            """A token's candidates this CTA claimed in a wait, its arguments
            read and its thread pinned at its start (`CANDIDATE_ARGS`,
            `pinned_thread_view`; ``slot`` unused: its task does not
            wait)."""
            view = rank_view(read_stage_args(kernel_context, candidate_args))
            send_candidates(position, view, pinned_thread_view())

        def run_claimed_task(position, slot):
            """A task this CTA claimed in a store task's wait: a token's
            candidates or, past ``num_tokens``, an owned token's sampling
            (`sample_claimed`), its wait's outcome in ``slot`` too."""
            if position < num_tokens:
                run_claimed_candidates(position, slot)
            else:
                sample_claimed(position - num_tokens, slot)

        def send_candidates(token_idx, view, thread, outcome_slot=None):
            """1. The rank's heads and, a sampled token, its candidates into
            the owner's candidate row of this rank, off ``view``
            (`rank_view`'s) and ``thread`` (`thread_view`'s). With
            ``outcome_slot`` (an LDS word): the token's CTA, which claims the
            task past the loads of its first block and its keys, stores the
            claim's outcome (`LOST`) there past its wave's block head and
            ahead of the head stores, reads it past the heads' barrier and
            skips the rest where it lost (its heads then stored twice, with
            the same bytes). Without it, the task is already this CTA's."""
            args, group_bases, group_rank = view
            tid, lane, wave, lds, radix = thread
            owner = token_idx % tp_size
            owned_index = token_idx // tp_size
            _, cap, temperature, sampled = token_inputs(token_idx, args)
            plane_ids, vocab_start = args["plane_ids"], args["vocab_start"]
            num_local_tiles = args["num_local_tiles"]
            stats_rsrc = token_stats(args["stats"], token_idx, num_local_tiles)
            if const_expr(blocks_on_waves):
                block = wave * (lanes * keys_per_thread) // BLOCK_IDS
                writes_head = (wave * (lanes * keys_per_thread)) % BLOCK_IDS == 0
            else:
                block = fx.min(wave, num_rank_blocks - 1)
                writes_head = wave < num_rank_blocks

            def issue_keys_and_claim():
                """Past the block's loads (`block_head`'s ``between``): the
                plane row's keys, then, with ``outcome_slot``, thread 0's
                claim -> (the keys, the claim's word before it). The vmcnt
                counter retires in issue order, and a wait past the claim's
                branch counts on its path: with the claim past every load, the
                head's waits are on the block's loads alone and the swap stays
                in flight through the head."""
                words = plane_words(
                    args["key_plane"], token_idx, plane_ids, 0, keys_per_thread, tid
                )
                own_claim = Int64(0)
                if const_expr(outcome_slot is not None):
                    own_claim = _claim_by_thread_0(claims, token_idx, launch_tag, tid)
                # the keys' loads and the claim stay issued ahead of the head
                keep_issued()
                return words, own_claim

            wave_block_head, (words, own_claim) = wave_head(
                stats_rsrc,
                block,
                num_local_tiles,
                temperature,
                lane,
                issue_keys_and_claim,
            )
            wave_reach = lowest_storable_key(wave_block_head[0], temperature)
            if const_expr(replicated):
                # every rank's buffer: each samples the token itself
                destination_bases = list(group_bases)
                row_offset = candidate_row(token_idx, group_rank, args)
                flag_index = candidate_flag(token_idx, group_rank)
            else:
                # the owner's base read off the lane table by its traced rank
                destination_bases = [group_bases[owner]]
                row_offset = candidate_row(owned_index, group_rank, args)
                flag_index = candidate_flag(owned_index, group_rank)
            rows = [
                rsrc(base + row_offset, row_words * 4) for base in destination_bases
            ]
            if const_expr(outcome_slot is not None):
                # read past the head and ahead of the head stores, so its wait
                # covers no store: wave 0 waits out what of the swap's round
                # trip the head did not cover, and every wave's keys (issued
                # before the swap, `high_pass`'s next) land with it
                _store_claim_outcome(own_claim, launch_tag, outcome_slot, tid)
            if writes_head & (lane == 0):
                lds_head_out(wave_block_head, lds.heads.ptr, block)
                max_logit, argmax, z = wave_block_head
                head_words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32)]
                for row in rows:
                    store_hand_off(
                        ACROSS_RANKS,
                        fx.Vector.from_elements([*head_words, Int32(0)], fx.Int32),
                        row,
                        HEAD_WORDS * (1 + block),
                    )
            if sampled:
                high_pass(words, wave_reach, radix, lane, tid)
            else:
                gpu.barrier()

            def push_candidates():
                """The rest past the heads' barrier: the rank's max, a
                sampled token's candidates, the count and the flag."""
                rank_max, _, _ = merge_heads(
                    lds_heads(lds.heads.ptr), num_rank_blocks, temperature, lane
                )
                num_candidates = Int32(0)
                if sampled & is_finite(rank_max):
                    reach = lowest_storable_key(rank_max, temperature)
                    select_context = (
                        lane,
                        wave,
                        lds,
                        vocab_start + keys_per_thread * tid,
                    )
                    num_candidates = select_top_n(
                        words, reach, cap, radix, select_context, None
                    )
                    if tid < num_candidates:
                        entry = selected_entry(
                            lds,
                            tid,
                            tid < num_candidates,
                            (args["low_plane"], token_idx, plane_ids, vocab_start),
                        )
                        packed_entry = fx.Vector.from_elements(
                            list(entry_words(entry)), fx.Int32
                        )
                        for row in rows:
                            store_hand_off(
                                ACROSS_RANKS,
                                packed_entry,
                                row,
                                header_words + 2 * tid,
                            )
                if tid == 0:
                    for row in rows:
                        store_hand_off(
                            ACROSS_RANKS,
                            fx.Vector.from_elements(
                                [num_candidates, Int32(0), Int32(0), Int32(0)],
                                fx.Int32,
                            ),
                            row,
                            0,
                        )

                def put_all(flag_regions, pair_index, value):
                    for flag_region in flag_regions:
                        mailbox.put(flag_region, pair_index, value)

                publish(
                    put_all,
                    [candidate_flags_region(base, args) for base in destination_bases],
                    flag_index,
                    Int32(1),
                    tid == 0,
                )

            if const_expr(outcome_slot is None):
                push_candidates()
            else:
                # a task another CTA claimed first is that CTA's to finish
                outcome = uniform(fx.ptr_load(outcome_slot))
                if outcome != LOST:
                    push_candidates()

        def candidate_heads(owned_index, args):
            """`merge_heads`' reader of the token's blocks' heads from its
            ranks' candidate rows: block b rank ``b / num_rank_blocks``'s,
            its own ``b % num_rank_blocks``-th."""
            rows_rsrc = rsrc(
                args["local_base"] + candidate_row(owned_index, 0, args),
                tp_size * row_words * 4,
            )

            def head_of(block_index):
                source_rank = block_index // num_rank_blocks
                offset = source_rank * row_words + HEAD_WORDS * (
                    1 + block_index % num_rank_blocks
                )
                head_words = fx.Vector(
                    load_hand_off(ACROSS_RANKS, rows_rsrc, offset, 4)
                )
                return head_words[0], head_words[1], head_words[2]

            return rows_rsrc, head_of

        def candidate_words(rows_rsrc, tid):
            """Thread ``tid``'s `candidates_per_thread` candidates' keys,
            packed two a word (`MASKED_KEY` past its rank's count): positions
            ``candidates_per_thread * tid`` on of the ranks' rows,
            `MAX_NUM_Q_CANDIDATES` a rank. A quad's place among the thread's
            entries is the load's scalar offset: every quad reads off the
            thread's one first entry."""
            first = candidates_per_thread * tid
            source_rank = first // MAX_NUM_Q_CANDIDATES
            index = first % MAX_NUM_Q_CANDIDATES
            row_offset = source_rank * row_words
            count = Int32(load_hand_off(ACROSS_RANKS, rows_rsrc, row_offset, 1))
            entry_offset = row_offset + header_words + 2 * index
            # the thread's entries within the count, each compared as its
            # place among them: no position of an entry held
            entries_in_count = count - index
            keys = []
            for quad_index in range_constexpr(candidates_per_thread // 2):
                quad = fx.Vector(
                    load_hand_off(
                        ACROSS_RANKS,
                        rows_rsrc,
                        entry_offset,
                        4,
                        soffset_bytes=16 * quad_index,
                    )
                )
                for half in range_constexpr(2):
                    candidate = 2 * quad_index + half
                    key = (quad[2 * half + 1] >> 16) & 0xFFFF
                    keys.append(
                        (entries_in_count > candidate).select(key, Int32(MASKED_KEY))
                    )
            return [
                keys[2 * i] | (keys[2 * i + 1] << 16) for i in range(len(keys) // 2)
            ]

        def candidate_entry(rows_rsrc, mine, lds, tid):
            """Thread ``tid``'s entry of the owner's selection (``lds``' slot
            ``tid``, a candidate's position): (global id, key, low half)."""
            candidate = selected_id(lds.ids.ptr, tid)
            source_rank = candidate // MAX_NUM_Q_CANDIDATES
            index = candidate % MAX_NUM_Q_CANDIDATES
            offset = source_rank * row_words + header_words + 2 * index
            entry = fx.Vector(
                load_hand_off(ACROSS_RANKS, rows_rsrc, mine.select(offset, 0), 2)
            )
            return entry[0], (entry[1] >> 16) & 0xFFFF, entry[1] & 0xFFFF

        def rank_q_rows(token_idx, view):
            """The token's q row in every rank's buffer, as `QRowStores`."""
            args, group_bases, _ = view
            q_row_stores = []
            for rank_base in group_bases:
                row = rsrc(rank_base + q_row(token_idx, args), Q_ROW_WORDS * 4)
                q_row_stores.append(
                    QRowStores(
                        (row, Q_ROW_IDS_WORD),
                        (row, Q_ROW_PROBS_WORD),
                        (row, Q_ROW_META_WORD),
                        (row, Q_ROW_OUT_WORD),
                        ACROSS_RANKS.policy,
                    )
                )
            return q_row_stores

        def candidate_flags(owned_index, flags_region):
            """The wait on every rank's candidate flag of the owner's
            ``owned_index``-th token in the rank's ``flags_region``, a lane a
            rank (a replicated build's: of token ``owned_index``)."""
            return mailbox.each_lane_poll(
                flags_region,
                candidate_flag(owned_index, fx.min(lane, tp_size - 1)),
                lane < tp_size,
            )

        def owned_token(owned_index, rank):
            """The token of ``rank``'s ``owned_index``-th sampling (a
            replicated build's: token ``owned_index``)."""
            if const_expr(replicated):
                return owned_index
            return owned_index * tp_size + rank

        def sample_owned(owned_index, slot):
            """2. The owner's selection and sampling of its token, its q row
            into every rank's buffer, past every rank's candidates
            (`await_flags`, its outcome in LDS ``slot``), by the token's
            owner CTA: claimed with its first poll, run only where it
            won. A replicated build's: every token, on every rank, its q row
            into the rank's own store."""
            token_idx = owned_token(owned_index, group_rank)
            token_values = token_inputs(token_idx, params)
            flags = candidate_flags(
                owned_index, candidate_flags_region(local_base, params)
            )
            own_position = num_tokens + owned_index
            if await_flags(
                flags, num_tokens, slot, run_claimed_candidates, own_position
            ):
                sample_and_push(
                    owned_index, token_values, entry_view, pinned_thread_view()
                )

        def sample_claimed(owned_index, slot):
            """`sample_owned`'s task this CTA claimed in a wait: its wait's
            arguments read at its start (`SAMPLE_WAIT_ARGS`), its sampling's
            and its pinned thread past the wait (`SAMPLE_ARGS`,
            `pinned_thread_view`), none held through the wait."""
            wait_args = read_stage_args(kernel_context, SAMPLE_WAIT_ARGS)
            flags = candidate_flags(
                owned_index, preg(wait_args["local_base"], flags_layout, "flags")
            )
            await_flags(flags, num_tokens, slot, run_claimed_candidates)
            view = rank_view(read_stage_args(kernel_context, SAMPLE_ARGS))
            token_idx = owned_token(owned_index, view[2])
            token_values = token_inputs(token_idx, view[0])
            sample_and_push(owned_index, token_values, view, pinned_thread_view())

        def sample_and_push(owned_index, token_values, view, thread):
            """`sample_owned`'s task past its wait, off ``view``
            (`rank_view`'s) and ``thread`` (`thread_view`'s), ``token_values``
            the token's `token_inputs`."""
            args, group_bases, group_rank = view
            tid, lane, wave, lds, radix = thread
            token_idx = owned_token(owned_index, group_rank)
            q_base, cap, temperature, sampled = token_values
            rows_rsrc, head_of = candidate_heads(owned_index, args)
            max_logit, argmax, z = merge_heads(
                head_of, num_token_blocks, temperature, lane
            )
            if const_expr(replicated):
                # straight into the rank's own store and drafted id
                q_row_stores = (
                    step_row_stores(
                        (
                            args["q_ids"],
                            args["q_probs"],
                            args["q_meta"],
                            args["num_q_candidates"],
                        ),
                        args["out"],
                        args["out_stride"],
                        q_base,
                        args["position"],
                        token_idx,
                        int64_out,
                    ),
                )
            else:
                q_row_stores = rank_q_rows(token_idx, view)
            if sampled & is_finite(max_logit):
                clear_words(lds.mass.ptr, MASS_WORDS, tid)
                words = candidate_words(rows_rsrc, tid)
                reach = lowest_storable_key(max_logit, temperature)
                gpu.barrier()
                high_pass(words, reach, radix, lane, tid)
                select_context = (lane, wave, lds, candidates_per_thread * tid)
                num_selected = select_top_n(
                    words, reach, cap, radix, select_context, None
                )
                entry = candidate_entry(rows_rsrc, tid < num_selected, lds, tid)
                weigh_cut_store_and_sample(
                    entry,
                    num_selected,
                    (max_logit, z, temperature, argmax, q_base, token_idx),
                    token_sampling_inputs(
                        args["seed"],
                        args["noise_offset"],
                        args["vocab_size"],
                        args["top_p"],
                        token_idx,
                    ),
                    q_row_stores,
                    stores_int64,
                    (lane, wave, lds, tid),
                )
            else:
                store_point_mass(argmax, q_base, q_row_stores, stores_int64, tid)

            if const_expr(replicated):
                # no flag: the q row is this rank's alone; the barrier ahead
                # of the next task's LDS
                gpu.barrier()
            else:
                publish_q_row(token_idx, group_bases, args, tid)

        def publish_q_row(token_idx, group_bases, args, tid):
            """The owner's q-row flag of the token into every rank's buffer
            (`publish`, its barrier ahead of the next task's LDS)."""

            def put_all(flag_regions, pair_index, value):
                for flag_region in flag_regions:
                    mailbox.put(flag_region, pair_index, value)

            q_row_flag_bytes = Int64(args["q_row_flags_offset"])
            publish(
                put_all,
                [
                    shift(preg(rank_base, flags_layout, "flags"), q_row_flag_bytes)
                    for rank_base in group_bases
                ],
                token_idx,
                Int32(1),
                tid == 0,
            )

        def store_q_row(token_idx, slot):
            """3. The owner's q row of the token into this rank's store and
            drafted id, past its flag (`await_flags`, its outcome in LDS
            ``slot``; a store task runs any task of the rank no CTA holds)."""
            q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
            flags = mailbox.each_lane_poll(
                shift(local_flags, Int64(q_row_flags_offset)), token_idx, lane == 0
            )
            await_flags(flags, num_tokens + num_owned, slot, run_claimed_task)
            src = rsrc(local_base + q_row(token_idx, params), Q_ROW_WORDS * 4)
            step_row = step_row_stores(
                (q_ids, q_probs, q_meta, num_q_candidates),
                out,
                out_stride,
                q_base,
                position,
                token_idx,
                int64_out,
            )
            if q_base >= 0:
                meta = fx.Vector(load_hand_off(ACROSS_RANKS, src, Q_ROW_META_WORD, 2))
                if tid < meta[0]:
                    entry_id = Int32(
                        load_hand_off(ACROSS_RANKS, src, Q_ROW_IDS_WORD + tid, 1)
                    )
                    prob = Int32(
                        load_hand_off(ACROSS_RANKS, src, Q_ROW_PROBS_WORD + tid, 1)
                    )
                    store_row_field(step_row, "ids", entry_id, tid)
                    store_row_field(step_row, "probs", prob, tid)
                if tid == 0:
                    store_row_field(step_row, "meta", meta, 0)
            if tid == 0:
                drafted = Int32(load_hand_off(ACROSS_RANKS, src, Q_ROW_OUT_WORD, 1))
                store_id(drafted, step_row, int64_out)

        # every phase for each of the CTA's tokens before the next: a phase's
        # flags all pushed before this CTA waits on any of the next's. A
        # waiting task's barrier is its wait's, past wave 0's poll; a task may
        # end with no barrier past its outcome's read (its wait's, or its
        # claim's: a token's candidates), so the next task's outcome goes to
        # the other word
        task_outcomes = lds.task_outcomes.ptr
        outcome_word = Int32(0)
        for phase in range_constexpr(num_phases):
            work_index = cta
            work_count = num_owned if const_expr(phase == 1) else num_tokens
            while work_index < work_count:
                if const_expr(phase == 0):
                    gpu.barrier()
                    send_candidates(
                        work_index,
                        entry_view,
                        pinned_thread_view(),
                        task_outcomes + outcome_word,
                    )
                    outcome_word = outcome_word ^ 1
                if const_expr(phase == 1):
                    sample_owned(work_index, task_outcomes + outcome_word)
                    outcome_word = outcome_word ^ 1
                if const_expr(phase == 2):
                    store_q_row(work_index, task_outcomes + outcome_word)
                    outcome_word = outcome_word ^ 1
                work_index = work_index + grid
        # the launch's last CTA moves the count on, past every CTA's read of
        # it at the entry; the count's next reader this rank's next launch
        gpu.barrier()
        if tid == 0:
            arrived = take(word(launch_counts + 4))
            if arrived == grid - 1:
                bo.buffer_store(
                    Int32(0),
                    rsrc(launch_counts, 8),
                    1,
                    cache_modifier=ACROSS_LAUNCHES.cache,
                )
                bo.buffer_store(
                    launch_tag,
                    rsrc(launch_counts, 8),
                    0,
                    cache_modifier=ACROSS_LAUNCHES.cache,
                )

    @launcher(name)
    def launch(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        stats: Int64,
        num_local_tiles: Int32,
        num_tokens: Int32,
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
        local_base: Int64,
        peer_bases: Int64,
        tp_rank: Int32,
        launch_counts: Int64,
        q_row_flags_offset: Int32,
        candidates_offset: Int32,
        q_rows_offset: Int32,
        claims_offset: Int32,
        num_ctas: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            key_plane,
            low_plane,
            plane_ids,
            stats,
            num_local_tiles,
            num_tokens,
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
            local_base,
            peer_bases,
            tp_rank,
            launch_counts,
            q_row_flags_offset,
            candidates_offset,
            q_rows_offset,
            claims_offset,
        ).launch(grid=(num_ctas, 1, 1), block=(THREADS,), stream=stream)

    return launch
