# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's sampling over every TP rank's plane row of a
token (``tp_size``, more than one), in one launch: each token selected and
sampled once, on its owner rank (``token_idx % tp_size``), from the
candidates every rank sends it, and its q row sent back to every rank,
through the sampling's peer buffer (`sample_peer_buffer`).

The launch holds a CTA a token up to the CTAs every CU holds at once, each
CTA taking the tokens ``grid`` apart, so every CTA runs while any waits.
Three phases, each run for every token of the CTA before the next; a phase
pushes its rows into a rank's buffer (plain words) and flags them there
(`publish`, a `Mailbox` pair), and the phase past it waits on flags every
CTA pushed before it waits on any: no wait is on a CTA that cannot run.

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
the count on."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.kernel_symbols import across_ranks_symbol
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    MASS_WORDS,
    MAX_BLOCKS,
    RACE_SLOTS,
    QRowStores,
    is_finite,
    merge_heads,
    step_row_stores,
    store_id,
    store_point_mass,
    store_row_field,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.q_select_and_sample import (
    clear_words,
    hist_copies,
    lds_head_out,
    lds_heads,
    lowest_storable_key,
    selected_entry,
    token_stats,
    wave_head,
)
from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    HEAD_WORDS,
    MAX_NUM_Q_CANDIDATES,
    Q_ROW_IDS_WORD,
    Q_ROW_META_WORD,
    Q_ROW_OUT_WORD,
    Q_ROW_PROBS_WORD,
    Q_ROW_WORDS,
    candidate_header_words,
    candidate_row_words,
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
)
from atom.model_ops.spec_sampling.draft.unit_plan import BLOCK_IDS, THREADS
from atom.model_ops.spec_sampling.hand_off import (
    ACROSS_LAUNCHES,
    ACROSS_RANKS,
    store_hand_off,
)
from atom.mono.device.ops import launcher, rsrc, uniform_below, wave_of
from atom.mono.device.pointers import ld_inv_i32
from atom.mono.device.queue import take, word
from atom.mono.device.ranks import group_view
from atom.mono.device.sync import Mailbox, preg, publish, shift
from atom.mono.plan.layout import PeerLayout, Writers
from atom.sampling_params import SAMPLER_EPS

_CURRENT_STREAM = fx.Stream(None)


def _flags_layout(tp_size: int) -> PeerLayout:
    """The flags' region, every rank's put into by ``tp_size`` ranks (its
    scope: `sync.preg`); the candidate flags from its start, the q-row flags
    where the kernel's arguments say."""
    return PeerLayout([("flags", 1, Writers.GROUP)], {Writers.GROUP: tp_size})


@functools.cache
def build_across_ranks(int64_out: bool, keys_per_thread: int, tp_size: int):
    """The launcher of the sampling over ``tp_size`` ranks, int64 output ids
    where ``int64_out``, ``keys_per_thread`` the keys a thread of a rank's
    plane row (8 a head block)."""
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
            keys: fx.Array[Int32, THREADS, 16]
            heads: fx.Array[Int32, HEAD_WORDS * MAX_BLOCKS, 16]

        return LdsLayout

    copies = hist_copies(lds_layout, max_copies(), MIN_COPIES)
    LdsLayout = lds_layout(copies)
    name = across_ranks_symbol(int64_out, keys_per_thread, tp_size)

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
    ):
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform_below(tid // lanes, waves)
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
        cta, grid = fx.block_idx.x, fx.grid_dim.x
        # the launch's tag (its count + 1, nonzero)
        launch_count = ld_inv_i32(launch_counts)
        launch_tag = (launch_count & Int32(0x7FFFFFFF)) + Int32(1)
        mailbox = Mailbox.of_launch(launch_tag)
        group_bases, group_rank, _ = group_view(
            peer_bases, local_base, tp_rank, tp_size
        )
        rank_bases = [group_bases[peer_index] for peer_index in range(tp_size)]
        local_flags = preg(local_base, flags_layout, "flags")
        q_row_flag_bytes = Int64(q_row_flags_offset)
        # the histogram copies zero once: every pass zeroes them past its fold
        # (`top_k_radix_select`), the barrier ahead of each token's work
        radix = RadixHist(lds.hist.ptr, copies)
        clear_words(lds.hist.ptr, hist_words(copies), tid)

        def candidate_row(owned_index, source_rank):
            """The byte offset of ``source_rank``'s candidate row of the
            owner's ``owned_index``-th token."""
            row = owned_index * tp_size + source_rank
            return Int64(candidates_offset) + Int64(row) * Int64(row_words * 4)

        def q_row(token_idx):
            """The byte offset of the token's q row."""
            return Int64(q_rows_offset) + Int64(token_idx) * Int64(Q_ROW_WORDS * 4)

        def token_inputs(token_idx):
            """A token's per-token inputs: (q_base, cap, temperature,
            sampled)."""
            q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
            top_k_limit = ld_inv_i32(top_k + Int64(token_idx) * 4)
            cap = (top_k_limit > 0).select(
                fx.min(top_k_limit, num_q_candidates), num_q_candidates
            )
            temperature = ld_inv_i32(temperatures + Int64(token_idx) * 4).bitcast(
                Float32
            )
            sampled = (q_base >= 0) & (temperature > Float32(SAMPLER_EPS))
            return q_base, cap, temperature, sampled

        def send_candidates(token_idx):
            """1. The rank's heads and, a sampled token, its candidates into
            the owner's candidate row of this rank."""
            owner = token_idx % tp_size
            owned_index = token_idx // tp_size
            _, cap, temperature, sampled = token_inputs(token_idx)
            words = plane_words(
                key_plane, token_idx, plane_ids, 0, keys_per_thread, tid
            )
            stats_rsrc = token_stats(stats, token_idx, num_local_tiles)
            if const_expr(blocks_on_waves):
                block = wave * (lanes * keys_per_thread) // BLOCK_IDS
                writes_head = (wave * (lanes * keys_per_thread)) % BLOCK_IDS == 0
            else:
                block = fx.min(wave, num_rank_blocks - 1)
                writes_head = wave < num_rank_blocks
            wave_block_head = wave_head(
                stats_rsrc, block, num_local_tiles, temperature, lane
            )
            wave_reach = lowest_storable_key(wave_block_head[0], temperature)
            # the owner's base read off the lane table by its traced rank
            owner_base = group_bases[owner]
            row = rsrc(
                owner_base + candidate_row(owned_index, group_rank), row_words * 4
            )
            if writes_head & (lane == 0):
                lds_head_out(wave_block_head, lds.heads.ptr, block)
                max_logit, argmax, z = wave_block_head
                head_words = [max_logit.bitcast(Int32), argmax, z.bitcast(Int32)]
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
            rank_max, _, _ = merge_heads(
                lds_heads(lds.heads.ptr), num_rank_blocks, temperature, lane
            )
            num_candidates = Int32(0)
            if sampled & is_finite(rank_max):
                reach = lowest_storable_key(rank_max, temperature)
                select_context = (lane, wave, lds, vocab_start + keys_per_thread * tid)
                num_candidates = select_top_n(words, reach, cap, radix, select_context)
                if tid < num_candidates:
                    global_id, key, low_half = selected_entry(
                        lds,
                        tid,
                        tid < num_candidates,
                        (low_plane, token_idx, plane_ids, vocab_start),
                    )
                    store_hand_off(
                        ACROSS_RANKS,
                        fx.Vector.from_elements(
                            [global_id, (key << 16) | low_half], fx.Int32
                        ),
                        row,
                        header_words + 2 * tid,
                    )
            if tid == 0:
                store_hand_off(
                    ACROSS_RANKS,
                    fx.Vector.from_elements(
                        [num_candidates, Int32(0), Int32(0), Int32(0)], fx.Int32
                    ),
                    row,
                    0,
                )
            owner_flags = preg(owner_base, flags_layout, "flags")
            publish(
                mailbox.put,
                owner_flags,
                owned_index * tp_size + group_rank,
                Int32(1),
                tid == 0,
            )

        def candidate_heads(owned_index):
            """`merge_heads`' reader of the token's blocks' heads from its
            ranks' candidate rows: block b rank ``b / num_rank_blocks``'s,
            its own ``b % num_rank_blocks``-th."""
            rows_rsrc = rsrc(
                local_base + candidate_row(owned_index, 0), tp_size * row_words * 4
            )

            def head_of(block_index):
                source_rank = block_index // num_rank_blocks
                offset = source_rank * row_words + HEAD_WORDS * (
                    1 + block_index % num_rank_blocks
                )
                head_words = fx.Vector(
                    bo.buffer_load(rows_rsrc, offset, vec_width=4, dtype=T.i32)
                )
                return head_words[0], head_words[1], head_words[2]

            return rows_rsrc, head_of

        def candidate_words(rows_rsrc):
            """The thread's `candidates_per_thread` candidates' keys, packed
            two a word (`MASKED_KEY` past its rank's count): positions
            ``candidates_per_thread * tid`` on of the ranks' rows,
            `MAX_NUM_Q_CANDIDATES` a rank."""
            first = candidates_per_thread * tid
            source_rank = first // MAX_NUM_Q_CANDIDATES
            index = first % MAX_NUM_Q_CANDIDATES
            row_offset = source_rank * row_words
            count = Int32(
                bo.buffer_load(rows_rsrc, row_offset, vec_width=1, dtype=T.i32)
            )
            entry_offset = row_offset + header_words + 2 * index
            keys = []
            for quad_index in range_constexpr(candidates_per_thread // 2):
                quad = fx.Vector(
                    bo.buffer_load(
                        rows_rsrc,
                        entry_offset + 4 * quad_index,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for half in range_constexpr(2):
                    candidate = 2 * quad_index + half
                    key = (quad[2 * half + 1] >> 16) & 0xFFFF
                    keys.append(
                        (index + candidate < count).select(key, Int32(MASKED_KEY))
                    )
            return [
                keys[2 * i] | (keys[2 * i + 1] << 16) for i in range(len(keys) // 2)
            ]

        def candidate_entry(rows_rsrc, mine):
            """Thread ``tid``'s entry of the owner's selection (LDS slot
            ``tid``, a candidate's position): (global id, key, low half)."""
            candidate = fx.ptr_load(lds.ids.ptr + tid)
            source_rank = candidate // MAX_NUM_Q_CANDIDATES
            index = candidate % MAX_NUM_Q_CANDIDATES
            offset = source_rank * row_words + header_words + 2 * index
            entry = fx.Vector(
                bo.buffer_load(
                    rows_rsrc, mine.select(offset, 0), vec_width=2, dtype=T.i32
                )
            )
            return entry[0], (entry[1] >> 16) & 0xFFFF, entry[1] & 0xFFFF

        def rank_q_rows(token_idx):
            """The token's q row in every rank's buffer, as `QRowStores`."""
            q_row_stores = []
            for rank_base in rank_bases:
                row = rsrc(rank_base + q_row(token_idx), Q_ROW_WORDS * 4)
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

        def sample_owned(owned_index):
            """2. The owner's selection and sampling of its token, its q row
            into every rank's buffer."""
            token_idx = owned_index * tp_size + group_rank
            q_base, cap, temperature, sampled = token_inputs(token_idx)
            mailbox.poll_each_lane(
                local_flags,
                owned_index * tp_size + fx.min(lane, tp_size - 1),
                lane < tp_size,
            )
            rows_rsrc, head_of = candidate_heads(owned_index)
            max_logit, argmax, z = merge_heads(
                head_of, num_token_blocks, temperature, lane
            )
            q_row_stores = rank_q_rows(token_idx)
            if sampled & is_finite(max_logit):
                clear_words(lds.mass.ptr, MASS_WORDS, tid)
                words = candidate_words(rows_rsrc)
                reach = lowest_storable_key(max_logit, temperature)
                gpu.barrier()
                high_pass(words, reach, radix, lane, tid)
                select_context = (lane, wave, lds, candidates_per_thread * tid)
                num_selected = select_top_n(words, reach, cap, radix, select_context)
                entry = candidate_entry(rows_rsrc, tid < num_selected)
                weigh_cut_store_and_sample(
                    entry,
                    num_selected,
                    (max_logit, z, temperature, argmax, q_base, token_idx),
                    (
                        ld_inv_i32(seed),
                        noise_offset + Int64(token_idx) * Int64(vocab_size),
                        top_p,
                    ),
                    q_row_stores,
                    False,
                    (lane, wave, lds, tid),
                )
            else:
                store_point_mass(argmax, q_base, q_row_stores, False, tid)

            def put_all(flag_regions, pair_index, value):
                for flag_region in flag_regions:
                    mailbox.put(flag_region, pair_index, value)

            publish(
                put_all,
                [
                    shift(preg(rank_base, flags_layout, "flags"), q_row_flag_bytes)
                    for rank_base in rank_bases
                ],
                token_idx,
                Int32(1),
                tid == 0,
            )

        def store_q_row(token_idx):
            """3. The owner's q row of the token into this rank's store and
            drafted id."""
            q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
            mailbox.poll_each_lane(
                shift(local_flags, q_row_flag_bytes), token_idx, lane == 0
            )
            src = rsrc(local_base + q_row(token_idx), Q_ROW_WORDS * 4)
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
                meta = fx.Vector(
                    bo.buffer_load(src, Q_ROW_META_WORD, vec_width=2, dtype=T.i32)
                )
                if tid < meta[0]:
                    entry_id = Int32(
                        bo.buffer_load(
                            src, Q_ROW_IDS_WORD + tid, vec_width=1, dtype=T.i32
                        )
                    )
                    prob = Int32(
                        bo.buffer_load(
                            src, Q_ROW_PROBS_WORD + tid, vec_width=1, dtype=T.i32
                        )
                    )
                    store_row_field(step_row, "ids", entry_id, tid)
                    store_row_field(step_row, "probs", prob, tid)
                if tid == 0:
                    store_row_field(step_row, "meta", meta, 0)
            if tid == 0:
                drafted = Int32(
                    bo.buffer_load(src, Q_ROW_OUT_WORD, vec_width=1, dtype=T.i32)
                )
                store_id(drafted, step_row, int64_out)

        # every phase for each of the CTA's tokens before the next: a phase's
        # flags all pushed before this CTA waits on any of the next's
        num_owned = (num_tokens - group_rank + (tp_size - 1)) // tp_size
        for phase in range_constexpr(3):
            work_index = cta
            work_count = num_owned if const_expr(phase == 1) else num_tokens
            while work_index < work_count:
                gpu.barrier()
                if const_expr(phase == 0):
                    send_candidates(work_index)
                if const_expr(phase == 1):
                    sample_owned(work_index)
                if const_expr(phase == 2):
                    store_q_row(work_index)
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
        ).launch(grid=(num_ctas, 1, 1), block=(THREADS,), stream=stream)

    return launch
