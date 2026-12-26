# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors

"""`dspark_markov_sample_tp` against the whole-vocab op. Every rank of a
vocab-sharded LM head stores and samples the same bits. Where each shard starts
on a `markov_tile_gemv.tile_ids` boundary, those are the whole-vocab op's bits; where
a boundary tile is split, Z rounds otherwise, so a token without top-p is still
the whole-vocab op's bit for bit and a top-p token the oracle's
(`markov_q_reference`) wherever its cut clears the tolerance.

The ranks run as processes, each on its own GPU, their sample peer buffers one
group's: the launch's hand-offs between ranks are the real ones. Each case
needs a GPU a rank in one process (`multi_gpu`).
"""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from spec_lossless_reference import (
    DEV,
    MARKOV_RANK,
    assert_store_row_is_q,
    empty_store,
    markov_q_reference_rows,
    poisoned_work,
    sample,
    verify,
    verify_batch,
)

from atom.model_ops.spec_sampling.draft.dspark_markov_sample import (
    dspark_markov_sample_tp,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    RUN_IDS,
    plane_ids,
)
from atom.model_ops.spec_sampling.draft.markov_sample_launch import MarkovWork
from atom.model_ops.spec_sampling.draft.markov_sample_plan import sample_layout
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import tile_ids
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.sampling_params import SAMPLER_EPS

NUM_Q_CANDIDATES = 1024


def _inputs(num_tokens, vocab_size, seed):
    torch.manual_seed(seed)
    tensor_options = {"dtype": torch.bfloat16, "device": DEV}
    base = torch.randn(num_tokens, vocab_size, **tensor_options) * 3
    # A sharp peak in the last shard, and a tie across two shards.
    base[1, vocab_size - 7] = 40.0
    base[2, 11] = base[2, vocab_size // 2 + 11] = 30.0
    prev_ids = torch.randint(
        0, vocab_size, (num_tokens,), dtype=torch.int64, device=DEV
    )
    w1 = torch.randn(vocab_size, MARKOV_RANK, **tensor_options) * 0.1
    w2 = torch.randn(vocab_size, MARKOV_RANK, **tensor_options) * 0.1
    temperatures = torch.linspace(0.3, 1.5, num_tokens, device=DEV)
    temperatures[3] = SAMPLER_EPS  # greedy: drafts the argmax, stores its delta
    top_k = torch.full((num_tokens,), -1, dtype=torch.int32, device=DEV)
    top_k[4] = 20
    top_p = torch.ones(num_tokens, device=DEV)
    top_p[5] = 0.7
    q_row_base = torch.arange(num_tokens, dtype=torch.int32, device=DEV) * 2
    q_row_base[6] = -1  # no destination: drafts the argmax, stores nothing
    seed_tensor = torch.tensor([17], dtype=torch.int32, device=DEV)
    per_token = (temperatures, top_k, top_p, q_row_base, seed_tensor)
    return base, (prev_ids, w1, w2), per_token


def _whole_vocab(base, tables, per_token, position, noise_offset, store_num_tokens):
    """The whole-vocab op: its (out, store, logits)."""
    temperatures, top_k, top_p, q_row_base, seed = per_token
    store = empty_store(store_num_tokens, NUM_Q_CANDIDATES)
    greedy = temperatures <= SAMPLER_EPS
    out, logits = sample(
        base,
        *tables,
        store,
        q_row_base,
        position,
        temperatures,
        greedy,
        seed,
        top_k,
        top_p,
        noise_offset,
    )
    return out, store, logits


def _rank_worker(tp_rank, tp_size, init_method, out_dir, call, replays):
    """Rank ``tp_rank`` of ``tp_size`` (a process, its own GPU): its (out,
    store) of the TP op over its shard, then ``replays`` replays of a graph
    of it (each storing and drafting those bits again), and the launch count
    it ends on, saved to ``out_dir``."""
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        base, tables, per_token, position, noise_offset, store_num_tokens = call
        num_tokens, vocab_size = base.shape
        shard_size = vocab_size // tp_size
        vocab_start = tp_rank * shard_size
        own_logits = (
            base[:, vocab_start : vocab_start + shard_size].contiguous().to(DEV)
        )
        temperatures, top_k, top_p, q_row_base, seed = _on_dev(per_token)
        store = empty_store(store_num_tokens, NUM_Q_CANDIDATES)
        out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
        prev_ids, w1, w2 = _on_dev(tables)
        work = poisoned_work(
            num_tokens,
            vocab_size,
            w1,
            w2,
            own_logits.dtype,
            tp_size,
            dist.group.WORLD,
            tp_rank,
        )
        _check_work(work, num_tokens, vocab_size, tp_size)
        args = (own_logits, prev_ids, w1, w2, out, *store, q_row_base, position)
        args += (temperatures, top_k, top_p, seed, noise_offset, *work)
        args += (vocab_start, tp_rank)
        dspark_markov_sample_tp(*args)
        torch.cuda.synchronize()
        eager = [tensor.clone() for tensor in (out, *store)]
        if replays:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                dspark_markov_sample_tp(*args)
            for _ in range(replays):
                graph.replay()
            torch.cuda.synchronize()
            for eager_tensor, replayed in zip(eager, (out, *store)):
                assert torch.equal(
                    eager_tensor, replayed
                ), f"rank {tp_rank}: a replay drafted otherwise"
        launch_count = work.sample_launch_counts[0].item()
        torch.save((launch_count, *eager), os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_work(work, num_tokens, vocab_size, tp_size):
    """`dspark_markov_sample_work` at a TP degree: the planes and statistics
    over a rank's shard, the survivors form's and the staging tokens, and a
    sample peer buffer of every rank's base and the layout's bytes."""
    assert isinstance(work, MarkovWork)
    assert work.planes.shape == (2, num_tokens, plane_ids(vocab_size // tp_size))
    # the run maxima a one-GPU fused sampling reads; none over TP ranks
    run_max_tokens = num_tokens if tp_size == 1 else 0
    assert work.run_max_keys.shape == (
        run_max_tokens,
        work.planes.shape[-1] // RUN_IDS,
    )
    assert work.stats.shape[0] == num_tokens
    # the hand-offs of a one-GPU survivors batch: none over TP ranks
    assert work.heads_and_floors.shape[0] == 0
    assert work.candidate_tiles.shape[1] == 0
    assert work.survivor_records.shape[0] == 0
    # the entries a one-GPU split launch stages; none over TP ranks
    staged_entries = NUM_Q_CANDIDATES if tp_size == 1 else 0
    assert work.staging.shape[:2] == (num_tokens, staged_entries)
    assert work.sample_peer_bases.numel() == tp_size
    layout = sample_layout(work.staging.shape[0], work.planes.shape[-1], tp_size)
    assert work.sample_bytes.numel() == layout.nbytes


def _on_dev(tensors):
    return tuple(tensor.to(DEV) for tensor in tensors)


def _on_cpu(tensors):
    return tuple(tensor.cpu() for tensor in tensors)


def _sharded(
    base,
    tables,
    per_token,
    position,
    noise_offset,
    store_num_tokens,
    tp_size,
    replays=0,
):
    """Every rank's (out, store) of the TP op over ``tp_size`` shards: a
    process a rank, each on its own GPU, their sample peer buffers one group's
    (the launch's hand-offs between ranks are the real ones); with
    ``replays``, also every rank's launch count past that many graph
    replays."""
    call = (base.cpu(), _on_cpu(tables), _on_cpu(per_token))
    call += (position, noise_offset, store_num_tokens)
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(
            _rank_worker,
            args=(tp_size, f"file://{tmp_dir}/init", tmp_dir, call, replays),
            nprocs=tp_size,
            join=True,
        )
        rank_results = [
            torch.load(os.path.join(tmp_dir, f"rank{tp_rank}.pt"), map_location=DEV)
            for tp_rank in range(tp_size)
        ]
    runs = [(out, SparseQStore(*store)) for _, out, *store in rank_results]
    if replays:
        return runs, [launch_count for launch_count, *_ in rank_results]
    return runs


def _same(a, b):
    out_a, store_a = a
    out_b, store_b = b
    return torch.equal(out_a, out_b) and all(
        torch.equal(tensor_a, tensor_b) for tensor_a, tensor_b in zip(store_a, store_b)
    )


@pytest.mark.parametrize(
    "tp_size",
    [pytest.param(n, marks=pytest.mark.multi_gpu(n)) for n in (2, 4, 8)],
)
@pytest.mark.parametrize(
    "vocab_size", [4 * 8192, 129280, 200064], ids=["aligned", "real", "m31"]
)
@pytest.mark.parametrize("num_tokens", [8, 32])
def test_every_rank_stores_and_samples_alike_and_as_the_whole_vocab_op(
    num_tokens, vocab_size, tp_size
):
    """At 32768 ids every shard starts on a tile; at the real vocabs
    (DeepSeek-V4.1's, MiniMax-M3.1's) not at every TP size. A greedy token, a
    token without a destination, a top-k and a top-p token among them."""
    _check_ranks(num_tokens, vocab_size, tp_size)


def _check_ranks(num_tokens, vocab_size, tp_size):
    """Every rank's stores and drafts alike, and as the whole-vocab op's
    (bit for bit where every shard starts on a tile, else by the oracle on
    the top-p token)."""
    position = 1
    noise_offset = position * num_tokens * vocab_size
    base, tables, per_token = _inputs(num_tokens, vocab_size, tp_size + vocab_size)
    store_num_tokens = 2 * num_tokens + 2
    call = (base, tables, per_token, position, noise_offset, store_num_tokens)
    ref_out, ref_store, logits = _whole_vocab(*call)
    runs = _sharded(*call, tp_size)
    for tp_rank, run in enumerate(runs[1:], 1):
        assert _same(run, runs[0]), f"rank {tp_rank} differs from rank 0"
    out, store = runs[0]
    if (vocab_size // tp_size) % tile_ids() == 0:
        assert _same(runs[0], (ref_out, ref_store))
        return
    temperatures, top_k, top_p, q_row_base, seed = per_token
    refs = markov_q_reference_rows(
        logits,
        temperatures,
        top_k,
        top_p,
        NUM_Q_CANDIDATES,
        int(seed.item()),
        noise_offset,
    )
    for token_idx, store_row_base in enumerate(q_row_base.tolist()):
        assert out[token_idx] == ref_out[token_idx] or top_p[token_idx] < 1, token_idx
        if store_row_base < 0:
            continue
        written = store_row_base + position
        if top_p[token_idx] >= 1:
            assert torch.equal(store.meta[written], ref_store.meta[written]), token_idx
            num_stored = ref_store.meta[written, 0].item()
            assert torch.equal(
                store.ids[written, :num_stored], ref_store.ids[written, :num_stored]
            )
            assert torch.equal(
                store.probs[written, :num_stored],
                ref_store.probs[written, :num_stored],
            )
        else:
            assert_store_row_is_q(
                store, written, refs[token_idx], out[token_idx].item(), NUM_Q_CANDIDATES
            )
    # The filters still bite: the top-k token stores at most 20, the greedy
    # token its delta.
    assert store.meta[q_row_base[4].long() + position, 0].item() <= 20
    assert store.meta[q_row_base[3].long() + position, 0].item() == 1


#: Tokens a whole-vocab reference call takes (`test_three_head_blocks_...`).
REF_NUM_TOKENS = 64


@pytest.mark.multi_gpu(8)
def test_three_head_blocks_a_unit_store_and_sample_as_the_whole_vocab_op():
    """TP8 over 163840 ids past 128 tokens: each rank's 20480-id shard one
    unit (`shard_bits` 0), its 24 keys a thread three head blocks -- not a
    power of two, each block's head its own wave's. Every rank's store and
    drafts are the whole-vocab op's, bit for bit; that op takes
    `REF_NUM_TOKENS` tokens a call, at its tokens' own noise offset (a
    token's sample its own at any batch)."""
    num_tokens, vocab_size, tp_size, position = 136, 163840, 8, 1
    noise_offset = position * num_tokens * vocab_size
    base, tables, per_token = _inputs(num_tokens, vocab_size, 29)
    store_num_tokens = 2 * num_tokens + 2
    call = (base, tables, per_token, position, noise_offset, store_num_tokens)
    runs = _sharded(*call, tp_size)
    for tp_rank, run in enumerate(runs[1:], 1):
        assert _same(run, runs[0]), f"rank {tp_rank} differs from rank 0"
    out, store = runs[0]
    prev_ids, w1, w2 = tables
    *token_args, seed = per_token
    for first_token in range(0, num_tokens, REF_NUM_TOKENS):
        part = slice(first_token, first_token + REF_NUM_TOKENS)
        ref_out, ref_store, _ = _whole_vocab(
            base[part],
            (prev_ids[part], w1, w2),
            (*(tensor[part] for tensor in token_args), seed),
            position,
            noise_offset + first_token * vocab_size,
            store_num_tokens,
        )
        assert torch.equal(out[part], ref_out), first_token
        for store_row_base in token_args[3][part].tolist():
            if store_row_base < 0:
                continue
            written = store_row_base + position
            for stored, ref_stored in zip(store, ref_store):
                assert torch.equal(stored[written], ref_stored[written]), (
                    first_token,
                    store_row_base,
                )


def _widths_worker(tp_rank, tp_size, init_method, out_dir, call, widths):
    """Rank ``tp_rank`` of ``tp_size``: its (out, store) of the TP op over
    the first ``num_tokens`` tokens of ``call``'s batch for each of
    ``widths``, one work for the widest (as a drafter allocates it), saved
    to ``out_dir``."""
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        base, tables, per_token, position, noise_offset, store_num_tokens = call
        vocab_size = base.shape[1]
        shard_size = vocab_size // tp_size
        vocab_start = tp_rank * shard_size
        own_logits = base[:, vocab_start : vocab_start + shard_size].to(DEV)
        prev_ids, w1, w2 = _on_dev(tables)
        *token_args, seed = _on_dev(per_token)
        work = poisoned_work(
            max(widths),
            vocab_size,
            w1,
            w2,
            own_logits.dtype,
            tp_size,
            dist.group.WORLD,
            tp_rank,
        )
        results = []
        for num_tokens in widths:
            temperatures, top_k, top_p, q_row_base = (
                tensor[:num_tokens] for tensor in token_args
            )
            store = empty_store(store_num_tokens, NUM_Q_CANDIDATES)
            out = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
            dspark_markov_sample_tp(
                own_logits[:num_tokens].contiguous(),
                prev_ids[:num_tokens],
                w1,
                w2,
                out,
                *store,
                q_row_base,
                position,
                temperatures,
                top_k,
                top_p,
                seed,
                noise_offset,
                *work,
                vocab_start,
                tp_rank,
            )
            torch.cuda.synchronize()
            results.append((out.clone(), *(tensor.clone() for tensor in store)))
        torch.save(results, os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


#: Launch widths of the width-invariance test: a token a CTA, a rank's
#: owned tokens uneven, and past the CTAs the GPU holds at once (each CTA
#: then taking the tokens a grid apart, `across_ranks_args`).
WIDTHS = (8, 127, 4097)
#: Small launch widths: up to `sample_peer_buffer.REPLICATED_MAX_TOKENS`
#: replicated launches (every rank sampling every token) over both halves of
#: their regions, an owner launch of the widest between them (each form
#: following the other), whose bits the replicated ones must match.
SMALL_WIDTHS = (1, 3, 8, 16, 8, 2)


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=pytest.mark.multi_gpu(n)) for n in (2, 8)]
)
@pytest.mark.parametrize("widths", [WIDTHS, SMALL_WIDTHS], ids=["wide", "small"])
def test_a_token_stores_and_samples_alike_at_every_width(tp_size, widths):
    """The same tokens at the same token indices in launches of each of
    ``widths``, from one work for the widest: every rank stores and drafts
    each token the same bits at every width (a replicated launch's and an
    owner launch's alike). A greedy token, a token without a destination, a
    top-k and a top-p token among them."""
    vocab_size, position = 4 * 8192, 1
    max_num_tokens = max(widths)
    base, tables, per_token = _inputs(max_num_tokens, vocab_size, 53 + tp_size)
    noise_offset = position * max_num_tokens * vocab_size
    store_num_tokens = 2 * max_num_tokens + 2
    call = (base.cpu(), _on_cpu(tables), _on_cpu(per_token))
    call += (position, noise_offset, store_num_tokens)
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(
            _widths_worker,
            args=(tp_size, f"file://{tmp_dir}/init", tmp_dir, call, widths),
            nprocs=tp_size,
            join=True,
        )
        rank_results = [
            torch.load(os.path.join(tmp_dir, f"rank{tp_rank}.pt"), map_location=DEV)
            for tp_rank in range(tp_size)
        ]
    for tp_rank, results in enumerate(rank_results[1:], 1):
        for width_index, num_tokens in enumerate(widths):
            assert all(
                torch.equal(tensor, rank_tensor)
                for tensor, rank_tensor in zip(
                    rank_results[0][width_index], results[width_index]
                )
            ), (tp_rank, num_tokens)
    q_row_base = per_token[3]
    widest = max(range(len(widths)), key=widths.__getitem__)
    wide, wide_run = widths[widest], rank_results[0][widest]
    for narrow, narrow_run in zip(widths, rank_results[0]):
        assert torch.equal(narrow_run[0], wide_run[0][:narrow]), (narrow, wide)
        q_rows = q_row_base[:narrow]
        written = (q_rows[q_rows >= 0] + position).long()
        for narrow_stored, wide_stored in zip(narrow_run[1:], wide_run[1:]):
            assert torch.equal(narrow_stored[written], wide_stored[written]), (
                narrow,
                wide,
            )


#: Launch widths of the queued-launches test: replicated launches back to back
#: (both halves of their regions in turn) and owner launches between them,
#: four rounds of them (a race a round may miss).
QUEUED_WIDTHS = (1, 3, 16, 8, 2, 16, 8, 1) * 4
#: Spin cycles (`torch.cuda._sleep`) a rank waits ahead of some launches, so
#: the ranks run their launches out of step.
SKEW_CYCLES = 2_000_000


def _launch_inputs(launch, max_num_tokens, vocab_size, seed):
    """Launch ``launch``'s own logits, previous ids and per-token arguments
    (the Markov tables are every launch's): no two launches' candidates
    alike."""
    base, (prev_ids, _, _), per_token = _inputs(
        max_num_tokens, vocab_size, seed + 1000 * launch
    )
    return base, prev_ids, per_token


def _queued_worker(tp_rank, tp_size, init_method, out_dir, call, widths):
    """Rank ``tp_rank`` of ``tp_size``: launches of each of ``widths``, each
    on its own inputs and into its own store, queued back to back with no
    synchronization between them, this rank spinning ahead of every launch
    ``i`` with ``(i + tp_rank) % 3 == 0``; every launch's (out, store) saved
    to ``out_dir``."""
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        launches, (w1, w2), position, noise_offset, store_num_tokens = call
        w1, w2 = _on_dev((w1, w2))
        vocab_size = launches[0][0].shape[1]
        shard_size = vocab_size // tp_size
        vocab_start = tp_rank * shard_size
        work = poisoned_work(
            max(widths),
            vocab_size,
            w1,
            w2,
            launches[0][0].dtype,
            tp_size,
            dist.group.WORLD,
            tp_rank,
        )
        staged = []
        for num_tokens, (base, prev_ids, per_token) in zip(widths, launches):
            own_logits = base[:num_tokens, vocab_start : vocab_start + shard_size]
            *token_args, seed = _on_dev(per_token)
            staged.append(
                (
                    own_logits.contiguous().to(DEV),
                    prev_ids[:num_tokens].to(DEV),
                    *(tensor[:num_tokens] for tensor in token_args),
                    seed,
                    empty_store(store_num_tokens, NUM_Q_CANDIDATES),
                    torch.empty(num_tokens, dtype=torch.int64, device=DEV),
                )
            )
        torch.cuda.synchronize()
        dist.barrier()
        for launch, staged_launch in enumerate(staged):
            own_logits, prev_ids, temperatures, top_k, top_p, q_row_base = (
                staged_launch[:6]
            )
            seed, store, out = staged_launch[6:]
            if (launch + tp_rank) % 3 == 0:
                torch.cuda._sleep(SKEW_CYCLES)
            dspark_markov_sample_tp(
                own_logits,
                prev_ids,
                w1,
                w2,
                out,
                *store,
                q_row_base,
                position,
                temperatures,
                top_k,
                top_p,
                seed,
                noise_offset,
                *work,
                vocab_start,
                tp_rank,
            )
        torch.cuda.synchronize()
        results = [
            (out.clone(), *(tensor.clone() for tensor in store))
            for *_, store, out in staged
        ]
        torch.save(results, os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=pytest.mark.multi_gpu(n)) for n in (2, 8)]
)
def test_queued_launches_of_their_own_candidates_store_and_sample_their_own(tp_size):
    """Launches of `QUEUED_WIDTHS`, each on its own logits and previous ids
    (so no two launches push alike candidates), queued with no
    synchronization between them and the ranks skewed (some spinning ahead of
    some launches): a rank already in a later launch pushes into its peers
    while a slower peer may still read the one before. Every launch's out
    and store, on every rank, are its own whole-vocab op's bits (every shard
    starts on a tile at 32768 ids), a replicated launch's and an owner
    launch's alike."""
    vocab_size, position, seed = 4 * 8192, 1, 71 + tp_size
    max_num_tokens = max(QUEUED_WIDTHS)
    launches = [
        _launch_inputs(launch, max_num_tokens, vocab_size, seed)
        for launch in range(len(QUEUED_WIDTHS))
    ]
    _, (_, w1, w2), _ = _inputs(max_num_tokens, vocab_size, seed)
    noise_offset = position * max_num_tokens * vocab_size
    store_num_tokens = 2 * max_num_tokens + 2
    call = (
        [(base.cpu(), prev.cpu(), _on_cpu(args)) for base, prev, args in launches],
        _on_cpu((w1, w2)),
        position,
        noise_offset,
        store_num_tokens,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(
            _queued_worker,
            args=(tp_size, f"file://{tmp_dir}/init", tmp_dir, call, QUEUED_WIDTHS),
            nprocs=tp_size,
            join=True,
        )
        rank_results = [
            torch.load(os.path.join(tmp_dir, f"rank{tp_rank}.pt"), map_location=DEV)
            for tp_rank in range(tp_size)
        ]
    for launch, (num_tokens, (base, prev_ids, per_token)) in enumerate(
        zip(QUEUED_WIDTHS, launches)
    ):
        *token_args, seed_tensor = per_token
        ref_out, ref_store, _ = _whole_vocab(
            base[:num_tokens],
            (prev_ids[:num_tokens], w1, w2),
            (*(tensor[:num_tokens] for tensor in token_args), seed_tensor),
            position,
            noise_offset,
            store_num_tokens,
        )
        for tp_rank, results in enumerate(rank_results):
            out, *store = results[launch]
            assert _same((out, store), (ref_out, ref_store)), (
                launch,
                num_tokens,
                tp_rank,
            )


#: Replays of a captured TP op (`test_graph_replays_...`).
REPLAYS = 3


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=pytest.mark.multi_gpu(n)) for n in (2, 8)]
)
def test_graph_replays_draft_alike_and_move_every_ranks_launch_count_alike(tp_size):
    """A graph of the TP op, as the drafter captures it, replayed: each
    replay stores and drafts the eager launch's bits on every rank, and
    every rank's launch count -- the hand-offs' tag -- is the eager launch
    and the replays, the same on every rank."""
    num_tokens, vocab_size, position = 8, 129280, 1
    base, tables, per_token = _inputs(num_tokens, vocab_size, 41)
    noise_offset = position * num_tokens * vocab_size
    store_num_tokens = 2 * num_tokens + 2
    call = (base, tables, per_token, position, noise_offset, store_num_tokens)
    runs, launch_counts = _sharded(*call, tp_size, replays=REPLAYS)
    for tp_rank, run in enumerate(runs[1:], 1):
        assert _same(run, runs[0]), f"rank {tp_rank} differs from rank 0"
    assert launch_counts == [1 + REPLAYS] * tp_size


def _draft_and_verify_worker(tp_rank, tp_size, init_method, out_dir, call):
    """Rank ``tp_rank`` of ``tp_size`` (a process, its own GPU) through a
    step as the drafter and the sampler run it: the TP draft over its shard
    (position 0, its q rows into its own store), then the ratio verify of
    those drafts against the target's logits as the TP head hands them out,
    every rank's shard gathered (`ParallelLMHead.gather_logits`); its drafts,
    output ids and verdict saved to ``out_dir``."""
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        base, tables, per_token, target, step = call
        num_tokens, vocab_size = base.shape
        shard_size = vocab_size // tp_size
        vocab_start = tp_rank * shard_size
        shard = slice(vocab_start, vocab_start + shard_size)
        temperatures, top_k, top_p, q_row_base, seed = _on_dev(per_token)
        store = empty_store(2 * num_tokens + 2, NUM_Q_CANDIDATES)
        drafts = torch.empty(num_tokens, dtype=torch.int64, device=DEV)
        prev_ids, w1, w2 = _on_dev(tables)
        work = poisoned_work(
            num_tokens,
            vocab_size,
            w1,
            w2,
            base.dtype,
            tp_size,
            dist.group.WORLD,
            tp_rank,
        )
        args = (base[:, shard].contiguous().to(DEV), prev_ids, w1, w2, drafts)
        args += (*store, q_row_base, 0, temperatures, top_k, top_p, seed, 0)
        dspark_markov_sample_tp(*args, *work, vocab_start, tp_rank)
        # bf16 through fp32 exactly: the gather of every rank's own shard
        own_target = target[:, shard].float().contiguous()
        shards = [torch.empty_like(own_target) for _ in range(tp_size)]
        dist.all_gather(shards, own_target)
        target_logits = torch.cat(shards, 1).to(DEV, torch.bfloat16)
        batch = verify_batch(drafts, 1, target_logits, temperatures, q_row_base)
        out, verify_outcome = verify(
            SparseQStore(*store), step=step, top_ks=top_k, top_ps=top_p, **batch
        )
        torch.cuda.synchronize()
        torch.save(
            (drafts.cpu(), out.cpu(), verify_outcome.cpu()),
            os.path.join(out_dir, f"rank{tp_rank}.pt"),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=pytest.mark.multi_gpu(n)) for n in (2, 8)]
)
@pytest.mark.parametrize("num_tokens", [8, 32], ids=["replicated", "owner"])
def test_every_rank_verifies_its_own_drafts_to_the_same_ids(num_tokens, tp_size):
    """A step's ids need no broadcast past a ratio verify
    (`ModelRunner._tp_ids_need_broadcast`): each rank drafts over its shard
    (a replicated launch at 8 tokens, an owner launch at 32), gathers the
    target's logits and verifies its own drafts against them, and every rank
    ends on the same drafts, output ids and verdict, bit for bit. Sampled,
    greedy, top-k, top-p and q-less requests among them, some drafts
    accepted and some rejected."""
    vocab_size = 129280
    base, tables, per_token = _inputs(num_tokens, vocab_size, 53 + tp_size)
    torch.manual_seed(59)
    # the target near the draft, so some drafts are accepted
    target = (base.float() + torch.randn(base.shape, device=DEV)).to(torch.bfloat16)
    call = (base.cpu(), _on_cpu(tables), _on_cpu(per_token), target.cpu(), 7)
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(
            _draft_and_verify_worker,
            args=(tp_size, f"file://{tmp_dir}/init", tmp_dir, call),
            nprocs=tp_size,
            join=True,
        )
        rank_results = [
            torch.load(os.path.join(tmp_dir, f"rank{tp_rank}.pt"))
            for tp_rank in range(tp_size)
        ]
    for tp_rank, result in enumerate(rank_results[1:], 1):
        for name, mine, rank_0s in zip(
            ("drafts", "out", "verify_outcome"), result, rank_results[0]
        ):
            assert torch.equal(mine, rank_0s), f"rank {tp_rank}: {name} differs"
    accepted = rank_results[0][2][0]
    assert (accepted > 0).any() and (accepted < 1).any(), accepted
