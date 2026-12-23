# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ratio verify over logits left in the TP ranks' peer buffers
(`peer_logits.PeerVerifyLogits`, `logits.PeerShardLogits`): every token's
shards read through its shard table verify what the strided view of the
gathered shards verifies, bit for bit (the same logits, tiled alike) -- on
one device with the ranks emulated (each rank's buffer its own allocation),
and over real TP ranks, back-to-back verifies alternating the buffer's
halves behind the flag wait; the warmup compiles every build such a verify
launches; the race fix-up reads the rank's own shard."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sharded_logits import all2all_logits
from spec_lossless_reference import (
    DEV,
    draft_q,
    greedy_at_eps,
    top_of,
    verify,
    verify_batch,
)

from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    RatioVerifyInputs,
    num_vocab_tiles,
    ratio_verify,
    ratio_verify_scratch,
    warmup_ratio_verify,
)
from atom.sampling_params import SAMPLER_EPS

VOCAB = 129280
STEPS = 5


def _drafted(batch_size, seed, support=200):
    """``(logits, q rows, drafts)``: each row's q its top ``support`` of
    random logits, the drafts sampled from it, the target near it."""
    torch.manual_seed(seed)
    rows = batch_size * STEPS
    q_logits = torch.randn(rows, VOCAB, device=DEV) * 2
    q_rows = top_of(q_logits, support)
    drafts = torch.multinomial(q_rows, 1).view(-1).to(torch.int32)
    logits = (q_logits + torch.randn(rows, VOCAB, device=DEV)).to(torch.bfloat16)
    return logits, q_rows, drafts


def _filters(kind, batch_size):
    if kind == "none":
        return None, None
    if kind == "batch":
        return 50, 0.9
    top_ks = torch.randint(1, 300, (batch_size,), device=DEV, dtype=torch.int32)
    top_ps = torch.rand(batch_size, device=DEV) * 0.9 + 0.05
    return top_ks, top_ps


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("filters", ["none", "batch", "per_req"])
@pytest.mark.parametrize("num_vocab_shards", [2, 8])
def test_peer_shards_verify_what_the_gathered_view_verifies(
    block, filters, num_vocab_shards
):
    """Every rank's read of the shards through its tables (each rank's
    buffer an allocation of its own) gives the tokens, outcome and tile
    statistics the strided view of the same shards gives."""
    for batch_size, seed in ((1, 3), (5, 4), (16, 5)):
        logits, q_rows, drafts = _drafted(batch_size, seed)
        temps = torch.full((batch_size,), 0.8, device=DEV)
        q = draft_q(q_rows, drafts)
        top_ks, top_ps = _filters(filters, batch_size)
        scratches = [
            ratio_verify_scratch(batch_size, STEPS, VOCAB, DEV, (num_vocab_shards,))
            for _ in range(2)
        ]
        results = []
        for rank, scratch in (
            (None, scratches[0]),
            (0, scratches[1]),
            (num_vocab_shards - 1, scratches[1]),
        ):
            for t in scratch.work.stats:  # rows the batch leaves unwritten
                t.fill_(7)
            args = verify_batch(drafts, STEPS, logits, temps, scratch=scratch)
            args["noise_stream_ids"] = torch.arange(
                batch_size, device=DEV, dtype=torch.int64
            )
            out = verify(
                **args,
                q=q,
                step=11,
                top_ks=top_ks,
                top_ps=top_ps,
                block=block,
                num_vocab_shards=num_vocab_shards,
                peer_rank=rank,
            )
            torch.cuda.synchronize()
            stats = [t.clone() for t in scratch.work.stats]
            results.append((rank, out, stats))
        _, want, want_stats = results[0]
        for rank, got, got_stats in results[1:]:
            assert torch.equal(got[0], want[0]), (batch_size, rank, "tokens")
            assert torch.equal(got[1], want[1]), (batch_size, rank, "outcome")
            for g, w in zip(got_stats, want_stats):
                assert torch.equal(g, w), (batch_size, rank, "tile statistics")


class _Peers:
    """A stand-in `PeerVerifyLogits` for the warmup: emulated peer logits."""

    def __init__(self, num_vocab_shards):
        self.tp_size = num_vocab_shards

    def warmup_logits(self, num_tokens):
        from sharded_logits import peer_logits

        return peer_logits(
            torch.zeros(num_tokens, VOCAB, dtype=torch.bfloat16, device=DEV),
            self.tp_size,
        )


@pytest.mark.parametrize("block", [False, True])
def test_the_warmup_builds_every_peer_verify(monkeypatch, block):
    """After `warmup_ratio_verify` with a peer buffer, peer verifies of every
    filter variant compile nothing."""
    from atom.model_ops.spec_sampling.verify import (
        softmax_tile_stats_from_logits as stats_module,
    )

    built = []
    build = stats_module._build_stats

    def recorded(*args, **kwargs):
        built.append((args, tuple(sorted(kwargs.items()))))
        return build(*args, **kwargs)

    monkeypatch.setattr(stats_module, "_build_stats", recorded)
    scratch = ratio_verify_scratch(4, STEPS, VOCAB, DEV, (1, 8))
    warmup_ratio_verify(
        STEPS,
        VOCAB,
        num_q_candidates_for(VOCAB),
        torch.bfloat16,
        scratch,
        block,
        (1,),
        None,
        peer_logits=_Peers(8),
    )
    torch.cuda.synchronize()
    warmed = set(built)
    assert any(args[4].peer_tables for args, _ in warmed)
    logits, q_rows, drafts = _drafted(4, 9)
    q = draft_q(q_rows, drafts)
    for filters in ("none", "batch", "per_req"):
        top_ks, top_ps = _filters(filters, 4)
        args = verify_batch(
            drafts, STEPS, logits, torch.ones(4, device=DEV), scratch=scratch
        )
        verify(
            **args,
            q=q,
            step=1,
            top_ks=top_ks,
            top_ps=top_ps,
            block=block,
            num_vocab_shards=8,
            peer_rank=2,
        )
    torch.cuda.synchronize()
    assert set(built) <= warmed, set(built) - warmed


class _Head:
    """An LM head whose GEMM hands this rank's shard of a verify's logits."""

    def __init__(self, shard):
        self.shard = shard

    def local_logits(self, x, out):
        out.copy_(self.shard)
        return out


def _tp_worker(tp_rank, tp_size, init_method, out_dir):
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        from atom.model_ops.spec_sampling.verify.peer_logits import PeerVerifyLogits

        shard = VOCAB // tp_size
        peers = PeerVerifyLogits(
            16 * (STEPS + 1), shard, tp_rank, tp_size, dist.group.WORLD, DEV
        )
        scratch = ratio_verify_scratch(16, STEPS, VOCAB, DEV, (tp_size,))
        # the verify count's int32 tags wrap within these verifies
        peers.counter.fill_(2**31 - 3)
        res = []
        # back to back: the halves alternate, a batch of another size between
        for k, batch_size in enumerate((3, 16, 1, 7, 2)):
            logits, q_rows, drafts = _drafted(batch_size, 100 + k)
            q = draft_q(q_rows, drafts)
            args = verify_batch(
                drafts,
                STEPS,
                logits,
                torch.ones(batch_size, device=DEV),
                scratch=scratch,
            )
            step_logits = args["step_logits"]
            head = _Head(step_logits[:, tp_rank * shard : (tp_rank + 1) * shard])
            got = peers.logits(head, step_logits)
            assert torch.equal(got.local, head.shard)
            out = torch.empty((batch_size, STEPS + 1), dtype=torch.int32, device=DEV)
            outcome = torch.empty((3, batch_size), dtype=torch.int32, device=DEV)
            ratio_verify(
                out,
                outcome,
                args["cu_num_draft_tokens"],
                args["input_ids"],
                got,
                RatioVerifyInputs(
                    q_store=q,
                    q_row_base=args["q_row_base"],
                    step=k,
                    noise_stream_ids=torch.arange(
                        batch_size, device=DEV, dtype=torch.int64
                    ),
                    temperatures=args["temperatures"],
                    top_ks=None,
                    top_ps=None,
                    scratch=scratch,
                ),
                STEPS,
            )
            torch.cuda.synchronize()
            res.append((out.cpu(), outcome.cpu()))
        torch.save(res, os.path.join(out_dir, f"rank{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tp_size",
    [
        pytest.param(2, marks=pytest.mark.multi_gpu(2)),
        pytest.param(4, marks=pytest.mark.multi_gpu(4)),
        pytest.param(8, marks=pytest.mark.multi_gpu(8)),
    ],
)
def test_peer_verifies_over_ranks_verify_what_a_gather_verifies(tp_size):
    """Real TP ranks, each verify's shards written by each rank into its
    buffer's next half and read by every rank behind the flag wait: every
    rank's tokens and outcome are the strided gathered view's."""
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _tp_worker,
            args=(tp_size, f"file://{tmp}/init", tmp),
            nprocs=tp_size,
            join=True,
        )
        got = [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(tp_size)]
    scratch = ratio_verify_scratch(16, STEPS, VOCAB, DEV, (tp_size,))
    for k, batch_size in enumerate((3, 16, 1, 7, 2)):
        logits, q_rows, drafts = _drafted(batch_size, 100 + k)
        args = verify_batch(
            drafts, STEPS, logits, torch.ones(batch_size, device=DEV), scratch=scratch
        )
        args["noise_stream_ids"] = torch.arange(
            batch_size, device=DEV, dtype=torch.int64
        )
        want = verify(
            **args, q=draft_q(q_rows, drafts), step=k, num_vocab_shards=tp_size
        )
        for r in range(tp_size):
            assert torch.equal(got[r][k][0], want[0].cpu()), (k, r, "tokens")
            assert torch.equal(got[r][k][1], want[1].cpu()), (k, r, "outcome")


#: Verifies of the push test over real TP ranks (`_push_worker`).
PUSH_VERIFIES = 600
#: Batch sizes the push test cycles through, up to its buffer's 16 requests.
PUSH_BATCH_SIZES = (1, 2, 3, 5, 8, 12, 16, 7, 4, 1)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bytes, so NaNs compare by their bits."""
    return t.contiguous().view(torch.uint8)


def _push_case(k: int):
    """Verify ``k`` of the push test, the same on every rank: ``(batch size,
    filters, block, temperatures)``, a sixth of the rows greedy."""
    batch_size = PUSH_BATCH_SIZES[k % len(PUSH_BATCH_SIZES)]
    filters = ("none", "batch", "per_req")[(k // len(PUSH_BATCH_SIZES)) % 3]
    block = (k // 100) % 2 == 1
    g = torch.Generator(device=DEV).manual_seed(7000 + k)
    temps = torch.rand(batch_size, device=DEV, generator=g) * 0.7 + 0.5
    greedy = torch.rand(batch_size, device=DEV, generator=g) < 1 / 6
    return batch_size, filters, block, greedy_at_eps(temps, greedy)


def _push_worker(tp_rank, tp_size, init_method, out_dir, num_verifies):
    """Each rank's statistics of its own shard, pushed into every rank's
    (`logits.StatsPush`), against the strided gathered view verified on the
    rank alone: the tile statistics, the renormed rows, the tokens and the
    outcome, bit for bit, verify after verify; now and then a step whose
    logits no verify reads (the next GEMM then waits first)."""
    torch.cuda.set_device(tp_rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=tp_rank, world_size=tp_size
    )
    try:
        from atom.model_ops.spec_sampling.verify.peer_logits import PeerVerifyLogits

        shard = VOCAB // tp_size
        peers = PeerVerifyLogits(
            16 * (STEPS + 1), shard, tp_rank, tp_size, dist.group.WORLD, DEV
        )
        peers.counter.fill_(2**31 - 5)
        scratch = ratio_verify_scratch(16, STEPS, VOCAB, DEV, (tp_size,))
        ref_scratch = ratio_verify_scratch(16, STEPS, VOCAB, DEV, (tp_size,))
        # first the serving warmup on the buffer, every rank alike: its
        # pushes store into the buffer's regions, never the scratch's
        warmup_ratio_verify(
            STEPS,
            VOCAB,
            num_q_candidates_for(VOCAB),
            torch.bfloat16,
            scratch,
            False,
            (1,),
            None,
            peer_logits=peers,
        )
        torch.cuda.synchronize()
        dist.barrier()
        misses = {"tokens": 0, "outcome": 0, "stats": 0, "renorm": 0}
        verified = 0
        for k in range(num_verifies):
            batch_size, filters, block, temps = _push_case(k)
            logits, q_rows, drafts = _drafted(batch_size, 20000 + k)
            q = draft_q(q_rows, drafts)
            top_ks, top_ps = _filters(filters, batch_size)
            ref_args = verify_batch(drafts, STEPS, logits, temps, scratch=ref_scratch)
            streams = ref_args["noise_stream_ids"]
            for t in (*ref_scratch.work.stats, *ref_scratch.work.renorm):
                t.fill_(7)
            want = verify(
                **ref_args,
                q=q,
                step=k,
                top_ks=top_ks,
                top_ps=top_ps,
                block=block,
                num_vocab_shards=tp_size,
            )
            args = verify_batch(drafts, STEPS, logits, temps, scratch=scratch)
            step_logits = args["step_logits"]
            head = _Head(step_logits[:, tp_rank * shard : (tp_rank + 1) * shard])
            got_logits = peers.logits(head, step_logits)
            if k % 97 == 50:
                continue  # no verify reads these: the next GEMM waits first
            for t in scratch.work.renorm:
                t.fill_(7)
            out = torch.empty((batch_size, STEPS + 1), dtype=torch.int32, device=DEV)
            outcome = torch.empty((3, batch_size), dtype=torch.int32, device=DEV)
            ratio_verify(
                out,
                outcome,
                args["cu_num_draft_tokens"],
                args["input_ids"],
                got_logits,
                RatioVerifyInputs(
                    q_store=q,
                    q_row_base=args["q_row_base"],
                    step=k,
                    noise_stream_ids=streams,
                    temperatures=temps,
                    top_ks=top_ks,
                    top_ps=top_ps,
                    scratch=scratch,
                    block=block,
                ),
                STEPS,
            )
            torch.cuda.synchronize()
            verified += 1
            misses["tokens"] += not torch.equal(out, want[0])
            misses["outcome"] += not torch.equal(outcome, want[1])
            # every live slot tile's statistics: the max and its id always,
            # the sum where the token samples, the counts where it counted
            num_tiles = num_vocab_tiles(VOCAB, tp_size)
            n = batch_size * (STEPS + 1) * num_tiles
            ref, got = ref_scratch.work.stats, got_logits.push.stats
            sampled = (temps > SAMPLER_EPS).repeat_interleave((STEPS + 1) * num_tiles)
            counted = (ref.counts[:n] != 7).any(1)
            bad = not torch.equal(_bits(ref.tile_max[:n]), _bits(got.tile_max[:n]))
            bad |= not torch.equal(ref.tile_argmax[:n], got.tile_argmax[:n])
            bad |= not torch.equal(
                ref.tile_exp_sum[:n][sampled].view(torch.int32),
                got.tile_exp_sum[:n][sampled].view(torch.int32),
            )
            bad |= not torch.equal(ref.counts[:n][counted], got.counts[:n][counted])
            misses["stats"] += bad
            misses["renorm"] += any(
                not torch.equal(_bits(a), _bits(b))
                for a, b in zip(ref_scratch.work.renorm, scratch.work.renorm)
            )
        torch.save((verified, misses), os.path.join(out_dir, f"push{tp_rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tp_size,num_verifies",
    [
        pytest.param(2, 60, marks=pytest.mark.multi_gpu(2)),
        pytest.param(4, 60, marks=pytest.mark.multi_gpu(4)),
        pytest.param(8, PUSH_VERIFIES, marks=pytest.mark.multi_gpu(8)),
    ],
)
def test_each_ranks_own_statistics_pushed_verify_what_a_gather_verifies(
    tp_size, num_verifies
):
    """Real TP ranks, each taking its own shard's tile statistics and pushing
    them into every rank's (`logits.StatsPush`), fixed seeds, every filter
    variant, the token rule and (verifies 100-199, 300-399 and 500-599, so
    at TP8 alone) the
    block rule, greedy rows among sampled: the
    statistics, renormed rows, tokens and outcome of every verify are those
    of the strided gathered view, bit for bit, on every rank."""
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _push_worker,
            args=(tp_size, f"file://{tmp}/init", tmp, num_verifies),
            nprocs=tp_size,
            join=True,
        )
        got = [torch.load(os.path.join(tmp, f"push{r}.pt")) for r in range(tp_size)]
    skipped = sum(1 for k in range(num_verifies) if k % 97 == 50)
    for r, (verified, misses) in enumerate(got):
        assert verified == num_verifies - skipped, (r, verified)
        assert misses == {"tokens": 0, "outcome": 0, "stats": 0, "renorm": 0}, (
            r,
            misses,
        )


def test_the_race_pass_reads_the_ranks_own_shard():
    """`race_verify_pass` given peer logits reads ``local``, the rank's own
    shard, at its row stride; given the gathered ``(num_tokens, 1,
    vocab_size)`` logits, the rank's shard of them."""
    from sharded_logits import peer_logits

    from atom.model_ops.spec_sampling.verify import race_verify as rv

    logits = torch.randn(6, VOCAB, device=DEV).to(torch.bfloat16)
    view = peer_logits(logits, 8, 3)
    seen = {}

    class _Spy:
        def __getitem__(self, grid):
            def run(local, *args, **kwargs):
                seen["local"] = local

            return run

    from atom.model_ops.spec_sampling.draft.race_sample import RaceStore

    real = rv._race_pass
    rv._race_pass = _Spy()
    try:
        race_store = RaceStore(
            torch.zeros(5, VOCAB // 8, device=DEV),
            torch.zeros(5, 2, device=DEV),
        )
        work = rv.RaceVerifyWork(6, STEPS, VOCAB // 8, DEV)
        out = torch.zeros(1, STEPS + 1, dtype=torch.int32, device=DEV)
        gathered = logits.view(6, 1, VOCAB)
        for step_logits in (view, gathered):
            rv.race_verify_pass(
                out,
                step_logits,
                None,
                None,
                rv.RenormedRows(*([None] * 7)),
                race_store,
                None,
                None,
                None,
                0,
                False,
                work,
                3,
                8,
            )
            if step_logits is view:
                assert seen["local"] is view.local
    finally:
        rv._race_pass = real
    # the gathered logits: this rank's shard of each token, at the same stride
    local = seen["local"]
    assert local.data_ptr() == gathered[:, 0, 3 * (VOCAB // 8) :].data_ptr()
    assert local.stride(0) == VOCAB


def test_all2all_and_peer_helpers_lay_the_same_shards():
    """The emulation's shards are the gathered view's."""
    from sharded_logits import peer_logits

    logits = torch.randn(6, VOCAB, device=DEV).to(torch.bfloat16)
    view = peer_logits(logits, 8, 5)
    gathered = all2all_logits(logits, 8)
    shard = VOCAB // 8
    for s in range(8):
        assert torch.equal(view.buffers[s][: 6 * shard].view(6, shard), gathered[:, s])
    assert torch.equal(view.local, gathered[:, 5])
