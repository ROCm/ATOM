# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DSparkLossless` on the host, CPU, the real module code under the AITER
stand-ins (`aiter_stub.atom_without_aiter`).

- The sampled op's work is allocated, when the loaded draft binds, for the op
  the draft samples its block with (`DSparkDraftModel.lossless_sample_shard`):
  a whole-vocab draft's (Kimi-K3's, at any TP) this rank's own, which is what
  `dspark_markov_sample` takes; a sharded head's (DeepSeek-V4.1's where its
  greedy block keeps the head sharded) its TP group's, which is what
  `dspark_markov_sample_tp` takes. V4.1's and MiniMax-M3.1's blocks sample
  by the same answer.
- The work's ``survivors`` form hand-offs hold the max batch's rows only
  where a batch of up to its tokens takes that form (`survivors_max_num_tokens`:
  wide enough at the draft's Markov rank, `is_survivors_batch`, and one the
  form's launches take, `survivors_batch_unsupported`).
- The work's tile statistics are a view of the tokens' rows, their
  allocation holding past the last the tail `block_stats` may read
  (`stats_tail_words`).
- A verified step's noise stream ids are its requests' ids, so no two
  requests of a step share the verify's uniforms, fan-out siblings or not.

The proposer wiring around these (arming, its refusals, the draft graphs) is
`tests/gpu/test_spec_lossless_staging.py`.
"""

import inspect
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

MAX_BS = 4
MTP_K = 3
VOCAB_SIZE = 64
MARKOV_RANK = 16
TP_SIZE = 8
LOSSLESS = (
    "draft_seed",
    "draft_q_row_base",
    "draft_verify_q_row_base",
    "draft_verify_noise_stream_ids",
)


# `DSparkDraftModel`'s default lossless hooks, which `FakeDraftModel` runs as
# the real draft models do: set by the module's `m`.
DEFAULT_HOOKS = SimpleNamespace()


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        DEFAULT_HOOKS.draft = load("atom.models.dspark_draft").DSparkDraftModel
        yield SimpleNamespace(
            consensus=load("atom.mono.runtime.consensus"),
            targets=load("atom.model_ops.spec_sampling.targets"),
            build_gate=load("atom.mono.runtime.build_gate"),
            lossless=load("atom.spec_decode.dspark_lossless"),
            staging=load("atom.spec_decode.draft_q_staging"),
            sample_launch=load(
                "atom.model_ops.spec_sampling.draft.markov_sample_launch"
            ),
            unit_plan=load("atom.model_ops.spec_sampling.draft.unit_plan"),
            target=load("atom.mono.device.target"),
            draft=load("atom.models.dspark_draft"),
            v41=load("atom.models.deepseek_v41.dspark"),
            m3=load("atom.models.minimax_m3.dspark"),
            k3=load("atom.models.kimi_k3_dspark"),
            k3_gqa=load("atom.models.kimi_k3_dspark_gqa"),
            scheduler=load("atom.model_engine.scheduler"),
            sequence=load("atom.model_engine.sequence"),
            sampling_params=load("atom.sampling_params"),
            h2d=load("atom.utils.h2d"),
            utils=load("atom.utils"),
            rejection=load("atom.model_ops.rejection_sampler"),
            race=load("atom.model_ops.spec_sampling.draft.race_sample"),
            race_verify=load("atom.model_ops.spec_sampling.verify.race_verify"),
        )


class FakeDraftModel:
    """A bound draft as `DSparkLossless` reads it, sampling ``shard``."""

    lossless_block_verify = True
    lossless_unpins_greedy_admission = False
    draft_block_has_anchor = False
    vocab_size = VOCAB_SIZE

    def lossless_num_q_candidates(self):
        return DEFAULT_HOOKS.draft.lossless_num_q_candidates(self)

    def lossless_draft_unsupported(self, device):
        return DEFAULT_HOOKS.draft.lossless_draft_unsupported(self, device)

    def allocate_lossless_work(self, *args):
        return DEFAULT_HOOKS.draft.allocate_lossless_work(self, *args)

    def __init__(self, shard=None):
        self.shard = shard
        self.draft_sampling = None
        self.markov_head = SimpleNamespace(
            markov_w1=SimpleNamespace(weight=torch.empty(VOCAB_SIZE, MARKOV_RANK)),
            markov_w2=SimpleNamespace(weight=torch.empty(VOCAB_SIZE, MARKOV_RANK)),
        )

    def lossless_sample_shard(self):
        return self.shard


def drafter(model):
    """A drafter as `DSparkLossless` reads it, at an engine TP above one: the
    engine's TP does not decide the work, the draft's head does."""
    return SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=MAX_BS,
            tensor_parallel_size=TP_SIZE,
            torch_dtype=torch.bfloat16,
        ),
        speculative_config=SimpleNamespace(synthetic_acceptance_rates=None),
        mtp_k=MTP_K,
        draft_tokens_per_seq=MTP_K,
        uses_confidence_schedule=False,
        device=torch.device("cpu"),
        model=model,
        metadata_buffers={},
        runner=SimpleNamespace(rank=1),
    )


def patch_markov_work(monkeypatch, m, allocate, cpu_group=None):
    """The op and TP group `DSparkDraftModel.allocate_lossless_work` looks up
    when it runs."""
    monkeypatch.setattr(m.sample_launch, "dspark_markov_sample_work", allocate)
    monkeypatch.setattr(
        sys.modules["aiter.dist.parallel_state"],
        "get_tp_group",
        lambda: SimpleNamespace(cpu_group=cpu_group),
    )


def target_vars(m):
    """CPU stand-ins for the runner's `forward_vars` the draft reads."""
    return {
        name: m.utils.CpuGpuBuffer(MAX_BS, dtype=dtype, device="cpu", pin_memory=False)
        for name, dtype in (
            ("temperatures", torch.float32),
            ("top_ks", torch.int32),
            ("top_ps", torch.float32),
        )
    }


# ---- the work follows the op the draft samples with --------------------------


@pytest.mark.parametrize(
    "module, flavor",
    [
        ("k3", "KimiK3DSpark"),
        ("k3_gqa", "KimiK3DSparkGQA"),
        ("k3_gqa", "KimiK3DSparkGQASWA"),
    ],
)
def test_kimi_k3_drafts_sample_the_whole_vocab(m, module, flavor):
    """Kimi-K3's block scores the gathered head (the base `head_and_sample`),
    so its lossless block samples the whole vocab at any TP."""
    cls = getattr(getattr(m, module), flavor)
    assert cls.supports_lossless_draft
    base = m.draft.DSparkDraftModel.lossless_sample_shard
    assert cls.lossless_sample_shard is base
    assert base(FakeDraftModel()) is None


def lm_head(weight, tp_size):
    """A `ParallelLMHead` as the draft reads it: rank 1's slice (rank 0's at
    TP1) of the ``(vocab_size, hidden_size)`` ``weight``; called, the gathered
    logits (DeepSeek-V4.1's ``get_logits``)."""
    shard_size = VOCAB_SIZE // tp_size
    tp_rank = 1 if tp_size > 1 else 0
    start = tp_rank * shard_size

    class Head:
        def __call__(self, hidden):
            return hidden @ weight.T

        get_logits = __call__

    head = Head()
    head.weight = weight[start : start + shard_size]
    head.vocab_start_idx = start
    head.tp_rank = tp_rank
    head.tp_size = tp_size
    return head


def sampled_block_model(
    m, monkeypatch, module, cls, tp_size, *, sharded, confidence=True
):
    """``cls`` with a sampled block bound, on random head and Markov weights
    but for the sampled op itself, whose drafts are fixed. ``sharded``: whether
    its greedy block keeps the head sharded. Returns the model,
    its hidden states, and what the op and the confidence head were handed."""
    batch_size, num_draft, hidden_size = 2, 3, 8
    monkeypatch.setattr(module, "tgemm", SimpleNamespace(mm=lambda x, w: x @ w.T))
    seen = {}

    def sample_block(base_logits, anchor_ids, sampling, shard):
        seen.update(
            logits=base_logits, anchors=anchor_ids, sampling=sampling, shard=shard
        )
        return torch.tensor([[1, 2, 3], [4, 5, 6]])

    def confidence_head(hidden, embeds):
        seen.update(hidden=hidden, embeds=embeds)
        return "confidence"

    markov = m.draft.DSparkMarkovHead(VOCAB_SIZE, 4)
    monkeypatch.setattr(markov, "sample_block", sample_block)
    head = lm_head(torch.randn(VOCAB_SIZE, hidden_size), tp_size)
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model.__dict__.update(
        lm_head=head,
        head=head,
        markov_head=markov,
        confidence_head=confidence_head,
        mtp=[SimpleNamespace(markov_head=markov, confidence_head=confidence_head)],
        emit_confidence=confidence,
        draft_sampling="bound",
        _sharded_markov_sample=lambda: sharded,
    )
    return model, torch.randn(batch_size * num_draft, hidden_size), seen


def check_sampled_block(m, model, hidden, seen, tp_size, sharded):
    """The op got the logits of ``hidden`` over the shard it was named, and
    the confidence head, where it ran, W1 of each position's predecessor."""
    head = model.lm_head
    batch_size, num_draft = 2, 3
    assert seen["sampling"] == "bound" and seen["anchors"].tolist() == [7, 8]
    if sharded:
        assert seen["shard"] == m.draft.VocabShard(VOCAB_SIZE // tp_size, 1, tp_size)
        logits = hidden @ head.weight.T
    else:
        assert seen["shard"] is None
        logits = head(hidden)
    assert torch.equal(seen["logits"], logits.view(batch_size, num_draft, -1))
    if "embeds" in seen:
        prev_ids = torch.tensor([[7, 1, 2], [8, 4, 5]])
        assert torch.equal(seen["embeds"], model.markov_head.markov_w1.weight[prev_ids])


@pytest.mark.parametrize(
    "tp_size, sharded",
    [(1, False), (4, True), (4, False)],
    ids=["gathered", "sharded", "gathered-tp4"],
)
def test_v41_lossless_block_samples_its_heads_logits(m, monkeypatch, tp_size, sharded):
    """DeepSeek-V4.1's sampled block gets the logits and the shard its greedy
    block scores with; its confidence head reads the mHC hidden, not the
    normed one the LM head reads."""
    cls = m.v41.DeepseekV41DSpark
    assert cls.supports_lossless_draft and cls.lossless_block_verify
    model, normed, seen = sampled_block_model(
        m, monkeypatch, m.v41, cls, tp_size, sharded=sharded
    )
    hc_hidden = torch.randn(2, 3, 8)
    ids, conf = model._head_and_sample_q(normed, hc_hidden, torch.tensor([7, 8]))
    assert ids.tolist() == [[1, 2, 3], [4, 5, 6]] and conf == "confidence"
    check_sampled_block(m, model, normed, seen, tp_size, sharded)
    assert torch.equal(seen["hidden"], hc_hidden)


@pytest.mark.parametrize(
    "tp_size, confidence, sharded",
    [(1, False, False), (4, False, True), (1, True, False), (4, True, False)],
    ids=["gathered", "sharded", "confidence", "confidence-tp4"],
)
def test_m3_lossless_block_samples_its_heads_logits(
    m, monkeypatch, tp_size, confidence, sharded
):
    """MiniMax-M3.1's sampled block gets the logits and the shard its greedy
    block scores with, and its confidence head the hidden the LM head reads,
    a row a position. With the confidence head on, its greedy block gathers the
    logits under TP, and so does its sampled block."""
    cls = m.m3.MiniMaxM3DSpark
    assert cls.supports_lossless_draft and cls.lossless_block_verify
    model, hidden, seen = sampled_block_model(
        m,
        monkeypatch,
        m.m3,
        cls,
        tp_size,
        confidence=confidence,
        sharded=sharded,
    )
    ids, conf = model.head_and_sample(hidden, torch.tensor([7, 8]), 3)
    assert ids.tolist() == [[1, 2, 3], [4, 5, 6]]
    check_sampled_block(m, model, hidden, seen, tp_size, sharded)
    assert conf == ("confidence" if confidence else None)
    assert ("hidden" in seen) == confidence
    if confidence:
        assert torch.equal(seen["hidden"], hidden.view(2, 3, 8))


@pytest.mark.parametrize("bound, greedy", [(False, False), (True, True)])
def test_m3_keeps_its_greedy_block_unless_it_samples(m, bound, greedy):
    """Unarmed, and in the armed drafter's greedy pass, the greedy sharded
    block drafts as before."""
    model = SimpleNamespace(
        draft_sampling="bound" if bound else None,
        _sharded_markov_sample=lambda: True,
        _head_and_sample_sharded=lambda *a: "greedy",
    )
    head_and_sample = m.m3.MiniMaxM3DSpark.head_and_sample
    assert head_and_sample(model, None, None, 7, greedy=greedy) == "greedy"


@pytest.mark.parametrize(
    "model_default, override, expected",
    [
        (False, None, False),
        (True, None, True),
        (False, "1", True),
        (True, "0", False),
        (False, "0", False),
        (True, "1", True),
    ],
)
def test_bind_target_respects_block_verify_override(
    m, monkeypatch, model_default, override, expected
):
    model = FakeDraftModel()
    model.lossless_block_verify = model_default
    armed = drafter(model)
    lossless = m.lossless.DSparkLossless(armed)
    patch_markov_work(monkeypatch, m, lambda *args: ())

    if override is None:
        monkeypatch.delenv("ATOM_SPEC_BLOCK_VERIFY", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_BLOCK_VERIFY", override)
    lossless.bind_target(target_vars(m), armed)
    assert lossless.ratio_spec.block is expected


@pytest.mark.parametrize("shard", [None, (2, TP_SIZE)], ids=["whole", "shard"])
def test_the_work_is_allocated_for_the_op_the_draft_samples_with(m, monkeypatch, shard):
    """Nothing is allocated before the draft is loaded, when its head and so
    its op are unknown; bound, the work is the op's: one rank's for the whole
    vocab whatever the engine's TP, the TP group's for a shard. The bound state says whether the
    ranks' ids agree (`RatioVerifySpec.ids_agree`): only a draft sampled
    through the sharded op, never one over gathered logits."""
    # The top-n op's work; the race's arming is the next test's.
    monkeypatch.delenv("ATOM_SPEC_BLOCK_VERIFY", raising=False)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", "0")
    real = m.sample_launch.dspark_markov_sample_work
    calls = []
    work = SimpleNamespace(nbytes=0)

    def allocate(*args, **kwargs):
        bound = inspect.signature(real).bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return (work,)

    cpu_group = object()
    # Disabled ranks still vote before any peer allocation.
    monkeypatch.setattr(m.consensus, "group_agree", lambda ok, group: ok)
    patch_markov_work(monkeypatch, m, allocate, cpu_group)
    vocab_shard = (
        None
        if shard is None
        else m.draft.VocabShard(shard[0] * VOCAB_SIZE // shard[1], *shard)
    )
    model = FakeDraftModel(vocab_shard)
    armed = drafter(model)
    lossless = m.lossless.DSparkLossless(armed)
    assert not calls and model.draft_sampling is None
    assert lossless.ratio_spec is None
    lossless.bind_target(target_vars(m), armed)
    assert lossless.ratio_spec == m.lossless.RatioVerifySpec(True, shard is not None)
    (args,) = calls
    assert args["owner"] is lossless
    assert (args["max_num_tokens"], args["vocab_size"]) == (MAX_BS, VOCAB_SIZE)
    assert args["markov_w1"] is model.markov_head.markov_w1.weight
    assert args["markov_w2"] is model.markov_head.markov_w2.weight
    assert args["logits_dtype"] is armed.config.torch_dtype
    if shard is None:
        assert (args["group"], args["tp_rank"], args["tp_size"]) == (None, 0, 1)
    else:
        assert args["group"] is cpu_group
        assert (args["tp_rank"], args["tp_size"]) == shard
    assert model.draft_sampling.work == (work,)


@pytest.mark.parametrize(
    "taken_from_min_tokens, is_allocated",
    [(None, False), (0, True), (1, True)],
    ids=["no_batch", "the_fewest_alone", "past_the_fewest_alone"],
)
def test_the_survivors_hand_offs_hold_rows_where_any_batch_up_to_the_max_takes_it(
    m, monkeypatch, taken_from_min_tokens, is_allocated
):
    """Whether a batch's CTAs share rows follows its grid, not monotone in
    its tokens: the hand-offs hold the max batch's rows where the form's
    launches take any one batch up to it (`survivors_batch_unsupported`
    None at its tokens alone, the max's not among them), and none where
    they take none (a target whose CTAs never share rows)."""
    sample_launch = m.sample_launch
    min_tokens = sample_launch.plan.SURVIVORS_MIN_TOKENS[256]
    max_num_tokens = min_tokens + 2
    taken_num_tokens = (
        () if taken_from_min_tokens is None else (min_tokens + taken_from_min_tokens,)
    )
    work = _work_of_64_id_tiles(
        sample_launch, monkeypatch, max_num_tokens, 256, taken_num_tokens
    )
    _assert_survivor_rows(work, max_num_tokens if is_allocated else 0)


def _assert_survivor_rows(work, num_rows):
    """``work``'s ``survivors`` form hand-offs hold ``num_rows`` tokens'
    rows."""
    assert work.heads_and_floors.shape[0] == num_rows
    assert work.candidate_tiles.shape[1] == num_rows
    assert work.survivor_records.shape[0] == num_rows


@pytest.mark.parametrize(
    "wave_size, tail_words", [(64, 256), (32, 896)], ids=["wave64", "wave32"]
)
def test_the_statistics_tail_is_a_head_block_less_a_wave(
    m, monkeypatch, wave_size, tail_words
):
    """`stats_tail_words`, the words `block_stats` may read past the last
    token's statistics: a head block's tiles less a wave's lanes,
    `STAT_WORDS` words each, a plain int on a target of either wave
    (`target.wave_size`), whatever the stand-ins' target."""
    monkeypatch.setattr(m.target, "wave_size", lambda: wave_size)
    assert type(m.sample_launch.stats_tail_words()) is int
    assert m.sample_launch.stats_tail_words() == tail_words


def test_the_statistics_allocation_holds_the_tail_past_the_tokens(m, monkeypatch):
    """The work's ``stats`` is a view of the tokens' rows alone, its
    allocation `stats_tail_words` words past them, on a wave64 target."""
    monkeypatch.setattr(m.target, "wave_size", lambda: 64)
    sample_launch = m.sample_launch
    work = _work_of_64_id_tiles(sample_launch, monkeypatch, MAX_BS, MARKOV_RANK)
    stats = work.stats
    assert stats.shape == (MAX_BS, -(-VOCAB_SIZE // 64), sample_launch.STAT_WORDS)
    assert stats.is_contiguous()
    allocation_words = stats.untyped_storage().nbytes() // stats.element_size()
    assert allocation_words == stats.numel() + sample_launch.stats_tail_words()


def _work_of_64_id_tiles(
    sample_launch, monkeypatch, max_num_tokens, markov_rank, taken_num_tokens=None
):
    """`dspark_markov_sample_work` over `VOCAB_SIZE` ids on one GPU, the
    tiles of a 64-id wave, whatever the stand-ins' target, the ``survivors``
    form's launches taking a batch of any of ``taken_num_tokens`` tokens
    (any batch where None; `survivors_batch_unsupported`)."""
    monkeypatch.setattr(
        sample_launch, "tile_count", lambda vocab_size: -(-vocab_size // 64)
    )
    monkeypatch.setattr(
        sample_launch,
        "plane_ids",
        lambda vocab_size: sample_launch.tile_count(vocab_size) * 64,
    )

    def batch_unsupported(num_tokens, *_):
        if taken_num_tokens is None or num_tokens in taken_num_tokens:
            return None
        return f"no batch of {num_tokens} tokens"

    monkeypatch.setattr(
        sample_launch.plan, "survivors_batch_unsupported", batch_unsupported
    )
    monkeypatch.setattr(sample_launch, "compute_units", lambda device_index: 256)
    warmed = []
    monkeypatch.setattr(
        sample_launch, "warmup_survivors", lambda *args: warmed.append(args)
    )
    work = sample_launch.dspark_markov_sample_work(
        object(),
        max_num_tokens,
        VOCAB_SIZE,
        torch.empty(VOCAB_SIZE, markov_rank),
        torch.empty(VOCAB_SIZE, markov_rank),
        torch.bfloat16,
        torch.device("cpu"),
    )

    assert [args[0] for args in warmed] == (
        [max_num_tokens] if work.heads_and_floors.shape[0] else []
    )
    return work


# ---- a verified step's noise stream ids are its requests' ids -----------------


def scheduled_batch(m):
    """A real `ScheduledBatch` of four decodes: one request alone and the
    three fan-out siblings of another prompt (`LLMEngine`'s ``n > 1``), with
    ids past 32 bits, which a noise stream id holds whole."""
    Sequence = m.sequence.Sequence
    params = m.sampling_params.SamplingParams(temperature=1.0)
    alone = Sequence([1, 2, 3], 4, params, id=7)
    siblings = [
        Sequence(
            [4, 5],
            4,
            params,
            id=(1 << 40) + i,
            needs_independent_noise=True,
            sibling_index=i,
        )
        for i in range(3)
    ]
    seqs = {seq.id: seq for seq in (alone, *siblings)}
    for seq in seqs.values():
        seq.type = m.sequence.SequenceType.DECODE
    return m.scheduler.ScheduledBatch(
        seqs,
        [1] * len(seqs),
        len(seqs),
        total_tokens_num_decode=len(seqs),
        total_seqs_num=len(seqs),
        total_seqs_num_decode=len(seqs),
    )


def stage(m, armed, batch, *, verifies):
    """One forward's staging into the runner's `sampling` publication, over
    the buffers ``armed``'s lossless state registered."""
    group = m.h2d.PublicationGroup(
        None,
        "sampling",
        [
            SimpleNamespace(name=name, buffer=buffer)
            for name, buffer in armed.metadata_buffers.items()
        ],
    )
    armed.lossless.stage(
        batch,
        len(batch.req_ids),
        group,
        drafts_verifiable=True,
        verifies=verifies,
        running_bs=len(batch.req_ids),
    )
    return {name: group.counts[group.indices[name]] for name in LOSSLESS}


def test_a_verified_step_publishes_each_requests_id_as_its_noise_stream_id(
    m, monkeypatch
):
    """Every request of a step verifies on a noise stream of its own, keyed
    by its request id (`RatioVerifyInputs.noise_stream_ids`): an ``n == 1``
    request apart from the others, and fan-out siblings apart from each
    other."""
    armed = drafter(FakeDraftModel())
    armed.lossless = lossless = m.lossless.DSparkLossless(armed)
    patch_markov_work(monkeypatch, m, lambda *args: ())
    lossless.bind_target(target_vars(m), armed)
    batch = scheduled_batch(m)
    counts = stage(m, armed, batch, verifies=True)
    noise_stream_ids = armed.metadata_buffers["draft_verify_noise_stream_ids"]
    assert counts["draft_verify_noise_stream_ids"] == len(batch.req_ids)
    assert noise_stream_ids.np.dtype == np.int64
    assert noise_stream_ids.gpu.dtype == torch.int64
    assert (
        noise_stream_ids.np[:4].tolist()
        == batch.req_ids
        == [7, *((1 << 40) + i for i in range(3))]
    )
    verify_sampling = m.lossless.StepSampling(
        torch.ones(4), None, None, False, False, False
    )
    ratio = lossless.verify_inputs(4, verify_sampling).ratio
    assert ratio.noise_stream_ids.data_ptr() == noise_stream_ids.gpu.data_ptr()
    assert ratio.noise_stream_ids.shape == (4,)
    # A step that verifies nothing publishes no noise stream ids.
    counts = stage(m, armed, batch, verifies=False)
    assert counts["draft_verify_noise_stream_ids"] is None


# ---- the race draft arms only where its layout holds -------------------------


def test_race_arms_only_on_a_sharded_head_without_confidence_scheduling(m):
    """The race verify reads gathered logits of a TP-sharded head and every
    request's whole draft: a gathered / pure-DP head and the confidence
    scheduler (q buckets, ragged verifies) keep the top-n draft."""

    reason = m.lossless.race_unsupported_reason
    vocab = 8 * m.targets.RACE_REF_SHARD  # DeepSeek-V4.1's, at TP8
    for arch in ("gfx950", "gfx1250"):
        assert reason(8, False, arch, 5, vocab) is None
        assert reason(8, False, arch, 63, vocab) is None
    assert "sharded" in reason(None, False, "gfx950", 5, vocab)
    assert "confidence" in reason(8, True, "gfx950", 5, vocab)
    # GPUs outside RACE_ARCHS keep the top-n draft
    assert "gfx942" in reason(8, False, "gfx942", 5, vocab)
    assert reason(8, False, None, 5, vocab) is not None
    # at most the verify's slots a request (drafts + bonus); wider blocks
    # keep the top-n draft rather than fail at arm
    assert "64 drafts" in reason(8, False, "gfx950", 64, vocab)
    # only on a shard no wider than the one it pays on: TP4 and TP2 keep the
    # top-n draft
    for tp in (2, 4):
        assert "vocab shard" in reason(tp, False, "gfx950", 5, vocab)


@pytest.mark.parametrize(
    "case", ["armed", "gathered", "confidence", "off", "other-gpu"]
)
def test_bind_target_arms_the_race_only_where_its_layout_holds(m, monkeypatch, case):
    """`bind_target` arms the race (`_arm_race`, its work then the draft's
    `DraftSampling.race`) only with ``ATOM_SPEC_LOSSLESS_RACE`` set, on a
    TP-sharded head with no confidence schedule; elsewhere the draft keeps
    the top-n draft (``race`` None) and the drafter serves on."""
    patch_markov_work(
        monkeypatch, m, lambda *args, **kwargs: (SimpleNamespace(nbytes=0),)
    )
    monkeypatch.setattr(
        m.lossless, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(
        m.lossless,
        "race_disabled_reason",
        lambda arch: "disabled" if case == "off" else None,
    )
    monkeypatch.setattr(
        m.lossless,
        "get_gfx_runtime",
        lambda: "gfx942" if case == "other-gpu" else "gfx950",
    )
    calls = []
    race = SimpleNamespace(store=[], race_rows=3, custom_all_gather=False)
    monkeypatch.setattr(m.lossless, "race_custom_gather", lambda *args: False)
    monkeypatch.setattr(m.lossless, "race_work", lambda *args, **kwargs: race)
    monkeypatch.setattr(
        m.lossless, "race_verify_warmup", lambda *args: calls.append("warm")
    )
    monkeypatch.setattr(
        m.lossless.RaceVerifyWork, "open_peers", lambda *args: calls.append("open")
    )
    vocab_shard = (
        None
        if case == "gathered"
        else m.draft.VocabShard(2 * VOCAB_SIZE // TP_SIZE, 2, TP_SIZE)
    )
    model = FakeDraftModel(vocab_shard)
    armed = drafter(model)
    armed.uses_confidence_schedule = case == "confidence"
    lossless = m.lossless.DSparkLossless(armed)
    lossless.bind_target(target_vars(m), armed)
    assert lossless.ratio_spec.race_armed is (case == "armed")
    if case == "armed":
        assert calls == ["warm", "open"]
        assert lossless.race_work is race and model.draft_sampling.race is race
    else:
        assert not calls
        assert lossless.race_work is None and model.draft_sampling.race is None


def _cpu_geometry(monkeypatch, race):
    """`race_work` sizes its tiles by the Triton launch geometry; under the
    CPU stand-ins (no ``triton.next_power_of_2``) one tile a row stands in."""
    monkeypatch.setattr(
        race,
        "markov_launch_geometry",
        lambda rows, vocab: SimpleNamespace(v_tiles=1, row_tiles=rows),
    )


def _race_work(race, race_rows, **kwargs):
    """`race_work` on the CPU for blocks of ``race_rows`` rows."""
    return race.race_work(
        MTP_K,
        race_rows,
        2 * race_rows * MTP_K,
        VOCAB_SIZE,
        torch.full((MAX_BS,), -1, dtype=torch.int32),
        torch.device("cpu"),
        **kwargs,
    )


def test_race_work_is_sized_by_the_race_not_the_batch(m, monkeypatch):
    """`race_work` sizes its buffers by the rows a block races and its store
    by the race's slot rows, whatever `max_num_seqs`."""
    race = m.race
    _cpu_geometry(monkeypatch, race)
    work = _race_work(race, 3)
    assert work.race_rows == 3
    assert work.records.shape == (MTP_K, 3, race.REC)
    assert work.tile_stats.shape == (3, race.TILE_STATS)
    assert work.store.logits.shape == (2 * 3 * MTP_K, VOCAB_SIZE)
    assert work.store.row_stats.shape == (2 * 3 * MTP_K, 2)


def test_race_bound_is_race_max_rows_unless_set(m, monkeypatch):
    """Unset, the row bound is `RACE_MAX_ROWS` (the race arms on no shard
    wider than the one it was measured on, so nothing scales it);
    ``ATOM_SPEC_LOSSLESS_RACE_MAX_BS`` wins."""
    race = m.race
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE_MAX_BS", raising=False)
    assert race.race_max_rows() == race.RACE_MAX_ROWS == 16
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE_MAX_BS", "24")
    assert race.race_max_rows() == 24


def test_host_and_draft_race_a_block_by_one_predicate(m):
    """The host's staging and the draft head decide "this block races" by
    the same function over the same bound: a block of ``running_bs`` rows
    races exactly where ``running_bs <= race_rows``."""
    predicate = m.staging.race_takes_block
    assert m.draft.race_takes_block is predicate
    assert predicate(16, 16) and not predicate(17, 16)


@pytest.mark.parametrize("env", [None, "1", "0", ""])
def test_race_defaults_to_the_enabled_architectures(m, monkeypatch, env):
    """Only ``DEFAULT_RACE_ARCHS`` enable Race by default. Set
    ``ATOM_SPEC_LOSSLESS_RACE=1`` to opt in elsewhere. Zero or an empty
    value keeps the top-n draft on either architecture."""
    if env is None:
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", env)
    if env is None:
        assert m.race.race_disabled_reason("gfx950") is None
        assert m.race.race_disabled_reason("gfx1250") == (
            "Race defaults to gfx950. "
            "Set ATOM_SPEC_LOSSLESS_RACE=1 to enable it on gfx1250"
        )
    elif env != "1":
        assert (
            m.race.race_disabled_reason("gfx950")
            == "ATOM_SPEC_LOSSLESS_RACE is disabled"
        )
    assert m.race.race_enabled("gfx950") is (env in (None, "1"))
    assert m.race.race_enabled("gfx1250") is (env == "1")


def test_race_gathers_by_the_custom_communicator_whatever_the_env(m, monkeypatch):
    """The records take aiter's custom all-gather wherever the TP group has
    the communicator and it takes them, ``ATOM_USE_CUSTOM_ALL_GATHER=0`` or
    not; RCCL without one (or a disabled one, or no device communicator at
    all, a simulated TP group) rather than assert."""
    race = m.race
    _cpu_geometry(monkeypatch, race)

    class _Ca:
        def __init__(self, disabled, takes):
            self.disabled = disabled
            self.takes = takes
            self.seen = None

        def should_custom_ag(self, inp):
            self.seen = tuple(inp.shape)
            return self.takes

    def group(ca):
        return SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=ca))

    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "0")
    ca = _Ca(False, True)
    assert race.race_custom_gather(group(ca), 16)
    assert ca.seen == (16, race.REC)
    assert not race.race_custom_gather(group(_Ca(False, False)), 16)
    assert not race.race_custom_gather(group(_Ca(True, True)), 16)
    assert not race.race_custom_gather(group(None), 16)
    no_dc = SimpleNamespace(device_communicator=None)
    assert not race.race_custom_gather(no_dc, 16)
    assert not _race_work(race, 4).custom_all_gather
    # The race's own switch sends them through RCCL, communicator or not.
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE_CUSTOM_GATHER", "0")
    ca = _Ca(False, True)
    assert not race.race_custom_gather(group(ca), 16)
    assert ca.seen is None


@pytest.mark.parametrize("custom", [False, True])
def test_arm_race_sizes_the_race_by_its_rows_and_opens_its_verify(
    m, monkeypatch, custom
):
    """`_arm_race` reads the race's row bound once, on this rank's vocab
    shard, and sizes everything by it: the work, its store (the race's own
    slot map, `_RACE_SLOT_OVERSUBSCRIBE` blocks of it) and the gather query
    (`race_custom_gather`), whose all-gather the work takes; it arms the
    host's race staging with that slot map, opens the verify's peers over the
    TP group and warms the verify up on the race's store."""
    lossless_mod = m.lossless
    group = SimpleNamespace(cpu_group=None)
    seen = {}
    monkeypatch.setattr(lossless_mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(lossless_mod, "race_max_rows", lambda: 3)

    def gather(tp_group, rows):
        seen["gather"] = (tp_group, rows)
        return custom

    def work(*args, custom_all_gather=False):
        seen["work"] = (args, custom_all_gather)
        return SimpleNamespace(
            store=[], race_rows=args[1], custom_all_gather=custom_all_gather
        )

    class _VerifyWork:
        def __init__(self, *args):
            seen["verify"] = args
            self.tp_rank, self.tp_size = args[-2:]

        def open_peers(self, *args):
            seen["peers"] = args

    def warmup(*args):
        seen["warmup"] = args

    monkeypatch.setattr(lossless_mod, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(lossless_mod, "race_custom_gather", gather)
    monkeypatch.setattr(lossless_mod, "race_work", work)
    monkeypatch.setattr(lossless_mod, "RaceVerifyWork", _VerifyWork)
    monkeypatch.setattr(lossless_mod, "race_verify_warmup", warmup)
    armed = drafter(FakeDraftModel())
    lossless = lossless_mod.DSparkLossless(armed)
    shard = SimpleNamespace(tp_rank=1, tp_size=2)
    lossless.ratio_spec = lossless_mod.RatioVerifySpec(True, True)
    lossless._arm_race(armed, VOCAB_SIZE, shard)
    slots = lossless_mod._RACE_SLOT_OVERSUBSCRIBE * 3
    assert seen["gather"] == (group, 3)
    assert seen["work"] == (
        (
            MTP_K,
            3,
            slots * MTP_K,
            VOCAB_SIZE // 2,
            lossless.race_row_base.gpu,
            armed.device,
        ),
        custom,
    )
    assert lossless.race_work.custom_all_gather is custom
    assert (lossless.race_verify.work.tp_rank, lossless.race_verify.work.tp_size) == (
        1,
        2,
    )
    assert lossless.staging.races
    race_slots = lossless.staging._race.slots
    assert (race_slots.num_slots, race_slots.rows_per_slot) == (slots, MTP_K)
    assert lossless.staging._race.race_rows == lossless.race_work.race_rows == 3
    assert seen["verify"] == (
        MAX_BS * (MTP_K + 1),
        MTP_K,
        VOCAB_SIZE // 2,
        armed.device,
        1,
        2,
    )
    assert seen["peers"] == (group.cpu_group,)
    assert seen["warmup"] == (lossless.race_verify.work, True, False)


@pytest.mark.parametrize("case", ["top_n", "race", "none_raced"])
def test_only_staged_races_redecide_the_logits_verdict(m, monkeypatch, case):
    rs = m.rejection
    order, calls = [], []
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: order.append("ratio"))
    monkeypatch.setattr(
        m.race_verify,
        "race_verify_fixup",
        lambda *args: (order.append("race"), calls.append(args)),
    )
    batch_size = 2
    metadata = SimpleNamespace(
        cu_num_draft_tokens=torch.zeros(batch_size, dtype=torch.int32),
        num_spec_steps=MTP_K,
        input_ids="input_ids",
        target_logits_indices=torch.arange(batch_size * MTP_K),
        bonus_logits_indices=torch.arange(batch_size),
    )
    store = object()
    race_rows = torch.arange(MAX_BS, dtype=torch.int32)
    lossless = m.lossless.DSparkLossless(drafter(FakeDraftModel()))
    work = SimpleNamespace(max_slots=batch_size * (MTP_K + 1))
    if case != "top_n":
        lossless.race_verify = m.race_verify.RaceVerify(store, race_rows, work)
    lossless.staging = SimpleNamespace(verify_races=case == "race")
    rates = (0.25,) * MTP_K
    lossless.ratio_spec = m.lossless.RatioVerifySpec(True, True, rates)
    lossless.seed.np[0] = 7
    sampling = SimpleNamespace(temperatures="temperatures", top_ks=None, top_ps=None)
    sampler = SimpleNamespace(
        _ratio_scratch=SimpleNamespace(work=SimpleNamespace(renorm="renorm")),
    )
    logits = torch.zeros(1, dtype=torch.bfloat16)
    out, outcome = rs.RejectionSampler._verify_by_ratio(
        sampler, metadata, logits, sampling, lossless
    )
    assert order == (["ratio", "race"] if case == "race" else ["ratio"])
    if case != "race":
        assert not calls
        return
    (args,) = calls
    assert args[0] is out and args[1] is outcome and args[2] is logits
    assert args[3] is metadata.target_logits_indices
    assert args[4] is metadata.bonus_logits_indices
    assert args[5] == "renorm" and args[6] is store
    assert args[7].data_ptr() == race_rows.data_ptr()
    assert args[7].shape == (batch_size,)
    assert args[8] == "temperatures"
    assert args[9].data_ptr() == lossless.verify_noise_stream_ids.gpu.data_ptr()
    assert args[10:13] == (7, True, rates)
    assert args[13] is work
    assert len(args) == 14


def test_a_raced_step_publishes_the_race_rows(m, monkeypatch):
    """With the race armed, a step publishes the race row bases beside the q
    row bases (a verified step its verify race rows too); unarmed, neither."""
    armed = drafter(FakeDraftModel())
    armed.lossless = lossless = m.lossless.DSparkLossless(armed)
    batch = scheduled_batch(m)
    names = ("draft_race_row_base", "draft_verify_race_row_base")

    def race_counts(verifies):
        group = m.h2d.PublicationGroup(
            None,
            "sampling",
            [
                SimpleNamespace(name=name, buffer=buffer)
                for name, buffer in armed.metadata_buffers.items()
            ],
        )
        lossless.stage(
            batch,
            len(batch.req_ids),
            group,
            drafts_verifiable=True,
            verifies=verifies,
            running_bs=len(batch.req_ids),
        )
        return tuple(group.counts[group.indices[name]] for name in names)

    assert race_counts(True) == (None, None)
    lossless.staging.arm_race(
        m.lossless.DraftQSlots(8, MTP_K),
        MAX_BS,
        lossless.race_row_base.np,
        lossless.verify_race_row_base.np,
    )
    n = len(batch.req_ids)
    assert race_counts(False) == (n, None)
    assert race_counts(True) == (n, n)
    assert (lossless.race_row_base.np[:n] >= 0).all()


@pytest.mark.parametrize(
    "case",
    [
        "gate",
        "resident",
        "peer",
        "unqualified",
        "opt-in",
        "mooncake",
        "lmcache_mp",
        "mooncake_store",
        "umbp",
        "masked",
        "env-mask",
    ],
)
def test_race_admission_precedes_peer_mapping(m, monkeypatch, case):
    mod = m.lossless
    model = FakeDraftModel(m.draft.VocabShard(16, 0, TP_SIZE))
    armed = drafter(model)
    connectors = {"mooncake", "lmcache_mp", "mooncake_store", "umbp"}
    if case in connectors:
        armed.config.kv_transfer_config = {"kv_connector": case}
    if case == "env-mask":
        monkeypatch.setenv("HSA_CU_MASK", "0:0-191")
    if case == "masked":
        armed.config.enable_rapidserve = armed.config.disagg_constrained = True
    lossless = mod.DSparkLossless(armed)
    patch_markov_work(monkeypatch, m, lambda *args: ())
    monkeypatch.setattr(mod, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(
        mod,
        "get_gfx_runtime",
        lambda: "gfx1250" if case in ("unqualified", "opt-in") else "gfx950",
    )
    monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE", raising=False)
    if case == "opt-in":
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", "1")
    opened = []
    launch = m.race_verify.race_launch

    def compile_kernel(*args):
        if case == "gate":
            raise m.build_gate.GateRefused("test rejection")

    monkeypatch.setattr(launch, "build", lambda *args: object())
    monkeypatch.setattr(launch, "compile_gated", compile_kernel)
    monkeypatch.setattr(launch, "compiled_ctas_per_cu", lambda kernel: 1)
    monkeypatch.setattr(
        launch, "compute_units", lambda _: 32 if case == "resident" else 256
    )
    monkeypatch.setattr(
        m.consensus, "group_agree", lambda ok, group: ok and case != "peer"
    )
    monkeypatch.setattr(
        mod.RaceVerifyWork, "open_peers", lambda *args: opened.append(True)
    )
    monkeypatch.setattr(mod, "race_custom_gather", lambda *args: False)
    monkeypatch.setattr(
        mod,
        "race_work",
        lambda *args, **kwargs: SimpleNamespace(
            store=[], race_rows=3, custom_all_gather=False
        ),
    )
    lossless.bind_target(target_vars(m), armed)
    expected = case == "opt-in" or case in connectors
    assert bool(opened) == expected
    assert lossless.staging.races == expected
    assert lossless.ratio_spec.race_armed == expected
    assert (model.draft_sampling.race is not None) == expected
    assert (lossless.race_verify is not None) == expected


def test_gate_refusal_disables_only_survivors(m, monkeypatch):
    launch = m.sample_launch
    monkeypatch.setattr(launch, "compute_units", lambda _: 256)
    monkeypatch.setattr(launch, "device_survivors_max_num_tokens", lambda *args: 4)

    def refuse(*args):
        raise launch.MonoUnsupported("build refused")

    monkeypatch.setattr(launch, "warmup_survivors", refuse)
    monkeypatch.setattr(launch, "tile_count", lambda _: 1)
    monkeypatch.setattr(launch, "plane_ids", lambda _: 1024)
    weights = torch.empty(VOCAB_SIZE, MARKOV_RANK)
    work = launch.dspark_markov_sample_work(
        object(), 4, VOCAB_SIZE, weights, weights, torch.bfloat16, "cpu"
    )
    assert work.heads_and_floors.shape[0] == 0
    assert work.planes.shape[1] == 4
