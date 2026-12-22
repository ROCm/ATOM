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
  `dspark_markov_sample_tp` takes. V4.1's block samples by the same answer.
- A verified step's noise stream ids are its requests' ids, so no two
  requests of a step share the verify's uniforms, fan-out siblings or not.

The proposer wiring around these (arming, its refusals, the draft graphs) is
`tests/gpu/test_spec_lossless_staging.py`.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

MAX_BS = 4
MTP_K = 3
VOCAB_SIZE = 64
TP_SIZE = 8
LOSSLESS = (
    "draft_seed",
    "draft_q_row_base",
    "draft_verify_q_row_base",
    "draft_verify_noise_stream_ids",
)


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            lossless=load("atom.spec_decode.dspark_lossless"),
            draft=load("atom.models.dspark_draft"),
            v41=load("atom.models.deepseek_v41.dspark"),
            k3=load("atom.models.kimi_k3_dspark"),
            k3_gqa=load("atom.models.kimi_k3_dspark_gqa"),
            scheduler=load("atom.model_engine.scheduler"),
            sequence=load("atom.model_engine.sequence"),
            sampling_params=load("atom.sampling_params"),
            h2d=load("atom.utils.h2d"),
            utils=load("atom.utils"),
        )


class FakeDraftModel:
    """A bound draft as `DSparkLossless` reads it, sampling ``shard``."""

    lossless_block_verify = True
    vocab_size = VOCAB_SIZE

    def __init__(self, shard=None):
        self.shard = shard
        self.draft_sampling = None

    def lossless_sample_shard(self):
        return self.shard


def drafter(model):
    """A drafter as `DSparkLossless` reads it, at an engine TP above one: the
    engine's TP does not decide the work, the draft's head does."""
    return SimpleNamespace(
        config=SimpleNamespace(max_num_seqs=MAX_BS, tensor_parallel_size=TP_SIZE),
        draft_tokens_per_seq=MTP_K,
        device=torch.device("cpu"),
        model=model,
        metadata_buffers={},
        runner=SimpleNamespace(rank=1),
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


@pytest.mark.parametrize("sharded", [False, True], ids=["gathered", "sharded"])
def test_v41_samples_its_shard_where_its_greedy_block_keeps_one(
    m, monkeypatch, sharded
):
    group = SimpleNamespace(rank_in_group=3, world_size=4)
    monkeypatch.setattr(m.v41, "get_tp_group", lambda: group)
    model = SimpleNamespace(
        head=SimpleNamespace(vocab_start_idx=48),
        _sharded_markov_sample=lambda: sharded,
    )
    shard = m.v41.DeepseekV41DSpark.lossless_sample_shard(model)
    assert shard == (m.draft.VocabShard(48, 3, 4) if sharded else None)


@pytest.mark.parametrize("tp_size", [1, 4], ids=["gathered", "sharded"])
def test_v41_lossless_block_samples_by_the_same_answer(m, monkeypatch, tp_size):
    """The block hands the sampled op the logits and the shard that
    `lossless_sample_shard` answers, the answer its work was allocated for:
    a shard's ``(batch_size, num_draft, vocab_size / tp_size)`` slice, else
    the gathered ``(batch_size, num_draft, vocab_size)``."""
    batch_size, num_draft, hidden_size = 2, 3, 8
    shard = (
        None if tp_size == 1 else m.draft.VocabShard(VOCAB_SIZE // tp_size, 1, tp_size)
    )
    seen = {}

    def sample_block(base_logits, anchor_ids, sampling, shard_arg):
        seen.update(shape=tuple(base_logits.shape), sampling=sampling, shard=shard_arg)
        return torch.zeros(batch_size, num_draft, dtype=torch.int64)

    markov = SimpleNamespace(
        sample_block=sample_block,
        markov_w1=lambda ids: torch.zeros(*ids.shape, 4),
    )
    head = SimpleNamespace(
        weight=torch.zeros(VOCAB_SIZE // tp_size, hidden_size),
        get_logits=lambda x: torch.zeros(x.shape[0], VOCAB_SIZE),
    )
    monkeypatch.setattr(m.v41, "tgemm", SimpleNamespace(mm=lambda x, w: x @ w.T))
    sampling = object()
    model = SimpleNamespace(
        head=head,
        mtp=[
            SimpleNamespace(
                markov_head=markov, confidence_head=lambda hidden, embeds: None
            )
        ],
        draft_sampling=sampling,
        lossless_sample_shard=lambda: shard,
    )
    m.v41.DeepseekV41DSpark._head_and_sample_q(
        model,
        torch.zeros(batch_size * num_draft, hidden_size),
        torch.zeros(batch_size, num_draft, hidden_size),
        torch.zeros(batch_size, dtype=torch.int64),
    )
    assert seen["shard"] is shard and seen["sampling"] is sampling
    assert seen["shape"] == (batch_size, num_draft, VOCAB_SIZE // tp_size)


@pytest.mark.parametrize("shard", [None, (2, TP_SIZE)], ids=["whole", "shard"])
def test_the_work_is_allocated_for_the_op_the_draft_samples_with(m, monkeypatch, shard):
    """Nothing is allocated before the draft is loaded, when its head and so
    its op are unknown; bound, the work is the op's: one rank's for the whole
    vocab whatever the engine's TP, the TP group's for a shard. The bound state says whether the
    ranks' ids agree (`DSparkLossless.ids_agree`): only a draft sampled
    through the sharded op, never one over gathered logits."""
    real = m.lossless.dspark_markov_sample_work
    calls = []
    work = SimpleNamespace(nbytes=0)

    def allocate(*args, **kwargs):
        bound = inspect.signature(real).bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return (work,)

    cpu_group = object()
    monkeypatch.setattr(m.lossless, "dspark_markov_sample_work", allocate)
    monkeypatch.setattr(
        m.lossless, "get_tp_group", lambda: SimpleNamespace(cpu_group=cpu_group)
    )
    vocab_shard = (
        None
        if shard is None
        else m.draft.VocabShard(shard[0] * VOCAB_SIZE // shard[1], *shard)
    )
    model = FakeDraftModel(vocab_shard)
    armed = drafter(model)
    lossless = m.lossless.DSparkLossless(armed)
    assert not calls and model.draft_sampling is None
    assert lossless.ids_agree is False
    lossless.bind_target(target_vars(m), armed)
    assert lossless.ids_agree is (shard is not None)
    (args,) = calls
    assert args["owner"] is lossless
    assert (args["max_num_tokens"], args["vocab_size"]) == (MAX_BS, VOCAB_SIZE)
    if shard is None:
        assert (args["group"], args["tp_rank"], args["tp_size"]) == (None, 0, 1)
    else:
        assert args["group"] is cpu_group
        assert (args["tp_rank"], args["tp_size"]) == shard
    assert model.draft_sampling.work == (work,)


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
    )
    return {name: group.counts[group.indices[name]] for name in LOSSLESS}


def test_a_verified_step_publishes_each_requests_id_as_its_noise_stream_id(m):
    """Every request of a step verifies on a noise stream of its own, keyed
    by its request id (`RatioVerifyInputs.noise_stream_ids`): an ``n == 1``
    request apart from the others, and fan-out siblings apart from each
    other."""
    armed = drafter(FakeDraftModel())
    armed.lossless = lossless = m.lossless.DSparkLossless(armed)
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
    verify_sampling = m.lossless.VerifySampling(
        torch.ones(4), None, None, False, False, False
    )
    ratio = lossless.verify_inputs(4, verify_sampling)
    assert ratio.noise_stream_ids.data_ptr() == noise_stream_ids.gpu.data_ptr()
    assert ratio.noise_stream_ids.shape == (4,)
    # A step that verifies nothing publishes no noise stream ids.
    counts = stage(m, armed, batch, verifies=False)
    assert counts["draft_verify_noise_stream_ids"] is None
