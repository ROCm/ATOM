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
            staging=load("atom.spec_decode.draft_q_staging"),
            draft=load("atom.models.dspark_draft"),
            v41=load("atom.models.deepseek_v41.dspark"),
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
        config=SimpleNamespace(
            max_num_seqs=MAX_BS,
            tensor_parallel_size=TP_SIZE,
            torch_dtype=torch.bfloat16,
        ),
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
    # The top-n op's work; the race's arming is the next test's.
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", "0")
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
        running_bs=len(batch.req_ids),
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


# ---- the race draft arms only where its layout holds -------------------------


def test_race_arms_only_on_a_sharded_head_without_confidence_scheduling(m):
    """The race verify reads gathered logits of a TP-sharded head and every
    request's whole draft: a gathered / pure-DP head and the confidence
    scheduler (q buckets, ragged verifies) keep the top-n draft."""
    reason = m.lossless.DSparkLossless.race_unsupported_reason
    shard = SimpleNamespace(tp_rank=0, tp_size=8, vocab_start_idx=0)
    vocab = 8 * m.race.RACE_REF_SHARD  # DeepSeek-V4.1's, at TP8
    assert reason(shard, False, "gfx950", 5, vocab) is None
    assert "sharded" in reason(None, False, "gfx950", 5, vocab)
    assert "confidence" in reason(shard, True, "gfx950", 5, vocab)
    # only on the GPUs it was validated on
    assert "gfx942" in reason(shard, False, "gfx942", 5, vocab)
    assert reason(shard, False, None, 5, vocab) is not None
    # at most the verify's slots a request (drafts + bonus); wider blocks
    # keep the top-n draft rather than fail at arm
    assert reason(shard, False, "gfx950", 63, vocab) is None
    assert "64 drafts" in reason(shard, False, "gfx950", 64, vocab)
    # only on a shard no wider than the one it pays on: TP4 and TP2 keep the
    # top-n draft
    for tp in (2, 4):
        wide = SimpleNamespace(tp_rank=0, tp_size=tp, vocab_start_idx=0)
        assert "vocab shard" in reason(wide, False, "gfx950", 5, vocab)


@pytest.mark.parametrize(
    "case", ["armed", "gathered", "confidence", "off", "other-gpu"]
)
def test_bind_target_arms_the_race_only_where_its_layout_holds(m, monkeypatch, case):
    """`bind_target` arms the race (`_arm_race`, its work then the draft's
    `DraftSampling.race`) only with ``ATOM_SPEC_LOSSLESS_RACE`` set, on a
    TP-sharded head with no confidence schedule; elsewhere the draft keeps
    the top-n draft (``race`` None) and the drafter serves on."""
    monkeypatch.setattr(
        m.lossless,
        "dspark_markov_sample_work",
        lambda *args, **kwargs: (SimpleNamespace(nbytes=0),),
    )
    monkeypatch.setattr(
        m.lossless, "get_tp_group", lambda: SimpleNamespace(cpu_group=object())
    )
    monkeypatch.setattr(m.lossless, "race_enabled", lambda: case != "off")
    monkeypatch.setattr(
        m.lossless,
        "get_gfx_runtime",
        lambda: "gfx942" if case == "other-gpu" else "gfx950",
    )
    calls = []
    race = object()

    def arm(self, armed_drafter, vocab_size, shard):
        calls.append((armed_drafter, vocab_size, shard))
        self.race_work = race

    monkeypatch.setattr(m.lossless.DSparkLossless, "_arm_race", arm)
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
    if case == "armed":
        assert calls == [(armed, VOCAB_SIZE, vocab_shard)]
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
    assert "race_takes_block" in inspect.getsource(m.staging.DraftQStaging)
    assert "race_takes_block(" in inspect.getsource(
        m.draft.DSparkMarkovHead.sample_block
    )
    assert predicate(16, 16) and not predicate(17, 16)


@pytest.mark.parametrize("env", [None, "1", "0", ""])
def test_the_race_is_on_unless_turned_off(m, monkeypatch, env):
    """``ATOM_SPEC_LOSSLESS_RACE`` defaults on; ``0`` (or an empty value)
    keeps the top-n draft."""
    if env is None:
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_RACE", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_RACE", env)
    assert m.race.race_enabled() is (env in (None, "1"))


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
    m, monkeypatch, caplog, custom
):
    """`_arm_race` reads the race's row bound once, on this rank's vocab
    shard, and sizes everything by it: the work, its store (the race's own
    slot map, `_RACE_SLOT_OVERSUBSCRIBE` blocks of it), the gather query
    (`race_custom_gather`), whose all-gather the work takes, and the peer
    logit buffer (the race's largest verify, whatever a larger token cap
    says); it arms the host's race staging with that slot map, opens the
    verify's peers over the TP group and warms the verify up on the race's
    store and the peer buffer's layout. A cap past the race's largest verify
    is reported by rank 0 alone."""
    lossless_mod = m.lossless
    group = SimpleNamespace(cpu_group=object())
    seen = {}
    monkeypatch.setattr(lossless_mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(lossless_mod, "race_max_rows", lambda: 3)
    monkeypatch.setattr(lossless_mod, "get_gfx_runtime", lambda: "gfx950")
    # the peer buffer's tokens past any cap: the race's (the cap's own test
    # is test_peer_verify_gate's)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS", "1000")
    caplog.set_level("WARNING")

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

        def open_peers(self, *args):
            seen["peers"] = args

    def warmup(*args, **kw):
        seen["warmup"] = args, kw

    peers = object()

    def peer_logits(*args):
        seen["peer_logits"] = args
        return peers

    monkeypatch.setattr(lossless_mod, "race_custom_gather", gather)
    monkeypatch.setattr(lossless_mod, "race_work", work)
    monkeypatch.setattr(lossless_mod, "RaceVerifyWork", _VerifyWork)
    monkeypatch.setattr(lossless_mod, "race_verify_warmup", warmup)
    monkeypatch.setattr(lossless_mod, "PeerVerifyLogits", peer_logits)
    armed = drafter(FakeDraftModel())
    # rank 0 reports the cap, the other ranks not; rank 1's arm checked below
    for tp_rank in (0, 1):
        caplog.clear()
        lossless = lossless_mod.DSparkLossless(armed)
        shard = SimpleNamespace(tp_rank=tp_rank, tp_size=2)
        lossless._arm_race(armed, VOCAB_SIZE, shard)
        reported = "ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS=1000 exceeds"
        assert (reported in caplog.text) is (tp_rank == 0)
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
    assert lossless.race_tp == (1, 2)
    assert lossless.staging.races
    race_slots = lossless.staging._race.slots
    assert (race_slots.num_slots, race_slots.rows_per_slot) == (slots, MTP_K)
    assert lossless.staging._race.race_rows == lossless.race_work.race_rows == 3
    assert seen["verify"] == (
        MAX_BS * (MTP_K + 1),
        MTP_K,
        VOCAB_SIZE // 2,
        armed.device,
    )
    assert seen["peers"] == (group.cpu_group, 1, 2)
    # the verify's peer logit buffer: the race's largest verify, this rank's
    # shard
    assert seen["peer_logits"] == (
        3 * (MTP_K + 1),
        VOCAB_SIZE // 2,
        1,
        2,
        group.cpu_group,
        armed.device,
        torch.bfloat16,
    )
    # the race pass warmed on the peer buffer's layout too
    assert lossless.peer_logits is peers
    assert seen["warmup"] == (
        (
            lossless.race_verify_work,
            lossless.race_work.store,
            1,
            2,
            True,
            armed.device,
        ),
        {"peer_logits": peers},
    )


def test_the_ratio_verify_hands_its_verdicts_to_the_drafter(m, monkeypatch):
    """`RejectionSampler._verify_by_ratio` calls the drafter's
    `after_ratio_verify` once, after the ratio verify, with the step's
    metadata, logits and inputs, this sampler's regions and the verdict
    tensors it returns: the sampler itself holds no draft-specific step."""
    rs = m.rejection
    order = []
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: order.append("ratio"))
    ratio = SimpleNamespace(_replace=lambda **kw: ratio)
    seen = []
    lossless = SimpleNamespace(
        verify_inputs=lambda bs, sampling: ratio,
        after_ratio_verify=lambda *args: (order.append("after"), seen.append(args)),
        peer_logits=None,
    )
    sampler = SimpleNamespace(_ratio_scratch="scratch", _ratio_synthetic_rates=None)
    metadata = SimpleNamespace(
        cu_num_draft_tokens=torch.zeros(2, dtype=torch.int32),
        num_spec_steps=MTP_K,
        input_ids="input_ids",
    )
    logits = torch.zeros(1)
    out, outcome = rs.RejectionSampler._verify_by_ratio(
        sampler, metadata, logits, None, lossless
    )
    assert order == ["ratio", "after"]
    ((meta, lg, rt, scratch, rates, o, oc),) = seen
    assert meta is metadata and lg is logits and rt is ratio
    assert scratch == "scratch" and rates is None
    assert o is out and oc is outcome


@pytest.mark.parametrize("case", ["top_n", "race", "none_raced"])
def test_after_ratio_verify_hands_a_raced_verify_to_the_race_fixup(
    m, monkeypatch, case
):
    """`DSparkLossless.after_ratio_verify` runs the race fix-up
    (`race_verify_fixup`) exactly where the drafter armed a race and the
    host staged some request of this verify as raced: on the metadata's own
    target / bonus logits indices, this rank's race store, the staged verify
    race rows and verify work, at the race's TP rank and size; nothing on a
    top-n drafter, nor on a verify none of whose requests the race drew."""
    rs = m.rejection
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: None)
    calls = []
    monkeypatch.setattr(
        m.lossless, "race_verify_fixup", lambda *args: calls.append(args)
    )

    class _Ratio(SimpleNamespace):
        def _replace(self, **kw):
            return _Ratio(**{**vars(self), **kw})

    ratio = _Ratio(
        q_row_base="q_row_base",
        temperatures="temperatures",
        noise_stream_ids="noise_stream_ids",
        step=7,
        block=True,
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
    lossless = SimpleNamespace(
        verify_inputs=lambda bs, sampling: ratio,
        race_work=None if case == "top_n" else SimpleNamespace(store=store),
        race_verify_work=SimpleNamespace(
            records=torch.empty(batch_size * (MTP_K + 1), 6)
        ),
        race_tp=(3, 8),
        peer_logits=None,
        staging=SimpleNamespace(verify_races=case != "none_raced"),
        verify_race_row_base=SimpleNamespace(gpu=race_rows),
    )
    lossless.after_ratio_verify = (
        lambda *args: m.lossless.DSparkLossless.after_ratio_verify(lossless, *args)
    )
    sampler = SimpleNamespace(
        _ratio_scratch=SimpleNamespace(work=SimpleNamespace(renorm="renorm")),
        _ratio_synthetic_rates=None,
    )
    logits = torch.zeros(1)
    out, outcome = rs.RejectionSampler._verify_by_ratio(
        sampler, metadata, logits, None, lossless
    )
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
    assert args[8:13] == ("temperatures", "noise_stream_ids", 7, True, None)
    assert args[13] is lossless.race_verify_work
    assert args[14:] == (3, 8)


@pytest.mark.parametrize(
    "env,tp_size,cap,arch",
    [
        ("0", 2, None, "gfx950"),
        ("1", 1, None, "gfx950"),
        ("1", 2, "3", "gfx950"),
        ("1", 2, None, "gfx942"),
        ("1", 8, None, "gfx1250"),
    ],
)
def test_arm_race_opens_no_peer_logits_when_off_or_on_one_rank(
    m, monkeypatch, env, tp_size, cap, arch
):
    """`ATOM_SPEC_LOSSLESS_PEER_VERIFY=0`, one rank, a token cap below one
    request's tokens, or a GPU the peer verify has not run on
    (`PEER_VERIFY_ARCHS`): no peer logit buffer is opened, and the verify
    keeps the gathered logits."""
    lossless_mod = m.lossless
    monkeypatch.setattr(lossless_mod, "get_gfx_runtime", lambda: arch)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_PEER_VERIFY", env)
    if cap is not None:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS", cap)
    group = SimpleNamespace(cpu_group=object())
    monkeypatch.setattr(lossless_mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(lossless_mod, "race_max_rows", lambda: 3)
    monkeypatch.setattr(lossless_mod, "race_custom_gather", lambda *args: False)
    monkeypatch.setattr(
        lossless_mod,
        "race_work",
        lambda *args, custom_all_gather=False: SimpleNamespace(
            store=[], race_rows=args[1], custom_all_gather=False
        ),
    )

    class _VerifyWork:
        def __init__(self, *args):
            pass

        def open_peers(self, *args):
            pass

    opened = []
    monkeypatch.setattr(lossless_mod, "RaceVerifyWork", _VerifyWork)
    monkeypatch.setattr(lossless_mod, "race_verify_warmup", lambda *a, **kw: None)
    monkeypatch.setattr(
        lossless_mod, "PeerVerifyLogits", lambda *args: opened.append(args)
    )
    armed = drafter(FakeDraftModel())
    lossless = lossless_mod.DSparkLossless(armed)
    lossless.peer_logits = object()
    shard = SimpleNamespace(tp_rank=0, tp_size=tp_size)
    lossless._arm_race(armed, VOCAB_SIZE, shard)
    assert lossless.peer_logits is None and not opened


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
