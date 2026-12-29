# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_SPEC_LOSSLESS_SAMPLING's proposer wiring: arming and its fallbacks, the
publication the staged buffers ride, the draft-graph warmup, and the verify
policy, run through the real `DSparkProposer` methods on CPU buffers.

Imports the proposer, hence aiter's sampler ops, which probe the GPU arch at
import, so this file runs in the GPU suite; the row-by-row staging policy
itself is `DraftQStaging`, tested without aiter in
`tests/test_draft_q_staging.py`.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from atom.model_ops.rejection_sampler import StepSampling
from atom.model_ops.spec_sampling import sparse_q_store
from atom.model_ops.spec_sampling.draft import dspark_markov_sample
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from atom.model_ops.spec_sampling.verify.layout import TILE
from atom.models.dspark_draft import DSparkDraftModel
from atom.mono.device import target
from atom.spec_decode import dspark_lossless, dspark_proposer
from atom.spec_decode.drafter import Drafter
from atom.spec_decode.dspark_proposer import DSparkProposer
from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationGroup

MAX_BS = 4
MTP_K = 3
VOCAB_SIZE = 16
LOSSLESS = (
    "draft_seed",
    "draft_q_row_base",
    "draft_verify_q_row_base",
    "draft_verify_noise_stream_ids",
)


class FakeDraftModel:
    supports_lossless_draft = True
    lossless_block_verify = False
    lossless_unpins_greedy_admission = False
    vocab_size = VOCAB_SIZE

    lossless_num_q_candidates = DSparkDraftModel.lossless_num_q_candidates
    lossless_draft_unsupported = DSparkDraftModel.lossless_draft_unsupported
    allocate_lossless_work = DSparkDraftModel.allocate_lossless_work

    def __init__(self):
        self.markov_head = SimpleNamespace(
            markov_w1=nn.Embedding(VOCAB_SIZE, 8),
            markov_w2=nn.Embedding(VOCAB_SIZE, 8),
        )
        self.draft_sampling = None

    def lossless_sample_shard(self):
        return None


def proposer(
    monkeypatch,
    *,
    lossless=True,
    pp=1,
    pcp=1,
    model=None,
    bind=True,
    synthetic=None,
    **config,
):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if lossless else "0")
    monkeypatch.setattr(dspark_lossless, "get_pcp_world_size", lambda: pcp)
    # CPU stand-in weights; the GPU arming check has its own test below.
    monkeypatch.setattr(
        dspark_markov_sample, "sampled_weights_unsupported", lambda w1, w2: None
    )
    monkeypatch.setattr(dspark_lossless, "get_gfx_runtime", lambda: "gfx950")
    prop = DSparkProposer.__new__(DSparkProposer)
    prop._fused_meta = False  # the generic block metadata path
    # no confidence schedule (`uses_confidence_schedule`, read where the race
    # arms; this stand-in's whole-vocab draft then takes the top-n draft)
    prop._confidence_schedule = False
    prop.config = SimpleNamespace(
        max_num_seqs=MAX_BS,
        pipeline_parallel_size=pp,
        **{
            "torch_dtype": torch.bfloat16,
            "kv_transfer_config": {},
            "enable_rapidserve": False,
            "disagg_is_decode": False,
            "enable_mixed_prefill_decode": False,
            **config,
        },
    )
    prop.speculative_config = SimpleNamespace(
        synthetic_acceptance_rates=synthetic,
        block_drafter_profile=SimpleNamespace(draft_block_has_anchor=False),
    )
    prop.device = torch.device("cpu")
    prop.runner = SimpleNamespace(rank=1)
    prop.metadata_buffers = {}
    prop.mtp_k = MTP_K
    prop.model = FakeDraftModel() if model is None else model
    window = getattr(prop.model, "window_size", None)
    prop.draft_tokens_per_seq = MTP_K if window is None else min(MTP_K, int(window))
    prop.query_rows_per_seq = prop.draft_tokens_per_seq
    prop.lossless = dspark_lossless.DSparkLossless.arm(prop)
    if bind and prop.lossless is not None:
        prop.lossless.bind_target(target_vars(), prop)
    return prop


def target_vars():
    """CPU stand-ins for the runner's `forward_vars` the draft reads."""
    return {
        name: CpuGpuBuffer(MAX_BS, dtype=dtype, device="cpu")
        for name, dtype in (
            ("temperatures", torch.float32),
            ("top_ks", torch.int32),
            ("top_ps", torch.float32),
        )
    }


def group(prop):
    """The runner's publication over the proposer's buffers: the real
    `PublicationGroup`, so staging records counts through `set_counts`."""
    return PublicationGroup(
        None,
        "sampling",
        [
            SimpleNamespace(name=name, buffer=buffer)
            for name, buffer in prop.metadata_buffers.items()
        ],
    )


def batch(
    req_ids,
    temperatures=None,
    *,
    top_ks=None,
    top_ps=None,
    dummy=False,
    final_chunk=None,
):
    n = len(req_ids)
    temps = np.ones(n, np.float32) if temperatures is None else temperatures
    return SimpleNamespace(
        req_ids=list(req_ids),
        temperatures=np.asarray(temps, np.float32),
        top_ks=np.asarray([-1] * n if top_ks is None else top_ks, np.int32),
        top_ps=np.asarray([1.0] * n if top_ps is None else top_ps, np.float32),
        is_dummy_run=dummy,
        is_final_chunk=final_chunk,
    )


def stage(prop, scheduled_batch, *, verifiable=True, verifies=True):
    """One forward's staging."""
    g = group(prop)
    prop.lossless.stage(
        scheduled_batch,
        len(scheduled_batch.req_ids),
        g,
        drafts_verifiable=verifiable,
        verifies=verifies,
        running_bs=len(scheduled_batch.req_ids),
    )
    return {name: g.counts[g.indices[name]] for name in LOSSLESS}


def dest(prop):
    return prop.metadata_buffers["draft_q_row_base"].np.tolist()


def verify(prop):
    return prop.metadata_buffers["draft_verify_q_row_base"].np.tolist()


# ---- arming -----------------------------------------------------------------


def test_everything_the_kernels_read_rides_the_sampling_publication(monkeypatch):
    prop = proposer(monkeypatch)
    for name in LOSSLESS:
        assert prop.metadata_buffers[name].publication_group == "sampling", name
    sampling = prop.model.draft_sampling
    assert sampling.q_row_base is prop.metadata_buffers["draft_q_row_base"].gpu
    # Unpublished rows are harmless from the start: no destination.
    assert dest(prop) == [-1] * MAX_BS and verify(prop) == [-1] * MAX_BS


def test_the_draft_reads_the_targets_own_temperatures_and_filters(monkeypatch):
    """No copy to drift: once bound, the draft's per-row temperatures and
    filters are the runner's `forward_vars` buffers themselves. Arming only
    allocates; the model is bound once, complete."""
    prop = proposer(monkeypatch, bind=False)
    assert prop.model.draft_sampling is None
    forward_vars = target_vars()
    prop.lossless.bind_target(forward_vars, prop)
    sampling = prop.model.draft_sampling
    assert sampling.temperatures is forward_vars["temperatures"].gpu
    assert sampling.top_k is forward_vars["top_ks"].gpu
    assert sampling.top_p is forward_vars["top_ps"].gpu


@pytest.mark.parametrize(
    "lossless, dp, passes",
    [(True, 1, 2), (True, 2, 1), (False, 1, 1)],
    ids=["armed", "armed-dp2", "flag-off"],
)
def test_an_armed_drafter_declares_a_greedy_block_only_without_dp(
    monkeypatch, lossless, dp, passes
):
    """The greedy block is a second pass over the same backbone, not a term
    of the graph key: replay is decided on the DP-agreed batch alone, and
    which head a step needs is a per-rank fact."""
    model = FakeDraftModel()
    model.supports_block_graph = True
    prop = proposer(
        monkeypatch,
        lossless=lossless,
        model=model,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )
    declared = prop._declare_draft_graphs()
    assert len(declared) == passes and declared[0] is prop.block
    assert prop.block.epilogue == prop._block_head and not prop.block.variant
    if passes == 1:
        assert prop.block_greedy is None
        return
    assert declared[1] is prop.block_greedy
    assert prop.block_greedy.forward == prop.block.forward
    assert prop.block_greedy.epilogue == prop._block_head_greedy
    assert prop.block_greedy.name != prop.block.name


@pytest.mark.parametrize(
    "top_k, num_q_candidates", [(None, VOCAB_SIZE), (5, 5), (99999, VOCAB_SIZE)]
)
def test_the_q_store_is_k_wide_and_never_wider_than_the_vocab(
    monkeypatch, top_k, num_q_candidates
):
    if top_k is not None:
        monkeypatch.setattr(sparse_q_store, "NUM_Q_CANDIDATES", top_k)
    sampling = proposer(monkeypatch).model.draft_sampling
    store = sampling.q_store
    num_q_rows = 2 * MAX_BS * MTP_K
    assert store.ids.shape == store.probs.shape == (num_q_rows, num_q_candidates)
    assert store.meta.shape == (num_q_rows, 2)
    # The draft's planes and statistics are per draft token, whatever K is.
    work = sampling.work
    assert work.planes.shape[:2] == (2, MAX_BS)
    assert work.planes.shape[2] >= VOCAB_SIZE
    assert work.stats.shape[0] == MAX_BS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lossless": False},
        {"pp": 2},
        {"pcp": 2},
        {
            "model": SimpleNamespace(
                supports_lossless_draft=False,
                lossless_unpins_greedy_admission=False,
                draft_block_has_anchor=False,
            )
        },
        {"kv_transfer_config": {"kv_role": "kv_producer"}},
        {"kv_transfer_config": {"connectors": [{"kv_role": "kv_producer"}]}},
        {"enable_rapidserve": True, "disagg_is_decode": False},
    ],
    ids=[
        "flag-off",
        "pp",
        "pcp",
        "unported-flavor",
        "pd-producer",
        "pd-producer-multi",
        "rapidserve-prefill",
    ],
)
def test_the_greedy_pair_stays_when_not_armed(monkeypatch, kwargs):
    prop = proposer(monkeypatch, **kwargs)
    assert prop.lossless is None
    assert not set(LOSSLESS) & set(prop.metadata_buffers)


def test_a_block_narrower_than_the_verify_keeps_the_greedy_pair(monkeypatch, caplog):
    """A window caps the drafted rows below `mtp_k`, which the verify walks;
    q rows that short would let the verify read into the next slot."""
    model = FakeDraftModel()
    model.window_size = MTP_K - 1
    with caplog.at_level("WARNING", logger="atom"):
        prop = proposer(monkeypatch, model=model)
    assert prop.lossless is None
    assert not set(LOSSLESS) & set(prop.metadata_buffers)
    assert f"draft_tokens_per_seq={MTP_K - 1}, mtp_k={MTP_K}" in caplog.text
    # A window at least as wide as the block arms.
    model = FakeDraftModel()
    model.window_size = MTP_K
    assert proposer(monkeypatch, model=model).lossless is not None


@pytest.mark.parametrize(
    "config",
    [
        {"kv_transfer_config": {"kv_role": "kv_consumer"}},
        {"enable_rapidserve": True, "disagg_is_decode": True},
    ],
    ids=["pd-consumer", "rapidserve-decode"],
)
def test_the_verifying_side_of_a_disaggregated_pair_still_arms(monkeypatch, config):
    assert proposer(monkeypatch, **config).lossless is not None


def test_a_head_the_fused_op_cannot_run_keeps_the_greedy_pair(monkeypatch):
    prop = proposer(monkeypatch, lossless=False)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(
        dspark_markov_sample,
        "sampled_weights_unsupported",
        lambda w1, w2: "markov weights are torch.float32/torch.float32",
    )
    prop.lossless = dspark_lossless.DSparkLossless.arm(prop)
    assert prop.lossless is None and prop.model.draft_sampling is None


def test_a_sampler_without_aiters_filters_keeps_the_greedy_pair(monkeypatch):
    """The verify's p_f is aiter's kept set; `Sampler`'s native fallback
    would sample the bonus from another one."""
    prop = proposer(monkeypatch, lossless=False)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(dspark_lossless, "AITER_TOPK_TOPP_AVAILABLE", False)
    prop.lossless = dspark_lossless.DSparkLossless.arm(prop)
    assert prop.lossless is None and prop.model.draft_sampling is None


def test_the_ops_scratch_is_allocated_once_when_bound(monkeypatch):
    """When the loaded draft binds, before the KV cache is sized: the
    profiling run sees it and no step allocates. A whole-vocab draft's work
    is this rank's own (`dspark_markov_sample`'s, one peer base)."""
    prop = proposer(monkeypatch, bind=False)
    assert prop.model.draft_sampling is None
    prop.lossless.bind_target(target_vars(), prop)
    work = prop.model.draft_sampling.work
    assert sum(t.nbytes for t in work) > 0
    assert work.sample_peer_bases.numel() == 1


@pytest.mark.parametrize("vocab_shard_counts", [(1,), (1, 8)])
@pytest.mark.parametrize("block", [False, True])
def test_the_rejection_sampler_owns_the_verify_scratch_and_warmup(
    monkeypatch, block, vocab_shard_counts
):
    """The ratio verify compiles per store num_q_candidates, draft count,
    vocab, logits dtype, verify rule and a token's ``num_vocab_shards``, so
    the warmup must use the ones serving will; its scratch, sized for the
    most tiles any of those layouts cuts, warmup and step counter are the
    rejection sampler's, not the drafter's."""
    from atom.model_ops import rejection_sampler as rs_mod

    sampler = rs_mod.RejectionSampler()
    monkeypatch.setattr(sparse_q_store, "NUM_Q_CANDIDATES", 8)
    store = proposer(monkeypatch).lossless.q_store
    calls = []
    monkeypatch.setattr(rs_mod, "warmup_ratio_verify", lambda *a: calls.append(a))
    sampler.arm_ratio(
        MAX_BS,
        MTP_K,
        VOCAB_SIZE,
        torch.bfloat16,
        "cpu",
        spec=rs_mod.RatioVerifySpec(block, True),
        vocab_shard_counts=vocab_shard_counts,
        num_q_candidates=int(store.ids.shape[1]),
    )
    renorm = sampler._ratio_scratch.work.renorm
    assert renorm.row_max.shape[0] == MAX_BS * (MTP_K + 1)
    # A tile a vocab shard: 8 vocab shards of 2 ids cut 8 tiles, contiguous
    # logits one.
    assert renorm.survivor_mass.shape[1] == max(vocab_shard_counts)
    (
        (
            steps,
            vocab_size,
            num_q_candidates,
            dtype,
            scratch,
            rule,
            warmed_vocab_shard_counts,
            synthetic,
        ),
    ) = calls
    # The store's num_q_candidates, as the drafter sizes it
    # (`num_q_candidates_for`).
    assert (steps, vocab_size, num_q_candidates, dtype, rule) == (
        MTP_K,
        VOCAB_SIZE,
        8,
        torch.bfloat16,
        block,
    )
    assert scratch is sampler._ratio_scratch
    assert warmed_vocab_shard_counts == vocab_shard_counts
    # No forced acceptance: the real accept decision's build.
    assert synthetic is None


@pytest.mark.parametrize(
    "case, match",
    [
        ({"config": {"torch_dtype": torch.float32}}, "verifies bf16 logits"),
        ({"config": {"torch_dtype": torch.float16}}, "verifies bf16 logits"),
        (
            {"arch": "gfx1201"},
            "has kernels for gfx942, gfx950, gfx1250 only; this GPU is gfx1201",
        ),
    ],
    ids=["fp32-logits", "fp16-logits", "arch"],
)
def test_what_the_verify_does_not_take_keeps_the_greedy_pair(
    monkeypatch, caplog, case, match
):
    """An LM head the ratio verify cannot read, or a GPU its kernels do not
    run on, is refused once at arming, as every refusal is
    (`lossless_unsupported_reason`): a warning, and the greedy pair kept."""
    prop = proposer(monkeypatch, lossless=False, **case.get("config", {}))
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(
        dspark_lossless, "get_gfx_runtime", lambda: case.get("arch", "gfx950")
    )
    with caplog.at_level("WARNING"):
        prop.lossless = dspark_lossless.DSparkLossless.arm(prop)
    assert prop.lossless is None and prop.model.draft_sampling is None
    assert match in caplog.text


@pytest.mark.parametrize("arch", IMPLEMENTED_ARCHS)
def test_arming_accepts_every_implemented_target(monkeypatch, arch):
    """Arming refuses no target the kernels are written for
    (`targets.IMPLEMENTED_ARCHS`); that each of their builds compiles there
    is tests/compile_only/test_spec_sampling_builds_on_every_target.py's."""
    prop = proposer(monkeypatch, lossless=False)
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(dspark_lossless, "get_gfx_runtime", lambda: arch)
    assert dspark_lossless.DSparkLossless.arm(prop) is not None


def test_a_vocab_past_a_wave_of_tiles_arms(monkeypatch):
    """The verify holds a row's tiles in groups of a wave's lanes
    (`layout.tile_groups`): no vocab is refused."""
    model = FakeDraftModel()
    model.vocab_size = target.wave_size() * TILE + 1
    assert proposer(monkeypatch, model=model).lossless is not None


# ---- staging ----------------------------------------------------------------


def test_every_flavors_propose_claims_its_staging(monkeypatch):
    """`Drafter.propose` claims the staging before any flavor's `_propose`,
    so a flavor that replaces the native one (V4 mono) cannot forget it."""
    from atom.models.deepseek_v4.mono.proposer import MonoDSparkProposer

    prop = proposer(monkeypatch)
    mono = MonoDSparkProposer.__new__(MonoDSparkProposer)
    mono._fused_meta = False  # the generic block metadata path
    mono.__dict__.update(vars(prop))
    drafted = []
    monkeypatch.setattr(
        MonoDSparkProposer, "_propose", lambda self, *args: drafted.append(args)
    )
    args = tuple(range(6))
    stage(mono, batch([1]))
    mono.propose(*args)
    assert drafted == [args]
    # A second propose without a staging of its own never reaches the flavor.
    with pytest.raises(RuntimeError, match="fresh DSparkLossless.stage"):
        mono.propose(*args)
    assert drafted == [args]


def test_a_draft_graph_warmup_writes_through_no_row_base(monkeypatch):
    """A recapture after a rollout sleep/wake warms the block directly, not
    through propose; whatever bases the last served step staged must not
    reach it, or the synthetic batch overwrites live requests' q."""
    prop = proposer(monkeypatch)
    stage(prop, batch([1, 2, 3]))
    assert any(base >= 0 for base in dest(prop)[:3])
    seen = {}

    def base_warmup(self, build_context, end_trace=None):
        seen["np"] = self.metadata_buffers["draft_q_row_base"].np.tolist()
        seen["gpu"] = self.metadata_buffers["draft_q_row_base"].gpu.tolist()

    monkeypatch.setattr(dspark_proposer.Drafter, "_warmup_draft_graphs", base_warmup)
    prop.warmup_draft_graphs(None)
    assert seen["np"] == [-1] * MAX_BS and seen["gpu"] == [-1] * MAX_BS
    # The slot map is untouched: those requests still own their q rows.
    assert {1, 2, 3} <= set(prop.lossless.staging.slots._slot_of)


def test_the_v4_mono_draft_graph_warmup_writes_through_no_row_base(monkeypatch):
    """The V4 mono proposer replaces the native warmup without calling it;
    `Drafter.warmup_draft_graphs` still clears the staged row bases first."""
    from atom.models.deepseek_v4.mono.proposer import MonoDSparkProposer

    prop = proposer(monkeypatch)
    stage(prop, batch([1, 2, 3]))
    assert any(base >= 0 for base in dest(prop)[:3])
    mono = MonoDSparkProposer.__new__(MonoDSparkProposer)
    mono._fused_meta = False  # the generic block metadata path
    mono.__dict__.update(vars(prop))
    seen = {}

    def retire():
        seen["np"] = mono.metadata_buffers["draft_q_row_base"].np.tolist()
        seen["gpu"] = mono.metadata_buffers["draft_q_row_base"].gpu.tolist()

    mono._mono_session = SimpleNamespace(
        retire_draft_captures_for_startup=retire,
        draft_runner=SimpleNamespace(_request_destinations=[]),
    )
    mono.block = SimpleNamespace(will_capture=False, release_graphs=lambda: None)
    monkeypatch.setattr(prop.runner, "capture_sizes", [], raising=False)
    mono.warmup_draft_graphs(None)
    assert seen["np"] == [-1] * MAX_BS and seen["gpu"] == [-1] * MAX_BS


# ---- verify policy ----------------------------------------------------------


def test_the_verify_reads_the_store_and_each_requests_first_q_row(monkeypatch):
    prop = proposer(monkeypatch)
    stage(prop, batch([1, 2]))
    stage(prop, batch([2, 1]))
    temps, top_ks, top_ps = torch.ones(2), 5, torch.tensor([0.9, 0.7])
    sampling = StepSampling(temps, top_ks, top_ps, False, False, False)
    ratio = prop.lossless.verify_inputs(2, sampling).ratio
    # The sparse store itself; the verify borrows nothing of the draft's.
    assert ratio.q_store is prop.lossless.q_store
    # The step the last stage published: this forward's draft and verify key.
    assert ratio.step == prop.metadata_buffers["draft_seed"].np[0] == 1
    # The published verify bases, read where the H2D lands them.
    gpu = prop.metadata_buffers["draft_verify_q_row_base"].gpu
    q_row_base = ratio.q_row_base
    assert q_row_base.shape == (2,) and q_row_base.data_ptr() == gpu.data_ptr()
    # The batch's own sampling inputs, as `postprocess` took them.
    assert ratio.temperatures is temps
    assert ratio.top_ks is top_ks and ratio.top_ps is top_ps
    # Every request's noise stream id as staged, its request id, read where
    # the H2D lands it (`tests/test_dspark_lossless.py` stages a real batch).
    noise_stream_ids = prop.metadata_buffers["draft_verify_noise_stream_ids"]
    assert ratio.noise_stream_ids.data_ptr() == noise_stream_ids.gpu.data_ptr()
    assert ratio.noise_stream_ids.dtype == torch.int64
    assert noise_stream_ids.np[:2].tolist() == [2, 1]
    # The scratch is the rejection sampler's.
    assert ratio.scratch is None
    assert min(verify(prop)[:2]) >= 0


# ---- exclusion with relaxed MTP ----------------------------------------------


class _Bare(Drafter):
    def _resolve_mtp_k(self):
        return 1

    def _propose(self, *args, **kwargs):
        raise NotImplementedError


@pytest.mark.parametrize("lossless, relaxed", [(1, 1), (1, 0), (0, 1), (0, 0)])
def test_dspark_refuses_relaxed_mtp_where_lossless_sampling_arms(
    monkeypatch, lossless, relaxed
):
    monkeypatch.setenv("ATOM_ENABLE_RELAXED_MTP", str(relaxed))
    if lossless and relaxed:
        with pytest.raises(ValueError, match="ATOM_ENABLE_RELAXED_MTP"):
            proposer(monkeypatch)
    else:
        prop = proposer(monkeypatch, lossless=bool(lossless))
        assert (prop.lossless is not None) is bool(lossless)


@pytest.mark.parametrize("lossless", [True, False])
def test_dspark_arms_lossless_sampling_under_synthetic_acceptance(
    monkeypatch, lossless
):
    """Forced acceptance keeps the sampled draft and the ratio verify, only
    the accept decision following its rates (InferenceX's throughput runs
    set both), so it arms exactly where the flag says."""
    prop = proposer(monkeypatch, lossless=lossless, synthetic=[0.5])
    assert (prop.lossless is not None) is lossless


def test_a_plain_drafter_starts_with_both_flags_set(monkeypatch):
    """Only DSpark reads ATOM_SPEC_LOSSLESS_SAMPLING to arm, so an MTP/EAGLE
    relaxed deployment that inherits it is not refused."""
    from atom.spec_decode import drafter as drafter_mod

    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setenv("ATOM_ENABLE_RELAXED_MTP", "1")
    monkeypatch.setitem(drafter_mod.support_draft_model_arch_dict, "Plain", "plain")
    monkeypatch.setattr(drafter_mod, "resolve_obj_by_qualname", lambda name: None)
    monkeypatch.setattr(_Bare, "_build_draft_model", lambda self, cls: None)
    monkeypatch.setattr(_Bare, "_allocate_metadata_buffers", lambda *args: {})
    monkeypatch.setattr(_Bare, "_build_draft_graphs", lambda self: None)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_hf_config=SimpleNamespace(architectures=["Plain"])
        ),
        torch_dtype=torch.bfloat16,
        max_num_batched_tokens=8,
        max_num_seqs=2,
    )
    drafter = _Bare(config, torch.device("cpu"), None)
    assert drafter.mtp_k == 1
    assert drafter.lossless is None
