# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Lossless DSpark sampling (``ATOM_SPEC_LOSSLESS_SAMPLING``) together with a
forced acceptance length (``--spec-decode-acceptance-length``).

An InferenceX throughput run sets both: the flag is what makes the connector
read an ATOM DSpark run as a probabilistic draft (and so pick the
probabilistic golden curve), and the curve's acceptance length is injected
through the flag. The engine must start with both, keep each request's
sampling, the sampled draft and the probability-ratio verify (their cost is
what the run measures), and take only the accept count from the forced
schedule.

These run on the CPU job under the AITER stand-ins: arming, request
admission, and which verify `RejectionSampler.verify` dispatches to with
which rates. The verify's decisions themselves are
`tests/gpu/test_ratio_verify.py`'s (the production kernels, against the fp64
reference).
"""

import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_aiter
from torch import nn
from transformers import LlamaConfig

from atom.config import SpeculativeConfig
from atom.sampling_params import SamplingParams

# ``atom.model_engine.llm_engine`` imports aiter through CoreManager on real
# installs: stub it for the import only (`test_io_processor_fanout.py`).
with stubbed_aiter():
    from atom.model_engine.llm_engine import InputOutputProcessor

# Golden acceptance lengths by draft length (ROCm/ATOM#4512's Kimi-K3.1-Pro
# DSpark curve, thinking on), the kind InferenceX injects for throughput points.
GOLDEN_AL = {1: 1.852, 2: 2.522, 3: 3.006, 4: 3.363, 5: 3.671, 6: 3.831, 7: 3.957}
K = sorted(GOLDEN_AL)
MAX_BS = 4
VOCAB_SIZE = 64
# A sampled request, as an InferenceX client sends it.
SAMPLED = {"temperature": 0.8, "top_k": 40, "top_p": 0.95}
GREEDY = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}


class _LosslessDraft:
    """A DSpark draft flavor with a sampled draft (`supports_lossless_draft`)."""

    supports_lossless_draft = True
    lossless_block_verify = False
    lossless_unpins_greedy_admission = False
    vocab_size = VOCAB_SIZE

    def __init__(self):
        self.markov_head = SimpleNamespace(
            markov_w1=nn.Embedding(VOCAB_SIZE, 8),
            markov_w2=nn.Embedding(VOCAB_SIZE, 8),
        )
        self.draft_sampling = None

    def lossless_sample_shard(self):
        return None


@pytest.fixture
def load():
    """`importlib.import_module` against the stand-ins on the CPU job."""
    with atom_without_aiter() as load:
        yield load


def speculative_config(k, length=None, method="dspark"):
    """The `SpeculativeConfig` `EngineArgs` builds from ``--method`` /
    ``--num-speculative-tokens`` / ``--spec-decode-acceptance-length``.
    ``method`` "mtp <model_type>": an MTP draft of that target."""
    method, _, model_type = method.partition(" ")
    draft = LlamaConfig()
    draft.model_type = model_type or draft.model_type
    return SpeculativeConfig(
        method=method,
        num_speculative_tokens=k,
        synthetic_acceptance_length=length,
        draft_model_hf_config=draft,
    )


def arm(load, monkeypatch, spec, k, pcp=1, producer=False):
    """`DSparkLossless.arm` on a DSpark drafter of ``k`` draft tokens, under
    PCP ``pcp``, a P/D producer (RapidServe prefill) where ``producer``:
    ``(module, armed state or None)``."""
    lossless = load("atom.spec_decode.dspark_lossless")
    # CPU stand-ins for the checks that ask the GPU build.
    monkeypatch.setattr(lossless, "get_pcp_world_size", lambda: pcp)
    monkeypatch.setattr(
        load("atom.model_ops.spec_sampling.draft.dspark_markov_sample"),
        "sampled_weights_unsupported",
        lambda w1, w2: None,
    )
    monkeypatch.setattr(lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(lossless, "get_gfx_runtime", lambda: "gfx950")
    model = _LosslessDraft()
    base = load("atom.models.dspark_draft").DSparkDraftModel
    for hook in (
        "lossless_num_q_candidates",
        "lossless_draft_unsupported",
        "allocate_lossless_work",
    ):
        setattr(model, hook, types.MethodType(getattr(base, hook), model))
    drafter = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=MAX_BS,
            torch_dtype=torch.bfloat16,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            kv_transfer_config={},
            enable_rapidserve=producer,
            disagg_is_decode=False,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=spec,
        draft_tokens_per_seq=k,
        mtp_k=k,
        is_block_drafter=True,
        model=model,
        uses_confidence_schedule=False,
        device=torch.device("cpu"),
        runner=SimpleNamespace(rank=0),
        metadata_buffers={},
    )
    armed = lossless.DSparkLossless.arm(drafter)
    if armed is not None:
        monkeypatch.setattr(
            load("atom.model_ops.spec_sampling.draft.markov_sample_launch"),
            "dspark_markov_sample_work",
            lambda *args: (),
        )
        filters = {
            k: SimpleNamespace(gpu=torch.ones(MAX_BS))
            for k in ("temperatures", "top_ks", "top_ps")
        }
        armed.bind_target(filters, drafter)
    return lossless, armed


# ---- arming -----------------------------------------------------------------


@pytest.mark.parametrize("k", K)
def test_lossless_sampling_arms_with_an_injected_acceptance_length(
    load, monkeypatch, k
):
    """The InferenceX configuration: the flag, ``--method dspark`` and the
    golden AL for ``k`` draft tokens. The engine starts, armed (the two were
    refused together before)."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    spec = speculative_config(k, GOLDEN_AL[k])
    assert len(spec.synthetic_acceptance_rates) == k
    lossless, armed = arm(load, monkeypatch, spec, k)
    assert isinstance(armed, lossless.DSparkLossless)
    # The bound draft supplies the conditional rates to both verify paths.
    rs = load("atom.model_ops.rejection_sampler")
    sampling = rs.StepSampling(torch.ones(1), None, None, False, False, False)
    ratio = armed.verify_inputs(1, sampling).ratio
    assert ratio.block is False and ratio.q_store is armed.q_store
    assert ratio.synthetic_rates is armed.ratio_spec.synthetic_rates
    assert ratio.synthetic_rates == rs.synthetic_cond_rates(
        spec.synthetic_acceptance_rates
    )


@pytest.mark.parametrize("k", K)
@pytest.mark.parametrize("flag", [False, True], ids=["flag-off", "flag-on"])
@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_the_flag_alone_decides_arming_whatever_the_acceptance(
    load, monkeypatch, k, flag, forced
):
    """Lossless on / off x forced acceptance on / off: the draft samples
    exactly where the flag is set; forced acceptance no longer matters."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if flag else "0")
    spec = speculative_config(k, GOLDEN_AL[k] if forced else None)
    lossless, armed = arm(load, monkeypatch, spec, k)
    if flag:
        assert isinstance(armed, lossless.DSparkLossless)
    else:
        assert armed is None


@pytest.mark.parametrize("method", ["dspark", "mtp deepseek_v4"])
@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_a_draft_that_cannot_sample_refuses_forced_acceptance(
    load, monkeypatch, forced, method
):
    """The flag set on a draft without a sampled draft: with a real AL it
    falls back to the greedy pair as before; under forced acceptance, whose
    requests the engine admitted with their own sampling for the sampled
    draft, it refuses at startup rather than verify them by exact match. An
    MTP draft's requests it admitted greedy, so that one starts."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.setattr(_LosslessDraft, "supports_lossless_draft", False)
    k = 3
    spec = speculative_config(k, GOLDEN_AL[k] if forced else None, method)
    if forced and method == "dspark":
        with pytest.raises(ValueError, match="needs the sampled draft"):
            arm(load, monkeypatch, spec, k)
    else:
        _, armed = arm(load, monkeypatch, spec, k)
        assert armed is None


@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_a_configuration_that_cannot_arm_refuses_forced_acceptance(
    load, monkeypatch, forced
):
    """A sampled draft under a configuration it cannot arm in (PCP > 1):
    the greedy-pair fallback with a real AL, a startup refusal under forced
    acceptance."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    k = 3
    spec = speculative_config(k, GOLDEN_AL[k] if forced else None)
    if forced:
        with pytest.raises(ValueError, match="needs the sampled draft"):
            arm(load, monkeypatch, spec, k, pcp=2)
    else:
        _, armed = arm(load, monkeypatch, spec, k, pcp=2)
        assert armed is None


@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_a_producer_keeps_the_greedy_pair_under_forced_acceptance(
    load, monkeypatch, forced
):
    """A P/D producer drafts for handoff and verifies nothing: it starts on
    the greedy pair with or without forced acceptance."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    k = 3
    spec = speculative_config(k, GOLDEN_AL[k] if forced else None)
    _, armed = arm(load, monkeypatch, spec, k, producer=True)
    assert armed is None


# ---- request admission ----------------------------------------------------------


@pytest.mark.parametrize(
    "method, flag, forced, greedy",
    [
        # Forced acceptance with a sampling draft: requests keep their sampling.
        ("dspark", True, True, False),
        ("mtp glm_moe_dsa", True, True, False),
        ("mtp glm5_next_text", True, True, False),
        # Forced acceptance with a greedy draft: admitted greedy, as before.
        ("dspark", False, True, True),
        ("mtp glm_moe_dsa", False, True, True),
        ("mtp deepseek_v4", True, True, True),
        ("mtp", True, True, True),
        ("mtp", False, True, True),
        # Real acceptance: nothing is overridden.
        ("dspark", True, False, False),
        ("dspark", False, False, False),
        ("mtp glm_moe_dsa", True, False, False),
        ("mtp", True, False, False),
        ("mtp", False, False, False),
    ],
)
def test_forced_acceptance_forces_greedy_only_where_the_draft_is_greedy(
    load, monkeypatch, method, flag, forced, greedy
):
    """`SpeculativeConfig.synthetic_forces_greedy` over method x flag x forced
    acceptance; an MTP draft without a sampled head keeps its behavior."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if flag else "0")
    spec = speculative_config(4, GOLDEN_AL[4] if forced else None, method)
    assert spec.synthetic_forces_greedy() is greedy


def _processor(spec):
    """An `InputOutputProcessor` with just what `preprocess_fanout` reads
    (`test_io_processor_fanout.py`), serving ``spec``."""
    proc = InputOutputProcessor.__new__(InputOutputProcessor)
    proc.config = MagicMock()
    proc.config.enable_rapidserve = False
    proc.config.kv_transfer_config = None
    proc.config.speculative_config = spec
    proc.tokenizer = MagicMock()
    proc.block_size = 4
    proc.requests = {}
    proc.has_per_req_cache = False
    proc.num_speculative_tokens = spec.num_speculative_tokens
    return proc


def _admitted(spec):
    """The sampling a `SAMPLED` request is admitted with."""
    (seq,) = _processor(spec).preprocess_fanout(
        [1, 2, 3], SamplingParams(**SAMPLED), stop_token_sequences=[]
    )
    return {"temperature": seq.temperature, "top_k": seq.top_k, "top_p": seq.top_p}


@pytest.mark.parametrize("method", ["dspark", "mtp glm_moe_dsa"])
@pytest.mark.parametrize("k", K)
def test_the_engine_keeps_a_sampled_request_where_the_draft_samples(
    load, monkeypatch, k, method
):
    """The InferenceX run: `LLMEngine` no longer admits every request greedy,
    so the sampled draft and the ratio verify see the request's own
    temperature / top-k / top-p."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    assert _admitted(speculative_config(k, GOLDEN_AL[k], method)) == SAMPLED


@pytest.mark.parametrize(
    "method, flag", [("dspark", False), ("mtp", True), ("mtp", False)]
)
def test_the_engine_still_forces_greedy_where_the_draft_is_greedy(
    load, monkeypatch, method, flag
):
    """Forced acceptance with exact match emits the target argmax at a
    rejection: those requests stay admitted greedy, as before."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if flag else "0")
    assert _admitted(speculative_config(4, GOLDEN_AL[4], method)) == GREEDY


@pytest.mark.parametrize("flag", [False, True], ids=["flag-off", "flag-on"])
def test_the_engine_keeps_sampling_under_real_acceptance(load, monkeypatch, flag):
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if flag else "0")
    assert _admitted(speculative_config(4)) == SAMPLED


# ---- which verify runs ----------------------------------------------------------


class _Launch:
    """A stand-in Triton kernel: ``kernel[grid](*args)`` records the call."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, args, kwargs))


@pytest.fixture
def verifies(load, monkeypatch):
    """`rejection_sampler` with every verify replaced by a recorder:
    ``(module, {path: calls})``."""
    rs = load("atom.model_ops.rejection_sampler")
    seen = {"ratio": [], "synthetic": _Launch(), "exact": _Launch()}
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: seen["ratio"].append(args))
    monkeypatch.setattr(rs, "rejection_synthetic_sample_kernel", seen["synthetic"])
    monkeypatch.setattr(rs, "rejection_greedy_sample_kernel", seen["exact"])
    # One rank: the target's sample broadcasts nowhere.
    monkeypatch.setattr(rs, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(
        rs,
        "topk_select",
        lambda logits, k, **_: (None, logits.argmax(-1, keepdim=True).int()),
    )
    return rs, seen


def _metadata(batch_size, k):
    """A step's `SpecDecodeMetadata` as `RejectionSampler.verify` reads it:
    ``batch_size`` requests of ``k`` drafts, each followed by its bonus row."""
    num_tokens = batch_size * k
    starts = torch.arange(batch_size) * (k + 1)
    return SimpleNamespace(
        input_ids=torch.zeros(batch_size * (k + 1), dtype=torch.int32),
        target_logits_indices=(starts[:, None] + torch.arange(k)).view(-1),
        bonus_logits_indices=starts + k,
        num_spec_steps=k,
        cu_num_draft_tokens=torch.arange(k, num_tokens + 1, k, dtype=torch.int32),
    )


class _Lossless:
    """A top-n drafter with no race armed."""

    def __init__(self, load, rates=None):
        self.step = load("atom.model_ops.spec_sampling.verify.verify_step").VerifyStep
        self.rv = load("atom.model_ops.spec_sampling.verify.ratio_verify")
        self.store = load("atom.model_ops.spec_sampling.sparse_q_store")
        rs = load("atom.model_ops.rejection_sampler")
        self.ratio_spec = self.rv.RatioVerifySpec(
            False, True, rs.synthetic_cond_rates(rates)
        )

    def verify_inputs(self, batch_size, sampling):
        ratio = self.rv.RatioVerifyInputs(
            q_store=self.store.SparseQStore.allocate(batch_size, 8, "cpu"),
            q_row_base=torch.zeros(batch_size, dtype=torch.int32),
            step=3,
            synthetic_rates=self.ratio_spec.synthetic_rates,
            noise_stream_ids=torch.arange(batch_size, dtype=torch.int64),
            temperatures=sampling.temperatures,
            top_ks=sampling.top_ks,
            top_ps=sampling.top_ps,
        )
        return self.step(ratio)


def _sampling(rs, temperatures):
    temperatures = torch.tensor(temperatures)
    greedy = temperatures <= 0.0
    return rs.StepSampling(
        temperatures, None, None, bool(greedy.all()), bool(greedy.any()), False
    )


def _bonus_sampler(batch_size):
    """A stand-in `Sampler`: the bonus id 0 of each request."""
    sampler = MagicMock(return_value=torch.zeros(batch_size, 1, dtype=torch.int32))
    sampler.fuses_verify_picks.return_value = False
    sampler.sample_verification_tokens = lambda target_logits, *a, **kw: torch.zeros(
        target_logits.shape[0], dtype=torch.int32
    )
    return sampler


@pytest.mark.parametrize("k", K)
@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
@pytest.mark.parametrize(
    "temperatures", [[1.0, 1.0], [0.0, 1.0]], ids=["sampled", "mixed"]
)
def test_a_lossless_step_stays_the_ratio_verify_under_forced_acceptance(
    load, verifies, k, forced, temperatures
):
    """A step with a sampled row and the drafter's ratio inputs verifies by
    the probability ratio, forced acceptance or not; forced, it carries the
    conditional rates (`RatioVerifyInputs.synthetic_rates`), never the
    exact-match forced kernel. A greedy row in it is the ratio verify's too."""
    rs, seen = verifies
    rates = rs.acceptance_length_to_rates(GOLDEN_AL[k], k) if forced else None
    sampler = rs.RejectionSampler(rates)
    sampler._ratio_scratch = SimpleNamespace(work=SimpleNamespace(renorm=None))
    out, verdict = sampler.verify(
        _metadata(2, k),
        torch.randn(2 * (k + 1), VOCAB_SIZE).to(torch.bfloat16),
        _sampling(rs, temperatures),
        _bonus_sampler(2),
        _Lossless(load, rates),
    )
    assert out.shape == (2, k + 1) and verdict.shape == (3, 2)
    assert not seen["synthetic"].calls and not seen["exact"].calls
    ((*_, ratio, steps),) = seen["ratio"]
    assert steps == k and ratio.scratch is sampler._ratio_scratch
    if forced:
        cond = rs._get_synthetic_cond_rates(tuple(rates), torch.device("cpu"))
        assert ratio.synthetic_rates == tuple(cond.tolist())
        assert len(ratio.synthetic_rates) == k
    else:
        assert ratio.synthetic_rates is None


@pytest.mark.parametrize("k", K)
def test_without_a_sampled_row_forced_acceptance_keeps_its_own_kernel(
    load, verifies, k
):
    """An all-greedy step, or a drafter without a sampled draft: unchanged,
    the exact-match forced kernel with the conditional rates; without forced
    acceptance the exact-match kernel."""
    rs, seen = verifies
    rates = rs.acceptance_length_to_rates(GOLDEN_AL[k], k)
    logits = torch.randn(2 * (k + 1), VOCAB_SIZE)
    for sampling, lossless in (
        (_sampling(rs, [0.0, 0.0]), _Lossless(load)),
        (_sampling(rs, [1.0, 0.0]), None),
    ):
        rs.RejectionSampler(rates).verify(
            _metadata(2, k), logits, sampling, _bonus_sampler(2), lossless
        )
    assert len(seen["synthetic"].calls) == 2
    for grid, args, _ in seen["synthetic"].calls:
        assert grid == (2,)
        assert args[9] is rs._get_synthetic_cond_rates(
            tuple(rates), torch.device("cpu")
        )
    rs.RejectionSampler(None).verify(
        _metadata(2, k), logits, _sampling(rs, [0.0, 0.0]), _bonus_sampler(2), None
    )
    assert len(seen["exact"].calls) == 1
    assert not seen["ratio"]


@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_the_sampler_warms_the_verify_it_will_launch(load, monkeypatch, forced):
    """`RejectionSampler.arm_ratio` builds the chain at the draft's forced
    acceptance, so no serving step compiles it, and its verifies hand the
    chain the same rates."""
    rs = load("atom.model_ops.rejection_sampler")
    k = 4
    rates = rs.acceptance_length_to_rates(GOLDEN_AL[k], k) if forced else None
    sampler = rs.RejectionSampler(rates)
    warmed = []
    monkeypatch.setattr(rs, "warmup_ratio_verify", lambda *args: warmed.append(args))
    # The scratch's layout asks the GPU target: a stand-in on the CPU job.
    monkeypatch.setattr(
        rs,
        "ratio_verify_scratch",
        lambda *args: SimpleNamespace(work=SimpleNamespace(renorm=None)),
    )
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    rates = [0.5, 0.25, 0.0625, 0.0] if forced else None
    config = SimpleNamespace(
        synthetic_acceptance_rates=rates,
        block_drafter_profile=SimpleNamespace(draft_block_has_anchor=False),
    )
    _, draft = arm(load, monkeypatch, config, k)
    expected = (0.5, 0.5, 0.25, 0.0) if forced else None
    assert draft.ratio_spec.synthetic_rates == expected
    num_q_candidates = int(draft.q_store.ids.shape[1])
    sampler.arm_ratio(
        MAX_BS,
        k,
        VOCAB_SIZE,
        torch.bfloat16,
        "cpu",
        draft.ratio_spec,
        num_q_candidates=num_q_candidates,
    )
    ((steps, vocab_size, width, dtype, scratch, block, shards, synthetic),) = warmed
    assert (steps, vocab_size, width, dtype, block, shards) == (
        k,
        VOCAB_SIZE,
        num_q_candidates,
        torch.bfloat16,
        False,
        (1,),
    )
    assert scratch is sampler._ratio_scratch
    assert synthetic is draft.ratio_spec.synthetic_rates
    launched = []
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: launched.append(args))
    sampler.verify(
        _metadata(2, k),
        torch.randn(2 * (k + 1), VOCAB_SIZE).to(torch.bfloat16),
        _sampling(rs, [1.0, 1.0]),
        _bonus_sampler(2),
        draft,
    )
    ((*_, ratio, _steps),) = launched
    assert ratio.synthetic_rates is synthetic
