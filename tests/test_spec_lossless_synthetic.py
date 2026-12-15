# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Lossless DSpark sampling (``ATOM_SPEC_LOSSLESS_SAMPLING``) together with a
forced acceptance length (``--spec-decode-acceptance-length``).

An InferenceX AgentX throughput run sets both: the flag is what makes the
connector read an ATOM DSpark run as a probabilistic draft (and so pick the
probabilistic golden curve), and the curve's acceptance length is injected
through the flag. The engine must start with both, keep each request's
sampling, the sampled draft and the probability-ratio verify (their cost is
what the run measures), and take only the accept count from the forced
schedule.

These run on the CPU job under the AITER / Triton stand-ins: arming, request
admission, and which verify `rejection_sample` dispatches to. The verify's
decisions themselves are `test_ratio_verify.py`'s (the production kernels,
against the fp64 reference).
"""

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

# The Kimi-K3.1-Pro DSpark golden acceptance lengths (thinking on) by draft
# length, which InferenceX injects for AgentX throughput points.
GOLDEN_AL = {1: 1.852, 2: 2.522, 3: 3.006, 4: 3.363, 5: 3.671, 6: 3.831, 7: 3.957}
K = sorted(GOLDEN_AL)
MAX_BS = 4
VOCAB = 64
# A sampled request, as an InferenceX client sends it.
SAMPLED = {"temperature": 0.8, "top_k": 40, "top_p": 0.95}
GREEDY = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}


class _LosslessDraft:
    """A DSpark draft flavor with a sampled draft (`supports_lossless_draft`)."""

    supports_lossless_draft = True
    lossless_block_verify = False
    vocab_size = VOCAB

    def __init__(self):
        self.markov_head = SimpleNamespace(
            markov_w1=nn.Embedding(VOCAB, 8), markov_w2=nn.Embedding(VOCAB, 8)
        )
        self.draft_sampling = None


@pytest.fixture
def load():
    """`importlib.import_module` against the stand-ins on the CPU job."""
    with atom_without_aiter() as load:
        yield load


def speculative_config(k, length=None, method="dspark"):
    """The `SpeculativeConfig` `EngineArgs` builds from ``--method`` /
    ``--num-speculative-tokens`` / ``--spec-decode-acceptance-length``."""
    return SpeculativeConfig(
        method=method,
        num_speculative_tokens=k,
        synthetic_acceptance_length=length,
        draft_model_hf_config=LlamaConfig(),
    )


def arm(load, monkeypatch, spec, k):
    """`DSparkLossless.arm` on a DSpark drafter of ``k`` draft tokens:
    ``(module, armed state or None)``."""
    lossless = load("atom.spec_decode.dspark_lossless")
    # CPU stand-ins for the checks that ask the GPU build.
    monkeypatch.setattr(lossless, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(lossless, "markov_weights_unsupported", lambda w1, w2: None)
    monkeypatch.setattr(lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    drafter = SimpleNamespace(
        config=SimpleNamespace(
            max_num_seqs=MAX_BS,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            kv_transfer_config={},
            enable_rapidserve=False,
            disagg_is_decode=False,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=spec,
        draft_tokens_per_seq=k,
        mtp_k=k,
        model=_LosslessDraft(),
        device=torch.device("cpu"),
        runner=SimpleNamespace(rank=0),
        metadata_buffers={},
    )
    return lossless, lossless.DSparkLossless.arm(drafter)


# ---- arming -----------------------------------------------------------------


@pytest.mark.parametrize("k", K)
def test_lossless_sampling_arms_with_an_injected_acceptance_length(
    load, monkeypatch, k
):
    """The InferenceX K3.1 configuration: the flag, ``--method dspark`` and
    the golden AL for ``k`` draft tokens. The engine starts, armed (the two
    were refused together before)."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    spec = speculative_config(k, GOLDEN_AL[k])
    assert len(spec.synthetic_acceptance_rates) == k
    lossless, armed = arm(load, monkeypatch, spec, k)
    assert isinstance(armed, lossless.DSparkLossless)
    # What it hands the verify is the ratio verify's input, by the token rule.
    ratio = armed.verify_inputs(1, torch.ones(1), None, None)
    assert ratio.block is False and ratio.q is armed.q_store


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


# ---- request admission ----------------------------------------------------------


@pytest.mark.parametrize(
    "method, flag, forced, greedy",
    [
        # Forced acceptance with a sampling draft: requests keep their sampling.
        ("dspark", True, True, False),
        # Forced acceptance with a greedy draft: admitted greedy, as before.
        ("dspark", False, True, True),
        ("mtp", True, True, True),
        ("mtp", False, True, True),
        # Real acceptance: nothing is overridden.
        ("dspark", True, False, False),
        ("dspark", False, False, False),
        ("mtp", True, False, False),
        ("mtp", False, False, False),
    ],
)
def test_forced_acceptance_forces_greedy_only_where_the_draft_is_greedy(
    load, monkeypatch, method, flag, forced, greedy
):
    """`SpeculativeConfig.synthetic_forces_greedy` over method x flag x forced
    acceptance; a non-DSpark method (MTP) keeps its behavior."""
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


@pytest.mark.parametrize("k", K)
def test_the_engine_keeps_a_sampled_request_where_the_draft_samples(
    load, monkeypatch, k
):
    """The InferenceX K3.1 run: `LLMEngine` no longer admits every request
    greedy, so the sampled draft and the ratio verify see the request's own
    temperature / top-k / top-p."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    assert _admitted(speculative_config(k, GOLDEN_AL[k])) == SAMPLED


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
    monkeypatch.setattr(rs, "_ratio_sample", lambda *args: seen["ratio"].append(args))
    monkeypatch.setattr(rs, "rejection_synthetic_sample_kernel", seen["synthetic"])
    monkeypatch.setattr(rs, "rejection_greedy_sample_kernel", seen["exact"])
    monkeypatch.setattr(
        rs,
        "topk_select",
        lambda logits, k, **_: (None, logits.argmax(-1, keepdim=True).int()),
    )
    return rs, seen


def _verify_args(batch, k):
    rows = batch * k
    return {
        "input_ids": torch.zeros(rows + batch, dtype=torch.int32),
        "target_logits_indices": torch.arange(rows),
        "num_spec_steps": k,
        "cu_num_draft_tokens": torch.arange(k, rows + 1, k, dtype=torch.int32),
        "target_logits": torch.randn(rows, VOCAB),
        "bonus_token_ids": torch.zeros(batch, 1, dtype=torch.int32),
        "bonus_logits_indices": torch.arange(k, (k + 1) * batch, k + 1),
    }


def _ratio(load, batch, temperatures):
    """A drafter's `RatioVerifyInputs` for ``batch`` requests."""
    rv = load("atom.model_ops.spec_sampling.ratio_verify")
    store = load("atom.model_ops.spec_sampling.sparse_q_store")
    return rv.RatioVerifyInputs(
        store.SparseQStore.allocate(batch, 8, "cpu"),
        torch.zeros(batch, dtype=torch.int32),
        3,
        temperatures,
        None,
        None,
    )


@pytest.mark.parametrize("k", K)
@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
@pytest.mark.parametrize(
    "temperatures",
    [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]],
    ids=["sampled", "mixed", "greedy"],
)
def test_a_lossless_verify_stays_the_ratio_verify_under_forced_acceptance(
    load, verifies, k, forced, temperatures
):
    """With the drafter's ratio inputs the step verifies by the probability
    ratio, forced acceptance or not; forced, it carries the conditional rates
    (`_ratio_accept_kernel`'s SYNTHETIC), never the exact-match forced
    kernel. (The runner hands ratio inputs only to a step with a sampled row;
    a greedy row in it is the ratio kernel's too.)"""
    rs, seen = verifies
    rates = tuple(rs.acceptance_length_to_rates(GOLDEN_AL[k], k)) if forced else None
    ratio = _ratio(load, 2, torch.tensor(temperatures))
    out, verdict = rs.rejection_sample(
        **_verify_args(2, k), ratio=ratio, synthetic_acceptance_rates=rates
    )
    assert out.shape == (2, k + 1) and verdict.shape == (3, 2)
    assert not seen["synthetic"].calls and not seen["exact"].calls
    ((*_, passed_ratio, _bonus, _bonus_rows, steps, synthetic),) = seen["ratio"]
    assert passed_ratio is ratio and steps == k
    if forced:
        expected = rs._get_synthetic_cond_rates(rates, torch.device("cpu"))
        assert synthetic is expected and synthetic.dtype == torch.float32
        assert synthetic.numel() == k
    else:
        assert synthetic is None


@pytest.mark.parametrize("k", K)
def test_without_a_lossless_draft_forced_acceptance_keeps_its_own_kernel(
    load, verifies, k
):
    """No ratio inputs (a greedy draft, or an all-greedy step): unchanged, the
    exact-match forced kernel with the conditional rates; without forced
    acceptance the exact-match kernel."""
    rs, seen = verifies
    rates = tuple(rs.acceptance_length_to_rates(GOLDEN_AL[k], k))
    rs.rejection_sample(
        **_verify_args(2, k), ratio=None, synthetic_acceptance_rates=rates
    )
    ((grid, args, _),) = seen["synthetic"].calls
    assert grid == (2,)
    assert args[9] is rs._get_synthetic_cond_rates(rates, torch.device("cpu"))
    rs.rejection_sample(**_verify_args(2, k), ratio=None)
    assert len(seen["exact"].calls) == 1
    assert not seen["ratio"]


@pytest.mark.parametrize("forced", [False, True], ids=["real-AL", "forced-AL"])
def test_the_sampler_warms_the_verify_it_will_launch(load, monkeypatch, forced):
    """`RejectionSampler.arm_ratio` compiles the SYNTHETIC variant where the
    sampler forces acceptance, so no serving step compiles it, and `forward`
    hands the verify the same rates."""
    rs = load("atom.model_ops.rejection_sampler")
    sq = load("atom.model_ops.spec_sampling.sparse_q_store")
    monkeypatch.setattr(sq, "Q_WIDTH", 8)
    k = 4
    rates = rs.acceptance_length_to_rates(GOLDEN_AL[k], k) if forced else None
    sampler = rs.RejectionSampler(rates)
    warmed = []
    monkeypatch.setattr(rs, "warmup_ratio_verify", lambda *args: warmed.append(args))
    sampler.arm_ratio(MAX_BS, k, VOCAB, torch.bfloat16, "cpu")
    ((steps, vocab, width, dtype, scratch, block, synthetic),) = warmed
    assert (steps, vocab, width, dtype, block) == (k, VOCAB, 8, torch.bfloat16, False)
    assert scratch is sampler._ratio_scratch
    launched = []
    monkeypatch.setattr(rs, "_ratio_sample", lambda *args: launched.append(args))
    args = _verify_args(2, k)
    metadata = SimpleNamespace(
        input_ids=args["input_ids"],
        target_logits_indices=args["target_logits_indices"],
        num_spec_steps=k,
        cu_num_draft_tokens=args["cu_num_draft_tokens"],
        bonus_logits_indices=args["bonus_logits_indices"],
    )
    sampler.forward(
        metadata,
        args["target_logits"].to(torch.bfloat16),
        args["bonus_token_ids"],
        ratio=_ratio(load, 2, torch.ones(2)),
    )
    ((*_, served),) = launched
    if forced:
        assert synthetic is not None and served is synthetic
        assert sampler._synthetic_step == 1
    else:
        assert served is None and synthetic is None
