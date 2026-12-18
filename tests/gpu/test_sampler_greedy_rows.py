# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Greedy correction preserves tokens without a device-to-host mask decision."""

import numpy as np
import pytest
import torch

from atom.model_ops import sampler
from atom.sampling_params import SAMPLER_EPS, is_greedy


def _torch_topk_select(probs, k, *, tie):
    assert k == 1 and tie == "low"
    return None, probs.argmax(-1, keepdim=True).to(torch.int32)


@pytest.mark.parametrize(
    "num_tokens,vocab_size", [(1, 8), (4, 16), (17, 61), (64, 129)]
)
@pytest.mark.parametrize("frac", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("column", [False, True])
def test_greedy_correction_preserves_sampled_tokens(
    monkeypatch, num_tokens, vocab_size, frac, column
):
    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    probs = torch.rand(
        num_tokens, vocab_size, generator=torch.Generator().manual_seed(31)
    )
    temperatures = torch.ones(num_tokens)
    # Scattered zero-temperature tokens, not just a prefix.
    temperatures[torch.randperm(num_tokens)[: int(num_tokens * frac)]] = 0
    sampled = torch.full(
        (num_tokens, 1) if column else (num_tokens,), -1, dtype=torch.long
    )
    got = sampler._apply_greedy_tokens(probs, temperatures, sampled)
    expected = torch.tensor(
        [
            int(probs[token].argmax()) if temperatures[token] == 0 else -1
            for token in range(num_tokens)
        ],
        dtype=torch.int32,
    )
    assert got.shape == (num_tokens,) and got.dtype == torch.int32
    assert torch.equal(got, expected)
    assert (sampled == -1).all()  # Caller-owned sampled results are not mutated.


def _noise_picks_the_high_tie(logits, temperatures):
    """Stand-in for the Gumbel sample: on an exact tie it may land on either id."""
    return torch.full((logits.shape[0],), 5, dtype=torch.int)


@pytest.mark.parametrize("filters", [(None, None), (None, 0.9)])
def test_all_greedy_batch_takes_the_low_tie_whatever_its_filters(monkeypatch, filters):
    # Temperatures as the runner hands them over: clamped to SAMPLER_EPS.
    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    instance = sampler.Sampler()
    monkeypatch.setattr(instance, "_temperature_sample", _noise_picks_the_high_tie)
    logits = torch.zeros(3, 8)
    logits[:, 2] = logits[:, 5] = 1.0
    temperatures = torch.full((3,), sampler.SAMPLER_EPS)
    got = instance(logits, temperatures, *filters, all_greedy=True)
    assert got.tolist() == [2, 2, 2]


def test_mixed_batch_greedy_tokens_take_the_low_tie(monkeypatch):
    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    instance = sampler.Sampler()
    monkeypatch.setattr(instance, "_temperature_sample", _noise_picks_the_high_tie)
    logits = torch.zeros(4, 8)
    logits[:, 2] = logits[:, 5] = 1.0
    temperatures = torch.tensor([sampler.SAMPLER_EPS, 0.7, sampler.SAMPLER_EPS, 1.0])
    got = instance(logits, temperatures, None, None, all_greedy=False)
    assert got.tolist() == [2, 5, 2, 5]


@pytest.mark.parametrize("path", ["aiter", "native"])
@pytest.mark.parametrize("greedy", ["none", "mixed", "all"])
def test_gpu_sampling_greedy_tokens_and_no_mask_readback(path, greedy):
    # Real reducers and samplers. One-hot stochastic tokens make their expected
    # samples exact without depending on RNG state; greedy tokens have ties.
    num_tokens, vocab_size = 8, 4096
    probs = torch.zeros(num_tokens, vocab_size, device="cuda")
    probs[:, 7] = 1
    temperatures = torch.ones(num_tokens, device="cuda")
    indices = {"none": [], "mixed": [1, 4, 6], "all": list(range(num_tokens))}[greedy]
    for token in indices:
        temperatures[token] = 0
        probs[token, 3] = 1
    probs /= probs.sum(-1, keepdim=True)
    expected = torch.full((num_tokens,), 7, dtype=torch.int32, device="cuda")
    for token in indices:
        expected[token] = 3
    top_ps = torch.ones(num_tokens, device="cuda")  # Avoid independent scalar .item().
    instance = sampler.Sampler()

    def run():
        if path == "aiter":
            return instance._aiter_sample(
                probs, None, top_ps, False, True, temperatures
            )
        return instance._native_sample(probs, None, top_ps, temperatures)

    run()  # Compile before measuring.
    torch.cuda.synchronize()
    # Both checks read CPU op names alone, which every image's profiler records
    # (tests/gpu_profiler_env.py).
    cpu_only = [torch.profiler.ProfilerActivity.CPU]
    with torch.profiler.profile(activities=cpu_only) as profile:
        result = run()
    assert result.shape == (num_tokens,) and result.dtype == torch.int32
    assert torch.equal(result, expected)
    names = {event.key for event in profile.key_averages()}
    assert not names.intersection({"aten::is_nonzero", "aten::nonzero"})
    # RNG/sampling internals can extract their own scalar values. The greedy
    # correction itself must not extract any scalar, even for an empty mask.
    with torch.profiler.profile(activities=cpu_only) as correction_profile:
        sampler._apply_greedy_tokens(probs, temperatures, result)
    correction_names = {event.key for event in correction_profile.key_averages()}
    assert not correction_names.intersection(
        {"aten::is_nonzero", "aten::nonzero", "aten::item", "aten::_local_scalar_dense"}
    )


def _no_topk_select(*_args, **_kwargs):
    raise AssertionError("no greedy token: the argmax must not run")


@pytest.mark.parametrize("column", [False, True])
def test_no_greedy_token_skips_the_correction(monkeypatch, column):
    monkeypatch.setattr(sampler, "topk_select", _no_topk_select)
    num_tokens = 5
    probs = torch.rand(num_tokens, 16)
    temperatures = torch.full((num_tokens,), 0.7)
    sampled = torch.arange(num_tokens, dtype=torch.long)
    if column:
        sampled = sampled.view(num_tokens, 1)
    got = sampler._apply_greedy_tokens(probs, temperatures, sampled, any_greedy=False)
    assert got.shape == (num_tokens,) and got.dtype == torch.int32
    assert got.tolist() == list(range(num_tokens))


@pytest.mark.parametrize("filters", [(None, None), (None, 0.9), (4, None)])
def test_a_batch_without_greedy_tokens_samples_the_same_either_way(
    monkeypatch, filters
):
    """``any_greedy=False`` drops only work whose result nobody keeps."""
    monkeypatch.setattr(sampler, "AITER_TOPK_TOPP_AVAILABLE", False)
    monkeypatch.setattr(sampler.warnings, "warn", lambda *a, **k: None)
    instance = sampler.Sampler()
    monkeypatch.setattr(instance, "_temperature_sample", _noise_picks_the_high_tie)
    logits = torch.randn(6, 32, generator=torch.Generator().manual_seed(7))
    temperatures = torch.tensor([0.5, 0.7, 1.0, 1.3, 0.9, 0.6])

    def run(any_greedy):
        torch.manual_seed(11)
        return instance(
            logits, temperatures, *filters, all_greedy=False, any_greedy=any_greedy
        )

    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    expected = run(True)
    monkeypatch.setattr(sampler, "topk_select", _no_topk_select)
    got = run(False)
    assert got.dtype == expected.dtype == torch.int32
    assert torch.equal(got, expected)


def test_verification_tokens_pass_any_greedy_through(monkeypatch):
    monkeypatch.setattr(sampler, "topk_select", _no_topk_select)
    instance = sampler.Sampler()
    seen = {}

    def forward(*_args, **kwargs):
        seen.update(kwargs)
        return torch.zeros(3, dtype=torch.int32)

    monkeypatch.setattr(instance, "forward", forward)
    instance.sample_verification_tokens(
        torch.zeros(3, 8),
        torch.tensor([1, 3]),
        torch.tensor([0.7, 0.9]),
        None,
        None,
        any_greedy=False,
    )
    assert seen["any_greedy"] is False


def _boundary_temperatures():
    """Requested fp32 temperatures around `SAMPLER_EPS`: 0, the smallest
    subnormal, inside (0, eps], eps's fp32 neighbours and eps itself, and two
    sampled ones."""
    eps = np.float32(SAMPLER_EPS)
    return np.array(
        [
            0.0,
            np.nextafter(np.float32(0), np.float32(1)),
            1e-12,
            np.nextafter(eps, np.float32(0)),
            eps,
            np.nextafter(eps, np.float32(1)),
            1e-6,
            1.0,
        ],
        dtype=np.float32,
    )


def test_host_and_kernels_take_one_greedy_test_around_the_clamp():
    # `prepare_sample` judges the requested temperatures and clamps a copy;
    # the sampler and every verify kernel judge the clamped copy.
    raw = _boundary_temperatures()
    clamped = np.maximum(raw, SAMPLER_EPS).astype(np.float32)
    host = is_greedy(raw)
    assert host.tolist() == [True] * 5 + [False] * 3
    assert (is_greedy(clamped) == host).all()
    assert torch.equal(is_greedy(torch.from_numpy(clamped)), torch.from_numpy(host))
    # a kernel's ``sampled = T > SAMPLER_EPS`` on the fp32 clamped value
    kernel_sampled = torch.from_numpy(clamped) > torch.tensor(
        SAMPLER_EPS, dtype=torch.float32
    )
    assert torch.equal(kernel_sampled, ~torch.from_numpy(host))


def test_a_batch_inside_the_clamp_takes_the_greedy_fast_path_alike(monkeypatch):
    # Requests at (0, SAMPLER_EPS]: the whole batch is greedy by the host's
    # test, and the fast path picks what the per-token correction picks.
    monkeypatch.setattr(sampler, "topk_select", _torch_topk_select)
    instance = sampler.Sampler()
    monkeypatch.setattr(instance, "_temperature_sample", _noise_picks_the_high_tie)
    raw = _boundary_temperatures()[:5]
    assert not (raw == 0).all() and is_greedy(raw).all()
    clamped = torch.from_numpy(np.maximum(raw, SAMPLER_EPS).astype(np.float32))
    logits = torch.zeros(len(raw), 8)
    logits[:, 2] = logits[:, 5] = 1.0
    fast = instance(logits, clamped, None, None, all_greedy=True)
    per_token = instance(logits, clamped, None, None, all_greedy=False)
    assert fast.tolist() == per_token.tolist() == [2] * len(raw)
