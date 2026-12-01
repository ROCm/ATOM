# SPDX-License-Identifier: MIT
"""Disabled top-k rows retain their distribution in the AITER-only k path."""

from types import SimpleNamespace

import pytest
import torch

sampler = pytest.importorskip("atom.model_ops.sampler", exc_type=ImportError)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("disabled_k", [-1, 0])
@pytest.mark.parametrize("representation", ["scalar", "singleton", "per_row"])
@pytest.mark.parametrize("greedy", [False, True])
def test_topk_only_preserves_disabled_rows(
    monkeypatch, disabled_k, representation, greedy
):
    vocab_size = 129280
    torch.manual_seed(3967)
    logits = torch.randn(2, vocab_size, device="cuda")
    temperatures = torch.tensor(
        [sampler.SAMPLER_EPS if greedy else 1.0, 0.7], device="cuda"
    )
    if representation == "scalar":
        top_ks = disabled_k
    elif representation == "singleton":
        top_ks = torch.tensor([disabled_k], dtype=torch.int32, device="cuda")
    else:
        top_ks = torch.tensor([disabled_k, 40], dtype=torch.int32, device="cuda")
    original_ks = top_ks.clone() if isinstance(top_ks, torch.Tensor) else top_ks
    renorm = sampler.aiter_ops.top_k_renorm_probs
    outputs = []

    def check_renorm(probs, k_tensor, k_scalar):
        result = renorm(probs, k_tensor, k_scalar)
        reference = probs.clone()
        if representation == "per_row":
            pivot = probs[1].topk(40).values[-1]
            reference[1].masked_fill_(probs[1] < pivot, 0)
            reference[1] /= reference[1].sum()
        # Check before multinomial so a regression reports an assertion instead
        # of poisoning the GPU context by sampling an all-zero row.
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(result.sum(-1), torch.ones_like(temperatures))
        outputs.append(result)
        return result

    monkeypatch.setattr(sampler, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(
        sampler, "aiter_ops", SimpleNamespace(top_k_renorm_probs=check_renorm)
    )
    tokens = sampler.Sampler()(
        logits, temperatures, top_ks, None, all_greedy=False, any_greedy=greedy
    )
    torch.cuda.synchronize()
    assert len(outputs) == 1
    assert tokens.shape == (2,) and tokens.dtype == torch.int32
    assert ((tokens >= 0) & (tokens < vocab_size)).all()
    assert (outputs[0].gather(1, tokens.long().unsqueeze(-1)) > 0).all()
    if greedy:
        assert tokens[0] == logits[0].argmax()
    if isinstance(top_ks, torch.Tensor):
        assert torch.equal(top_ks, original_ks)
    else:
        assert top_ks == original_ks
