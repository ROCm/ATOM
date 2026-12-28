# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_K3_FUSED_LAUNCHES against the launches it replaces: AITER's routes bit
for bit on the same logits, the GEMMs' and the norm's error against float64."""

import pytest
import torch
from aiter import biased_grouped_topk
from aiter.tuned_gemm import tgemm

from atom.model_ops.layernorm import rmsnorm2d_fwd
from atom.model_ops.stream_gemm import _gfx950_256, fused

HIDDEN_SIZE, LATENT_SIZE, EPS = 7168, 3584, 1e-5
NUM_TOKENS = (1, 7, 16, 33, 63, 64, 77, 91, 98, 112, 126)

pytestmark = pytest.mark.skipif(not _gfx950_256(), reason="kernels for 256-CU gfx950")


def _bf16(*shape, scale=1.0):
    return torch.randn(*shape, device="cuda").mul_(scale).to(torch.bfloat16)


def _error(result, reference):
    return ((result.double() - reference).norm() / reference.norm()).item()


def _replayed(launch):
    """The outputs of ``launch`` after two replays of its graph."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = launch()
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    return outputs


@pytest.fixture(scope="module")
def weights():
    torch.manual_seed(7)
    front = _bf16(fused.NUM_EXPERTS + LATENT_SIZE, HIDDEN_SIZE, scale=0.02)
    bias = torch.randn(fused.NUM_EXPERTS, device="cuda") * 0.05
    return front, bias, _bf16(HIDDEN_SIZE, LATENT_SIZE, scale=0.02)


def _check_routes(front, bias, num_tokens, num_valid_tokens):
    hidden_states = _bf16(num_tokens, HIDDEN_SIZE)
    valid = torch.tensor([num_valid_tokens], dtype=torch.int32, device="cuda")
    router, down = front[: fused.NUM_EXPERTS], front[fused.NUM_EXPERTS :]

    def launch():
        return fused.route_and_project_down(
            hidden_states, router, down, bias, 1.0, valid
        )

    eager = launch()
    assert eager is not None
    logits, latent, topk_weights, topk_ids = eager
    want_weights = torch.empty_like(topk_weights)
    want_ids = torch.empty_like(topk_ids)
    biased_grouped_topk(logits, bias, want_weights, want_ids, 1, 1, True, 1.0, valid)
    torch.testing.assert_close(topk_ids, want_ids, rtol=0, atol=0)
    torch.testing.assert_close(topk_weights, want_weights, rtol=0, atol=0)
    for first, again in zip(eager, _replayed(launch)):
        assert torch.equal(first, again)
    return hidden_states, logits, latent


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_routes_and_projection(weights, num_tokens):
    front, bias, _ = weights
    x, logits, latent = _check_routes(front, bias, num_tokens, max(1, num_tokens - 2))
    for weight, result in (
        (front[: fused.NUM_EXPERTS], logits),
        (front[fused.NUM_EXPERTS :], latent),
    ):
        reference = x.double() @ weight.double().T
        separate = tgemm.mm(x, weight, None, otype=torch.bfloat16)
        assert _error(result, reference) <= 1.1 * _error(separate, reference)


@pytest.mark.parametrize("num_equal", (200, fused.NUM_EXPERTS))
def test_equal_scores_take_aiters_order(weights, num_equal):
    """More scores at the top than the candidates' slots hold: the slow path."""
    front, bias, _ = weights
    front, bias = front.clone(), torch.zeros_like(bias)
    front[:num_equal] = front[:1]
    bias[:num_equal] = 1.0  # above every sigmoid: these lead in each row
    _check_routes(front, bias, 63, 63)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_norm_and_projection(weights, num_tokens):
    up = weights[2]
    routed = _bf16(num_tokens, LATENT_SIZE, scale=3.0)
    gain = (1 + 0.1 * torch.randn(LATENT_SIZE, device="cuda")).to(torch.bfloat16)

    def launch():
        return fused.norm_and_project_up(routed, gain, EPS, up)

    result = launch()
    assert result is not None
    assert torch.equal(result, _replayed(launch))
    exact = routed.double()
    exact *= gain.double() / (exact.square().mean(1, keepdim=True) + EPS).sqrt()
    reference = exact @ up.double().T
    normed = rmsnorm2d_fwd(routed, gain, EPS, use_model_sensitive_rmsnorm=0)
    separate = tgemm.mm(normed, up, None, otype=torch.bfloat16)
    assert _error(result, reference) <= 1.1 * _error(separate, reference)
