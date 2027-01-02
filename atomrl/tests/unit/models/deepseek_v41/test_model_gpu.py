# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The whole tiny model on one GPU, forward and backward: with its own arithmetic, and with the fused
kernels and the bf16 GEMMs in place of it. The GPU takes the CPU's top-k picks (indexer, candidate
blocks, router): one that a rounding flips changes the output by more than any rounding does.
"""

import re

import pytest
import torch
from atomrl.models.deepseek_v41 import ops
from atomrl.models.deepseek_v41.model import QuantPoints

from tests.unit.models.deepseek_v41.test_lora import _ids, _model

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]

SWITCHES = ("SPARSE_ATTENTION_KERNEL", "MHC_KERNEL", "BF16_GEMM")


def _run(monkeypatch, device, on=(), picks=None):
    """(logits, gradients, top-k picks), with the picks of an earlier run when given."""
    for name in SWITCHES:
        monkeypatch.setattr(ops, name, name in on)
    real, taken, given = ops.topk, [], iter(picks or ())

    def topk(x, k, dim=-1, sorted=True):
        if picks is None:
            top = real(x, k, dim=dim, sorted=sorted)
        else:
            indices = next(given).to(x.device)
            top = torch.return_types.topk((x.gather(dim, indices), indices))
        taken.append(top.indices.cpu())
        return top

    monkeypatch.setattr(ops, "topk", topk)
    model, ids = _model(QuantPoints.none()).to(device), _ids(1).to(device)
    logits = model(ids)
    g = torch.Generator().manual_seed(2)
    logits.backward(torch.randn(logits.shape, generator=g).to(device))
    grads = {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}
    monkeypatch.setattr(ops, "topk", real)
    return logits.detach().cpu(), grads, taken


def _relative(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


@pytest.fixture(scope="module")
def on_cpu():
    with pytest.MonkeyPatch.context() as patch:
        return _run(patch, "cpu")


@pytest.mark.parametrize(
    "on",
    [(), *((name,) for name in SWITCHES), SWITCHES],
    ids=lambda on: "+".join(on) or "none",
)
def test_the_model_on_a_gpu_is_the_one_on_the_cpu(monkeypatch, on_cpu, on):
    want, want_grads, picks = on_cpu
    got, got_grads, taken = _run(monkeypatch, "cuda", on, picks)

    assert len(taken) == len(picks) > 0
    assert got.dtype == want.dtype and torch.isfinite(got).all()
    assert got_grads.keys() == want_grads.keys()
    assert _relative(got, want) < 2e-2
    # One parameter over all layers at once: a layer's few mHC scales and biases sum terms that
    # nearly cancel, so on their own their error says little.
    kinds = {}
    for name, grad in want_grads.items():
        kind = re.sub(r"^layers\.\d+\.|(?<=experts\.)\d+\.", "", name)
        kinds.setdefault(kind, []).append((got_grads[name], grad))
    for kind, pairs in kinds.items():
        error = _relative(
            *(torch.cat([g.flatten() for g in side]) for side in zip(*pairs))
        )
        assert error < 5e-2, f"{kind}: {error:.2e}"
