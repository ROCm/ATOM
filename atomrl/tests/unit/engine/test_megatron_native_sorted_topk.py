# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""megatron_cfg.moe_router_sorted_topk: no-grad forwards sort the router's top-k too."""

from __future__ import annotations

import inspect

import pytest
import torch
from atomrl.engine.training import megatron_native_engine as eng
from atomrl.workers.actor_worker import AtomActorWorker


@pytest.fixture
def router(monkeypatch):
    mod = pytest.importorskip(
        "megatron.core.transformer.moe.router", exc_type=ImportError
    )
    original = getattr(
        mod.topk_routing_with_score_function,
        "_atomrl_unsorted",
        mod.topk_routing_with_score_function,
    )
    monkeypatch.setattr(mod, "topk_routing_with_score_function", original)
    return mod


def _route(mod, monkeypatch, logits):
    """Route ``logits`` through the router's function; return its output and topk's ``sorted``."""
    seen = []
    real = torch.topk

    def topk(*args, **kwargs):
        seen.append(kwargs.get("sorted"))
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "topk", topk)
    try:
        out = mod.topk_routing_with_score_function(logits, 2, score_function="softmax")
    finally:
        monkeypatch.setattr(torch, "topk", real)
    return out, seen


def test_no_grad_routing_sorts_its_topk(router, monkeypatch) -> None:
    logits = torch.randn(
        6, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        (unsorted_probs, unsorted_map), seen = _route(router, monkeypatch, logits)
    assert seen == [False]
    eng._sort_router_topk()
    with torch.no_grad():
        (probs, routing_map), seen = _route(router, monkeypatch, logits)
    assert seen == [True]
    assert not probs.requires_grad and probs.grad_fn is None
    assert torch.equal(routing_map, unsorted_map)
    assert torch.allclose(probs, unsorted_probs)


def test_training_routing_is_unchanged(router, monkeypatch) -> None:
    eng._sort_router_topk()
    logits = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    (probs, _), seen = _route(router, monkeypatch, logits)
    assert seen == [True]
    probs.sum().backward()
    assert logits.grad is not None


def test_installs_once(router) -> None:
    eng._sort_router_topk()
    first = router.topk_routing_with_score_function
    eng._sort_router_topk()
    assert router.topk_routing_with_score_function is first


def test_engine_and_actor_wire_the_option() -> None:
    init = inspect.getsource(eng.MegatronNativeEngine.initialize)
    assert (
        'if ec.get("moe_router_sorted_topk"):' in init and "_sort_router_topk()" in init
    )
    assert '"moe_router_sorted_topk": meg_cfg.get("moe_router_sorted_topk", False)' in (
        inspect.getsource(AtomActorWorker)
    )
