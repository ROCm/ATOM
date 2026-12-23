# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The prefilled top-k buffers of fused shared experts, one per routing layout,
on the GPU-less CI (through `tests/aiter_stub.py`, the buffers on the CPU).

A target and its speculative draft can both fuse their shared expert into the
routed experts (LEGACY_AITER) with other layouts: DeepSeek-V4.1-Flash's target
routes top-6 of 384 experts, its DSpark draft top-3 of 128. With one buffer for
the process, the draft's (built second) replaced the target's, and the
target's routing then read the draft's columns and shared-expert id."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

TARGET = {"n_routed_experts": 384, "n_shared_experts": 1, "top_k": 6}
DRAFT = {"n_routed_experts": 128, "n_shared_experts": 1, "top_k": 3}


class _CpuTorch:
    """`torch` with the buffers' `device="cuda"` dropped."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*args, device=None, **kwargs):
        return torch.empty(*args, **kwargs)

    @staticmethod
    def tensor(*args, device=None, **kwargs):
        return torch.tensor(*args, **kwargs)


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        # `moe` reads its buffers through this same `topK`.
        moe = load("atom.model_ops.moe")
        yield SimpleNamespace(moe=moe, topK=load("atom.model_ops.topK"))


@pytest.fixture(scope="module")
def topK_module(modules):
    return modules.topK


@pytest.fixture
def topK(topK_module, monkeypatch):
    monkeypatch.setattr(topK_module, "torch", _CpuTorch())
    monkeypatch.setattr(
        topK_module, "get_forward_context", lambda: SimpleNamespace(context=None)
    )
    topK_module.init_aiter_topK_meta_data.cache_clear()
    yield topK_module
    topK_module.init_aiter_topK_meta_data.cache_clear()
    topK_module.aiter_topK_meta_data = None


def build(topK, layout):
    topK.init_aiter_topK_meta_data(**layout, tp_rank=0, tp_size=4, max_num_tokens=8)


def key(layout):
    return (layout["n_routed_experts"], layout["n_shared_experts"], layout["top_k"])


def test_a_later_layout_leaves_the_earlier_its_buffer(topK):
    build(topK, TARGET)
    build(topK, TARGET)  # every layer of the target asks
    build(topK, DRAFT)
    weights, ids = topK.topk_meta_rows(5, key(TARGET))
    assert ids.shape == (5, 7) and (ids[:, 6] == 384).all()
    assert weights.shape == (5, 7) and (weights[:, 6] == 1).all()
    weights, ids = topK.topk_meta_rows(5, key(DRAFT))
    assert ids.shape == (5, 4) and (ids[:, 3] == 128).all()
    # A reader without a layout keeps the buffer built last.
    assert topK.topk_meta_data()[1].shape == (8, 4)


@pytest.mark.parametrize("scoring", [None, "sigmoid"])
def test_topk_softmax_routes_each_layout_into_its_own_buffer(
    topK, monkeypatch, scoring
):
    """The layout comes from the gating width, so a target and a draft in one
    process each get their own columns and shared-expert id."""
    written = []

    def topk_softmax(topk_weights, topk_ids, *args):
        written.append(topk_ids)
        topk_ids.copy_(torch.arange(topk_ids.shape[1], dtype=torch.int32))

    monkeypatch.setattr(sys.modules["aiter"], "topk_softmax", topk_softmax)
    monkeypatch.setattr(topK, "triton_topk_softmax_rows", lambda *args: None)
    build(topK, TARGET)
    build(topK, DRAFT)
    scored = 0 if scoring is None else 1
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        gating = torch.randn(5, n_routed + scored)
        weights, ids = topK.rocm_aiter_topk_softmax_impl(
            gating,
            top_k,
            True,
            num_fused_shared_experts=1,
            fused_shared_experts_scoring_func=scoring,
        )
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert weights.shape == ids.shape
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert written[-1].shape == (5, top_k)
        assert written[-1].data_ptr() == ids.data_ptr()


def test_a_layout_not_built_is_refused_where_several_are(topK):
    build(topK, TARGET)
    build(topK, DRAFT)
    with pytest.raises(AssertionError, match="routing layout"):
        topK.topk_meta_rows(5, (256, 1, 8))


def test_a_single_layout_serves_every_reader_as_before(topK):
    build(topK, TARGET)
    _, ids = topK.topk_meta_rows(5, (256, 1, 8))
    assert ids.shape == (5, 7) and (ids[:, 6] == 384).all()


def test_a_buffer_set_directly_serves_every_layout(topK):
    weights, ids = torch.zeros(8, 7), torch.zeros(8, 7, dtype=torch.int32)
    topK.aiter_topK_meta_data = (weights, ids)
    assert topK.topk_meta_data(key(TARGET))[1] is ids
    assert topK.topk_meta_rows(3, key(DRAFT))[1].shape == (3, 7)


def test_gathered_rows_take_their_layers_shared_ids(topK):
    from atom.model_ops.fused_moe.expert_layout import SharedExpertMode

    build(topK, TARGET)
    build(topK, DRAFT)
    layer = SimpleNamespace(
        expert_layout=SimpleNamespace(
            mode=SharedExpertMode.LEGACY_AITER, num_routed=384
        ),
        num_fused_shared_experts=1,
        top_k=6,
    )
    topk_ids = torch.zeros(4, 7, dtype=torch.int32)
    topk_ids[:, 6] = -7
    topK.reassign_gathered_shared_ids(layer, topk_ids)
    assert (topk_ids[:, 6] == 384).all()


def _routed_ids(weights, ids):
    """Stands in for a routing kernel: the routed columns it is handed get
    ids 0..top_k-1, in place."""
    ids.copy_(torch.arange(ids.shape[1], dtype=torch.int32))


@pytest.mark.parametrize("scoring", ["sigmoid", "sqrtsoftplus"])
def test_select_experts_routes_each_layout_into_its_own_buffer(
    modules, topK, monkeypatch, scoring
):
    """The route a DeepSeek-V4.1 target takes on text steps (sqrtsoftplus,
    one fused shared expert): its layout comes from the logits' width."""
    moe = modules.moe
    monkeypatch.setattr(
        moe, "topk_gating", lambda weights, ids, *a, **kw: _routed_ids(weights, ids)
    )
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: None)
    build(topK, TARGET)
    build(topK, DRAFT)
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        weights, ids = moe.FusedMoE.select_experts(
            hidden_states=None,
            router_logits=torch.randn(5, n_routed),
            top_k=top_k,
            use_grouped_topk=False,
            renormalize=True,
            scoring_func=scoring,
            num_routing_experts=n_routed,
            num_fused_shared_experts=1,
        )
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert weights.shape == ids.shape


@pytest.mark.parametrize("biased", [False, True])
def test_grouped_topk_routes_each_layout_into_its_own_buffer(topK, monkeypatch, biased):
    aiter = sys.modules["aiter"]
    if biased:
        kernel, impl = "biased_grouped_topk", topK.rocm_aiter_biased_grouped_topk_impl
        args = lambda n: (torch.randn(5, n), torch.zeros(n))
        monkeypatch.setattr(
            aiter, kernel, lambda g, b, w, i, *a: _routed_ids(w, i), raising=False
        )
    else:
        kernel, impl = "grouped_topk", topK.rocm_aiter_grouped_topk_impl
        args = lambda n: (torch.randn(5, n),)
        monkeypatch.setattr(
            aiter, kernel, lambda g, w, i, *a: _routed_ids(w, i), raising=False
        )
    build(topK, TARGET)
    build(topK, DRAFT)
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        weights, ids = impl(
            *args(n_routed), 1, 1, True, top_k, num_fused_shared_experts=1
        )
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert weights.shape == ids.shape


@pytest.mark.parametrize("biased", [False, True])
def test_grouped_topk_fakes_take_each_layouts_shape(topK, biased):
    """A fake returns fresh tensors, so only its layout's shape can show."""
    build(topK, TARGET)
    build(topK, DRAFT)
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        gating = torch.randn(5, n_routed)
        if biased:
            fake = topK.rocm_aiter_biased_grouped_topk_fake
            weights, ids = fake(gating, torch.zeros(n_routed), 1, 1, True, top_k,
                                num_fused_shared_experts=1)  # fmt: skip
        else:
            fake = topK.rocm_aiter_grouped_topk_fake
            weights, ids = fake(gating, 1, 1, True, top_k, num_fused_shared_experts=1)
        assert ids.shape == weights.shape == (5, top_k + 1)
