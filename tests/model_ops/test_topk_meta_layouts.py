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
        # Readers bind `topK` symbols at import time, so load them under the
        # same stubbed `atom.model_ops.topK`.
        moe = load("atom.model_ops.moe")
        v41_moe = load("atom.models.deepseek_v41.moe")
        v4 = load("atom.models.deepseek_v4")
        rtp_topk_compat = load("atom.plugin.rtpllm.utils.topk_compat")
        yield SimpleNamespace(
            moe=moe,
            v41_moe=v41_moe,
            v4=v4,
            rtp_topk_compat=rtp_topk_compat,
            topK=load("atom.model_ops.topK"),
        )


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
            weights, ids = fake(
                gating,
                torch.zeros(n_routed),
                1,
                1,
                True,
                top_k,
                num_fused_shared_experts=1,
            )
        else:
            fake = topK.rocm_aiter_grouped_topk_fake
            weights, ids = fake(gating, 1, 1, True, top_k, num_fused_shared_experts=1)
        assert ids.shape == weights.shape == (5, top_k + 1)


def test_init_aiter_topk_meta_data_wrapped_bypasses_cache_and_updates_both(
    topK, monkeypatch
):
    build(topK, TARGET)
    cached = topK._topk_meta_by_layout[key(TARGET)]
    assert topK.aiter_topK_meta_data is cached

    # Repeated cached call reuses the same cached tensor objects.
    build(topK, TARGET)
    assert topK._topk_meta_by_layout[key(TARGET)][0] is cached[0]
    assert topK._topk_meta_by_layout[key(TARGET)][1] is cached[1]

    # Bypass the cache (as test_fused_shared_routed_scale.py does) and verify
    # fresh tensors are stored in both `_topk_meta_by_layout` and global.
    monkeypatch.setattr(topK, "aiter_topK_meta_data", None)
    ret = topK.init_aiter_topK_meta_data.__wrapped__(
        TARGET["n_routed_experts"],
        TARGET["n_shared_experts"],
        TARGET["top_k"],
        0,
        4,
        shared_experts_score=1.0,
        max_num_tokens=8,
    )
    assert ret is None
    rebuilt = topK._topk_meta_by_layout[key(TARGET)]
    assert topK.aiter_topK_meta_data is rebuilt
    assert rebuilt[0] is not cached[0] and rebuilt[1] is not cached[1]
    assert topK.topk_meta_data(key(TARGET)) is rebuilt

    # Calling `__wrapped__` again with identical arguments builds fresh tensors.
    topK.init_aiter_topK_meta_data.__wrapped__(
        TARGET["n_routed_experts"],
        TARGET["n_shared_experts"],
        TARGET["top_k"],
        0,
        4,
        shared_experts_score=1.0,
        max_num_tokens=8,
    )
    rebuilt_again = topK._topk_meta_by_layout[key(TARGET)]
    assert topK.aiter_topK_meta_data is rebuilt_again
    assert rebuilt_again[0] is not rebuilt[0] and rebuilt_again[1] is not rebuilt[1]


def test_v41_moe_mm_topk_routes_each_layout_into_its_own_buffer(
    modules, topK, monkeypatch
):
    v41_moe = modules.v41_moe
    calls = []
    monkeypatch.setattr(
        v41_moe,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=None,
            attn_metadata=SimpleNamespace(image_mask=torch.ones(5, dtype=torch.bool)),
        ),
    )
    monkeypatch.setattr(v41_moe, "pass_scheduled_tokens_gpu", lambda rows: None)

    def fake_mm_topk(*, out_ids, out_weights, **kwargs):
        calls.append((out_weights, out_ids))
        _routed_ids(out_weights, out_ids)

    monkeypatch.setattr(v41_moe, "mm_topk", fake_mm_topk)
    build(topK, TARGET)
    build(topK, DRAFT)
    bufs = {key(layout): topK.topk_meta_data(key(layout)) for layout in (TARGET, DRAFT)}
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        other = DRAFT if layout is TARGET else TARGET
        expected_w, expected_i = bufs[key(layout)]
        other_w, other_i = bufs[key(other)]
        layer = SimpleNamespace(
            experts=SimpleNamespace(num_fused_shared_experts=1),
            gate=SimpleNamespace(
                e_score_correction_bias=torch.zeros(n_routed),
                bias_vl=torch.zeros(n_routed),
            ),
            routed_scaling_factor=1.0,
        )
        weights, ids = v41_moe.MoE._topk(
            layer, None, torch.randn(5, n_routed), top_k, True
        )
        out_weights, out_ids = calls[-1]
        assert out_ids.shape == (5, top_k)
        assert out_weights.shape == (5, top_k)
        assert out_ids.data_ptr() == expected_i.data_ptr()
        assert out_ids.data_ptr() != other_i.data_ptr()
        assert out_weights.data_ptr() == expected_w.data_ptr()
        assert out_weights.data_ptr() != other_w.data_ptr()
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert weights.shape == ids.shape


def test_v4_hash_topk_routes_each_layout_into_its_own_buffer(
    modules, topK, monkeypatch
):
    v4 = modules.v4
    calls = []
    monkeypatch.setattr(
        v4,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(input_ids=torch.arange(5, dtype=torch.int64))
        ),
    )
    monkeypatch.setattr(v4, "pass_scheduled_tokens_gpu", lambda rows: None)

    def fake_hash_topk(
        ids,
        gating_output,
        tid2eid,
        renormalize,
        scaling,
        out_ids,
        out_weights,
        num_valid_rows,
    ):
        calls.append((out_weights, out_ids))
        _routed_ids(out_weights, out_ids)

    monkeypatch.setattr(v4, "hash_topk_triton", fake_hash_topk)
    build(topK, TARGET)
    build(topK, DRAFT)
    bufs = {key(layout): topK.topk_meta_data(key(layout)) for layout in (TARGET, DRAFT)}
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        other = DRAFT if layout is TARGET else TARGET
        expected_w, expected_i = bufs[key(layout)]
        other_w, other_i = bufs[key(other)]
        layer = SimpleNamespace(
            gate=SimpleNamespace(tid2eid=torch.zeros(16, top_k, dtype=torch.int32)),
            experts=SimpleNamespace(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
        weights, ids = v4.MoE._hash_topk(
            layer, None, torch.randn(5, n_routed), top_k, True
        )
        out_weights, out_ids = calls[-1]
        assert out_ids.shape == (5, top_k)
        assert out_weights.shape == (5, top_k)
        assert out_ids.data_ptr() == expected_i.data_ptr()
        assert out_ids.data_ptr() != other_i.data_ptr()
        assert out_weights.data_ptr() == expected_w.data_ptr()
        assert out_weights.data_ptr() != other_w.data_ptr()
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert weights.shape == ids.shape


@pytest.mark.parametrize("scoring", [None, "sigmoid"])
def test_rtp_topk_softmax_routes_each_layout_into_its_own_buffer(
    modules, topK, monkeypatch, scoring
):
    rtp_compat = modules.rtp_topk_compat
    rtp_compat._accepts_valid_rows.cache_clear()
    written = []

    def topk_softmax(
        topk_weights,
        topk_ids,
        token_ids,
        gating_output,
        renormalize,
        shared,
        scoring_arg,
        num_valid_rows=None,
    ):
        written.append((topk_weights, topk_ids))
        topk_ids.copy_(torch.arange(topk_ids.shape[1], dtype=torch.int32))

    monkeypatch.setattr(sys.modules["aiter"], "topk_softmax", topk_softmax)
    build(topK, TARGET)
    build(topK, DRAFT)
    bufs = {key(layout): topK.topk_meta_data(key(layout)) for layout in (TARGET, DRAFT)}
    scored = 0 if scoring is None else 1
    for layout in (TARGET, DRAFT):
        n_routed, top_k = layout["n_routed_experts"], layout["top_k"]
        other = DRAFT if layout is TARGET else TARGET
        expected_w, expected_i = bufs[key(layout)]
        other_w, other_i = bufs[key(other)]
        gating = torch.randn(5, n_routed + scored)
        weights, ids = rtp_compat.rtp_topk_softmax(
            gating,
            top_k,
            True,
            num_fused_shared_experts=1,
            fused_shared_experts_scoring_func=scoring,
        )
        passed_weights, passed_ids = written[-1]
        assert passed_ids.shape == (5, top_k)
        assert passed_weights.shape == (5, top_k + 1)
        assert passed_ids.data_ptr() == expected_i.data_ptr()
        assert passed_ids.data_ptr() != other_i.data_ptr()
        assert passed_weights.data_ptr() == expected_w.data_ptr()
        assert passed_weights.data_ptr() != other_w.data_ptr()
        assert ids.shape == (5, top_k + 1) and (ids[:, top_k] == n_routed).all()
        assert (ids[:, :top_k] == torch.arange(top_k)).all()
        assert weights.shape == ids.shape
