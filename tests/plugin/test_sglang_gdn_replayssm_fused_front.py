# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused GDN verify front matches the two-launch conv + gating path.

Front cases compare the five outputs of `_spec_conv_qkv` with the gates computed
in the conv launch and by a separate fused_gdn_gating launch, over head counts,
TP sizes, draft lengths, conv bias and projection layouts. Chain cases run five
verify/commit rounds with every accept count and compare outputs, temporal and
conv state, write positions and ring buffers.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("GDN kernels require a GPU", allow_module_level=True)

import atom.model_ops.mamba_ops.causal_conv1d as conv_mod
from atom.plugin.sglang.attention_backend import attention_gdn as plugin
from atom.plugin.sglang.attention_backend import (
    gdn_replayssm as runtime,
)

SENTINEL = 17
HEAD_DIM = 128
# (key heads, value heads, TP size). Qwen3.8-Flash-Next at TP2 has 8 key and
# 24 value heads per rank.
TP2 = (16, 48, 2)
OTHER_HEADS = [(16, 48, 1), (16, 48, 4), (4, 8, 1), (16, 32, 1)]


@functools.cache
def _fixture(num_k_heads, num_v_heads, tp_size):
    # A private copy of the verify test's fixture, rebound to these head counts.
    path = Path(__file__).with_name("test_sglang_gdn_replayssm_verify.py")
    name = f"_fused_front_fixture_{num_k_heads}_{num_v_heads}_{tp_size}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.NUM_K_HEADS, module.NUM_V_HEADS = num_k_heads, num_v_heads
    module.TP_SIZE = tp_size
    module.K_DIM = num_k_heads // tp_size * HEAD_DIM
    module.V_DIM = num_v_heads // tp_size * HEAD_DIM
    module.CONV_DIM = 2 * module.K_DIM + module.V_DIM
    return module


def _heads(fx):
    return fx.NUM_V_HEADS // fx.TP_SIZE


def _inputs(fx, bs, draft, gen, layout, gate_dtype=None):
    heads = _heads(fx)
    z_end = fx.CONV_DIM + fx.V_DIM
    width = {"qkv": fx.CONV_DIM, "qkvz": z_end, "qkvzba": z_end + 2 * heads}[layout]
    x = torch.randn(
        bs * draft, width, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    if layout == "qkvzba":
        # in_proj_qkvzba packs q|k|v, z, b and a in a row.
        assert gate_dtype is None
        return x[:, : fx.CONV_DIM], x[:, z_end + heads :], x[:, z_end : z_end + heads]
    # a and b share one row in the model, so test the strided views.
    gates = torch.randn(
        bs * draft, 2 * heads, device="cuda", dtype=torch.float32, generator=gen
    )
    gates = gates.to(torch.bfloat16 if gate_dtype is None else gate_dtype)
    return x[:, : fx.CONV_DIM], gates[:, :heads], gates[:, heads:]


def _setup(fx, bs, draft, seed, bias):
    torch.manual_seed(seed)
    fx.NUM_SLOTS = 2 * bs + 3
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    impl = fx._impl()
    if not bias:
        impl.conv1d.bias = None
    cache = fx._cache(bs, draft, gen)
    live = torch.arange(1, bs + 1, device="cuda", dtype=torch.int32).flip(0)
    return impl, cache, live.contiguous(), gen


def _backend(cache, live):
    all_layers = SimpleNamespace(
        conv=[cache.conv[0].unsqueeze(0)],
        intermediate_conv_window=[cache.intermediate_conv_window[0].unsqueeze(0)],
    )
    pool = SimpleNamespace(
        mamba2_layer_cache=lambda _layer_id: cache,
        mamba2_layer_index=lambda _layer_id: 0,
        mamba_map={3: 0},
        mamba_pool=SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=cache.temporal.unsqueeze(0))
        ),
        get_speculative_mamba2_params_all_layers=lambda: all_layers,
    )
    return SimpleNamespace(
        linear_attn_backend=SimpleNamespace(
            forward_metadata=SimpleNamespace(mamba_cache_indices=live),
            req_to_token_pool=pool,
        )
    )


def _close(actual, expected, *, exact=False, tol=2e-2):
    torch.testing.assert_close(
        actual, expected, rtol=0 if exact else tol, atol=0 if exact else tol
    )


def _count_launches(patch):
    """Count conv launches that compute the gates, and separate gate launches."""
    counts = {"fused": 0, "gating": 0}
    conv, gating = plugin.causal_conv1d_update, plugin.fused_gdn_gating

    def counted_conv(*args, **kwargs):
        counts["fused"] += kwargs.get("gating") is not None
        return conv(*args, **kwargs)

    def counted_gating(*args, **kwargs):
        counts["gating"] += 1
        return gating(*args, **kwargs)

    patch.setattr(plugin, "causal_conv1d_update", counted_conv)
    patch.setattr(plugin, "fused_gdn_gating", counted_gating)
    return counts


class _SentinelTorch:
    # Replaces `torch` inside the conv module only, so padding rows the kernel
    # must not write keep a known value.
    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *args, **kwargs):
        return torch.empty(*args, **kwargs).fill_(SENTINEL)

    def empty_like(self, *args, **kwargs):
        return torch.empty_like(*args, **kwargs).fill_(SENTINEL)


def _front_case(
    monkeypatch,
    fx,
    bs,
    draft,
    layout,
    *,
    bias=False,
    padded=False,
    graph=False,
    gate_dtype=None,
    conv_fp32=False,
):
    impl, cache, live, gen = _setup(fx, bs, draft, 20261209, bias)
    heads = _heads(fx)
    if padded:
        live[-1] = -1
    mixed, a, b = _inputs(fx, bs, draft, gen, layout, gate_dtype)
    if conv_fp32:
        cache.conv[0] = cache.conv[0].float()
        view = cache.intermediate_conv_window[0]
        physical = impl._spec_conv_window_phys(view, draft).float()
        cache.intermediate_conv_window[0] = physical.as_strided(
            view.shape, view.stride()
        )
    conv_before = cache.conv[0].clone()
    scratch = impl._spec_conv_window_phys(cache.intermediate_conv_window[0], draft)
    args = {
        "layer_cache": cache,
        "conv_states": cache.conv[0],
        "cache_indices": live,
        "mixed_blocks": mixed.view(bs, draft, fx.CONV_DIM),
        "a_blocks": a.view(bs, draft, heads),
        "b_blocks": b.view(bs, draft, heads),
        "conv_weights": impl.conv1d.weight.view(fx.CONV_DIM, fx.CONV_KERNEL),
        "bs": bs,
        "draft_token_num": draft,
    }

    def two_launch():
        scratch.fill_(SENTINEL)
        out = tuple(x.clone() for x in impl._spec_conv_qkv(**args))
        return out, scratch.clone()

    expected, expected_scratch = two_launch()
    counts = _count_launches(monkeypatch)
    if padded:
        monkeypatch.setattr(conv_mod, "torch", _SentinelTorch())
    scratch.fill_(SENTINEL)
    actual = impl._spec_conv_qkv(**args, fuse_gating=True)
    torch.cuda.synchronize()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            actual = impl._spec_conv_qkv(**args, fuse_gating=True)
    assert counts["fused"] > 0 and counts["gating"] == 0, counts
    if graph:
        scratch.fill_(SENTINEL)
        capture.replay()
        torch.cuda.synchronize()
        first_q = actual[0].clone()
        # Same pointers, new contents: a replay must read the new inputs.
        mixed.mul_(0.375)
        a.add_(0.25)
        b.neg_()
        expected, expected_scratch = two_launch()
        scratch.fill_(SENTINEL)
        capture.replay()
        torch.cuda.synchronize()
        assert not torch.equal(first_q, actual[0])
    mask = (live >= 0).repeat_interleave(draft)
    for index, (got, want) in enumerate(zip(actual, expected)):
        # q/k/v skip padding rows on both paths; the gates cover every row.
        if index < 3:
            if padded:
                _close(
                    got[:, ~mask], torch.full_like(got[:, ~mask], SENTINEL), exact=True
                )
            got, want = got[:, mask], want[:, mask]
        assert got.dtype == want.dtype and got.shape == want.shape
        _close(got, want, tol=1e-5 if got.dtype == torch.float32 else 1e-2)
    _close(scratch, expected_scratch, exact=True)
    _close(cache.conv[0], conv_before, exact=True)


@pytest.mark.parametrize("layout", ["qkv", "qkvz", "qkvzba"])
@pytest.mark.parametrize("bs", [1, 8, 10, 12, 14])
def test_front_matches_two_launch_path(monkeypatch, bs, layout):
    _front_case(monkeypatch, _fixture(*TP2), bs, 4, layout)


@pytest.mark.parametrize("draft", [2, 3, 8])
@pytest.mark.parametrize("heads", [TP2] + OTHER_HEADS)
def test_front_other_heads_and_draft_lengths(monkeypatch, heads, draft):
    _front_case(monkeypatch, _fixture(*heads), 6, draft, "qkvz")


@pytest.mark.parametrize("layout", ["qkv", "qkvzba"])
@pytest.mark.parametrize("heads", OTHER_HEADS)
def test_front_other_heads_and_layouts(monkeypatch, heads, layout):
    _front_case(monkeypatch, _fixture(*heads), 5, 4, layout)


@pytest.mark.parametrize("heads", [TP2, (4, 8, 1)])
def test_front_with_conv_bias(monkeypatch, heads):
    _front_case(monkeypatch, _fixture(*heads), 10, 4, "qkvz", bias=True)


def test_front_leaves_padding_rows_unwritten(monkeypatch):
    _front_case(monkeypatch, _fixture(*TP2), 10, 4, "qkvz", padded=True)


def test_front_graph_replay_reads_new_inputs(monkeypatch):
    _front_case(monkeypatch, _fixture(*TP2), 10, 4, "qkvz", graph=True)


def test_front_fp32_gates(monkeypatch):
    _front_case(monkeypatch, _fixture(*TP2), 10, 4, "qkvz", gate_dtype=torch.float32)


def test_front_fp32_conv_state(monkeypatch):
    _front_case(monkeypatch, _fixture(*TP2), 10, 4, "qkvz", conv_fp32=True)


def _chain(fx, bs, draft, cache_len, enabled, padded, bias):
    impl, cache, live, gen = _setup(fx, bs, draft, 1209, bias)
    impl.replayssm_fused_front = enabled
    heads = _heads(fx)
    baseline_pool = cache.temporal.clone()
    baseline_conv = cache.conv[0].clone()
    tracks = torch.arange(bs + 1, 2 * bs + 1, device="cuda", dtype=torch.int64)
    if padded:
        live[-1] = -1
        tracks[-1] = -1
    valid = live >= 0
    api = _backend(cache, live)
    untouched = torch.tensor(
        [0, 2 * bs + 1, 2 * bs + 2] + ([1, 2 * bs] if padded else []), device="cuda"
    )
    rounds = []
    runtime.reset_replay_runtime_for_tests()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("ATOM_REPLAYSSM_CACHE_LEN", str(cache_len))
            counts = _count_launches(patch)
            for round_index in range(5):
                out = fx._run(
                    patch,
                    impl,
                    cache,
                    live,
                    *_inputs(fx, bs, draft, gen, "qkvz"),
                    replay=True,
                )
                if padded:
                    pad_out = out.view(bs, draft, heads, HEAD_DIM)[-1]
                    _close(pad_out, torch.zeros_like(pad_out), exact=True)
                state = runtime.replay_runtime()
                assert state.cache_len == cache_len
                pos_before_commit = state.write_pos.clone()
                # Every accept count 0..draft occurs; larger batches mix them.
                accepted = (
                    torch.arange(bs, device="cuda", dtype=torch.int64) + round_index
                ) % (draft + 1)
                if padded:
                    accepted[-1] = 0
                last = accepted - 1
                runtime._commit_accepted(api, last, tracks, last)
                # A verify that flushed the checkpoint leaves the cursor in place;
                # commit then advances from zero instead of from that cursor.
                previous = pos_before_commit[live[valid].long()]
                base = torch.where(previous + 2 * draft > cache_len, 0, previous)
                expected_pos = base + accepted[valid].to(torch.int32)
                _close(state.write_pos[live[valid].long()], expected_pos, exact=True)
                _close(cache.temporal[untouched], baseline_pool[untouched], exact=True)
                _close(cache.conv[0][untouched], baseline_conv[untouched], exact=True)
                rounds.append(
                    {
                        "out": out.clone(),
                        "temporal": cache.temporal.clone(),
                        "conv": cache.conv[0].clone(),
                        "write_pos": state.write_pos.clone(),
                        "ring": tuple(t.clone() for t in state.layer_major_bufs[:3]),
                        "accepted": accepted.clone(),
                    }
                )
            fused_rounds = 5 if enabled else 0
            assert counts == {"fused": fused_rounds, "gating": 5 - fused_rounds}, counts
        return rounds
    finally:
        runtime.reset_replay_runtime_for_tests()


@pytest.mark.parametrize(
    "heads,bs,draft,cache_len,padded,bias",
    [
        (TP2, 1, 4, 8, False, False),
        (TP2, 1, 4, 16, False, False),
        (TP2, 10, 4, 8, False, False),
        (TP2, 10, 4, 16, False, False),
        (TP2, 14, 4, 8, False, False),
        (TP2, 14, 4, 16, False, False),
        (TP2, 10, 4, 8, True, False),
        # The verify test's own layer: TP1, 4 key / 8 value heads, conv bias.
        ((4, 8, 1), 3, 3, 8, False, True),
        ((16, 48, 4), 6, 2, 8, True, False),
    ],
)
def test_verify_commit_chain_matches_two_launch_path(
    heads, bs, draft, cache_len, padded, bias
):
    fx = _fixture(*heads)
    two_launch = _chain(fx, bs, draft, cache_len, False, padded, bias)
    fused_front = _chain(fx, bs, draft, cache_len, True, padded, bias)
    for want, got in zip(two_launch, fused_front):
        for key in ("out", "temporal"):
            _close(got[key], want[key])
        _close(got["conv"], want["conv"], exact=True)
        _close(got["write_pos"], want["write_pos"], exact=True)
        _close(got["accepted"], want["accepted"], exact=True)
        for g_ring, w_ring in zip(got["ring"], want["ring"]):
            _close(g_ring, w_ring)
