# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The fused GDN verify front matches the two-launch conv + gating path.

Front cases compare the five outputs of `_spec_conv_qkv` with and without the
fused launch. Chain cases run five verify/commit rounds with every accept count
and compare outputs, temporal and conv state, write positions and ring buffers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("GDN kernels require a GPU", allow_module_level=True)

from atom.plugin.sglang.attention_backend import attention_gdn as plugin
from atom.plugin.sglang.attention_backend import (
    gdn_replayssm as runtime,
)
from atom.plugin.sglang.attention_backend import (
    gdn_replayssm_fused_front as fused,
)

DRAFT, K_DIM, V_DIM, CONV_DIM = 4, 1024, 3072, 5120
SENTINEL = 17


def _verify_fixture():
    # A private copy of the verify test's fixture, rebound to the TP2 shape the
    # fused path accepts (16/48 heads at TP2 -> 8/24 per rank, no conv bias).
    path = Path(__file__).with_name("test_sglang_gdn_replayssm_verify.py")
    spec = importlib.util.spec_from_file_location("_fused_front_verify_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.NUM_K_HEADS, module.NUM_V_HEADS, module.TP_SIZE = 16, 48, 2
    module.K_DIM, module.V_DIM, module.CONV_DIM = K_DIM, V_DIM, CONV_DIM
    return module


REF = _verify_fixture()


def _inputs(bs, gen, stride, gate_dtype=None):
    x = torch.randn(
        bs * DRAFT, stride, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    if stride == 8240:
        # in_proj_qkvzba packs q|k|v (5120), z (3072), b (24) and a (24) in a row.
        assert gate_dtype is None
        return x[:, :CONV_DIM], x[:, 8216:], x[:, 8192:8216]
    # a and b share one 48-wide row in the model, so test the strided views.
    gates = torch.randn(
        bs * DRAFT, 48, device="cuda", dtype=torch.float32, generator=gen
    )
    gates = gates.to(torch.bfloat16 if gate_dtype is None else gate_dtype)
    return x[:, :CONV_DIM], gates[:, :24], gates[:, 24:]


def _setup(bs, seed):
    torch.manual_seed(seed)
    REF.NUM_SLOTS = 2 * bs + 3
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    impl = REF._impl()
    impl.conv1d.bias = None
    cache = REF._cache(bs, DRAFT, gen)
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


class _SentinelTorch:
    # Replaces `torch` inside the fused module only, so padding rows the kernel
    # must not write keep a known value.
    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *args, **kwargs):
        return torch.empty(*args, **kwargs).fill_(SENTINEL)

    def empty_like(self, *args, **kwargs):
        return torch.empty_like(*args, **kwargs).fill_(SENTINEL)


def _front_case(
    monkeypatch,
    bs,
    stride,
    *,
    padded=False,
    graph=False,
    gate_dtype=None,
    conv_fp32=False,
):
    impl, cache, live, gen = _setup(bs, 20261209)
    if padded:
        live[-1] = -1
    mixed, a, b = _inputs(bs, gen, stride, gate_dtype)
    if conv_fp32:
        cache.conv[0] = cache.conv[0].float()
        view = cache.intermediate_conv_window[0]
        physical = impl._spec_conv_window_phys(view, DRAFT).float()
        cache.intermediate_conv_window[0] = physical.as_strided(
            view.shape, view.stride()
        )
    conv_before = cache.conv[0].clone()
    scratch = impl._spec_conv_window_phys(cache.intermediate_conv_window[0], DRAFT)
    args = {
        "layer_cache": cache,
        "conv_states": cache.conv[0],
        "cache_indices": live,
        "mixed_blocks": mixed.view(bs, DRAFT, CONV_DIM),
        "a_blocks": a.view(bs, DRAFT, 24),
        "b_blocks": b.view(bs, DRAFT, 24),
        "conv_weights": impl.conv1d.weight.view(CONV_DIM, 4),
        "bs": bs,
        "draft_token_num": DRAFT,
    }

    def two_launch():
        scratch.fill_(SENTINEL)
        out = tuple(x.clone() for x in impl._spec_conv_qkv(**args))
        return out, scratch.clone()

    expected, expected_scratch = two_launch()
    calls = {"calls": 0, "selected": 0}
    original = fused.fused_replayssm_verify_front

    def counted(**kwargs):
        result = original(**kwargs)
        calls["calls"] += 1
        calls["selected"] += result is not None
        return result

    monkeypatch.setattr(fused, "fused_replayssm_verify_front", counted)
    if padded:
        monkeypatch.setattr(fused, "torch", _SentinelTorch())
    scratch.fill_(SENTINEL)
    actual = impl._spec_conv_qkv(**args, replayssm_fused_front=True)
    torch.cuda.synchronize()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            actual = impl._spec_conv_qkv(**args, replayssm_fused_front=True)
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
    assert calls["selected"] == calls["calls"] > 0, calls
    mask = (live >= 0).repeat_interleave(DRAFT)
    for index, (got, want) in enumerate(zip(actual, expected)):
        # q/k/v skip padding rows on both paths; the gates cover every row.
        if index < 3:
            if padded:
                _close(
                    got[:, ~mask], torch.full_like(got[:, ~mask], SENTINEL), exact=True
                )
            got, want = got[:, mask], want[:, mask]
        _close(got, want, tol=1e-5 if got.dtype == torch.float32 else 1e-2)
    _close(scratch, expected_scratch, exact=True)
    _close(cache.conv[0], conv_before, exact=True)


@pytest.mark.parametrize("stride", [5120, 8192, 8240])
@pytest.mark.parametrize("bs", [1, 8, 10, 12, 14])
def test_front_matches_two_launch_path(monkeypatch, bs, stride):
    _front_case(monkeypatch, bs, stride)


def test_front_leaves_padding_rows_unwritten(monkeypatch):
    _front_case(monkeypatch, 10, 8192, padded=True)


def test_front_graph_replay_reads_new_inputs(monkeypatch):
    _front_case(monkeypatch, 10, 8192, graph=True)


def test_front_fp32_gates(monkeypatch):
    _front_case(monkeypatch, 10, 8192, gate_dtype=torch.float32)


def test_front_fp32_conv_state(monkeypatch):
    _front_case(monkeypatch, 10, 8192, conv_fp32=True)


def _chain(bs, cache_len, enabled, padded):
    impl, cache, live, gen = _setup(bs, 1209)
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
    rounds, selected = [], [0]
    original = fused.fused_replayssm_verify_front

    def counted(**kwargs):
        value = original(**kwargs)
        selected[0] += value is not None
        return value

    runtime.reset_replay_runtime_for_tests()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("ATOM_REPLAYSSM_CACHE_LEN", str(cache_len))
            patch.setattr(plugin, "_REPLAYSSM_FUSED_FRONT", enabled)
            patch.setattr(fused, "fused_replayssm_verify_front", counted)
            for round_index in range(5):
                out = REF._run(
                    patch, impl, cache, live, *_inputs(bs, gen, 8192), replay=True
                )
                if padded:
                    pad_out = out.view(bs, DRAFT, 24, 128)[-1]
                    _close(pad_out, torch.zeros_like(pad_out), exact=True)
                state = runtime.replay_runtime()
                assert state.cache_len == cache_len
                pos_before_commit = state.write_pos.clone()
                # Every accept count 0..4 occurs; larger batches mix them.
                accepted = (
                    torch.arange(bs, device="cuda", dtype=torch.int64) + round_index
                ) % 5
                if padded:
                    accepted[-1] = 0
                last = accepted - 1
                runtime._commit_accepted(api, last, tracks, last)
                # A verify that flushed the checkpoint leaves the cursor in place;
                # commit then advances from zero instead of from that cursor.
                previous = pos_before_commit[live[valid].long()]
                base = torch.where(previous + 2 * DRAFT > cache_len, 0, previous)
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
            assert selected[0] == (5 if enabled else 0), selected
        return rounds
    finally:
        runtime.reset_replay_runtime_for_tests()


@pytest.mark.parametrize(
    "bs,cache_len,padded",
    [
        (1, 8, False),
        (1, 16, False),
        (10, 8, False),
        (10, 16, False),
        (14, 8, False),
        (14, 16, False),
        (10, 8, True),
    ],
)
def test_verify_commit_chain_matches_two_launch_path(bs, cache_len, padded):
    two_launch = _chain(bs, cache_len, False, padded)
    fused_front = _chain(bs, cache_len, True, padded)
    for want, got in zip(two_launch, fused_front):
        for key in ("out", "temporal"):
            _close(got[key], want[key])
        _close(got["conv"], want["conv"], exact=True)
        _close(got["write_pos"], want["write_pos"], exact=True)
        _close(got["accepted"], want["accepted"], exact=True)
        for g_ring, w_ring in zip(got["ring"], want["ring"]):
            _close(g_ring, w_ring)
