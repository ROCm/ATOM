# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regression tests for SGLang Qwen4Exp PLE speculative state lifecycle.

Collected by `.github/scripts/run_unit_tests.sh` (plain CPU runner, no GPU,
no aiter, no SGLang). Every dependency stub is test-scoped via `monkeypatch`.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import torch

from atom.plugin.sglang.qwen4_exp_pd import NativePLESlotState, register_ple_slot_state


def _import_bridge_with_stubs(monkeypatch):
    """Import `qwen4_exp_bridge` without aiter/triton native libs on CPU runners."""
    if "atom.plugin.sglang.qwen4_exp_bridge" not in sys.modules:
        fake_qwen4_attn = ModuleType("atom.model_ops.attentions.qwen4_exp_attn")

        class _PLEMetadata:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class _QSAMetadata:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        fake_qwen4_attn.Qwen4ExpPLEMetadata = _PLEMetadata
        fake_qwen4_attn.Qwen4ExpQSAMetadata = _QSAMetadata
        monkeypatch.setitem(
            sys.modules, "atom.model_ops.attentions.qwen4_exp_attn", fake_qwen4_attn
        )

    from atom.plugin.sglang import qwen4_exp_bridge as bridge

    return bridge


def _import_gdn_replayssm_with_stubs(monkeypatch):
    """Import `gdn_replayssm` without triton/aiter on plain CPU runners."""
    if "atom.plugin.sglang.attention_backend.gdn_replayssm" not in sys.modules:
        fake_replayssm = ModuleType("atom.model_ops.fla_ops.replayssm")
        fake_replayssm.flush_threshold_ok = lambda cap, qlen: cap >= 2 * qlen
        fake_replayssm.replayssm_commit = lambda *a, **kw: None
        fake_replayssm.replayssm_flush_wait = lambda: "s_waitcnt vmcnt(0)"
        fake_replayssm.replayssm_materialize = lambda *a, **kw: None
        monkeypatch.setitem(
            sys.modules, "atom.model_ops.fla_ops.replayssm", fake_replayssm
        )

    from atom.plugin.sglang.attention_backend import gdn_replayssm

    return gdn_replayssm


def test_ensure_ple_states_includes_deferred_spec_width(monkeypatch):
    bridge = _import_bridge_with_stubs(monkeypatch)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            hidden_size=8,
            hc_count=4,
            ngram_size=3,
            ple_conv_kernel_size=4,
            eos_token_id=248044,
        ),
        torch_dtype=torch.bfloat16,
    )

    # EAGLE steps=2 -> draft_token_num=3 -> allocate width + 3 so pre-verify
    # window plus all 3 candidate tokens fit (preserving full-reject rollback).
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    spec_model = _DummyModel()
    conv_spec, ngram_spec = bridge._ensure_ple_states(spec_model, cfg, num_slots=5)
    assert tuple(conv_spec.shape) == (5, 32, 9 + 3)
    assert tuple(ngram_spec.shape) == (5, 2 + 3)
    assert spec_model._atom_ple_conv_history == 9
    assert spec_model._atom_ple_ngram_width == 2

    # Non-spec serving allocates only the base history widths.
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 1)
    plain_model = _DummyModel()
    conv_plain, ngram_plain = bridge._ensure_ple_states(plain_model, cfg, num_slots=5)
    assert tuple(conv_plain.shape) == (5, 32, 9)
    assert tuple(ngram_plain.shape) == (5, 2)


def test_register_ple_slot_state_for_non_pd_serving_is_idempotent_and_copies_slots():
    siblings = []

    class _FakeMambaPool:
        def register_slot_state(self, state):
            siblings.append(state)

        def copy_from(self, src, dst):
            for s in siblings:
                s.copy_slots(src, dst)

        def clear_slots(self, idx):
            for s in siblings:
                s.reset_slots(idx)

    req_pool = SimpleNamespace(mamba_pool=_FakeMambaPool())
    conv = torch.arange(4 * 8 * 12, dtype=torch.bfloat16).reshape(4, 8, 12)
    ngram = torch.arange(4 * 5, dtype=torch.int64).reshape(4, 5)

    first = register_ple_slot_state(req_pool, conv, ngram, eos=99)
    assert isinstance(first, NativePLESlotState)
    assert siblings == [first]

    # Re-registering (e.g. next forward or PD init) refreshes refs without
    # adding a second sibling to MambaPool.
    conv2 = conv.clone()
    ngram2 = ngram.clone()
    second = register_ple_slot_state(req_pool, conv2, ngram2, eos=77)
    assert second is first
    assert len(siblings) == 1
    assert first.conv is conv2 and first.ngram is ngram2 and first.eos == 77

    # Non-PD radix restore (`copy_from`) and slot clear propagate to PLE pools.
    req_pool.mamba_pool.copy_from(torch.tensor([1]), torch.tensor([3]))
    torch.testing.assert_close(conv2[3], conv2[1])
    assert torch.equal(ngram2[3], ngram2[1])

    req_pool.mamba_pool.clear_slots(torch.tensor([1]))
    assert conv2[1].count_nonzero() == 0
    assert ngram2[1].tolist() == [77] * 5


def test_build_ple_metadata_registers_slot_state_in_non_pd_serving(monkeypatch):
    bridge = _import_bridge_with_stubs(monkeypatch)
    registered = []

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

    class _VerifyMode:
        @staticmethod
        def is_decode_or_idle():
            return False

        @staticmethod
        def is_extend():
            return True

        @staticmethod
        def is_target_verify():
            return True

    mamba_pool = SimpleNamespace(
        register_slot_state=lambda s: registered.append(s),
        mamba_cache=SimpleNamespace(temporal=torch.zeros(1, 6, 2, 4, 4)),
    )
    req_pool = SimpleNamespace(
        mamba_pool=mamba_pool,
        get_mamba_indices=lambda x: x,
    )
    idx = torch.tensor([2, 4], dtype=torch.int32)
    qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
    linear = SimpleNamespace(
        forward_metadata=SimpleNamespace(mamba_cache_indices=idx, query_start_loc=qsl),
        req_to_token_pool=req_pool,
    )
    fb = SimpleNamespace(
        forward_mode=_VerifyMode(),
        batch_size=2,
        num_padding=0,
        spec_info=SimpleNamespace(draft_token_num=3),
        attn_backend=SimpleNamespace(linear_attn_backend=linear),
        req_to_token_pool=req_pool,
    )
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            ple_layer_ids=[2],
            hidden_size=4,
            hc_count=2,
            ngram_size=3,
            ple_conv_kernel_size=4,
            eos_token_id=248044,
        ),
        torch_dtype=torch.bfloat16,
    )
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: False)
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)

    model = _DummyModel()
    md = bridge.build_ple_metadata(
        cfg, fb, torch.arange(6), model=model, gdn_metadata=None
    )
    assert md is not None
    assert md.num_accepted_tokens.tolist() == [0, 0]
    assert len(registered) == 1
    assert registered[0].conv is model._atom_ple_conv_state
    assert registered[0].ngram is model._atom_ple_ngram_state


def test_commit_ple_state_after_mtp_verify_orders_track_before_live_shift(monkeypatch):
    bridge = _import_bridge_with_stubs(monkeypatch)
    calls = []

    fake_ple_ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")
    fake_ple_ops.commit_ple_spec_state = lambda ngram, conv, src, dst, steps, *, history_width, conv_state_len, allow_full_reject=True: calls.append(
        (
            src.tolist(),
            dst.tolist(),
            steps.tolist(),
            history_width,
            conv_state_len,
            allow_full_reject,
        )
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", fake_ple_ops)

    native = SimpleNamespace(
        _atom_ple_conv_state=torch.zeros(8, 32, 12, dtype=torch.bfloat16),
        _atom_ple_ngram_state=torch.zeros(8, 5, dtype=torch.int64),
        _atom_ple_conv_history=9,
        _atom_ple_ngram_width=2,
    )
    wrapper = SimpleNamespace(_atom_lm=native)
    bridge.commit_ple_state_after_mtp_verify(
        wrapper,
        torch.tensor([3, 5, -1], dtype=torch.int32),
        torch.tensor([2, -1], dtype=torch.int64),
        track_idx=torch.tensor([6, 7], dtype=torch.int32),
        steps_to_track=torch.tensor([1, -1], dtype=torch.int64),
    )
    # Track snapshot (allow_full_reject=False) must precede live shift
    # (allow_full_reject=True, so step=-1 restores/keeps pre-verify window).
    assert calls == [
        ([3, 5], [6, 7], [1, -1], 2, 9, False),
        ([3, 5], [3, 5], [2, -1], 2, 9, True),
    ]


def test_replayssm_fallback_and_engaged_paths_commit_ple(monkeypatch):
    bridge = _import_bridge_with_stubs(monkeypatch)
    gdn_replayssm = _import_gdn_replayssm_with_stubs(monkeypatch)

    seen = []
    orig_called = []

    class _FakeHybrid:
        def update_mamba_state_after_mtp_verify(
            self,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            model,
            req_pool_indices=None,
        ):
            orig_called.append(last_correct_step_indices.tolist())

    fake_hybrid_mod = ModuleType(
        "sglang.srt.layers.attention.hybrid_linear_attn_backend"
    )
    fake_hybrid_mod.HybridLinearAttnBackend = _FakeHybrid
    fake_hybrid_mod.pp_spec_stable_rows_enabled = lambda: False
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.hybrid_linear_attn_backend",
        fake_hybrid_mod,
    )
    fake_scatter_mod = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
    fake_scatter_mod.fused_conv_window_scatter_with_mask = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.mamba.mamba_state_scatter_triton",
        fake_scatter_mod,
    )
    monkeypatch.setattr(
        bridge,
        "commit_ple_state_after_mtp_verify",
        lambda model, slot_idx, steps, *, track_idx=None, steps_to_track=None: (
            seen.append(
                (
                    slot_idx.tolist(),
                    steps.tolist(),
                    None if track_idx is None else track_idx.tolist(),
                    None if steps_to_track is None else steps_to_track.tolist(),
                )
            )
        ),
    )

    gdn_replayssm.reset_replay_runtime_for_tests()
    gdn_replayssm.install_sglang_replayssm_commit()

    backend = _FakeHybrid()
    backend.linear_attn_backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([4, 2, -1], dtype=torch.int32)
        ),
        _translate_mamba_indices=lambda x: x + 10,
        req_to_token_pool=SimpleNamespace(
            get_speculative_mamba2_params_all_layers=lambda: SimpleNamespace(
                conv=[], intermediate_conv_window=[]
            )
        ),
    )

    # 1. Fallback path (ReplaySSM not engaged).
    backend.update_mamba_state_after_mtp_verify(
        torch.tensor([2, -1], dtype=torch.int64),
        torch.tensor([1, 3], dtype=torch.int64),
        torch.tensor([1, -1], dtype=torch.int64),
        model=SimpleNamespace(),
    )
    assert orig_called == [[2, -1]]
    assert seen == [([4, 2], [2, -1], [11, 13], [1, -1])]

    # 2. Engaged ReplaySSM path.
    rt = gdn_replayssm.replay_runtime()
    rt.engaged = True
    rt.write_pos = torch.zeros(16, dtype=torch.int32)
    rt.max_query_len = 3
    rt.cache_len = 16
    monkeypatch.setattr(gdn_replayssm, "replayssm_commit", lambda *a, **kw: None)
    monkeypatch.setattr(
        gdn_replayssm, "_materialize_track_states", lambda *a, **kw: None
    )
    try:
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([1, 0], dtype=torch.int64),
            torch.tensor([2, 5], dtype=torch.int64),
            torch.tensor([0, -1], dtype=torch.int64),
            model=SimpleNamespace(),
        )
        assert len(orig_called) == 1
        assert seen[-1] == ([4, 2], [1, 0], [12, 15], [0, -1])
    finally:
        gdn_replayssm.reset_replay_runtime_for_tests()
