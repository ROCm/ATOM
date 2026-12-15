# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regression tests for SGLang Qwen4Exp PLE speculative state lifecycle.

Collected by `.github/scripts/run_unit_tests.sh` (plain CPU runner, no GPU,
no aiter, no SGLang). Stubbed imports live inside a yielding fixture that
restores `sys.modules` and every pre-existing parent package namespace on
teardown (matching `tests/aiter_stub.py`), so no production module is ever
left cached against test stand-ins.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch


@dataclass
class _StubPLEMetadata:
    query_start_loc: torch.Tensor
    ngram_state: torch.Tensor
    state_indices_in: torch.Tensor
    state_indices_out: torch.Tensor
    has_initial_state: torch.Tensor
    conv_state: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    checkpoint_targets: dict | None = None
    conv_state_out: torch.Tensor | None = None
    ngram_state_out: torch.Tensor | None = None


@pytest.fixture
def ple_plugin_modules():
    """Import SGLang PLE bridge/PD/ReplaySSM modules under scoped stubs.

    Snapshots `sys.modules` and pre-existing `atom.*` / `sglang.*` package
    namespaces before installing stand-ins, and restores everything on
    teardown so later tests never see stub-bound production modules.
    """
    saved_modules = dict(sys.modules)
    tracked_prefixes = ("atom", "sglang", "aiter", "triton")
    saved_namespaces = {
        name: dict(vars(mod))
        for name, mod in saved_modules.items()
        if mod is not None
        and any(name == p or name.startswith(p + ".") for p in tracked_prefixes)
    }

    target_mods = (
        "atom.plugin.sglang.qwen4_exp_bridge",
        "atom.plugin.sglang.qwen4_exp_pd",
        "atom.plugin.sglang.attention_backend.gdn_replayssm",
        "atom.plugin.sglang.attention_backend.attention_gdn",
    )
    for mod_name in target_mods:
        sys.modules.pop(mod_name, None)

    stub_attn = ModuleType("atom.model_ops.attentions.qwen4_exp_attn")
    stub_attn.Qwen4ExpPLEMetadata = _StubPLEMetadata
    stub_attn.Qwen4ExpQSAMetadata = SimpleNamespace
    sys.modules["atom.model_ops.attentions.qwen4_exp_attn"] = stub_attn

    stub_qsa = ModuleType("atom.model_ops.qwen4_exp.ops.qsa")
    stub_qsa.QSA_COMPRESS_RATIO = 4
    stub_qsa.QSA_PAGE_SIZE = 16
    stub_qsa.QSA_TOPK_BLOCKS = 32
    stub_qsa.QSA_WINDOW_BLOCKS = 8
    stub_qsa.flydsl_qsa_prefill_geometry = lambda *a, **kw: None
    sys.modules["atom.model_ops.qwen4_exp.ops.qsa"] = stub_qsa

    stub_replay = ModuleType("atom.model_ops.fla_ops.replayssm")
    stub_replay.flush_threshold_ok = lambda *a, **kw: True
    stub_replay.replayssm_flush_wait = lambda *a, **kw: None
    stub_replay.replayssm_commit = lambda *a, **kw: None
    stub_replay.replayssm_materialize = lambda *a, **kw: None
    stub_replay.replayssm_prefill = lambda *a, **kw: None
    stub_replay.replayssm_ring_slot_bytes = lambda *a, **kw: 0
    stub_replay.replayssm_verify = lambda *a, **kw: None
    sys.modules["atom.model_ops.fla_ops.replayssm"] = stub_replay

    try:
        bridge = importlib.import_module("atom.plugin.sglang.qwen4_exp_bridge")
        pd_mod = importlib.import_module("atom.plugin.sglang.qwen4_exp_pd")
        gdn_replayssm = importlib.import_module(
            "atom.plugin.sglang.attention_backend.gdn_replayssm"
        )
        yield SimpleNamespace(
            bridge=bridge,
            pd=pd_mod,
            gdn_replayssm=gdn_replayssm,
        )
    finally:
        for name in list(sys.modules):
            if name not in saved_modules:
                sys.modules.pop(name, None)
        for name, mod in saved_modules.items():
            sys.modules[name] = mod
        for name, namespace in saved_namespaces.items():
            mod = saved_modules[name]
            vars(mod).clear()
            vars(mod).update(namespace)


def _dummy_model():
    m = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
    return m


def _dummy_atom_config(hidden_size: int = 8, hc_count: int = 2, eos: int = 99):
    return SimpleNamespace(
        hf_config=SimpleNamespace(
            hidden_size=hidden_size,
            hc_count=hc_count,
            ngram_size=3,
            ple_conv_kernel_size=4,
            ple_layer_ids=[2],
            eos_token_id=eos,
        ),
        torch_dtype=torch.bfloat16,
    )


def test_ensure_ple_states_keeps_committed_pool_fixed_and_allocates_separate_scratch(
    ple_plugin_modules, monkeypatch
):
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 1)
    m_plain = _dummy_model()
    conv1, ngram1 = bridge._ensure_ple_states(m_plain, cfg, num_slots=6)
    assert conv1.shape == (6, 16, 9)
    assert ngram1.shape == (6, 2)
    assert getattr(m_plain, "_atom_ple_conv_spec_state", None) is None
    assert getattr(m_plain, "_atom_ple_ngram_spec_state", None) is None

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    m_mtp = _dummy_model()
    # Large physical Mamba pool (including radix slots) with small verify batch:
    # scratch must scale with `spec_rows`, not `num_slots`.
    conv3, ngram3 = bridge._ensure_ple_states(m_mtp, cfg, num_slots=256, spec_rows=16)
    # Committed pools keep exact fixed committed widths (PD-compatible!).
    assert conv3.shape == (256, 16, 9)
    assert ngram3.shape == (256, 2)
    assert conv3.is_contiguous() and ngram3.is_contiguous()
    # Speculative verify scratch holds width + draft_token_num columns, bounded
    # by the in-flight verify batch size rather than the full Mamba pool.
    assert m_mtp._atom_ple_conv_spec_state.shape == (16, 16, 12)
    assert m_mtp._atom_ple_ngram_spec_state.shape == (16, 5)
    assert m_mtp._atom_ple_conv_history == 9
    assert m_mtp._atom_ple_ngram_width == 2


def test_pd_ple_transfer_layout_matches_across_spec_widths_1_and_3(
    ple_plugin_modules, monkeypatch
):
    """Prefill (width 1) and Decode (width 3) peers must advertise identical
    contiguous PLE slot sizes to Mooncake and round-trip CPU slots cleanly."""
    bridge = ple_plugin_modules.bridge
    pd_mod = ple_plugin_modules.pd
    cfg = _dummy_atom_config()

    class _Pool:
        def __init__(self):
            self.siblings = []
            self.mamba_pool = SimpleNamespace(
                register_slot_state=lambda s: self.siblings.append(s)
            )

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 1)
    p_conv, p_ngram = bridge._ensure_ple_states(_dummy_model(), cfg, num_slots=8)
    p_pool = _Pool()
    p_sib = pd_mod.register_ple_slot_state(p_pool, p_conv, p_ngram, 99)

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    d_conv, d_ngram = bridge._ensure_ple_states(_dummy_model(), cfg, num_slots=8)
    d_pool = _Pool()
    d_sib = pd_mod.register_ple_slot_state(d_pool, d_conv, d_ngram, 99)

    p_entries = list(p_sib.iter_transfer_state_entries())
    d_entries = list(d_sib.iter_transfer_state_entries())
    assert [e[0] for e in p_entries] == [e[0] for e in d_entries]
    assert [e[3] for e in p_entries] == [e[3] for e in d_entries]
    for (_, p_t, _, _), (_, d_t, _, _) in zip(p_entries, d_entries):
        assert p_t.is_contiguous() and d_t.is_contiguous()
        assert p_t.shape == d_t.shape
        assert p_t[0].nbytes == d_t[0].nbytes
        assert p_t.nbytes == d_t.nbytes

    # Cross-peer CPU slot round-trip between width-1 and width-3 peers.
    p_conv[3].fill_(7.0)
    p_ngram[3] = torch.tensor([11, 22], dtype=torch.int64)
    saved = p_sib.get_cpu_slots(torch.tensor([3]))
    d_sib.load_cpu_slots(saved, torch.tensor([5]))
    assert torch.equal(d_conv[5], p_conv[3])
    assert torch.equal(d_ngram[5], p_ngram[3])


def test_register_ple_slot_state_for_non_pd_serving_is_idempotent_and_copies_slots(
    ple_plugin_modules,
):
    pd_mod = ple_plugin_modules.pd

    class _FakeMambaPool:
        def __init__(self):
            self._slot_siblings = []

        def register_slot_state(self, state):
            self._slot_siblings.append(state)

        def copy_from(self, src_index, dst_index):
            for sib in self._slot_siblings:
                sib.copy_slots(src_index, dst_index)

        def clear_slots(self, indices):
            for sib in self._slot_siblings:
                sib.reset_slots(indices)

    req_pool = SimpleNamespace(mamba_pool=_FakeMambaPool())
    conv = torch.zeros((6, 4, 9), dtype=torch.bfloat16)
    ngram = torch.full((6, 2), 99, dtype=torch.int64)
    conv[2].fill_(3.5)
    ngram[2] = torch.tensor([11, 22], dtype=torch.int64)

    sib1 = pd_mod.register_ple_slot_state(req_pool, conv, ngram, 99)
    sib2 = pd_mod.register_ple_slot_state(req_pool, conv, ngram, 99)
    assert sib1 is sib2
    assert len(req_pool.mamba_pool._slot_siblings) == 1

    req_pool.mamba_pool.copy_from(
        torch.tensor([2], dtype=torch.int64), torch.tensor([4], dtype=torch.int64)
    )
    assert torch.equal(conv[4], conv[2])
    assert torch.equal(ngram[4], ngram[2])

    req_pool.mamba_pool.clear_slots(torch.tensor([4], dtype=torch.int64))
    assert torch.all(conv[4] == 0)
    assert torch.all(ngram[4] == 99)


def test_build_ple_metadata_registers_slot_state_and_wires_prefill_checkpoints(
    ple_plugin_modules, monkeypatch
):
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()
    registered = []
    req_pool = SimpleNamespace(
        mamba_pool=SimpleNamespace(register_slot_state=lambda s: registered.append(s)),
        translate_mamba_indices=lambda x: x + 1,
    )
    model = _dummy_model()

    class _PrefillMode:
        @staticmethod
        def is_decode_or_idle():
            return False

        @staticmethod
        def is_extend():
            return True

        @staticmethod
        def is_target_verify():
            return False

        @staticmethod
        def is_draft_extend_v2():
            return False

    fb = SimpleNamespace(
        forward_mode=_PrefillMode(),
        batch_size=3,
        num_padding=1,  # only rows 0, 1 are live; row 2 is graph padding
        req_to_token_pool=req_pool,
        extend_prefix_lens=torch.tensor([0, 0, 0], dtype=torch.int32),
        extend_seq_lens=torch.tensor([64, 64, 1], dtype=torch.int32),
        mamba_track_mask=torch.tensor([True, False, True], dtype=torch.bool),
        mamba_track_indices=torch.tensor([4, 5, 6], dtype=torch.int64),
        mamba_track_aligned_lens=lambda: torch.tensor([64, 64, 64], dtype=torch.int64),
    )
    gdn_md = SimpleNamespace(
        non_spec_state_indices_tensor=torch.tensor([1, 2, -1], dtype=torch.int32),
        non_spec_state_indices_in_tensor=torch.tensor([1, 2, -1], dtype=torch.int32),
        num_accepted_tokens=None,
    )
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: False)
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda _fb, _idx: 10)
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda _fb: req_pool)

    md = bridge.build_ple_metadata(
        cfg, fb, torch.arange(129, dtype=torch.int64), model=model, gdn_metadata=gdn_md
    )
    assert md is not None
    assert len(registered) == 1
    assert registered[0].conv is md.conv_state
    assert registered[0].ngram is md.ngram_state
    assert md.conv_state_out is None and md.ngram_state_out is None
    # Only live, masked row 0 produces a checkpoint target; already-resolved
    # physical slot 4 must not be translated a second time.
    assert md.checkpoint_targets is not None
    assert md.checkpoint_targets["rows"].tolist() == [0]
    assert md.checkpoint_targets["slots"].tolist() == [4]
    assert md.checkpoint_targets["offs"].tolist() == [64]


def test_commit_ple_state_after_mtp_verify_writes_scratch_into_committed_pool(
    ple_plugin_modules, monkeypatch
):
    bridge = ple_plugin_modules.bridge
    calls = []
    fake_ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")

    def _record(
        ngram,
        conv,
        src,
        dst,
        steps,
        *,
        history_width,
        conv_state_len,
        allow_full_reject=True,
        dst_ngram_state=None,
        dst_conv_state=None,
    ):
        calls.append(
            (
                ngram is spec_ngram,
                conv is spec_conv,
                dst_ngram_state is committed_ngram,
                dst_conv_state is committed_conv,
                src.tolist(),
                dst.tolist(),
                steps.tolist(),
                history_width,
                conv_state_len,
                allow_full_reject,
            )
        )

    fake_ops.commit_ple_spec_state = _record
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", fake_ops)

    committed_conv = torch.zeros((64, 16, 9), dtype=torch.bfloat16)
    committed_ngram = torch.zeros((64, 2), dtype=torch.int64)
    spec_conv = torch.zeros((4, 16, 12), dtype=torch.bfloat16)
    spec_ngram = torch.zeros((4, 5), dtype=torch.int64)
    lm = SimpleNamespace(
        _atom_ple_conv_state=committed_conv,
        _atom_ple_ngram_state=committed_ngram,
        _atom_ple_conv_spec_state=spec_conv,
        _atom_ple_ngram_spec_state=spec_ngram,
        _atom_ple_conv_history=9,
        _atom_ple_ngram_width=2,
    )
    wrapper = SimpleNamespace(_atom_lm=lm)

    # Physical Mamba slots (50, 61) exceed scratch rows (4); commit reads
    # batch-row scratch slots [0, 1] and writes into physical committed slots.
    bridge.commit_ple_state_after_mtp_verify(
        wrapper,
        torch.tensor([50, 61, -1], dtype=torch.int32),
        torch.tensor([2, -1], dtype=torch.int64),
        track_idx=torch.tensor([40, 55], dtype=torch.int64),
        steps_to_track=torch.tensor([1, -1], dtype=torch.int64),
    )

    assert calls == [
        (True, True, True, True, [0, 1], [40, 55], [1, -1], 2, 9, False),
        (True, True, True, True, [0, 1], [50, 61], [2, -1], 2, 9, True),
    ]

    # PP stable-row mode passes explicit scratch source rows (`spec_src_idx`).
    calls.clear()
    bridge.commit_ple_state_after_mtp_verify(
        wrapper,
        torch.tensor([50, 61], dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int64),
        spec_src_idx=torch.tensor([3, 1], dtype=torch.int64),
    )
    assert calls == [
        (True, True, True, True, [3, 1], [50, 61], [1, 0], 2, 9, True),
    ]


def test_replayssm_fallback_and_engaged_paths_commit_ple(
    ple_plugin_modules, monkeypatch
):
    bridge = ple_plugin_modules.bridge
    gdn_replayssm = ple_plugin_modules.gdn_replayssm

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
        lambda model, slot_idx, steps, *, track_idx=None, steps_to_track=None, spec_src_idx=None: (
            seen.append(
                (
                    slot_idx.tolist(),
                    steps.tolist(),
                    None if track_idx is None else track_idx.tolist(),
                    None if steps_to_track is None else steps_to_track.tolist(),
                    None if spec_src_idx is None else spec_src_idx.tolist(),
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
    assert seen == [([4, 2], [2, -1], [11, 13], [1, -1], None)]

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
        assert seen[-1] == ([4, 2], [1, 0], [12, 15], [0, -1], None)

        # 3. PP stable-row mode forwards `req_pool_indices[:n]` as `spec_src_idx`.
        fake_hybrid_mod.pp_spec_stable_rows_enabled = lambda: True
        backend.linear_attn_backend.req_to_token_pool.get_mamba_indices = (
            lambda reqs: reqs + 100
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([2, 0], dtype=torch.int64),
            None,
            None,
            model=SimpleNamespace(),
            req_pool_indices=torch.tensor([7, 3, 0], dtype=torch.int64),
        )
        assert seen[-1] == ([117, 113], [2, 0], None, None, [7, 3])
    finally:
        gdn_replayssm.reset_replay_runtime_for_tests()


@pytest.mark.parametrize("verify_width", [1, 3])
def test_build_ple_metadata_eager_target_verify_binds_scratch_outputs_and_zero_acceptance(
    ple_plugin_modules, monkeypatch, verify_width
):
    """Eager TARGET_VERIFY (`gdn_metadata=None`) must read committed fixed-width
    pools, write separate speculative scratch pools (including width-1 zero-step
    EAGLE verify), and pass zero acceptance."""
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()
    model = _dummy_model()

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

        @staticmethod
        def is_draft_extend_v2():
            return False

    qsl = torch.tensor(
        [0, verify_width, 2 * verify_width, 2 * verify_width], dtype=torch.int32
    )
    slots = torch.tensor([50, 61, -1], dtype=torch.int32)
    fb = SimpleNamespace(
        forward_mode=_VerifyMode(),
        batch_size=3,
        num_padding=1,
        spec_info=SimpleNamespace(draft_token_num=verify_width),
    )
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: False)
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda _fb, _g: (qsl, slots)
    )
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda _fb, _idx: 64)
    monkeypatch.setattr(
        bridge, "_get_qsa_graph_max_tokens_per_req", lambda: verify_width
    )
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda _fb: None)

    md = bridge.build_ple_metadata(
        cfg,
        fb,
        torch.arange(3 * verify_width, dtype=torch.int64),
        model=model,
        gdn_metadata=None,
    )
    assert md is not None
    assert md.conv_state is model._atom_ple_conv_state
    assert md.ngram_state is model._atom_ple_ngram_state
    assert md.conv_state.shape == (64, 16, 9)
    assert md.ngram_state.shape == (64, 2)
    assert md.conv_state_out is model._atom_ple_conv_spec_state
    assert md.ngram_state_out is model._atom_ple_ngram_spec_state
    assert md.conv_state_out is not md.conv_state
    assert md.ngram_state_out is not md.ngram_state
    # Scratch scales with verify batch capacity (3), not the 64-slot Mamba pool.
    assert md.conv_state_out.shape == (3, 16, 9 + verify_width)
    assert md.ngram_state_out.shape == (3, 2 + verify_width)
    assert md.state_indices_in.tolist() == [50, 61, -1]
    assert md.state_indices_out.tolist() == [0, 1, -1]
    assert md.num_accepted_tokens.tolist() == [0, 0, 0]
    assert md.checkpoint_targets is None


@pytest.mark.parametrize("verify_width", [1, 3])
def test_build_decode_graph_ple_metadata_target_verify_binds_scratch_outputs_and_zero_acceptance(
    ple_plugin_modules, monkeypatch, verify_width
):
    """Graph TARGET_VERIFY binds committed input pools, batch-sized scratch
    output pools (including width-1 verify), persistent scratch-row output
    indices, and persistent zero acceptance; ordinary non-speculative graph
    DECODE allocates no scratch and leaves it unbound."""
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()

    class _Mode:
        def __init__(self, *, verify: bool):
            self._verify = verify

        def is_decode_or_idle(self):
            return not self._verify

        def is_extend(self):
            return self._verify

        def is_target_verify(self):
            return self._verify

    qsl = torch.tensor(
        [0, verify_width, 2 * verify_width, 3 * verify_width], dtype=torch.int32
    )
    slots = torch.tensor([50, 61, -1], dtype=torch.int32)
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: True)
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda _fb, _g: (qsl, slots)
    )
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda _fb, _idx: 64)
    monkeypatch.setattr(
        bridge, "_get_qsa_graph_max_tokens_per_req", lambda: verify_width
    )
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda _fb: None)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "max_bs", 4)
    monkeypatch.setattr(
        bridge._DECODE_GRAPH, "has_initial_state", torch.ones(4, dtype=torch.bool)
    )
    zero_buf = torch.zeros(4, dtype=torch.int32)
    scratch_idx_buf = torch.arange(4, dtype=torch.int32)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "num_accepted_tokens", zero_buf)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "spec_scratch_indices", scratch_idx_buf)

    # Ordinary non-speculative graph DECODE on a fresh model allocates no scratch.
    decode_model = _dummy_model()
    fb_decode = SimpleNamespace(forward_mode=_Mode(verify=False), batch_size=2)
    md_d = bridge.build_ple_metadata(
        cfg,
        fb_decode,
        torch.arange(2, dtype=torch.int64),
        model=decode_model,
        gdn_metadata=None,
    )
    assert md_d is not None
    assert md_d.conv_state is decode_model._atom_ple_conv_state
    assert md_d.ngram_state is decode_model._atom_ple_ngram_state
    assert md_d.state_indices_in.tolist() == [50, 61]
    assert md_d.state_indices_out.tolist() == [50, 61]
    assert md_d.conv_state_out is None
    assert md_d.ngram_state_out is None
    assert md_d.num_accepted_tokens is None
    if verify_width == 1:
        assert getattr(decode_model, "_atom_ple_conv_spec_state", None) is None
        assert getattr(decode_model, "_atom_ple_ngram_spec_state", None) is None

    # Graph TARGET_VERIFY binds batch-sized (max_bs=4) width+verify_width scratch.
    verify_model = _dummy_model()
    fb_verify = SimpleNamespace(forward_mode=_Mode(verify=True), batch_size=3)
    md_v = bridge.build_ple_metadata(
        cfg,
        fb_verify,
        torch.arange(3 * verify_width, dtype=torch.int64),
        model=verify_model,
        gdn_metadata=None,
    )
    assert md_v is not None
    assert md_v.conv_state is verify_model._atom_ple_conv_state
    assert md_v.ngram_state is verify_model._atom_ple_ngram_state
    assert md_v.conv_state.shape == (64, 16, 9)
    assert md_v.ngram_state.shape == (64, 2)
    assert md_v.conv_state_out is verify_model._atom_ple_conv_spec_state
    assert md_v.ngram_state_out is verify_model._atom_ple_ngram_spec_state
    assert md_v.conv_state_out is not md_v.conv_state
    assert md_v.ngram_state_out is not md_v.ngram_state
    assert md_v.conv_state_out.shape == (4, 16, 9 + verify_width)
    assert md_v.ngram_state_out.shape == (4, 2 + verify_width)
    assert md_v.state_indices_in.tolist() == [50, 61, -1]
    assert md_v.state_indices_out.data_ptr() == scratch_idx_buf.data_ptr()
    assert md_v.state_indices_out.tolist() == [0, 1, 2]
    assert md_v.num_accepted_tokens.data_ptr() == zero_buf.data_ptr()
    assert md_v.num_accepted_tokens.tolist() == [0, 0, 0]


def test_eager_verify_above_captured_graph_scratch_uses_overflow_buffer_and_commits(
    ple_plugin_modules, monkeypatch
):
    """If eager TARGET_VERIFY exceeds the captured graph scratch ceiling, keep
    the graph-baked scratch untouched and commit from a transient overflow buffer."""
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()
    model = _dummy_model()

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

        @staticmethod
        def is_draft_extend_v2():
            return False

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda _fb: None)
    bridge._ensure_ple_states(model, cfg, num_slots=32, for_verify=True, spec_rows=2)
    graph_conv_spec = model._atom_ple_conv_spec_state
    graph_ngram_spec = model._atom_ple_ngram_spec_state
    assert graph_conv_spec.shape == (2, 16, 12)

    # Simulate CUDA-graph capture locking persistent buffers at max_bs=2.
    monkeypatch.setattr(bridge._DECODE_GRAPH, "active", True)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "max_bs", 2)
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: False)
    qsl = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
    slots = torch.tensor([10, 15, 20, 25], dtype=torch.int32)
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda _fb, _g: (qsl, slots)
    )
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda _fb, _idx: 32)

    fb = SimpleNamespace(
        forward_mode=_VerifyMode(),
        batch_size=4,
        spec_info=SimpleNamespace(draft_token_num=3),
    )
    md = bridge.build_ple_metadata(
        cfg, fb, torch.arange(12, dtype=torch.int64), model=model, gdn_metadata=None
    )
    assert md is not None
    # Graph-baked scratch stays untouched at 2 rows.
    assert model._atom_ple_conv_spec_state is graph_conv_spec
    assert model._atom_ple_ngram_spec_state is graph_ngram_spec
    # Eager metadata binds a 4-row overflow scratch with row indices [0, 1, 2, 3].
    assert md.conv_state_out is not graph_conv_spec
    assert md.conv_state_out.shape == (4, 16, 12)
    assert md.ngram_state_out.shape == (4, 5)
    assert md.state_indices_in.tolist() == [10, 15, 20, 25]
    assert md.state_indices_out.tolist() == [0, 1, 2, 3]

    # Post-verify commit reads from the overflow scratch and clears it afterward.
    seen_src = []
    fake_ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")
    fake_ops.commit_ple_spec_state = lambda ng, cv, src, dst, *a, **kw: seen_src.append(
        (ng is md.ngram_state_out, cv is md.conv_state_out, src.tolist(), dst.tolist())
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", fake_ops)
    bridge.commit_ple_state_after_mtp_verify(
        model, slots, torch.tensor([2, 1, 0, -1], dtype=torch.int64)
    )
    assert seen_src == [(True, True, [0, 1, 2, 3], [10, 15, 20, 25])]
    assert model._atom_ple_eager_spec_scratch is None
