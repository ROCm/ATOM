# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regression tests for SGLang Qwen4Exp PLE speculative state lifecycle.

Collected by `.github/scripts/run_unit_tests.sh` (plain CPU runner, no GPU,
no aiter, no SGLang). Stubbed imports live inside a yielding fixture that
restores only its ATOM/SGLang/kernel module bindings and pre-existing parent
namespaces. Unrelated imports such as Torch's compiler registries stay intact.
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

    Restore the package bindings owned by this fixture, not process-global
    imports: removing freshly loaded Torch modules would leave their singleton
    registrations behind and make a later import fail.
    """
    tracked_prefixes = ("atom", "sglang", "aiter", "triton")

    def tracked(name):
        return any(name == p or name.startswith(p + ".") for p in tracked_prefixes)

    saved_modules = {name: mod for name, mod in sys.modules.items() if tracked(name)}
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
    stub_replay.resolve_replayssm_route = lambda route, **kw: route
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
            if tracked(name) and name not in saved_modules:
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


@pytest.fixture
def cpu_ple_commit(monkeypatch):
    """CPU implementation of the GPU window copy, not a call recorder."""
    ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")

    def commit(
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
        for source, dest, step in zip(src.tolist(), dst.tolist(), steps.tolist()):
            if source < 0 or dest < 0 or step < (-1 if allow_full_reject else 0):
                continue
            offset = step + 1
            if offset + history_width <= ngram.shape[1]:
                dst_ngram_state[dest] = ngram[source, offset : offset + history_width]
            if offset + conv_state_len <= conv.shape[2]:
                dst_conv_state[dest] = conv[source, :, offset : offset + conv_state_len]

    ops.commit_ple_spec_state = commit
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", ops)


@pytest.mark.parametrize("engaged", [False, True])
@pytest.mark.parametrize("stable_rows", [False, True])
@pytest.mark.parametrize("has_ple", [False, True])
def test_replayssm_verify_reuses_physical_indices_and_commits_windows(
    ple_plugin_modules, monkeypatch, cpu_ple_commit, engaged, stable_rows, has_ple
):
    bridge = ple_plugin_modules.bridge
    plugin = ple_plugin_modules.gdn_replayssm
    translations = []
    resolves = []
    hybrid_mod = ModuleType("sglang.srt.layers.attention.hybrid_linear_attn_backend")
    hybrid_mod.pp_spec_stable_rows_enabled = lambda: stable_rows

    class Hybrid:
        # The native fallback resolves IDs once and hands physical IDs to its
        # PLE post-scatter hook, just as SGLang 0.5.22 does.
        def update_mamba_state_after_mtp_verify(
            self, steps, track, track_steps, model, req_pool_indices=None
        ):
            linear = self.linear_attn_backend
            physical_track = linear._translate_mamba_indices(track)
            live = plugin._resolve_live_slot_indices(
                linear, len(steps), req_pool_indices
            )
            scatter(gdn_conv, window, live, steps)
            scatter(gdn_conv, window, physical_track, track_steps)
            if stable_rows:
                self._update_ple_state_after_mtp_verify(
                    live, steps, physical_track, track_steps, req_pool_indices
                )
            else:
                self._update_ple_state_after_mtp_verify(
                    live, steps, physical_track, track_steps
                )

        if stable_rows:

            def _update_ple_state_after_mtp_verify(
                self, live, steps, track, track_steps, src_indices_raw=None
            ):
                return None

        else:

            def _update_ple_state_after_mtp_verify(
                self, live, steps, track, track_steps
            ):
                return None

    hybrid_mod.HybridLinearAttnBackend = Hybrid
    monkeypatch.setitem(sys.modules, hybrid_mod.__name__, hybrid_mod)
    scatter_mod = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
    gdn_conv = torch.zeros(32, 1)
    window = torch.tensor([[[10.0], [11.0], [12.0]], [[20.0], [21.0], [22.0]]])

    def scatter(state, values, destinations, steps):
        for row, (dest, step) in enumerate(zip(destinations.tolist(), steps.tolist())):
            if dest >= 0 and step >= 0:
                state[dest] = values[row, step]

    scatter_mod.fused_conv_window_scatter_with_mask = scatter
    monkeypatch.setitem(sys.modules, scatter_mod.__name__, scatter_mod)

    def translate(indices):
        translations.append(indices.tolist())
        return torch.where(indices < 0, indices, indices + 10)

    def resolve(reqs):
        resolves.append(reqs.tolist())
        return reqs + 1

    backend = Hybrid()
    backend.linear_attn_backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([14, 12], dtype=torch.int32)
        ),
        _translate_mamba_indices=translate,
        req_to_token_pool=SimpleNamespace(
            get_mamba_indices=resolve,
            get_speculative_mamba2_params_all_layers=lambda: SimpleNamespace(
                conv=[gdn_conv], intermediate_conv_window=[window]
            ),
        ),
    )
    model = _dummy_model()
    if has_ple:
        monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
        conv, ngram = bridge._ensure_ple_states(
            model, _dummy_atom_config(), num_slots=32, for_verify=True, spec_rows=8
        )
        model._atom_ple_conv_spec_state.copy_(
            torch.arange(12).view(1, 1, 12).expand(8, 16, 12)
            + torch.arange(8).view(8, 1, 1) * 20
        )
        model._atom_ple_ngram_spec_state.copy_(
            torch.arange(5).view(1, 5).expand(8, 5)
            + torch.arange(8).view(8, 1) * 20
            + 100
        )
    plugin.reset_replay_runtime_for_tests()
    plugin.install_sglang_replayssm_commit()
    rt = plugin.replay_runtime()
    if engaged:
        rt.engaged = True
        rt.write_pos = torch.zeros(32, dtype=torch.int32)
        rt.max_query_len = 3
        rt.cache_len = 16

        def advance(cursor, slots, accepted, *args):
            cursor[slots.long()] += accepted

        monkeypatch.setattr(plugin, "replayssm_commit", advance)
    try:
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([1, -1]),
            torch.tensor([6, -1]),
            torch.tensor([0, -1]),
            SimpleNamespace(_atom_lm=model),
            req_pool_indices=torch.tensor([3, 1]) if stable_rows else None,
        )
        expected_translations = [[6, -1], [4, 2]] if stable_rows else [[6, -1]]
        assert sorted(translations) == sorted(expected_translations)
        assert resolves == ([[3, 1]] if stable_rows else [])
        assert gdn_conv[14].item() == 11
        assert gdn_conv[16].item() == 10
        assert gdn_conv[12].item() == 0
        if engaged:
            assert rt.write_pos[14].item() == 2
            assert rt.write_pos[12].item() == 0
        if has_ple:
            row_offset = 60 if stable_rows else 0
            assert torch.equal(ngram[14], torch.tensor([102, 103]) + row_offset)
            assert torch.equal(ngram[12], torch.tensor([120, 121]))
            assert torch.equal(ngram[16], torch.tensor([101, 102]) + row_offset)
            assert torch.equal(
                conv[14, 0], torch.arange(2, 11, dtype=conv.dtype) + row_offset
            )
            assert torch.equal(conv[12, 0], torch.arange(20, 29, dtype=conv.dtype))
            assert torch.equal(
                conv[16, 0], torch.arange(1, 10, dtype=conv.dtype) + row_offset
            )
            assert torch.all(ngram[0] == 99)
    finally:
        plugin.reset_replay_runtime_for_tests()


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


def test_graph_verify_undersized_scratch_routes_overflow_and_rejects_capture(
    ple_plugin_modules, monkeypatch
):
    """If scratch was pre-allocated smaller than a graph-buffer verify batch
    (e.g. PD pre-alloc before `_DECODE_GRAPH.active`), non-capturing verify
    routes through overflow without touching captured storage, while active
    CUDA-graph capture fails loudly instead of writing out of bounds."""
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

    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: 3)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda _fb: None)
    bridge._ensure_ple_states(model, cfg, num_slots=16, for_verify=True, spec_rows=1)
    undersized_conv = model._atom_ple_conv_spec_state
    assert undersized_conv.shape == (1, 16, 12)

    qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
    slots = torch.tensor([5, 9], dtype=torch.int32)
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda _fb: True)
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda _fb, _g: (qsl, slots)
    )
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda _fb, _idx: 16)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "active", True)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "max_bs", 8)
    monkeypatch.setattr(
        bridge._DECODE_GRAPH, "has_initial_state", torch.ones(8, dtype=torch.bool)
    )
    monkeypatch.setattr(
        bridge._DECODE_GRAPH, "num_accepted_tokens", torch.zeros(8, dtype=torch.int32)
    )
    monkeypatch.setattr(
        bridge._DECODE_GRAPH, "spec_scratch_indices", torch.arange(8, dtype=torch.int32)
    )

    fb = SimpleNamespace(forward_mode=_VerifyMode(), batch_size=2)
    # Non-capturing: routes through overflow buffer without replacing captured storage.
    monkeypatch.setattr(bridge, "_is_capturing", lambda: False)
    md = bridge.build_ple_metadata(
        cfg, fb, torch.arange(6, dtype=torch.int64), model=model, gdn_metadata=None
    )
    assert md is not None
    assert model._atom_ple_conv_spec_state is undersized_conv
    assert md.conv_state_out is not undersized_conv
    assert md.conv_state_out.shape == (8, 16, 12)
    assert md.ngram_state_out.shape == (8, 5)
    assert md.state_indices_out.tolist() == [0, 1]

    # Active CUDA-graph capture: refuses to bake an OOB scratch write.
    monkeypatch.setattr(bridge, "_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="speculative scratch too small"):
        bridge.build_ple_metadata(
            cfg, fb, torch.arange(6, dtype=torch.int64), model=model, gdn_metadata=None
        )


def test_commit_ple_state_reuses_high_water_src_index_buffer(
    ple_plugin_modules, monkeypatch
):
    """Repeated non-PP MTP commits reuse a persistent high-water `0..n-1`
    index buffer instead of allocating a fresh arange tensor every round."""
    bridge = ple_plugin_modules.bridge
    ptrs = []
    fake_ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")
    fake_ops.commit_ple_spec_state = lambda ng, cv, src, dst, *a, **kw: ptrs.append(
        (src.data_ptr(), src.tolist())
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", fake_ops)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "spec_scratch_indices", None)

    lm = SimpleNamespace(
        _atom_ple_conv_state=torch.zeros((16, 16, 9), dtype=torch.bfloat16),
        _atom_ple_ngram_state=torch.zeros((16, 2), dtype=torch.int64),
        _atom_ple_conv_spec_state=torch.zeros((8, 16, 12), dtype=torch.bfloat16),
        _atom_ple_ngram_spec_state=torch.zeros((8, 5), dtype=torch.int64),
        _atom_ple_conv_history=9,
        _atom_ple_ngram_width=2,
    )
    bridge.commit_ple_state_after_mtp_verify(
        lm,
        torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        torch.tensor([2, 1, 0, -1], dtype=torch.int64),
    )
    bridge.commit_ple_state_after_mtp_verify(
        lm,
        torch.tensor([5, 6], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int64),
    )
    assert ptrs[0][1] == [0, 1, 2, 3]
    assert ptrs[1][1] == [0, 1]
    assert ptrs[0][0] == ptrs[1][0]

    # When decode-graph `spec_scratch_indices` is present, reuse it directly.
    graph_buf = torch.arange(8, dtype=torch.int32)
    monkeypatch.setattr(bridge._DECODE_GRAPH, "spec_scratch_indices", graph_buf)
    ptrs.clear()
    bridge.commit_ple_state_after_mtp_verify(
        lm,
        torch.tensor([5, 6, 7], dtype=torch.int32),
        torch.tensor([0, 1, 2], dtype=torch.int64),
    )
    assert ptrs == [(graph_buf.data_ptr(), [0, 1, 2])]


def test_prefill_checkpoint_targets_cuda_masked_path_avoids_nonzero_sync(
    ple_plugin_modules, monkeypatch
):
    """When prefill track inputs live on CUDA, `_prefill_ple_checkpoint_targets`
    builds fixed-size masked targets without calling `.nonzero()` (no host sync)."""
    bridge = ple_plugin_modules.bridge

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor):
            self._t = t
            self.is_cuda = True

        def __getitem__(self, item):
            return _FakeCudaTensor(self._t[item])

        def to(self, *, device=None, dtype=None):
            return self._t.to(device=device, dtype=dtype)

    def _forbid_nonzero(self, *args, **kwargs):
        raise AssertionError("CUDA prefill checkpoint path must not call nonzero()")

    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid_nonzero)
    fb = SimpleNamespace(
        mamba_track_mask=_FakeCudaTensor(
            torch.tensor([True, False, True, True], dtype=torch.bool)
        ),
        mamba_track_indices=_FakeCudaTensor(
            torch.tensor([4, 5, -1, 7], dtype=torch.int64)
        ),
        mamba_track_aligned_lens=lambda: _FakeCudaTensor(
            torch.tensor([64, 64, 64, 4], dtype=torch.int64)
        ),
    )
    targets = bridge._prefill_ple_checkpoint_targets(
        fb,
        live_bs=4,
        conv_hist=9,
        ngram_width=2,
        last_slot=10,
        device=torch.device("cpu"),
    )
    assert targets is not None
    # Row 0 valid; row 1 mask=False; row 2 slot=-1; row 3 off=4 < min_window(9).
    assert targets["rows"].tolist() == [0, -1, -1, -1]
    assert targets["slots"].tolist() == [4, -1, -1, -1]
    assert targets["offs"].tolist() == [64, 0, 0, 0]


def test_decode_radix_tracking_copies_ple_once_at_last_gdn_layer_in_both_branches_and_epilogue(
    ple_plugin_modules, monkeypatch
):
    """Exercise real `attention_gdn._track_mamba_radix_slots` (both coalesced
    all-layers and per-layer fallback branches) and the post-replay epilogue
    `track_mamba_radix_after_decode_graph`, asserting PLE is copied once at
    the last GDN layer with live `[:bs]` indices and mask."""
    # Scoped stubs for GDN ops so `attention_gdn` imports cleanly in CPU CI.
    stub_attn_gdn = ModuleType("atom.model_ops.attention_gdn")
    stub_attn_gdn.GatedDeltaNet = object
    stub_attn_gdn.fused_gdn_gating = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "atom.model_ops.attention_gdn", stub_attn_gdn)

    stub_gdn_attn = ModuleType("atom.model_ops.attentions.gdn_attn")
    stub_gdn_attn.GDNAttentionMetadata = SimpleNamespace
    stub_gdn_attn.compute_causal_conv1d_metadata = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.attentions.gdn_attn", stub_gdn_attn
    )

    stub_fla = ModuleType("atom.model_ops.fla_ops")
    stub_fla.fused_recurrent_gated_delta_rule = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "atom.model_ops.fla_ops", stub_fla)

    stub_chunk = ModuleType("atom.model_ops.fla_ops.chunk")
    stub_chunk.pop_last_intermediate_states = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "atom.model_ops.fla_ops.chunk", stub_chunk)

    stub_front = ModuleType("atom.model_ops.fla_ops.gdn_prefill_front")
    stub_front.FrontSchedule = object
    stub_front.try_prefill_front = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.fla_ops.gdn_prefill_front", stub_front
    )

    stub_fused = ModuleType("atom.model_ops.fla_ops.gdn_fused_decode")
    stub_fused.can_replay = lambda *a, **kw: False
    stub_fused.in_proj_rows = lambda *a, **kw: None
    stub_fused.try_fused_decode = lambda *a, **kw: False
    stub_fused.try_fused_verify = lambda *a, **kw: False
    stub_fused.warn_unused = lambda **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.fla_ops.gdn_fused_decode", stub_fused
    )

    sys.modules["atom.model_ops.fla_ops.replayssm"].replayssm_gated_delta_rule = (
        lambda *a, **kw: None
    )
    stub_conv = ModuleType("atom.model_ops.mamba_ops.causal_conv1d")
    stub_conv.GDNGating = object
    stub_conv.causal_conv1d_update = lambda *a, **kw: None
    monkeypatch.setitem(
        sys.modules, "atom.model_ops.mamba_ops.causal_conv1d", stub_conv
    )

    sys.modules.pop("atom.plugin.sglang.attention_backend.attention_gdn", None)
    attention_gdn = importlib.import_module(
        "atom.plugin.sglang.attention_backend.attention_gdn"
    )

    all_layers_calls = []
    per_layer_calls = []
    ple_calls = []

    fake_scatter = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
    fake_scatter.track_mamba_states_all_layers = (
        lambda cp, sp, ci, tm, ti, bs, **kw: all_layers_calls.append(
            (ci.tolist(), ti.tolist(), tm.tolist(), bs, kw.get("check_freed_slots"))
        )
    )
    fake_scatter.track_mamba_states_if_needed = (
        lambda c, s, ci, tm, ti, bs, **kw: per_layer_calls.append(
            (ci.tolist(), ti.tolist(), tm.tolist(), bs, kw.get("check_freed_slots"))
        )
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.mamba.mamba_state_scatter_triton",
        fake_scatter,
    )
    fake_ple_ops = ModuleType("atom.model_ops.qwen4_exp.ops.ple")
    fake_ple_ops.copy_ple_state_slots = (
        lambda ng, cv, src, dst, mask, n: ple_calls.append(
            (
                ng is ple_ngram,
                cv is ple_conv,
                src.tolist(),
                dst.tolist(),
                mask.tolist(),
                n,
            )
        )
    )
    monkeypatch.setitem(sys.modules, "atom.model_ops.qwen4_exp.ops.ple", fake_ple_ops)

    ple_conv = torch.zeros((16, 4, 9), dtype=torch.bfloat16)
    ple_ngram = torch.zeros((16, 2), dtype=torch.int64)
    layer_cache = SimpleNamespace(conv=[torch.zeros(1)], temporal=torch.zeros(1))
    pool = SimpleNamespace(
        mamba_map={0: 0, 5: 1},
        mamba2_layer_cache=lambda _lid: layer_cache,
        _atom_pd_ple=SimpleNamespace(conv=ple_conv, ngram=ple_ngram),
    )
    fm = SimpleNamespace(
        mamba_cache_indices=torch.tensor([3, 7, -1, 9], dtype=torch.int32),
        mamba_track_indices=torch.tensor([10, 11, -1, 12], dtype=torch.int32),
    )

    class _DecodeMode:
        @staticmethod
        def is_decode_or_idle():
            return True

    def _make_backend(*, coalesced: bool):
        linear = SimpleNamespace(
            forward_metadata=fm,
            req_to_token_pool=pool,
            _track_pools=(
                (lambda: (torch.zeros(1), torch.zeros(1), 1)) if coalesced else None
            ),
        )
        return SimpleNamespace(linear_attn_backend=linear)

    # 1. Coalesced branch: layer 0 is skipped; last layer (5) copies PLE once.
    fb = SimpleNamespace(
        forward_mode=_DecodeMode(),
        batch_size=3,
        mamba_track_mask=torch.tensor([True, False, True, True], dtype=torch.bool),
        attn_backend=_make_backend(coalesced=True),
    )
    attention_gdn._track_mamba_radix_slots(fb, 0)
    assert all_layers_calls == []
    assert ple_calls == []
    attention_gdn._track_mamba_radix_slots(fb, 5)
    assert all_layers_calls == [
        ([3, 7, -1], [10, 11, -1], [True, False, True], 3, True)
    ]
    assert ple_calls == [(True, True, [3, 7, -1], [10, 11, -1], [True, False, True], 3)]

    # 2. Per-layer fallback branch: layer 0 tracks GDN only; last layer (5) copies PLE once.
    ple_calls.clear()
    per_layer_calls.clear()
    fb.attn_backend = _make_backend(coalesced=False)
    attention_gdn._track_mamba_radix_slots(fb, 0)
    assert len(per_layer_calls) == 1
    assert ple_calls == []
    attention_gdn._track_mamba_radix_slots(fb, 5)
    assert len(per_layer_calls) == 2
    assert ple_calls == [(True, True, [3, 7, -1], [10, 11, -1], [True, False, True], 3)]

    # 3. Post-replay epilogue drives both branches and copies PLE once each.
    for coalesced in (True, False):
        ple_calls.clear()
        all_layers_calls.clear()
        per_layer_calls.clear()
        fb_ep = SimpleNamespace(
            forward_mode=_DecodeMode(),
            batch_size=3,
            mamba_track_mask=torch.tensor([True, False, True, True], dtype=torch.bool),
        )
        attention_gdn.track_mamba_radix_after_decode_graph(
            fb_ep, attn_backend=_make_backend(coalesced=coalesced)
        )
        assert ple_calls == [
            (True, True, [3, 7, -1], [10, 11, -1], [True, False, True], 3)
        ]


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("reserve_maximum", [False, True])
def test_verify_width_3_to_5_same_eight_rows_preserves_both_windows(
    ple_plugin_modules, monkeypatch, cpu_ple_commit, graph, reserve_maximum
):
    """Adaptive maxima reserve width 5 before width-3 capture. A pre-existing
    width-3 binding instead uses eager overflow or refuses capture, never a
    silently truncated n-gram or convolution commit at unchanged row count."""
    bridge = ple_plugin_modules.bridge
    model = _dummy_model()
    cfg = _dummy_atom_config()
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_spec = lambda: SimpleNamespace(speculative_num_draft_tokens=3)
    runtime.max_speculative_num_draft_tokens = lambda: 5 if reserve_maximum else 3
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(bridge, "_use_decode_graph_buffers", lambda fb: graph)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda fb: None)
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda fb, idx: 16)
    monkeypatch.setattr(bridge, "_is_capturing", lambda: False)
    monkeypatch.setattr(bridge, "_get_cuda_graph_max_bs", lambda: 8)
    monkeypatch.setattr(bridge, "_server_args", lambda: None)
    monkeypatch.setattr(bridge, "_pp_spec_stable_rows_enabled", lambda: False)

    class VerifyMode:
        def is_decode_or_idle(self):
            return False

        def is_extend(self):
            return True

        def is_target_verify(self):
            return True

        def is_draft_extend_v2(self):
            return False

    slots = torch.arange(8, 16, dtype=torch.int32)
    fb = SimpleNamespace(
        forward_mode=VerifyMode(),
        batch_size=8,
        spec_info=SimpleNamespace(draft_token_num=3),
    )
    # Use the real graph-buffer allocator to publish the freeze boundary.
    bridge._DECODE_GRAPH.allocate_once(
        max_bs=8, max_tokens=40, max_pages=1, device=torch.device("cpu")
    )
    monkeypatch.setattr(
        bridge,
        "_linear_static_ple_slots",
        lambda fb, md: (
            torch.arange(9, dtype=torch.int32) * fb.spec_info.draft_token_num,
            slots,
        ),
    )
    first = bridge.build_ple_metadata(
        cfg, fb, torch.arange(24), model=model, gdn_metadata=None
    )
    captured_conv = model._atom_ple_conv_spec_state
    captured_ngram = model._atom_ple_ngram_spec_state
    assert first.conv_state_out.shape == (8, 16, 14 if reserve_maximum else 12)
    assert first.ngram_state_out.shape == (8, 7 if reserve_maximum else 5)

    fb.spec_info.draft_token_num = 5
    if not reserve_maximum and graph:
        monkeypatch.setattr(bridge, "_is_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="speculative scratch too small"):
            bridge.build_ple_metadata(
                cfg, fb, torch.arange(40), model=model, gdn_metadata=None
            )
        monkeypatch.setattr(bridge, "_is_capturing", lambda: False)
    wider = bridge.build_ple_metadata(
        cfg, fb, torch.arange(40), model=model, gdn_metadata=None
    )
    assert model._atom_ple_conv_spec_state is captured_conv
    assert model._atom_ple_ngram_spec_state is captured_ngram
    assert wider.conv_state_out.shape == (8, 16, 14)
    assert wider.ngram_state_out.shape == (8, 7)
    assert (wider.conv_state_out is captured_conv) == reserve_maximum
    assert (wider.ngram_state_out is captured_ngram) == reserve_maximum
    wider.conv_state_out.copy_(torch.arange(14).view(1, 1, 14).expand(8, 16, 14))
    wider.ngram_state_out.copy_(torch.arange(7).view(1, 7).expand(8, 7) + 100)
    bridge.commit_ple_state_after_mtp_verify(model, slots, torch.full((8,), 4))
    assert torch.equal(
        model._atom_ple_conv_state[8:],
        torch.arange(5, 14, dtype=torch.bfloat16).view(1, 1, 9).expand(8, 16, 9),
    )
    assert torch.equal(
        model._atom_ple_ngram_state[8:], torch.tensor([105, 106]).expand(8, 2)
    )


@pytest.mark.parametrize(
    "capacity,warmup_width",
    [(3, 5), (3, 3), (5, 5)],
    ids=["overflow-warmup", "grow-at-capture", "persistent-capture"],
)
def test_cached_entry_capture_owns_scratch_across_repeated_commits(
    ple_plugin_modules, monkeypatch, cpu_ple_commit, capacity, warmup_width
):
    """The forward entry must not bake eager overflow into a replay graph."""
    bridge = ple_plugin_modules.bridge
    cfg = _dummy_atom_config()
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(bridge, "_server_args", lambda: None)
    monkeypatch.setattr(bridge, "_get_qsa_graph_max_tokens_per_req", lambda: capacity)
    monkeypatch.setattr(bridge, "_get_cuda_graph_max_bs", lambda: 8)
    monkeypatch.setattr(bridge, "_resolve_ple_req_pool", lambda fb: None)
    monkeypatch.setattr(bridge, "_ple_state_pool_slots", lambda fb, idx: 16)
    monkeypatch.setattr(bridge, "_pp_spec_stable_rows_enabled", lambda: False)
    monkeypatch.setattr(bridge, "_is_draft_forward", lambda: False)
    capturing = [False]
    monkeypatch.setattr(bridge, "_is_capturing", lambda: capturing[0])
    bridge._ensure_ple_states(model, cfg, 16, for_verify=True, spec_rows=8)
    persistent = bridge._ple_spec_scratch(model)
    bridge._DECODE_GRAPH.allocate_once(
        max_bs=8, max_tokens=40, max_pages=1, device=torch.device("cpu")
    )
    # QSA construction is independent; retain its real graph-view writer so
    # warmup publishes last_qsa without manufacturing cached PLE metadata.
    monkeypatch.setattr(
        bridge,
        "build_qsa_metadata",
        lambda *args: bridge._DECODE_GRAPH.view_qsa(bs=8, num_tokens=40, max_seq_len=5),
    )
    slots = torch.arange(8, 16, dtype=torch.int32)
    starts = torch.arange(9, dtype=torch.int32) * warmup_width
    monkeypatch.setattr(
        bridge, "_linear_static_ple_slots", lambda fb, md: (starts, slots)
    )

    class VerifyMode:
        def is_decode_or_idle(self):
            return False

        def is_target_verify(self):
            return True

    fb = SimpleNamespace(
        forward_mode=VerifyMode(),
        batch_size=8,
        spec_info=SimpleNamespace(draft_token_num=warmup_width),
    )
    positions = torch.arange(40)

    def entry():
        return bridge.qwen4_exp_metadata_from_forward_batch(
            cfg, fb, positions, model=model, gdn_metadata=None
        ).ple_metadata

    warmup = entry()
    fb.spec_info.draft_token_num = 5
    starts.copy_(torch.arange(9, dtype=torch.int32) * 5)
    capturing[0] = True
    if capacity < 5:
        with pytest.raises(RuntimeError):
            entry()
        capturing[0] = False
        captured = None
    else:
        captured = entry()
        assert captured is warmup
        assert captured.conv_state_out is persistent[0]
        assert captured.ngram_state_out is persistent[1]
        capturing[0] = False

    for iteration in range(2):
        metadata = entry() if captured is None else captured
        metadata.conv_state_out.copy_(
            torch.arange(14).view(1, 1, 14).expand(8, 16, 14) + iteration * 100
        )
        metadata.ngram_state_out.copy_(
            torch.arange(7).view(1, 7).expand(8, 7) + 100 + iteration * 100
        )
        bridge.commit_ple_state_after_mtp_verify(model, slots, torch.full((8,), 4))
        assert model._atom_ple_conv_spec_state is persistent[0]
        assert model._atom_ple_ngram_spec_state is persistent[1]
        assert torch.equal(
            model._atom_ple_conv_state[8:],
            torch.arange(5, 14).view(1, 1, 9).expand(8, 16, 9) + iteration * 100,
        )
        assert torch.equal(
            model._atom_ple_ngram_state[8:],
            torch.tensor([105, 106]).expand(8, 2) + iteration * 100,
        )


def test_fixed_width_cli_reservation_without_adaptive_runtime_api(
    ple_plugin_modules, monkeypatch
):
    """Supported fixed-width SGLang still reserves its configured verify suffix."""
    bridge = ple_plugin_modules.bridge
    runtime = ModuleType("sglang.srt.runtime_context")
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(
        bridge,
        "_server_args",
        lambda: SimpleNamespace(speculative_num_draft_tokens=3),
    )
    model = _dummy_model()
    committed_conv, committed_ngram = bridge._ensure_ple_states(
        model, _dummy_atom_config(), 16, for_verify=True, spec_rows=8
    )
    assert committed_conv.shape == (16, 16, 9)
    assert committed_ngram.shape == (16, 2)
    assert model._atom_ple_conv_spec_state.shape == (8, 16, 12)
    assert model._atom_ple_ngram_spec_state.shape == (8, 5)
