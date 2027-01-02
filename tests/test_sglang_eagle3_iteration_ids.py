# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU pin: EAGLE3 draft-extend forwards ``iteration_ids`` on SGLang 1.0.0."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_bridge(monkeypatch):
    minimax_mod = types.ModuleType("atom.plugin.sglang.models.minimax_m3")
    minimax_mod.SGLangATOMMiniMaxM3Attention = object
    monkeypatch.setitem(
        sys.modules, "atom.plugin.sglang.models.minimax_m3", minimax_mod
    )
    bridge_path = (
        Path(__file__).resolve().parents[1]
        / "atom"
        / "plugin"
        / "sglang"
        / "eagle3_llama_bridge.py"
    )
    spec = importlib.util.spec_from_file_location(
        "test_eagle3_iteration_ids_bridge", bridge_path
    )
    bridge = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(bridge)
    return bridge


def test_draft_extend_forwards_iteration_ids(monkeypatch):
    """Prefill and decode wrappers must pass a 1.0.0 ``iteration_ids`` plan."""
    seen: dict[str, object] = {}

    class EagleDraftWorker:
        speculative_algorithm = SimpleNamespace(is_eagle3=lambda: False)
        speculative_num_draft_tokens = 1

        def _draft_extend_for_prefill(
            self,
            batch,
            target_hidden_states,
            next_token_ids,
            mm_input_embeds=None,
            iteration_ids=None,
            **extra,
        ):
            seen["prefill"] = iteration_ids
            return SimpleNamespace()

        def _draft_extend_for_decode(
            self, batch, batch_result, *, iteration_ids=None, **extra
        ):
            seen["decode"] = iteration_ids
            return SimpleNamespace()

    for name in ("sglang", "sglang.srt", "sglang.srt.speculative"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or types.ModuleType(name)
        )
    worker_mod = types.ModuleType("sglang.srt.speculative.eagle_worker_v2")
    worker_mod.EagleDraftWorker = EagleDraftWorker
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative.eagle_worker_v2", worker_mod
    )

    bridge = _load_bridge(monkeypatch)
    if hasattr(EagleDraftWorker, "_atom_eagle3_draft_extend_compat_patched"):
        delattr(EagleDraftWorker, "_atom_eagle3_draft_extend_compat_patched")
    bridge._patch_sglang_eagle3_draft_extend_compat()

    worker = EagleDraftWorker()
    plan = object()
    batch = SimpleNamespace(seq_lens=[0])
    ids = torch.zeros(1, dtype=torch.int32)
    ret = worker._draft_extend_for_prefill(batch, None, ids, iteration_ids=plan)
    assert seen["prefill"] is plan
    assert hasattr(ret, "_atom_sglang_eagle3_num_reject_tokens")
    worker._draft_extend_for_decode(batch, SimpleNamespace(), iteration_ids=plan)
    assert seen["decode"] is plan
