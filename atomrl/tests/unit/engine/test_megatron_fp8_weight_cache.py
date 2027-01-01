# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TE's cached FP8 weights in the loops that do not go through Megatron's schedules."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine


class _TELayer(torch.nn.Module):
    # A layer after its first forward: Megatron has cleared the flag, and TE
    # holds the FP8 cast of the weights that forward saw.
    def __init__(self):
        super().__init__()
        self.is_first_microbatch = False
        self._fp8_workspaces = {"weight": torch.zeros(4)}


class _Model(torch.nn.Module):
    # What ``MegatronModule.set_is_first_microbatch`` does under an FP8 config.
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_TELayer(), _TELayer()])

    def set_is_first_microbatch(self):
        for m in self.modules():
            if hasattr(m, "is_first_microbatch"):
                m.is_first_microbatch = True


class _Stop(Exception):
    pass


class _EmptyBatch:
    batch_size = 0
    meta: ClassVar[dict] = {}

    def __getitem__(self, key):
        raise _Stop


def _engine(cls):
    eng = object.__new__(cls)
    eng.engine_config = {}
    eng._tfcfg = SimpleNamespace(fp8="e4m3")
    eng.module = _Model()
    eng._cur_lr = lambda: 0.0
    return eng


def test_a_log_prob_forward_casts_the_fp8_weights_afresh():
    # The reference forward swaps the reference weights in and then must read
    # their cast, not the one the last update left behind.
    eng = _engine(MegatronBaseEngine)
    with pytest.raises(_Stop):
        eng.engine_compute_log_probs(_EmptyBatch())
    assert [m.is_first_microbatch for m in eng.module.layers] == [True, True]


def test_an_update_casts_the_fp8_weights_afresh():
    eng = _engine(MegatronBaseEngine)
    eng.engine_update_policy(_EmptyBatch())
    assert [m.is_first_microbatch for m in eng.module.layers] == [True, True]


@pytest.mark.parametrize("fails", [False, True])
def test_an_update_keeps_the_fp8_weight_copies(fails):
    # With the rollout on other workers nothing else can use that memory, so
    # the next forward refills the copies rather than allocating them again.
    eng = _engine(MegatronNativeEngine)

    def update(batch):
        if fails:
            raise _Stop
        return {}

    eng._update_policy = update
    if fails:
        with pytest.raises(_Stop):
            eng.engine_update_policy(_EmptyBatch())
    else:
        eng.engine_update_policy(_EmptyBatch())
    assert all(m._fp8_workspaces for m in eng.module.layers)


@pytest.mark.parametrize("fp8", ["e4m3", None])
def test_giving_memory_back_drops_the_fp8_weight_copies(fp8):
    # The actor gives memory back before a colocated rollout takes it.
    eng = _engine(MegatronNativeEngine)
    eng._tfcfg.fp8 = fp8
    eng.release_runtime_caches()
    kept = [bool(m._fp8_workspaces) for m in eng.module.layers]
    assert kept == [fp8 is None] * 2


def test_bf16_update_skips_fp8_workspace_traversal(monkeypatch):
    eng = _engine(MegatronNativeEngine)
    eng._tfcfg.fp8 = None
    eng._update_policy = lambda _: {}
    monkeypatch.setattr(
        eng, "release_fp8_weight_caches", lambda: pytest.fail("BF16 FP8 cache walk")
    )
    eng.engine_update_policy(_EmptyBatch())
