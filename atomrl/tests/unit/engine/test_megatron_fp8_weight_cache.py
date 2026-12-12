# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TE's cached FP8 weights in the loops that do not go through Megatron's schedules."""

from __future__ import annotations

from typing import ClassVar

import pytest
import torch
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine


class _TELayer(torch.nn.Module):
    # A layer after its first forward: Megatron has cleared the flag, and TE
    # holds the FP8 cast of the weights that forward saw.
    def __init__(self):
        super().__init__()
        self.is_first_microbatch = False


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


def _engine():
    eng = object.__new__(MegatronBaseEngine)
    eng.module = _Model()
    eng._cur_lr = lambda: 0.0
    return eng


def test_a_log_prob_forward_casts_the_fp8_weights_afresh():
    # The reference forward swaps the reference weights in and then must read
    # their cast, not the one the last update left behind.
    eng = _engine()
    with pytest.raises(_Stop):
        eng.engine_compute_log_probs(_EmptyBatch())
    assert [m.is_first_microbatch for m in eng.module.layers] == [True, True]


def test_an_update_casts_the_fp8_weights_afresh():
    eng = _engine()
    eng.engine_update_policy(_EmptyBatch())
    assert [m.is_first_microbatch for m in eng.module.layers] == [True, True]
