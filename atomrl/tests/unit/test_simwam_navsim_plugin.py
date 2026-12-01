# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how the SimWAM NAVSIM example reads LUMEN_ENABLE."""

import logging

import torch
from examples.SimWAM_NAVSIM import plugin


def test_lumen_linear_and_unknown_flags_are_ignored(caplog):
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        out = plugin.enable_lumen(model, "lumen_linear, nope")
    assert out is model
    assert model.forward == forward
    assert "lumen_linear is not supported" in caplog.text
    assert "Unknown LUMEN_ENABLE flag 'nope'" in caplog.text


def test_off_values_apply_nothing():
    model = torch.nn.Linear(4, 4)
    for spec in ("", "0", "off", "none, false"):
        assert plugin.enable_lumen(model, spec) is model


def test_train_graphs_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("SIMWAM_GRPO_TRAIN_GRAPH", "0")
    from examples.SimWAM_NAVSIM import train_graphs

    # off: returns before importing SimWAM
    assert train_graphs.install_train_graphs() is None
