# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which aux layers the vLLM plugin arms on an EAGLE3-style target."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.plugin.vllm.eagle3_aux_layers import resolve_eagle3_aux_hidden_state_layers


def _model_default_unread():
    raise AssertionError("the model default must not be read")


@pytest.mark.parametrize(
    "spec_config, profile, expected",
    [
        (SimpleNamespace(eagle3_aux_layer_ids=[2, 9]), (5, 19, 33), (2, 9)),
        (SimpleNamespace(eagle3_aux_layer_ids=[]), (5, 19, 33), (5, 19, 33)),
        (SimpleNamespace(eagle3_aux_layer_ids=None), (5, 19, 33), (5, 19, 33)),
        (None, (5, 19, 33), (5, 19, 33)),
    ],
    ids=["configured-ids-win", "empty-ids", "unset-ids", "no-speculative-config"],
)
def test_configured_ids_then_the_profile_default(spec_config, profile, expected):
    assert (
        resolve_eagle3_aux_hidden_state_layers(
            spec_config,
            profile_layer_ids=profile,
            model_layer_ids=_model_default_unread,
        )
        == expected
    )


@pytest.mark.parametrize(
    "spec_config", [None, SimpleNamespace(eagle3_aux_layer_ids=[])]
)
def test_the_model_default_without_configured_ids_or_profile(spec_config):
    def model_layer_ids():
        return [2, 30, 57]

    assert resolve_eagle3_aux_hidden_state_layers(
        spec_config, profile_layer_ids=None, model_layer_ids=model_layer_ids
    ) == (2, 30, 57)
