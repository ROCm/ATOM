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


def _spec(configured, profile_taps=None):
    profile = (
        None if profile_taps is None else SimpleNamespace(target_layer_ids=profile_taps)
    )
    return SimpleNamespace(eagle3_aux_layer_ids=configured, dflash2_profile=profile)


@pytest.mark.parametrize(
    "spec_config, expected",
    [
        (_spec([2, 9], (4, 18, 32)), (2, 9)),
        (_spec([], (4, 18, 32)), (5, 19, 33)),
        (_spec(None, (4, 18, 32)), (5, 19, 33)),
    ],
    ids=["configured-ids-win", "empty-ids", "unset-ids"],
)
def test_configured_ids_then_the_profile_default_as_one_based_ids(
    spec_config, expected
):
    assert (
        resolve_eagle3_aux_hidden_state_layers(
            spec_config, model_layer_ids=_model_default_unread
        )
        == expected
    )


@pytest.mark.parametrize("spec_config", [None, _spec([]), _spec(None)])
def test_the_model_default_without_configured_ids_or_profile(spec_config):
    def model_layer_ids():
        return [2, 30, 57]

    assert resolve_eagle3_aux_hidden_state_layers(
        spec_config, model_layer_ids=model_layer_ids
    ) == (2, 30, 57)
