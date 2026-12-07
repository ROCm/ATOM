# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM engine arguments the plan can and cannot serve (no vLLM needed)."""

import json

import pytest
from atomrl.weight_sync.adapters.rollouts.vllm.probe import (
    ONLINE_QUANTIZATION,
    check_engine_args,
    map_engine_args,
)


@pytest.fixture
def model(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    return str(tmp_path)


def test_unquantized_bf16_passes(model):
    check_engine_args({}, model)
    check_engine_args({"dtype": "bfloat16"}, model)


@pytest.mark.parametrize("q", sorted(ONLINE_QUANTIZATION))
def test_online_quantization_passes(model, q):
    check_engine_args({"quantization": q}, model)


def test_other_quantization_is_rejected_and_names_what_is_supported(model):
    with pytest.raises(NotImplementedError) as e:
        check_engine_args({"quantization": "awq"}, model)
    msg = str(e.value)
    assert "'awq'" in msg and "fp8_per_block" in msg and "BF16" in msg


def test_non_bf16_dtype_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"torch_dtype": "float16"}))
    with pytest.raises(NotImplementedError, match="float16"):
        check_engine_args({}, str(tmp_path))


@pytest.mark.parametrize("q", sorted(ONLINE_QUANTIZATION))
def test_maps_are_captured_without_online_quantization(q):
    args = {"quantization": q, "quantization_config": {"ignore": ["x"]}, "seed": 1}
    assert map_engine_args(args) == {"seed": 1}
    assert args["quantization"] == q


def test_maps_keep_other_engine_args():
    assert map_engine_args(None) is None
    assert map_engine_args({"seed": 1}) == {"seed": 1}
