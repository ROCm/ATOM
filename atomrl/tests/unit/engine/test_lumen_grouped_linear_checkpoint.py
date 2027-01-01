# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Loading a dist checkpoint into Lumen's grouped linear (the DSV4 experts), on CPU."""

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

pytest.importorskip(
    "megatron.core",
    reason="LumenGroupedLinear builds on megatron.core (CI's Python 3.12 job has it)",
)

_LUMEN = Path(__file__).resolve().parents[3] / "atomrl" / "lumen"


@pytest.fixture
def grouped_linear():
    """A LumenGroupedLinear on CPU. The atomrl.lumen, modules and quantize package
    __init__s query the GPU, so they are path-only packages here, for this test alone.
    """
    packages = {}
    for name, path in (
        ("atomrl.lumen", _LUMEN),
        ("atomrl.lumen.modules", _LUMEN / "modules"),
        ("atomrl.lumen.quantize", _LUMEN / "quantize"),
    ):
        packages[name] = types.ModuleType(name)
        packages[name].__path__ = [str(path)]
    config = SimpleNamespace(
        params_dtype=torch.float32,
        perform_initialization=False,
        expert_model_parallel_size=1,
    )
    with mock.patch.dict(sys.modules, packages):
        module = importlib.import_module("atomrl.lumen.modules.grouped_linear")
        with (
            mock.patch.object(module, "_get_tp_group", return_value=None),
            mock.patch.object(module, "_pg_size", return_value=1),
            mock.patch("torch.cuda.current_device", return_value="cpu"),
        ):
            yield module.LumenGroupedLinear(
                3, 4, 8, parallel_mode=None, config=config, init_method=lambda w: None
            )


def test_a_dist_checkpoint_with_an_extra_state_per_gemm_loads(grouped_linear):
    """_sharded_state_dict_grouped saves an extra state per GEMM; the module keeps one."""
    state = {
        name: torch.full_like(value, 2.0) if value.is_floating_point() else value
        for name, value in grouped_linear.state_dict().items()
    }
    for gemm_idx in (1, 2):
        state[f"_extra_state{gemm_idx}"] = torch.empty(0, dtype=torch.uint8)

    grouped_linear.load_state_dict(state)

    assert torch.equal(
        grouped_linear.weight2, torch.full_like(grouped_linear.weight2, 2.0)
    )


def test_a_key_the_module_does_not_have_is_still_refused(grouped_linear):
    state = dict(grouped_linear.state_dict())
    state["_extra_state1"] = torch.empty(0, dtype=torch.uint8)
    state["weight3"] = torch.zeros_like(grouped_linear.weight0)

    with pytest.raises(RuntimeError, match="weight3"):
        grouped_linear.load_state_dict(state)
