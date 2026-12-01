# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU allocation contract for the actual K3 PP capture input factory.

Only the two tensor-allocation methods are loaded from production source;
loading the complete model imports hardware-specific kernels. These checks
catch the generic 2D bank that cannot be passed to real K3 attention-residual
kernels on downstream PP stages.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.models.utils import IntermediateTensors


@pytest.fixture
def model():
    source = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"
    tree = ast.parse(source.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiLinearModel"
    )
    names = {"make_empty_intermediate_tensors", "block_bank"}
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {m.name for m in methods} == names
    scope = {"torch": torch, "IntermediateTensors": IntermediateTensors}
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)  # noqa: S102
    return type("AllocationOnly", (), {m.name: scope[m.name] for m in methods})()


@pytest.mark.parametrize(
    "layers,block_size,blocks", [(93, 12, 8), (13, 12, 2), (24, 12, 2)]
)
@pytest.mark.parametrize("tokens", [1, 256])
def test_downstream_capture_uses_full_bank(model, layers, block_size, blocks, tokens):
    model.config = SimpleNamespace(
        hidden_size=16, num_hidden_layers=layers, attn_res_block_size=block_size
    )
    got = model.make_empty_intermediate_tensors(
        tokens, torch.bfloat16, torch.device("cpu")
    )
    hidden, bank = got["hidden_states"], got["block_residual"]
    assert hidden.shape == (tokens, 16)
    assert bank.shape == (tokens, blocks, 16)
    assert bank.dtype == hidden.dtype == torch.bfloat16
    assert bank.is_contiguous()
    assert torch.count_nonzero(hidden) == torch.count_nonzero(bank) == 0
    # The last block must exist even when the layer count is not divisible.
    bank[:, -1].fill_(7)
    assert torch.all(bank[:, -1] == 7)
    assert torch.count_nonzero(hidden) == 0


def test_no_attention_residual_bank_is_none(model):
    model.config = SimpleNamespace(hidden_size=16, num_hidden_layers=93)
    got = model.make_empty_intermediate_tensors(4, torch.float32, torch.device("cpu"))
    assert got["hidden_states"].shape == (4, 16)
    assert got["block_residual"] is None
