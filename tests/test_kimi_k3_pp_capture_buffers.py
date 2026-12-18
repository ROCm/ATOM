# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Downstream graph inputs must match the received NCCL tensor layout.

The dev mailbox expands a closed prefix to a full bank. Main has no such
transport: its K3 forward rebuilds capacity from the received closed prefix.
Only the actual allocation/slicing methods are loaded to avoid GPU imports.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.models.utils import IntermediateTensors
from atom.utils.region_graph import TokenGraph


@pytest.fixture
def model_class():
    source = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"
    tree = ast.parse(source.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiLinearModel"
    )
    names = {"make_empty_intermediate_tensors", "block_bank", "block_bank_prefix"}
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {m.name for m in methods} == names
    scope = {"torch": torch, "IntermediateTensors": IntermediateTensors}
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)  # noqa: S102
    return type("AllocationOnly", (), {m.name: scope[m.name] for m in methods})


@pytest.mark.parametrize("start", [1, 12, 13, 24, 92])
@pytest.mark.parametrize("tokens", [1, 256])
def test_capture_key_matches_upstream_closed_bank(model_class, start, tokens):
    config = SimpleNamespace(
        hidden_size=16, num_hidden_layers=93, attn_res_block_size=12
    )
    upstream, downstream = model_class(), model_class()
    upstream.config = downstream.config = config
    upstream.start_layer, upstream.end_layer = 0, start
    downstream.start_layer = start
    hidden = torch.ones(tokens, 16, dtype=torch.bfloat16)
    bank = upstream.block_bank(hidden)
    bank.fill_(7)
    wire = upstream.block_bank_prefix(bank)
    # NCCL metadata carries shape/dtype/device, not a source view's strides.
    # recv_tensor_dict allocates torch.empty(size); a size-1 source dimension
    # can retain the full-bank stride even after contiguous().
    received_bank = torch.empty(wire.shape, dtype=wire.dtype, device=wire.device)
    received_bank.copy_(wire)
    received = IntermediateTensors(
        {"hidden_states": hidden, "block_residual": received_bank}
    )
    capture = downstream.make_empty_intermediate_tensors(
        tokens, hidden.dtype, hidden.device
    )
    assert (
        capture["block_residual"].shape == wire.shape == (tokens, -(-start // 12), 16)
    )
    assert capture["block_residual"].stride() == received_bank.stride()
    assert capture["block_residual"].dtype == wire.dtype
    kwargs = {"intermediate_tensors": capture, "inputs_embeds": None}
    key = TokenGraph.key((torch.zeros(tokens, dtype=torch.int64),), kwargs)
    assert key == TokenGraph.key(
        (torch.zeros(tokens, dtype=torch.int64),),
        dict(kwargs, intermediate_tensors=received),
    )
    restored = downstream.block_bank(hidden, received_bank)
    assert restored.shape == (tokens, 8, 16)
    assert torch.all(restored[:, : wire.shape[1]] == 7)
    if wire.shape[1] < 8:
        wrong = IntermediateTensors({"hidden_states": hidden, "block_residual": bank})
        assert key != TokenGraph.key(
            (torch.zeros(tokens, dtype=torch.int64),),
            dict(kwargs, intermediate_tensors=wrong),
        )
        with pytest.raises(ValueError, match="received block prefix"):
            downstream.block_bank(hidden, bank)


def test_no_attention_residual_factory_keeps_main_layout(model_class):
    model = model_class()
    model.config = SimpleNamespace(hidden_size=16, num_hidden_layers=93)
    model.start_layer = 12
    got = model.make_empty_intermediate_tensors(4, torch.float32, torch.device("cpu"))
    assert got["hidden_states"].shape == (4, 16)
    assert got["block_residual"].shape == (4, 0, 16)
    assert model.block_bank(got["hidden_states"], got["block_residual"]) is None
