# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The inputs a downstream Kimi-K3 PP stage records its prefill graphs on.

A token graph replays a step only on its recording's shapes (`TokenGraph.key`),
so a stage records on the layout a step receives. The model's
`make_empty_intermediate_tensors` is a plain NCCL hop's: the closed blocks of
the attention-residual bank. The mailbox's `recv`, and an NCCL hop under
``ATOM_PP_TRIM_BANK`` (`expand_from_nccl`), hand over the full bank, which
`PPMailbox.as_received` gives the capture inputs.

Only the model's two allocation methods are loaded from source: the complete
model imports hardware-specific kernels.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.distributed.pp_mailbox import HopLayout, PPMailbox, closed_bank_blocks
from atom.models.utils import IntermediateTensors

LAYERS, BLOCK, HIDDEN = 93, 12, 16
BLOCKS = math.ceil(LAYERS / BLOCK)  # 8
# The stage starts of K3's PP8 split (12,13,13,13,12,11,11,8) and the bank's edges.
STARTS = (12, 25, 38, 51, 63, 74, 85, 1, 13, 24, 92)


@pytest.fixture
def stage():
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
    model = type("AllocationOnly", (), {m.name: scope[m.name] for m in methods})()
    model.config = SimpleNamespace(
        hidden_size=HIDDEN, num_hidden_layers=LAYERS, attn_res_block_size=BLOCK
    )
    return model


def _receiver(first_layer, hop):
    """A stage's receiving end, holding only what `as_received` reads."""
    box = object.__new__(PPMailbox)
    closed = closed_bank_blocks(first_layer, BLOCK, BLOCKS)
    box.in_layout = HopLayout(256, HIDDEN, BLOCKS, closed, 0, 2, 1)
    box.total_blocks = BLOCKS
    box.recv_enabled = hop == "mailbox"
    box.trim_nccl_bank = hop == "nccl_trim"
    return box


@pytest.mark.parametrize("hop", ["mailbox", "nccl_trim", "nccl"])
@pytest.mark.parametrize("first_layer", STARTS)
@pytest.mark.parametrize("tokens", [1, 256])
def test_capture_inputs_take_the_received_bank_layout(stage, tokens, first_layer, hop):
    stage.start_layer = first_layer
    got = stage.make_empty_intermediate_tensors(
        tokens, torch.bfloat16, torch.device("cpu")
    )
    closed = closed_bank_blocks(first_layer, BLOCK, BLOCKS)
    assert got["block_residual"].shape == (tokens, closed, HIDDEN)  # as sent

    _receiver(first_layer, hop).as_received(got.tensors)

    hidden, bank = got["hidden_states"], got["block_residual"]
    blocks = closed if hop == "nccl" else BLOCKS
    assert hidden.shape == (tokens, HIDDEN)
    assert bank.shape == (tokens, blocks, HIDDEN)
    assert bank.dtype == hidden.dtype == torch.bfloat16
    assert bank.is_contiguous()
    assert torch.count_nonzero(hidden) == torch.count_nonzero(bank) == 0
    # The stage's bank takes it as it takes a received step's: a full bank as
    # is (the stage writes its blocks there), the closed blocks into a new one.
    taken = stage.block_bank(hidden, bank)
    assert taken.shape == (tokens, BLOCKS, HIDDEN)
    assert (taken is bank) == (blocks == BLOCKS)


def test_the_first_stage_receives_nothing(stage):
    stage.start_layer = 0
    got = stage.make_empty_intermediate_tensors(4, torch.float32, torch.device("cpu"))
    box = _receiver(0, "mailbox")
    box.in_layout = None  # the first stage's
    box.as_received(got.tensors)
    assert got["block_residual"].shape == (4, 0, HIDDEN)
