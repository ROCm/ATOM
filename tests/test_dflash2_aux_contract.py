# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


def test_qwen35_layer_materializes_post_layer_hidden_state():
    with atom_under_stubs() as load:
        qwen = load("atom.models.qwen3_5")

    layer = SimpleNamespace(fuse_allreduce_norm=False)
    mlp_output = torch.tensor([[1.0, 2.0]])
    residual = torch.tensor([[10.0, 20.0]])

    hidden = qwen.Qwen3_5DecoderLayer.aux_hidden_state(layer, (mlp_output, residual))

    torch.testing.assert_close(hidden, residual + mlp_output)


def test_glm53_flash_layer_uses_configured_mhc_geometry():
    with atom_under_stubs() as load:
        glm = load("atom.models.glm5_next")

    layer = SimpleNamespace(
        hc=SimpleNamespace(hc_mult=3),
        config=SimpleNamespace(hidden_size=5),
        parameters=lambda: iter(()),
    )
    residual = torch.arange(30, dtype=torch.bfloat16).reshape(2, 3, 5)

    hidden = glm.Glm5NextDecoderLayer.aux_hidden_state(layer, residual)

    torch.testing.assert_close(hidden, residual.mean(dim=-2))


def test_shared_aux_layer_contract_validates_and_defaults():
    with atom_under_stubs() as load:
        utils = load("atom.models.utils")

    assert utils.validate_aux_hidden_state_layers((2, 5, 8), 10) == (2, 5, 8)
    assert utils.default_aux_hidden_state_layers(10) == (2, 5, 7)
    with pytest.raises(ValueError, match=r"\[1, 10\]"):
        utils.validate_aux_hidden_state_layers((0, 5), 10)
    with pytest.raises(ValueError, match="strictly increasing"):
        utils.validate_aux_hidden_state_layers((2, 2), 10)
    # Captures run in layer order: an unsorted list would hand the draft its
    # states permuted, so it is refused rather than sorted.
    with pytest.raises(ValueError, match="strictly increasing"):
        utils.validate_aux_hidden_state_layers((5, 2), 10)


def test_shared_aux_count_error_is_model_neutral():
    with atom_under_stubs() as load:
        utils = load("atom.models.utils")

    with pytest.raises(RuntimeError, match="captured 1 auxiliary states") as error:
        utils.validate_aux_hidden_state_count([torch.zeros(1, 2)], (2, 5), 0)
    assert "DFlash" not in str(error.value)


def test_aux_count_counts_only_the_boundaries_this_stage_owns():
    with atom_under_stubs() as load:
        utils = load("atom.models.utils")

    # A last PP stage running layers [4, 10) owns boundaries 5..10; boundary 2
    # and boundary 4 (layer 3's output) are an earlier stage's.
    state = torch.zeros(1, 2)
    utils.validate_aux_hidden_state_count([state, state], (2, 4, 5, 8), 4)
    with pytest.raises(RuntimeError, match="captured 1 auxiliary states for 2"):
        utils.validate_aux_hidden_state_count([state], (2, 4, 5, 8), 4)
    with pytest.raises(RuntimeError, match="captured 3 auxiliary states for 2"):
        utils.validate_aux_hidden_state_count([state] * 3, (2, 4, 5, 8), 4)


@pytest.mark.parametrize("reduced", [False, True])
def test_materialized_aux_state_reduces_only_a_partial_mlp_output(monkeypatch, reduced):
    with atom_under_stubs() as load:
        utils = load("atom.models.utils")

    calls = []

    def all_reduce(value):
        calls.append(value)
        return value * 4

    # The TP all-reduce `materialize_aux_hidden_state` imports when it reduces.
    communication_op = ModuleType("aiter.dist.communication_op")
    communication_op.tensor_model_parallel_all_reduce = all_reduce
    monkeypatch.setitem(sys.modules, "aiter.dist.communication_op", communication_op)
    mlp_output = torch.tensor([[1.0, 2.0]])
    residual = torch.tensor([[10.0, 20.0]])

    hidden = utils.materialize_aux_hidden_state(
        mlp_output, residual, reduce_results=reduced
    )

    torch.testing.assert_close(hidden, residual + mlp_output * (4 if reduced else 1))
    assert len(calls) == int(reduced)
