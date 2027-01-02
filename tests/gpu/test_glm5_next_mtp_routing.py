# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""GLM-5-Next MTP's checkpoint remap and quant excludes, and the MTP draft
graph's staged residual shape: the model and the Eagle proposer import aiter
at load. The config routing is tests/test_glm5_next_mtp_routing.py.

Those modules are imported at use rather than at collection: aiter probes the
GPU arch at import."""

from types import SimpleNamespace

import pytest
import torch


def _mtp_symbols():
    from atom.models.glm5_next_mtp import Glm5NextMTP, _add_mtp_quant_excludes

    return Glm5NextMTP, _add_mtp_quant_excludes


def test_glm5_next_mtp_remaps_language_model_checkpoint_layer():
    Glm5NextMTP, _ = _mtp_symbols()
    model = object.__new__(Glm5NextMTP)
    model.config = SimpleNamespace(
        num_hidden_layers=45,
        num_nextn_predict_layers=1,
    )

    assert (
        model.remap_mtp_weight_name(
            "model.language_model.layers.45.self_attn.q_a_proj.weight"
        )
        == "model.layers.45.mtp_block.self_attn.q_a_proj.weight"
    )
    assert (
        model.remap_mtp_weight_name("model.language_model.layers.45.eh_proj.weight")
        == "model.layers.45.eh_proj.weight"
    )
    assert (
        model.remap_mtp_weight_name(
            "model.language_model.layers.45.shared_head.norm.weight"
        )
        == "model.layers.45.shared_head.norm.weight"
    )
    assert (
        model.remap_mtp_weight_name(
            "model.language_model.layers.44.self_attn.q_a_proj.weight"
        )
        is None
    )
    assert Glm5NextMTP.weights_mapping == {
        "index_kpool_compress_gate": "index_kpool_compress_gate.weight"
    }


def test_glm5_next_mtp_mirrors_block_quant_excludes():
    _, _add_mtp_quant_excludes = _mtp_symbols()
    quant_config = SimpleNamespace(
        exclude_layers=[
            "model.layers.45.self_attn.q_a_proj",
            "model.layers.45.input_layernorm",
            "model.layers.45.eh_proj",
            "model.layers.44.self_attn.q_a_proj",
        ],
        online_exclude_layers=["model.layers.45.mlp.gate"],
    )
    atom_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=45),
        quant_config=quant_config,
    )

    _add_mtp_quant_excludes(atom_config)

    assert "model.layers.45.mtp_block.self_attn.q_a_proj" in (
        quant_config.exclude_layers
    )
    assert "model.layers.45.mtp_block.input_layernorm" in (quant_config.exclude_layers)
    assert "model.layers.45.mtp_block.mlp.gate" in (quant_config.online_exclude_layers)
    assert "model.layers.45.mtp_block.eh_proj" not in quant_config.exclude_layers


@pytest.mark.parametrize(
    "architecture, expected, reuse_buffers",
    [
        ("Glm5NextMTPModel", (4096,), True),
        ("DeepseekV4MTPModel", (4, 4096), False),
        ("DeepSeekMTPModel", (4096,), True),
    ],
)
def test_mtp_graph_stages_actual_residual_shape(architecture, expected, reuse_buffers):
    from atom.spec_decode.eagle_proposer import EagleProposer

    hf = SimpleNamespace(architectures=[architecture], hidden_size=4096)
    if architecture != "DeepSeekMTPModel":
        hf.hc_mult = 4
    if architecture == "Glm5NextMTPModel":
        model_class, _ = _mtp_symbols()
        model = object.__new__(model_class)
    elif architecture == "DeepSeekMTPModel":
        from atom.models.deepseek_mtp import DeepSeekMTP

        model = object.__new__(DeepSeekMTP)
    else:
        model = SimpleNamespace()
    proposer = SimpleNamespace(
        runner=SimpleNamespace(use_mrope=False),
        mtp_k=3,
        speculative_config=SimpleNamespace(draft_model_hf_config=hf),
        model=model,
        dtype=torch.bfloat16,
        _step_forward=lambda *a, **kw: None,
        _step_head=lambda *a, **kw: None,
        _step_warmup_inputs=lambda *a, **kw: None,
        lossless=None,
    )
    (graph,) = EagleProposer._declare_draft_graphs(proposer)
    assert graph.inputs["hidden_states"].shape == expected
    assert proposer._reuse_step_buffers is reuse_buffers
    graph.bind(
        SimpleNamespace(max_num_seqs=8),
        "cpu",
        SimpleNamespace(gpu_forward_metrics=None),
    )
    source = torch.ones((4, *expected), dtype=torch.bfloat16)
    staged = graph.stage(4, {"hidden_states": source})["hidden_states"]
    assert staged.shape == (4, *expected)
    torch.testing.assert_close(staged, source)
