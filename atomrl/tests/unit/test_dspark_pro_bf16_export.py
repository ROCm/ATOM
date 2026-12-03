# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi K3.1 Pro BF16 exporter tests that do not require native ATOM."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/SDDD/Kimi_K3_1_Pro_SDDD_MI350_ATOM/scripts/export_dspark_hf.py"
)


@pytest.fixture
def exporter():
    spec = importlib.util.spec_from_file_location("pro_bf16_export", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def training_yaml(exporter, tmp_path):
    algorithm = {
        "draft": dict(exporter.PRO_DRAFT),
        "spec_distill": {
            "num_target_layers": 5,
            "aux_hidden_state_layer_ids": [75, 79, 83, 87, 91],
        },
    }
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({"algorithm": algorithm}), encoding="utf-8")
    return path, algorithm


def test_full_pro_geometry_and_rope(exporter, training_yaml):
    draft, distill = exporter._read_training_config(training_yaml[0])
    shapes = exporter._expected_shapes(draft, distill)
    assert len(shapes) == 67
    assert shapes["context_proj.weight"] == (7168, 35840)
    assert shapes["layers.4.self_attn.q_b_proj.weight"] == (18432, 1536)
    assert shapes["layers.4.self_attn.kv_b_proj.weight"] == (24576, 512)
    assert shapes["layers.4.mlp.gate_proj.weight"] == (14336, 7168)
    assert shapes["markov_head.markov_w2.weight"] == (163840, 512)

    served = exporter._build_config(draft, distill, plain=False)
    plain = exporter._build_config(draft, distill, plain=True)
    assert served["architectures"] == ["K3DSparkModel"]
    assert served["num_hidden_layers"] == served["num_nextn_predict_layers"] == 5
    assert served["target_num_hidden_layers"] == 93
    assert served["target_layer_ids"] == [75, 79, 83, 87, 91]
    assert served["mask_token_id"] == 163839
    assert served["block_size"] == 7
    assert served["full_attention_causal"] is served["dflash_config"]["causal"] is True
    assert served["torch_dtype"] == "bfloat16"
    assert served["max_position_embeddings"] == 1048576
    assert "quantization_config" not in served
    assert "rope_interleave" not in served
    assert served.pop("rope_parameters") == {
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 0.0,
        "mscale_all_dim": 0.0,
    }
    assert plain.pop("rope_parameters") == {
        "rope_theta": 1000000.0,
        "rope_type": "default",
    }
    assert served == plain


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("draft", "num_heads", 64, "num_heads"),
        ("draft", "mask_token_id", 163837, "mask_token_id"),
        ("draft", "block_causal", False, "block_causal"),
        ("draft", "block_causal", "true", "block_causal"),
        ("draft", "rope_scaling_type", "yarn", "plain RoPE"),
        (
            "spec_distill",
            "aux_hidden_state_layer_ids",
            [2, 23, 47, 71, 89],
            "layer_ids",
        ),
    ],
)
def test_pro_rejects_mismatched_training_yaml(
    exporter, training_yaml, section, key, value, message
):
    path, algorithm = training_yaml
    algorithm[section][key] = value
    path.write_text(yaml.safe_dump({"algorithm": algorithm}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        exporter._read_training_config(path)


def test_cli_serializes_draft_only_and_refuses_to_replace_it(
    exporter, training_yaml, tmp_path, monkeypatch, capsys
):
    # Keep real checkpoint I/O but scale down the weight shapes. The full
    # geometry is verified separately without allocating the real matrices.
    monkeypatch.setattr(
        exporter,
        "_expected_shapes",
        lambda *_: {"context_proj.weight": (2, 3), "final_norm.weight": (2,)},
    )
    ckpt, yarn, plain = (tmp_path / name for name in ("checkpoint.pt", "yarn", "plain"))
    state = {
        "fc.weight": torch.arange(6.0).reshape(3, 2).T,
        "norm.weight": torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
    }
    argv = [
        "--ckpt",
        str(ckpt),
        "--train-config",
        str(training_yaml[0]),
        "--output",
        str(yarn),
        "--plain-output",
        str(plain),
    ]
    torch.save({"step": 1, "state_dict": {"model_state_dict": state}}, ckpt)
    assert exporter.main(argv) == 0
    expected = {
        "context_proj.weight": state["fc.weight"].bfloat16(),
        "final_norm.weight": state["norm.weight"],
    }
    state["fc.weight"].add_(1)
    torch.save({"step": 2, "state_dict": {"model_state_dict": state}}, ckpt)
    with pytest.raises(SystemExit) as exc:
        exporter.main(argv)
    assert exc.value.code == 2
    assert "export destination already exists" in capsys.readouterr().err
    for out, rope_type in ((yarn, "yarn"), (plain, "default")):
        tensors = load_file(out / "model.safetensors")
        assert tensors.keys() == expected.keys()
        for name, tensor in tensors.items():
            torch.testing.assert_close(tensor, expected[name])
        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert index["metadata"] == {"total_parameters": 8, "total_size": 16}
        assert index["weight_map"] == dict.fromkeys(expected, "model.safetensors")
        config = json.loads((out / "config.json").read_text())
        assert config["rope_parameters"]["rope_type"] == rope_type


def test_failed_export_never_publishes_partial_weights(exporter, tmp_path, monkeypatch):
    out = tmp_path / "draft"
    write = Path.write_text

    def fail_config(path, *args, **kwargs):
        if path.name == "config.json":
            raise OSError("no space left")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_config)
    with pytest.raises(OSError, match="no space left"):
        exporter._write_export(out, {}, {}, tensors={"weight": torch.zeros(1)})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ({}, "missing fc.weight"),
        ({"fc.weight": torch.zeros(3)}, "expected shape"),
        ({"fc.weight": torch.zeros(2, dtype=torch.uint8)}, "unquantized"),
        (
            {"fc.weight": torch.zeros(2), "model.embed_tokens.weight": torch.zeros(1)},
            "draft-only",
        ),
        (
            {"fc.weight": torch.zeros(2), "lm_head.weight": torch.zeros(1)},
            "draft-only",
        ),
        (
            {"fc.weight": torch.zeros(2), "context_proj.weight": torch.zeros(2)},
            "unexpected context_proj.weight",
        ),
    ],
)
def test_draft_weights_are_checked_before_writing(exporter, state, message):
    with pytest.raises(ValueError, match=message):
        exporter._to_atom_tensors(state, {"context_proj.weight": (2,)})
