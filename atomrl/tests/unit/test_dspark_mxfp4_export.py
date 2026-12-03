# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests of the Kimi K3 DSpark MXFP4 export; the real quantizer needs a GPU."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml
from atomrl.models import DSparkModel
from examples.harness.manifest import EXAMPLES_DIR
from safetensors.torch import load_file, save_file

EXAMPLE = EXAMPLES_DIR / "SDDD" / "Kimi_K3_SDDD_MI350_ATOM"
TRAIN_MXFP4_CONFIG = EXAMPLE / "configs" / "train_from_scratch_mxfp4.yaml"
LAYERS = 5


def _export_module():
    path = EXAMPLE / "scripts" / "export_mxfp4.py"
    spec = importlib.util.spec_from_file_location("k3_example_export_mxfp4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recipe_selection() -> dict:
    doc = yaml.safe_load(TRAIN_MXFP4_CONFIG.read_text(encoding="utf-8"))
    return doc["quantization"]["training"]["mxfp4_quant_weight_selection"]


def _fake_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(weight.shape[0], weight.shape[1] // 2, dtype=torch.uint8),
        torch.ones(weight.shape[0], weight.shape[1] // 32, dtype=torch.uint8),
    )


def test_quantize_model_state_preserves_bf16_and_adds_e8m0_scale() -> None:
    module = _export_module()
    assert (
        module.scale_key_for("layers.0.self_attn.q_b_proj.weight")
        == "layers.0.self_attn.q_b_proj.weight_scale"
    )
    selected = "layers.0.mlp.down_proj.weight"
    state = {
        selected: torch.randn(32, 64, dtype=torch.bfloat16),
        "layers.0.self_attn.q_a_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16),
    }
    selection = {
        "mode": "explicit",
        "include_quant_weight": ["layers.*.mlp.down_proj.weight"],
    }

    output, report, hits = module.quantize_model_state(state, selection, _fake_quantize)

    assert output[selected].shape == (32, 32)
    assert output[selected].dtype == torch.uint8
    scale = output["layers.0.mlp.down_proj.weight_scale"]
    assert scale.shape == (32, 2)
    assert scale.dtype == torch.uint8
    assert output["layers.0.self_attn.q_a_proj.weight"].dtype == torch.bfloat16
    assert report[0]["logical_shape"] == [32, 64]
    assert hits == {"layers.*.mlp.down_proj.weight": 1}


def test_quantize_model_state_lets_an_exclude_win() -> None:
    module = _export_module()
    state = {
        f"layers.{i}.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16)
        for i in range(2)
    }
    selection = {
        "mode": "explicit",
        "include_quant_weight": ["layers.*.mlp.down_proj.weight"],
        "exclude_quant_weight": ["layers.1.mlp.down_proj.weight"],
    }

    output, report, _ = module.quantize_model_state(state, selection, _fake_quantize)

    assert output["layers.0.mlp.down_proj.weight"].dtype == torch.uint8
    assert output["layers.1.mlp.down_proj.weight"].dtype == torch.bfloat16
    assert [entry["weight"] for entry in report] == ["layers.0.mlp.down_proj.weight"]


def test_quantize_model_state_touches_only_the_layer_gemms() -> None:
    module = _export_module()
    state = {
        "embed_tokens.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "layers.0.input_layernorm.weight": torch.randn(32, dtype=torch.bfloat16),
        "layers.0.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16),
    }
    selection = {"mode": "explicit", "include_quant_weight": ["*.weight"]}

    output, report, _ = module.quantize_model_state(state, selection, _fake_quantize)

    assert [entry["weight"] for entry in report] == ["layers.0.mlp.down_proj.weight"]
    assert output["embed_tokens.weight"].dtype == torch.bfloat16
    assert output["markov_head.markov_w1.weight"].dtype == torch.bfloat16


def test_export_quant_config_is_quark_mxfp4() -> None:
    module = _export_module()
    exclude = ["context_proj", "layers.*.self_attn.fused_qkv_a_proj"]

    assert module.atom_quantization_config(exclude) == {
        "quant_method": "quark",
        "global_quant_config": {
            "weight": {"qscheme": "per_group", "dtype": "fp4_e2m1"},
            "input_tensors": {"is_dynamic": True},
        },
        "exclude": exclude,
    }


def test_atom_bf16_modules_follow_the_training_selection() -> None:
    module = _export_module()

    modules = module.atom_bf16_modules(_recipe_selection(), LAYERS)

    assert sorted(modules) == ["context_proj", "layers.*.self_attn.fused_qkv_a_proj"]


def test_atom_bf16_modules_name_the_layers_a_selection_leaves_out() -> None:
    module = _export_module()
    selection = _recipe_selection()
    selection["exclude_quant_weight"] = [
        *selection["exclude_quant_weight"],
        "layers.4.mlp.down_proj.weight",
    ]

    modules = module.atom_bf16_modules(selection, LAYERS)

    assert sorted(modules) == [
        "context_proj",
        "layers.*.self_attn.fused_qkv_a_proj",
        "layers.4.mlp.down_proj",
    ]


@pytest.mark.parametrize(
    ("dropped", "other_half"),
    [
        ("layers.*.mlp.up_proj.weight", "gate_proj"),
        ("layers.*.mlp.gate_proj.weight", "up_proj"),
    ],
)
def test_half_of_a_fused_pair_is_refused(dropped: str, other_half: str) -> None:
    module = _export_module()
    selection = _recipe_selection()
    selection["include_quant_weight"].remove(dropped)

    with pytest.raises(ValueError, match="gate_up_proj") as refused:
        module.atom_bf16_modules(selection, LAYERS)

    assert "gate_proj" in str(refused.value) and "up_proj" in str(refused.value)
    assert other_half in str(refused.value)


def test_half_of_the_fused_qkv_a_pair_is_refused() -> None:
    module = _export_module()
    selection = _recipe_selection()
    selection["exclude_quant_weight"].remove("layers.*.self_attn.q_a_proj.weight")
    selection["include_quant_weight"].append("layers.*.self_attn.q_a_proj.weight")

    with pytest.raises(ValueError, match="kv_a_proj_with_mqa"):
        module.atom_bf16_modules(selection, LAYERS)


@pytest.mark.parametrize(
    "weight",
    ["fc.weight", "markov_head.markov_w2.weight", "confidence_head.proj.weight"],
)
def test_a_weight_atom_serves_only_in_bf16_is_refused(weight: str) -> None:
    module = _export_module()
    selection = _recipe_selection()
    selection["exclude_quant_weight"] = [
        pattern
        for pattern in selection["exclude_quant_weight"]
        if pattern.split(".")[0] != weight.split(".")[0]
    ]
    selection["include_quant_weight"].append(weight)

    with pytest.raises(ValueError, match=weight.replace(".", r"\.")):
        module.atom_bf16_modules(selection, LAYERS)


def test_the_export_quantizer_needs_a_gpu() -> None:
    module = _export_module()

    with pytest.raises(ValueError, match="cuda"):
        module._production_quantizer(torch.device("cpu"))


# --------------------------------------------------------------- end to end
def _small_draft() -> DSparkModel:
    # Every quantized GEMM's input width is a multiple of the 32-wide block.
    return DSparkModel(
        hidden_dim=32,
        vocab_size=64,
        num_heads=4,
        num_kv_heads=4,
        num_layers=LAYERS,
        num_target_layers=5,
        block_size=3,
        ffn_dim=64,
        anchor_num=4,
        markov_rank=8,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=63,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
    )


def _write_training_run(tmp_path: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    checkpoint = tmp_path / "checkpoint_500.pt"
    state = {"model_state_dict": _small_draft().state_dict()}
    torch.save({"step": 500, "state_dict": state}, checkpoint)
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    key = "language_model.model.embed_tokens.weight"
    save_file(
        {key: torch.randn(64, 32)}, str(teacher / "model-00001-of-00001.safetensors")
    )
    (teacher / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    return checkpoint, teacher


def _export(module, tmp_path: Path, checkpoint: Path, teacher: Path, **kwargs):
    kwargs.setdefault("quantize_fn", _fake_quantize)
    return module.export_checkpoint(
        checkpoint=checkpoint,
        base_model=teacher,
        train_config=TRAIN_MXFP4_CONFIG,
        bf16_output=tmp_path / "draft-bf16",
        output_dir=tmp_path / "draft-mxfp4",
        # The small draft's sizes are not Kimi K3's.
        check_config=False,
        **kwargs,
    )


def _tensors(directory: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(directory.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors


def test_export_writes_the_mxfp4_draft_beside_its_bf16_export(tmp_path) -> None:
    module = _export_module()
    checkpoint, teacher = _write_training_run(tmp_path)

    manifest = _export(module, tmp_path, checkpoint, teacher)

    bf16 = _tensors(tmp_path / "draft-bf16")
    mxfp4 = _tensors(tmp_path / "draft-mxfp4")
    gemms = (
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "self_attn.q_b_proj",
        "self_attn.kv_b_proj",
        "self_attn.o_proj",
    )
    quantized = {f"layers.{i}.{name}.weight" for i in range(LAYERS) for name in gemms}
    assert {entry["weight"] for entry in manifest["quantized_weights"]} == quantized
    assert set(mxfp4) == set(bf16) | {
        key.removesuffix(".weight") + ".weight_scale" for key in quantized
    }
    for name, tensor in bf16.items():
        if name in quantized:
            assert mxfp4[name].dtype == torch.uint8, name
            assert mxfp4[name].shape == (tensor.shape[0], tensor.shape[1] // 2), name
        else:
            assert torch.equal(mxfp4[name], tensor), name

    index = json.loads(
        (tmp_path / "draft-mxfp4" / "model.safetensors.index.json").read_text()
    )
    assert set(index["weight_map"]) == set(mxfp4)
    config = json.loads((tmp_path / "draft-mxfp4" / "config.json").read_text())
    assert config["quantization_config"] == module.atom_quantization_config(
        ["context_proj", "layers.*.self_attn.fused_qkv_a_proj"]
    )
    assert config["mxfp4_export"]["weight_block_size"] == [1, 32]
    assert "quantization_config" not in json.loads(
        (tmp_path / "draft-bf16" / "config.json").read_text()
    )
    written = json.loads((tmp_path / "draft-mxfp4" / "mxfp4_manifest.json").read_text())
    assert written["atom_exclude"] == config["quantization_config"]["exclude"]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "checkpoint_500.pt",
        "draft-bf16",
        "draft-mxfp4",
        "teacher",
    ]


def test_export_keeps_existing_output_unless_forced(tmp_path) -> None:
    module = _export_module()
    checkpoint, teacher = _write_training_run(tmp_path)
    _export(module, tmp_path, checkpoint, teacher)

    with pytest.raises(FileExistsError, match="--force"):
        _export(module, tmp_path, checkpoint, teacher)
    (tmp_path / "draft-mxfp4" / "stale").write_text("x")
    _export(module, tmp_path, checkpoint, teacher, force=True)
    assert not (tmp_path / "draft-mxfp4" / "stale").exists()


def test_a_failed_export_leaves_no_output(tmp_path) -> None:
    module = _export_module()
    checkpoint, teacher = _write_training_run(tmp_path)

    def broken(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed, scale = _fake_quantize(weight)
        return packed, scale.to(torch.float32)

    with pytest.raises(RuntimeError, match="uint8"):
        _export(module, tmp_path, checkpoint, teacher, quantize_fn=broken)
    assert not (tmp_path / "draft-mxfp4").exists()
    assert not list(tmp_path.glob("draft-mxfp4.tmp-*"))
