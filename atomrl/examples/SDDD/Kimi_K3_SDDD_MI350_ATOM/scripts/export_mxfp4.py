#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Export a Kimi K3 DSpark draft trained in MXFP4 as the checkpoint ATOM serves.

The weights the training config selects for MXFP4 are written as packed E2M1
bytes with one uint8 E8M0 scale per 1x32 group, the layout of ATOM's
``per_1x32`` A4W4 path; every other tensor stays bfloat16. The export is for
serving only: training resumes from the trainer checkpoint, never from this.

It first runs scripts/export_dspark_hf.py into ``--bf16-output``, a complete
bf16 draft in its own right, and quantizes that into ``--output``. The ATOM
modules left in bf16 become the exclude list of config.json's quantization
config, derived from the training selection. ATOM loads q_a_proj with
kv_a_proj_with_mqa, and gate_proj with up_proj, into one fused GEMM each, so a
selection that quantizes one half of a pair is refused, as is one that
quantizes a weight ATOM does not quantize.

Quantizing needs a GPU; run it in the training image.

    python3 scripts/export_mxfp4.py --ckpt "$CKPT_DIR/checkpoint_57849.pt" \\
        --base-model "$MODEL_PATH" \\
        --train-config configs/train_from_scratch_mxfp4.yaml \\
        --bf16-output "$DRAFT_DIR-bf16" --output "$DRAFT_DIR"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
import yaml
from atomrl.lumen.mxfp4_policy import (
    classify_mxfp4_weight,
    coerce_mxfp4_quant_weight_selection,
)
from safetensors.torch import load_file, save_file

BLOCK_SIZE = 32
FORMAT_NAME = "atom_k3_dspark_mxfp4_v1"
SCALE_SUFFIX = ".weight_scale"
# Each GEMM of a draft layer, by its training name, and the ATOM module it
# loads into. Two names on one module are the halves of a fused GEMM.
_LAYER_GEMMS = {
    "self_attn.q_a_proj": "self_attn.fused_qkv_a_proj",
    "self_attn.kv_a_proj_with_mqa": "self_attn.fused_qkv_a_proj",
    "self_attn.q_b_proj": "self_attn.q_b_proj",
    "self_attn.kv_b_proj": "self_attn.kv_b_proj",
    "self_attn.o_proj": "self_attn.o_proj",
    "mlp.gate_proj": "mlp.gate_up_proj",
    "mlp.up_proj": "mlp.gate_up_proj",
    "mlp.down_proj": "mlp.down_proj",
}
# The draft's other Linear weights, with the ATOM module each belongs to. ATOM
# quantizes none of them.
_BF16_ONLY = {
    "fc.weight": "context_proj",
    "markov_head.markov_w2.weight": "markov_head",
    "confidence_head.proj.weight": "confidence_head",
}
QuantizeFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def _bf16_export_module():
    path = Path(__file__).resolve().parent / "export_dspark_hf.py"
    spec = importlib.util.spec_from_file_location("k3_export_dspark_hf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atom_quantization_config(exclude: list[str]) -> dict[str, object]:
    return {
        "quant_method": "quark",
        "global_quant_config": {
            "weight": {"qscheme": "per_group", "dtype": "fp4_e2m1"},
            "input_tensors": {"is_dynamic": True},
        },
        "exclude": exclude,
    }


def scale_key_for(weight_key: str) -> str:
    if not weight_key.endswith(".weight"):
        raise ValueError(f"expected a .weight key, got {weight_key!r}")
    return weight_key.removesuffix(".weight") + SCALE_SUFFIX


def _selected(name: str, selection) -> bool:
    return classify_mxfp4_weight(name, selection)[0] == "selected"


def atom_bf16_modules(selection: Mapping, layer_count: int) -> list[str]:
    """The ATOM modules the export leaves in bf16: config.json's exclude list."""
    selection = coerce_mxfp4_quant_weight_selection(selection)
    for weight, module in _BF16_ONLY.items():
        if _selected(weight, selection):
            raise ValueError(
                f"{weight} is selected for MXFP4, but ATOM does not quantize "
                f"{module}; exclude it"
            )
    bf16_layers: dict[str, list[int]] = {}
    for layer in range(layer_count):
        halves: dict[str, dict[str, bool]] = {}
        for name, module in _LAYER_GEMMS.items():
            weight = f"layers.{layer}.{name}.weight"
            halves.setdefault(module, {})[weight] = _selected(weight, selection)
        for module, picked in halves.items():
            if len(set(picked.values())) > 1:
                raise ValueError(
                    f"ATOM loads {' and '.join(picked)} into one {module}; "
                    "select both for MXFP4 or neither"
                )
            if not any(picked.values()):
                bf16_layers.setdefault(module, []).append(layer)
    modules = ["context_proj"]
    for module, layers in bf16_layers.items():
        if len(layers) == layer_count:
            modules.append(f"layers.*.{module}")
        else:
            modules.extend(f"layers.{layer}.{module}" for layer in layers)
    return modules


def quantize_model_state(
    model_state: Mapping[str, torch.Tensor],
    selection: Mapping,
    quantize_fn: QuantizeFn,
) -> tuple[OrderedDict[str, torch.Tensor], list[dict[str, object]], dict[str, int]]:
    """Quantize the selected layer GEMM weights of an exported bf16 draft."""
    selection = coerce_mxfp4_quant_weight_selection(selection)
    output: OrderedDict[str, torch.Tensor] = OrderedDict()
    quantized: list[dict[str, object]] = []
    hits = dict.fromkeys(selection.include_quant_weight, 0)

    for name, value in model_state.items():
        parts = name.split(".")
        is_layer_gemm = (
            len(parts) == 5
            and parts[0] == "layers"
            and parts[-1] == "weight"
            and ".".join(parts[2:4]) in _LAYER_GEMMS
        )
        status, patterns = classify_mxfp4_weight(name, selection)
        if not is_layer_gemm or status != "selected":
            output[name] = value.contiguous()
            continue
        if value.shape[-1] % BLOCK_SIZE:
            raise ValueError(
                f"{name} reduction dim {value.shape[-1]} is not divisible by "
                f"MXFP4 block size {BLOCK_SIZE}"
            )

        packed, scale = quantize_fn(value)
        expected_packed_shape = (value.shape[0], value.shape[1] // 2)
        expected_scale_shape = (value.shape[0], value.shape[1] // BLOCK_SIZE)
        if tuple(packed.shape) != expected_packed_shape:
            raise RuntimeError(
                f"{name}: packed shape {tuple(packed.shape)}, expected "
                f"{expected_packed_shape}"
            )
        if tuple(scale.shape) != expected_scale_shape:
            raise RuntimeError(
                f"{name}: scale shape {tuple(scale.shape)}, expected "
                f"{expected_scale_shape}"
            )
        if packed.dtype != torch.uint8 or scale.dtype != torch.uint8:
            raise RuntimeError(
                f"{name}: exporter requires uint8 packed weight/E8M0 scale, got "
                f"{packed.dtype}/{scale.dtype}"
            )

        output[name] = packed.cpu().contiguous()
        output[scale_key_for(name)] = scale.cpu().contiguous()
        quantized.append(
            {
                "weight": name,
                "logical_shape": list(value.shape),
                "packed_shape": list(packed.shape),
                "scale": scale_key_for(name),
                "scale_shape": list(scale.shape),
            }
        )
        for pattern in patterns:
            hits[pattern] += 1

    return output, quantized, hits


def _selection_from_training_yaml(path: Path) -> dict:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    training = document["quantization"]["training"]
    selection = training["mxfp4_quant_weight_selection"]
    if training.get("mxfp4") is not True or selection.get("mode") != "explicit":
        raise ValueError(
            "MXFP4 export requires training.mxfp4=true and explicit weight selection"
        )
    if not selection.get("include_quant_weight"):
        raise ValueError("include_quant_weight must be non-empty")
    return selection


def _production_quantizer(device: torch.device) -> QuantizeFn:
    if device.type != "cuda":
        raise ValueError("MXFP4 export requires --device cuda in the training image")
    from atomrl.lumen.ops.quantize.ops import convert_to_mxfp4

    def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight_device = weight.to(device=device, dtype=torch.bfloat16).contiguous()
        packed, scale = convert_to_mxfp4(
            weight_device,
            block_size=BLOCK_SIZE,
            axis=-1,
            use_sr=False,
            swizzle_scale=False,
        )
        result = packed.view(torch.uint8).cpu(), scale.view(torch.uint8).cpu()
        del weight_device, packed, scale
        torch.cuda.empty_cache()
        return result

    return quantize


def _clear(directory: Path, force: bool) -> None:
    if directory.exists():
        if not force:
            raise FileExistsError(f"{directory} already exists; pass --force")
        shutil.rmtree(directory)


def export_checkpoint(
    *,
    checkpoint: Path,
    base_model: Path,
    train_config: Path,
    bf16_output: Path,
    output_dir: Path,
    device: str = "cuda",
    force: bool = False,
    check_config: bool = True,
    quantize_fn: QuantizeFn | None = None,
) -> dict[str, object]:
    selection = _selection_from_training_yaml(train_config)
    if quantize_fn is None:
        quantize_fn = _production_quantizer(torch.device(device))
    bf16_export = _bf16_export_module()
    exclude = atom_bf16_modules(selection, bf16_export._NUM_LAYERS)

    _clear(bf16_output, force)
    _clear(output_dir, force)
    argv = [
        "--ckpt",
        str(checkpoint),
        "--base-model",
        str(base_model),
        "--output",
        str(bf16_output),
        "--train-config",
        str(train_config),
    ]
    bf16_export.main(argv if check_config else [*argv, "--skip-config-check"])

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(f"{output_dir.name}.tmp-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        index = json.loads(
            (bf16_output / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        output_weight_map: dict[str, str] = {}
        reports: list[dict[str, object]] = []
        pattern_hits = dict.fromkeys(selection["include_quant_weight"], 0)
        total_size = 0

        for shard_name in sorted(set(index["weight_map"].values())):
            state = load_file(bf16_output / shard_name, device="cpu")
            exported, quantized, hits = quantize_model_state(
                state, selection, quantize_fn
            )
            save_file(exported, staging / shard_name)
            for name, tensor in exported.items():
                output_weight_map[name] = shard_name
                total_size += tensor.numel() * tensor.element_size()
            reports.extend(quantized)
            for pattern, count in hits.items():
                pattern_hits[pattern] += count
            del state, exported

        unmatched = [pattern for pattern, count in pattern_hits.items() if count == 0]
        if unmatched:
            raise ValueError(
                f"include_quant_weight patterns matched no exported weight: "
                f"{unmatched}"
            )

        output_index = {
            "metadata": {
                "total_parameters": index["metadata"]["total_parameters"],
                "total_size": total_size,
            },
            "weight_map": dict(sorted(output_weight_map.items())),
        }
        (staging / "model.safetensors.index.json").write_text(
            json.dumps(output_index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        config = json.loads((bf16_output / "config.json").read_text(encoding="utf-8"))
        config["quantization_config"] = atom_quantization_config(exclude)
        config["mxfp4_export"] = {
            "format": FORMAT_NAME,
            "weight_block_size": [1, BLOCK_SIZE],
            "weight_storage_dtype": "uint8_packed_e2m1",
            "weight_scale_dtype": "uint8_e8m0",
            "weight_scale_suffix": SCALE_SUFFIX,
        }
        (staging / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        manifest: dict[str, object] = {
            "format": FORMAT_NAME,
            "source_checkpoint": str(checkpoint),
            "train_config": str(train_config),
            "block_size": [1, BLOCK_SIZE],
            "weight_storage_dtype": "uint8_packed_e2m1",
            "weight_scale_dtype": "uint8_e8m0",
            "weight_scale_suffix": SCALE_SUFFIX,
            "activation_scheme": "dynamic",
            "resumable_training_checkpoint": False,
            "quantized_weights": reports,
            "include_pattern_hits": pattern_hits,
            "atom_exclude": exclude,
        }
        (staging / "mxfp4_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="trainer checkpoint, checkpoint_<step>.pt",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        required=True,
        help="Kimi K3 model directory; its token embedding is copied into the draft",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        required=True,
        help="the MXFP4 training YAML this checkpoint came from",
    )
    parser.add_argument(
        "--bf16-output", type=Path, required=True, help="directory for the bf16 export"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="directory for the MXFP4 export"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--force", action="store_true", help="replace existing output directories"
    )
    parser.add_argument(
        "--skip-config-check",
        action="store_true",
        help="write config.json without comparing it with the training YAML",
    )
    args = parser.parse_args(argv)

    manifest = export_checkpoint(
        checkpoint=args.ckpt,
        base_model=args.base_model,
        train_config=args.train_config,
        bf16_output=args.bf16_output,
        output_dir=args.output,
        device=args.device,
        force=args.force,
        check_config=not args.skip_config_check,
    )
    print(
        f"Exported {len(manifest['quantized_weights'])} MXFP4 weights "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
