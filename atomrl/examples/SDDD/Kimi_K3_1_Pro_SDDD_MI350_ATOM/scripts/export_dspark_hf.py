#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Export an AtomRL Kimi K3.1 Pro DSpark checkpoint as a BF16 ATOM draft.

The export contains only trained draft tensors; native ATOM shares the token
embedding and LM head with the target. Serving uses YaRN with unscaled
attention; --plain-output writes the same weights with the training RoPE.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from safetensors.torch import save_file

DEFAULT_TRAIN_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "train_from_scratch.yaml"
)
VOCAB_SIZE = 163840
HIDDEN_SIZE = 7168
TARGET_NUM_HIDDEN_LAYERS = 93
TARGET_LAYERS = (75, 79, 83, 87, 91)
MAX_POSITION_EMBEDDINGS = 1048576

# These are the Pro draft's geometry and training semantics, not K3's.
PRO_DRAFT = {
    "num_layers": 5,
    "num_heads": 96,
    "num_kv_heads": 96,
    "ffn_dim": 14336,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000000.0,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "markov_rank": 512,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "mask_token_id": 163839,
    "block_size": 7,
    "block_causal": True,
}
DEPLOY_YARN = {
    "rope_type": "yarn",
    "factor": 32.0,
    "original_max_position_embeddings": 32768,
    "beta_fast": 32,
    "beta_slow": 1,
    # m(0) = 1 for both the rotary tables and the MLA softmax scale.
    "mscale": 0.0,
    "mscale_all_dim": 0.0,
}
# ATOM's name -> AtomRL's name. Unmatched names are ignored by native ATOM
# loading, so validate the entire trainer key set before proceeding.
RENAMED = {
    "context_proj.weight": "fc.weight",
    "context_norm.weight": "hidden_norm.weight",
    "final_norm.weight": "norm.weight",
}


def _read_training_config(path: Path) -> tuple[dict, dict]:
    with path.open(encoding="utf-8") as handle:
        # Inspect literals without needing dataset/cache interpolations.
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("algorithm"), dict):
        raise TypeError("training YAML must contain an algorithm mapping")
    algorithm = config["algorithm"]
    draft, distill = algorithm.get("draft"), algorithm.get("spec_distill")
    if not isinstance(draft, dict) or not isinstance(distill, dict):
        raise TypeError("training YAML must contain draft and spec_distill mappings")

    checks = [
        ("draft", draft, PRO_DRAFT),
        (
            "spec_distill",
            distill,
            {
                "num_target_layers": len(TARGET_LAYERS),
                "aux_hidden_state_layer_ids": list(TARGET_LAYERS),
            },
        ),
    ]
    problems = []
    for section, actual, expected in checks:
        for key, value in expected.items():
            given = actual.get(key)
            # Do not accept booleans in place of integers (or vice versa).
            if given != value or (
                type(value) in (bool, int) and type(given) is not type(value)
            ):
                problems.append(f"{section}.{key}: expected {value!r}, got {given!r}")
    extra_rope = sorted(
        key
        for key in draft
        if key.startswith("rope_")
        and key != "rope_theta"
        and not (key == "rope_scaling_type" and draft[key] is None)
    )
    if extra_rope:
        problems.append(f"training must use plain RoPE; found {extra_rope}")
    if problems:
        raise ValueError(
            "not a Kimi K3.1 Pro DSpark training config:\n" + "\n".join(problems)
        )
    return draft, distill


def _expected_shapes(draft: dict, distill: dict) -> dict[str, tuple[int, ...]]:
    h = HIDDEN_SIZE
    heads = draft["num_heads"]
    nope, rope, v = (
        draft["qk_nope_head_dim"],
        draft["qk_rope_head_dim"],
        draft["v_head_dim"],
    )
    q_lora, kv_lora = draft["q_lora_rank"], draft["kv_lora_rank"]
    ffn, rank = draft["ffn_dim"], draft["markov_rank"]
    layers = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "self_attn.q_a_proj.weight": (q_lora, h),
        "self_attn.q_a_layernorm.weight": (q_lora,),
        "self_attn.q_b_proj.weight": (heads * (nope + rope), q_lora),
        "self_attn.kv_a_proj_with_mqa.weight": (kv_lora + rope, h),
        "self_attn.kv_a_layernorm.weight": (kv_lora,),
        "self_attn.kv_b_proj.weight": (draft["num_kv_heads"] * (nope + v), kv_lora),
        "self_attn.o_proj.weight": (h, heads * v),
        "mlp.gate_proj.weight": (ffn, h),
        "mlp.up_proj.weight": (ffn, h),
        "mlp.down_proj.weight": (h, ffn),
    }
    return {
        "context_proj.weight": (h, h * distill["num_target_layers"]),
        "context_norm.weight": (h,),
        "final_norm.weight": (h,),
        "markov_head.markov_w1.weight": (VOCAB_SIZE, rank),
        "markov_head.markov_w2.weight": (VOCAB_SIZE, rank),
        "confidence_head.proj.weight": (1, h + rank),
        "confidence_head.proj.bias": (1,),
        **{
            f"layers.{i}.{name}": shape
            for i in range(draft["num_layers"])
            for name, shape in layers.items()
        },
    }


def _to_atom_tensors(state: dict, expected: dict) -> dict[str, torch.Tensor]:
    source = {RENAMED.get(key, key): (key, shape) for key, shape in expected.items()}
    problems = [f"missing {key}" for key in sorted(source.keys() - state.keys())]
    problems += [
        f"unexpected {key} (export accepts draft-only weights)"
        for key in sorted(state.keys() - source.keys())
    ]
    for key in sorted(source.keys() & state.keys()):
        _, shape = source[key]
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in (
            torch.bfloat16,
            torch.float32,
            torch.float16,
        ):
            problems.append(f"{key}: expected an unquantized floating-point tensor")
        elif tuple(tensor.shape) != shape:
            problems.append(f"{key}: expected shape {shape}, got {tuple(tensor.shape)}")
    if problems:
        raise ValueError(
            "checkpoint violates the ATOM draft contract:\n" + "\n".join(problems)
        )
    return {
        name: state[key].detach().to(torch.bfloat16, copy=True).contiguous()
        for key, (name, _) in sorted(source.items())
    }


def _build_config(draft: dict, distill: dict, *, plain: bool) -> dict:
    theta = draft["rope_theta"]
    rope = {"rope_type": "default"} if plain else DEPLOY_YARN
    return {
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": draft["ffn_dim"],
        "num_hidden_layers": draft["num_layers"],
        # All five draft layers bind their own rows in the target MLA pool.
        "num_nextn_predict_layers": draft["num_layers"],
        "num_attention_heads": draft["num_heads"],
        "num_key_value_heads": draft["num_kv_heads"],
        "q_lora_rank": draft["q_lora_rank"],
        "kv_lora_rank": draft["kv_lora_rank"],
        "qk_nope_head_dim": draft["qk_nope_head_dim"],
        "qk_rope_head_dim": draft["qk_rope_head_dim"],
        "v_head_dim": draft["v_head_dim"],
        "mla_use_nope": False,
        "mla_use_output_gate": False,
        "vocab_size": VOCAB_SIZE,
        "rms_norm_eps": draft["rms_norm_eps"],
        "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
        "rope_theta": theta,
        # Leave rope_interleave absent: native K3 DSpark defaults to the
        # trainer's interleaved pairs.
        "rope_parameters": {**rope, "rope_theta": theta},
        "num_target_layers": distill["num_target_layers"],
        "target_hidden_size": HIDDEN_SIZE,
        "target_num_hidden_layers": TARGET_NUM_HIDDEN_LAYERS,
        "target_layer_ids": distill["aux_hidden_state_layer_ids"],
        "mask_token_id": draft["mask_token_id"],
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "markov_rank": draft["markov_rank"],
        "markov_head_type": draft["markov_head_type"],
        "enable_confidence_head": draft["enable_confidence_head"],
        "confidence_head_with_markov": draft["confidence_head_with_markov"],
        "sample_from_anchor": True,
        "block_size": draft["block_size"],
        "sliding_window_non_causal": False,
        "full_attention_causal": draft["block_causal"],
        "dflash_config": {"causal": draft["block_causal"]},
        "tie_word_embeddings": False,
        "draft_vocab_size": VOCAB_SIZE,
        "torch_dtype": "bfloat16",
    }


def _require_new_output(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"export destination already exists: {output}")


def _write_export(
    output: Path, config: dict, index: dict, *, tensors=None, source: Path | None = None
) -> Path:
    _require_new_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination filesystem and publish only a complete export.
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
        staging = Path(temp) / "export"
        staging.mkdir()
        weight_file = staging / "model.safetensors"
        if source is None:
            save_file(tensors, weight_file)
        else:
            try:
                os.link(source, weight_file)
            except OSError:
                shutil.copyfile(source, weight_file)
        for name, data in (
            ("model.safetensors.index.json", index),
            ("config.json", config),
        ):
            (staging / name).write_text(
                json.dumps(data, indent=2) + "\n", encoding="utf-8"
            )
        _require_new_output(output)
        staging.rename(output)
    return output / weight_file.name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", type=Path, required=True, help="AtomRL checkpoint")
    parser.add_argument(
        "--output", type=Path, required=True, help="YaRN export directory"
    )
    parser.add_argument(
        "--plain-output", type=Path, help="optional plain RoPE export directory"
    )
    parser.add_argument("--train-config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    args = parser.parse_args(argv)
    try:
        _require_new_output(args.output)
        if args.plain_output is not None:
            yarn, plain = args.output.resolve(), args.plain_output.resolve()
            if yarn.is_relative_to(plain) or plain.is_relative_to(yarn):
                raise ValueError(
                    "--output and --plain-output must be separate directories"
                )
            _require_new_output(args.plain_output)
        draft, distill = _read_training_config(args.train_config)
        # AtomRL checkpoints also carry optimizer and RNG state, which need
        # not fit in RAM: map storage and touch only the model's tensors.
        payload = torch.load(
            args.ckpt, map_location="cpu", weights_only=False, mmap=True
        )
        state = payload["state_dict"]["model_state_dict"]
        tensors = _to_atom_tensors(state, _expected_shapes(draft, distill))
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")

    index = {
        "metadata": {
            "total_parameters": sum(t.numel() for t in tensors.values()),
            "total_size": sum(t.numel() * t.element_size() for t in tensors.values()),
        },
        "weight_map": dict.fromkeys(sorted(tensors), "model.safetensors"),
    }
    try:
        source = _write_export(
            args.output,
            _build_config(draft, distill, plain=False),
            index,
            tensors=tensors,
        )
        print(f"Exported step {payload.get('step', 'unknown')} (YaRN): {args.output}")
        if args.plain_output is not None:
            _write_export(
                args.plain_output,
                _build_config(draft, distill, plain=True),
                index,
                source=source,
            )
            print(f"Exported plain RoPE: {args.plain_output}")
    except OSError as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
