#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Export a trained Kimi K3 DSpark draft to the directory layout ATOM serves.

The output follows Inferact/Kimi-K3-DSpark: a ``K3DSparkModel`` with five MLA
layers, a vanilla Markov head and a confidence head, all tensors in bfloat16,
plus the teacher's frozen token embedding. ATOM loads the layers and the
Markov head; it skips the confidence head and the embedding, and shares the
target's embedding and LM head with the draft.

Two things are checked rather than assumed, because neither stops ATOM:

* Tensor names. ATOM only warns about a tensor whose name it does not know. A
  draft exported as ``fc`` / ``hidden_norm`` / ``norm`` where ATOM reads
  ``context_proj`` / ``context_norm`` / ``final_norm`` is still served, and
  accepts no tokens.
* ``config.json``. ATOM reads the draft's rotation settings and target layers
  back from it, so every field that also exists in the training YAML is
  compared with it (``--train-config``).

    python3 scripts/export_dspark_hf.py --ckpt "$CKPT_DIR/checkpoint_${NUM_STEPS}.pt" \
        --base-model "$MODEL_PATH" --output "$DRAFT_DIR"
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from atomrl.core.config import DraftModelConfig, SpecDistillConfig
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import save_file

_DEFAULT_TRAIN_CONFIG = (
    Path(__file__).resolve().parent.parent / "configs" / "train_from_scratch.yaml"
)
_NUM_LAYERS = 5
_LAYER_TENSORS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
# Trainer name -> ATOM name. Every other tensor has the same name on both
# sides. atomrl.models.dspark_hf_import holds the inverse.
_RENAMES = {
    "fc.weight": "context_proj.weight",
    "hidden_norm.weight": "context_norm.weight",
    "norm.weight": "final_norm.weight",
}


def _expected_atom_keys() -> set[str]:
    """The reference draft's tensor names, which ATOM's k3_dspark loader expects."""
    keys = {
        "embed_tokens.weight",
        "context_proj.weight",
        "context_norm.weight",
        "final_norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
    }
    for layer in range(_NUM_LAYERS):
        keys.update(f"layers.{layer}.{name}" for name in _LAYER_TENSORS)
    return keys


def _check_atom_key_contract(tensors: dict[str, torch.Tensor]) -> None:
    """Stop the export unless it holds exactly the reference draft's tensors."""
    expected = _expected_atom_keys()
    missing = sorted(expected - set(tensors))
    extra = sorted(set(tensors) - expected)
    if not missing and not extra:
        print(f"ATOM tensor names: OK ({len(tensors)} tensors)")
        return
    lines = ["exported tensor names do not match the reference draft's:"]
    lines += [f"  MISSING (the export has none): {key}" for key in missing]
    lines += [f"  EXTRA   (not in the reference draft): {key}" for key in extra]
    lines.append(
        "ATOM only warns about either, so a draft with a misnamed weight would "
        "be served with that weight at its initial value."
    )
    raise SystemExit("\n".join(lines))


def _export_config() -> dict:
    """``config.json`` for the draft, as in Inferact/Kimi-K3-DSpark.

    There is no ``rope_interleave`` key: ATOM reads its absence, like ``true``,
    as the interleaved rotation the trainer uses.
    """
    return {
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": 7168,
        "intermediate_size": 14336,
        "num_hidden_layers": _NUM_LAYERS,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": False,
        "mla_use_output_gate": False,
        "vocab_size": 163840,
        "rms_norm_eps": 1e-05,
        "max_position_embeddings": 1048576,
        "rope_theta": 50000.0,
        "num_target_layers": 5,
        "target_hidden_size": 7168,
        "target_num_hidden_layers": 93,
        "target_layer_ids": [2, 23, 47, 71, 89],
        "mask_token_id": 163837,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "tie_word_embeddings": False,
        "draft_vocab_size": 163840,
        "torch_dtype": "bfloat16",
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": 50000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    }


def _draft_cfg_from_yaml(path: str) -> dict:
    """The ``draft`` and ``spec_distill`` settings a run of this YAML trains with."""
    # Unresolved: only literal values are read, and the paths the YAML takes
    # from the environment need not be set here.
    algorithm = OmegaConf.to_container(OmegaConf.load(path), resolve=False).get(
        "algorithm"
    )
    algorithm = algorithm or {}
    # Over the trainer's defaults: a field the YAML leaves out is still a
    # value the run trained with.
    return {
        "draft": {**asdict(DraftModelConfig()), **(algorithm.get("draft") or {})},
        "spec_distill": {
            **asdict(SpecDistillConfig()),
            **(algorithm.get("spec_distill") or {}),
        },
    }


def _check_against_training_config(config: dict, trained: dict) -> list[str]:
    """One line per field on which ``config`` and the training YAML disagree."""
    draft = trained["draft"]
    distill = trained["spec_distill"]
    rope = config["rope_parameters"]

    # (exported name, exported value, trained value)
    pairs = [
        ("num_hidden_layers", config["num_hidden_layers"], draft.get("num_layers")),
        ("num_attention_heads", config["num_attention_heads"], draft.get("num_heads")),
        (
            "num_key_value_heads",
            config["num_key_value_heads"],
            # The trainer's fallback.
            draft.get("num_kv_heads") or draft.get("num_heads"),
        ),
        ("intermediate_size", config["intermediate_size"], draft.get("ffn_dim")),
        ("q_lora_rank", config["q_lora_rank"], draft.get("q_lora_rank")),
        ("kv_lora_rank", config["kv_lora_rank"], draft.get("kv_lora_rank")),
        ("qk_nope_head_dim", config["qk_nope_head_dim"], draft.get("qk_nope_head_dim")),
        ("qk_rope_head_dim", config["qk_rope_head_dim"], draft.get("qk_rope_head_dim")),
        ("v_head_dim", config["v_head_dim"], draft.get("v_head_dim")),
        ("rms_norm_eps", config["rms_norm_eps"], draft.get("rms_norm_eps")),
        ("markov_rank", config["markov_rank"], draft.get("markov_rank")),
        ("markov_head_type", config["markov_head_type"], draft.get("markov_head_type")),
        ("mask_token_id", config["mask_token_id"], draft.get("mask_token_id")),
        (
            "enable_confidence_head",
            config["enable_confidence_head"],
            draft.get("enable_confidence_head"),
        ),
        (
            "confidence_head_with_markov",
            config["confidence_head_with_markov"],
            draft.get("confidence_head_with_markov"),
        ),
        ("rope_theta", config["rope_theta"], draft.get("rope_theta")),
        ("rope_parameters.rope_theta", rope["rope_theta"], draft.get("rope_theta")),
        (
            "rope_parameters.rope_type",
            rope["rope_type"],
            draft.get("rope_scaling_type"),
        ),
        (
            "num_target_layers",
            config["num_target_layers"],
            distill.get("num_target_layers"),
        ),
        (
            "target_layer_ids",
            config["target_layer_ids"],
            distill.get("aux_hidden_state_layer_ids"),
        ),
    ]
    # Without a scaling type the trainer applies none, so its other rope
    # settings say nothing about the run.
    if draft.get("rope_scaling_type"):
        pairs += [
            (
                "rope_parameters.factor",
                rope["factor"],
                draft.get("rope_scaling_factor"),
            ),
            (
                "rope_parameters.original_max_position_embeddings",
                rope["original_max_position_embeddings"],
                draft.get("rope_original_max_pos"),
            ),
            (
                "rope_parameters.beta_fast",
                rope["beta_fast"],
                draft.get("rope_beta_fast"),
            ),
            (
                "rope_parameters.beta_slow",
                rope["beta_slow"],
                draft.get("rope_beta_slow"),
            ),
            ("rope_parameters.mscale", rope["mscale"], draft.get("rope_mscale")),
            (
                "rope_parameters.mscale_all_dim",
                rope["mscale_all_dim"],
                draft.get("rope_mscale_all_dim"),
            ),
        ]

    problems = []
    for name, exported, trained_value in pairs:
        if trained_value is None:
            same = False
        elif isinstance(exported, list):
            same = list(exported) == list(trained_value)
        elif isinstance(exported, float) or isinstance(trained_value, float):
            same = abs(float(exported) - float(trained_value)) < 1e-12
        else:
            same = exported == trained_value
        if not same:
            problems.append(
                f"  {name}: exporting {exported!r} but trained with {trained_value!r}"
            )
    interleave = config.get("rope_interleave")
    if interleave is not None and not interleave:
        problems.append(
            f"  rope_interleave: {interleave!r} makes ATOM apply the half-split "
            "rotation, but the trainer uses the interleaved one"
        )
    return problems


def _load_base_weight(model_dir: str, key: str) -> torch.Tensor:
    """Read one tensor of the teacher checkpoint, whatever prefix it carries."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]
    # The multimodal Kimi K3 checkpoint nests the language model one level
    # down, so the embedding is `language_model.model.embed_tokens.weight`.
    for candidate in (
        key,
        f"model.{key}",
        f"language_model.model.{key}",
        f"language_model.{key}",
    ):
        if candidate in weight_map:
            shard = os.path.join(model_dir, weight_map[candidate])
            with safe_open(shard, framework="pt", device="cpu") as handle:
                return handle.get_tensor(candidate)
    raise KeyError(f"{key} not found in {index_path}")


def _to_atom_tensors(
    model_state: dict[str, torch.Tensor], embed_tokens: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Rename the trainer's draft tensors to ATOM's names, in bfloat16."""
    tensors = {
        _RENAMES.get(name, name): tensor.to(torch.bfloat16)
        for name, tensor in model_state.items()
    }
    # No lm_head: ATOM scores the draft with the target's.
    tensors["embed_tokens.weight"] = embed_tokens.to(torch.bfloat16)
    return tensors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ckpt", required=True, help="trainer checkpoint, checkpoint_<step>.pt"
    )
    parser.add_argument(
        "--base-model",
        required=True,
        help="Kimi K3 model directory; its token embedding is copied into the draft",
    )
    parser.add_argument("--output", required=True, help="directory to write")
    parser.add_argument(
        "--train-config",
        default=str(_DEFAULT_TRAIN_CONFIG),
        help="the training YAML this checkpoint came from",
    )
    parser.add_argument(
        "--skip-config-check",
        action="store_true",
        help="write config.json without comparing it with the training YAML",
    )
    args = parser.parse_args(argv)

    config = _export_config()
    if not args.skip_config_check:
        if not os.path.exists(args.train_config):
            raise SystemExit(
                f"--train-config {args.train_config} not found. Point it at the "
                "YAML this checkpoint was trained with, or pass --skip-config-check."
            )
        problems = _check_against_training_config(
            config, _draft_cfg_from_yaml(args.train_config)
        )
        if problems:
            raise SystemExit(
                f"config.json disagrees with {args.train_config}:\n"
                + "\n".join(problems)
                + "\nATOM reads these values when it serves the draft, so the "
                "draft would run under settings it was not trained with."
            )
        print(f"config.json matches {args.train_config}")

    print(f"Loading checkpoint: {args.ckpt}")
    # The trainer's own checkpoint: it also holds optimizer state and is not a
    # weights-only file.
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    print(f"Checkpoint step: {state.get('step', checkpoint.get('step', 'unknown'))}")

    print(f"Loading the token embedding from: {args.base_model}")
    embed_tokens = _load_base_weight(args.base_model, "embed_tokens.weight")
    tensors = _to_atom_tensors(state["model_state_dict"], embed_tokens)
    for name in sorted(tensors):
        print(f"  {name}: {list(tensors[name].shape)}")
    _check_atom_key_contract(tensors)

    os.makedirs(args.output, exist_ok=True)
    # The embedding is most of the bytes, so it gets a shard of its own.
    shards = [
        (
            "model-00001-of-00002.safetensors",
            {k: v for k, v in sorted(tensors.items()) if k != "embed_tokens.weight"},
        ),
        (
            "model-00002-of-00002.safetensors",
            {"embed_tokens.weight": tensors["embed_tokens.weight"]},
        ),
    ]
    weight_map = {}
    for filename, shard in shards:
        print(f"Saving {filename} ({len(shard)} tensors)")
        save_file(shard, os.path.join(args.output, filename))
        weight_map.update(dict.fromkeys(shard, filename))

    total_parameters = sum(tensor.numel() for tensor in tensors.values())
    total_size = sum(
        tensor.numel() * tensor.element_size() for tensor in tensors.values()
    )
    index = {
        "metadata": {"total_parameters": total_parameters, "total_size": total_size},
        "weight_map": dict(sorted(weight_map.items())),
    }
    with open(
        os.path.join(args.output, "model.safetensors.index.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(index, handle, indent=2)
    with open(
        os.path.join(args.output, "config.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(config, handle, indent=2)

    print(f"Total parameters: {total_parameters:,}")
    print(f"Total size: {total_size / 1e9:.2f} GB")
    print(f"Export complete: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
