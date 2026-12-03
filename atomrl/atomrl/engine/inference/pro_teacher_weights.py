# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Read the Pro teacher tensors consumed by the draft from a local checkpoint."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig


def export_pro_teacher_weights(model: str, output: Path) -> None:
    root = Path(model)
    index = json.loads(
        (root / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    def pick(label, suffix):
        names = [
            name for name in index if name == suffix or name.endswith("." + suffix)
        ]
        if len(names) != 1:
            raise ValueError(f"expected exactly one Pro {label} tensor, found {names}")
        return names[0]

    names = {
        "lm_head_weight": pick("LM head", "lm_head.weight"),
        "embed_weight": pick("token embedding", "model.embed_tokens.weight"),
        "norm_weight": pick("final norm", "model.norm.weight"),
    }
    config = AutoConfig.from_pretrained(root, trust_remote_code=True)
    text = getattr(config, "text_config", config)
    vocab, hidden = text.vocab_size, text.hidden_size
    expected = {
        "lm_head_weight": (vocab, hidden),
        "embed_weight": (vocab, hidden),
        "norm_weight": (hidden,),
    }
    tensors = {}
    for shard in sorted({index[name] for name in names.values()}):
        with safe_open(root / shard, framework="pt", device="cpu") as source:
            for key, name in names.items():
                if index[name] == shard:
                    value = source.get_tensor(name)
                    dtype_ok = (
                        value.is_floating_point()
                        if key == "norm_weight"
                        else value.dtype == torch.bfloat16
                    )
                    if value.shape != expected[key] or not dtype_ok:
                        raise ValueError(
                            f"unexpected Pro teacher tensor {name}: "
                            f"{tuple(value.shape)} {value.dtype}"
                        )
                    tensors[key] = value
    torch.save(
        {**tensors, "norm_eps": float(getattr(text, "rms_norm_eps", 1e-6))}, output
    )
