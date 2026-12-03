# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
from types import SimpleNamespace

import pytest
import torch
from atomrl.engine.inference.pro_teacher_weights import (
    AutoConfig,
    export_pro_teacher_weights,
)
from safetensors.torch import save_file


@pytest.mark.parametrize("ambiguous", [False, True])
def test_static_pro_weights_come_from_only_the_indexed_tensors(
    tmp_path, monkeypatch, ambiguous
):
    head = torch.randn(4, 2).bfloat16()
    embed = torch.randn(4, 2).bfloat16()
    norm = torch.randn(2)
    emb_key = "language_model.model.embed_tokens.weight"
    head_key = "language_model.lm_head.weight"
    norm_key = "language_model.model.norm.weight"
    save_file({emb_key: embed, norm_key: norm}, tmp_path / "embed.safetensors")
    save_file({head_key: head}, tmp_path / "head.safetensors")
    weights = {
        emb_key: "embed.safetensors",
        norm_key: "embed.safetensors",
        head_key: "head.safetensors",
        "language_model.model.layers.1.input_layernorm.weight": "unused.safetensors",
    }
    if ambiguous:
        weights["model.norm.weight"] = "unused.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(
            text_config=SimpleNamespace(vocab_size=4, hidden_size=2, rms_norm_eps=1e-5)
        ),
    )
    out = tmp_path / "weights.pt"
    if ambiguous:
        with pytest.raises(ValueError, match="exactly one Pro final norm"):
            export_pro_teacher_weights(str(tmp_path), out)
        assert not out.exists()
        return
    export_pro_teacher_weights(str(tmp_path), out)
    result = torch.load(out, weights_only=True)
    assert result["norm_eps"] == 1e-5
    for key, tensor in (
        ("lm_head_weight", head),
        ("embed_weight", embed),
        ("norm_weight", norm),
    ):
        torch.testing.assert_close(result[key], tensor)
