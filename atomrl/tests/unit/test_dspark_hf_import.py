# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import pytest
import torch
from atomrl.models import DSparkModel
from atomrl.models.dspark_hf_import import load_dspark_from_hf
from safetensors.torch import save_file

# DSparkModel name -> name in an exported draft.
_EXPORT_NAMES = {
    "fc.weight": "context_proj.weight",
    "hidden_norm.weight": "context_norm.weight",
    "norm.weight": "final_norm.weight",
}


def _tiny_model() -> DSparkModel:
    return DSparkModel(
        hidden_dim=32,
        vocab_size=64,
        num_heads=4,
        num_kv_heads=4,
        num_layers=2,
        num_target_layers=2,
        block_size=3,
        ffn_dim=64,
        anchor_num=4,
        markov_rank=8,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        mask_token_id=63,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
    )


def _exported_tensors(model: DSparkModel) -> dict[str, torch.Tensor]:
    """The model's parameters under the names an exported draft uses."""
    tensors = {
        _EXPORT_NAMES.get(name, name): param.detach().clone()
        for name, param in model.named_parameters()
    }
    # An export carries the teacher's embedding so the draft can be served
    # standalone; the model has no parameter for it.
    tensors["embed_tokens.weight"] = torch.randn(64, 32)
    return tensors


def _export(tmp_path, tensors) -> str:
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def test_hf_import_roundtrip_consumes_every_tensor(tmp_path):
    torch.manual_seed(0)
    source = _tiny_model()
    tensors = _exported_tensors(source)
    torch.manual_seed(1)
    target = _tiny_model()
    assert not torch.equal(target.fc.weight, source.fc.weight)

    loaded = load_dspark_from_hf(target, _export(tmp_path, tensors))

    # Everything in the file except the teacher embedding lands in the model.
    assert loaded == len(tensors) - 1
    assert loaded == len(list(source.named_parameters()))
    for (name, expected), (_, actual) in zip(
        source.named_parameters(), target.named_parameters()
    ):
        assert torch.equal(actual, expected), name


def test_hf_import_reads_every_shard(tmp_path):
    torch.manual_seed(0)
    source = _tiny_model()
    tensors = _exported_tensors(source)
    names = sorted(tensors)
    half = len(names) // 2
    save_file({n: tensors[n] for n in names[:half]}, str(tmp_path / "a.safetensors"))
    save_file({n: tensors[n] for n in names[half:]}, str(tmp_path / "b.safetensors"))
    target = _tiny_model()

    assert load_dspark_from_hf(target, str(tmp_path)) == len(tensors) - 1
    assert torch.equal(target.norm.weight, source.norm.weight)


def test_hf_import_rejects_a_tensor_it_cannot_place(tmp_path):
    tensors = _exported_tensors(_tiny_model())
    tensors["layers.0.self_attn.unknown_proj.weight"] = torch.zeros(2, 2)
    target = _tiny_model()
    before = target.fc.weight.detach().clone()

    with pytest.raises(RuntimeError, match="unknown_proj"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))

    assert torch.equal(target.fc.weight, before)


def test_hf_import_rejects_an_export_missing_a_draft_parameter(tmp_path):
    tensors = _exported_tensors(_tiny_model())
    del tensors["markov_head.markov_w2.weight"]
    target = _tiny_model()
    before = target.fc.weight.detach().clone()

    with pytest.raises(RuntimeError, match=r"markov_head\.markov_w2\.weight"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))

    assert torch.equal(target.fc.weight, before)


def test_hf_import_rejects_a_shape_mismatch(tmp_path):
    tensors = _exported_tensors(_tiny_model())
    tensors["context_proj.weight"] = torch.zeros(32, 16)
    target = _tiny_model()

    with pytest.raises(RuntimeError, match=r"shape mismatch for fc\.weight"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))


def test_hf_import_rejects_a_directory_without_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dspark_from_hf(_tiny_model(), str(tmp_path))
