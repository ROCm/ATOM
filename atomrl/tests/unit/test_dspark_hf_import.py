# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import pytest
import torch
from atomrl.models import DSparkModel
from atomrl.models.dspark_hf_import import load_dspark_from_hf
from safetensors.torch import save_file

from tests.unit.tiny_dspark import HIDDEN, VOCAB, tiny_dspark_model

# DSparkModel name -> name in an exported draft.
_EXPORT_NAMES = {
    "fc.weight": "context_proj.weight",
    "hidden_norm.weight": "context_norm.weight",
    "norm.weight": "final_norm.weight",
}


def _exported_tensors(model: DSparkModel) -> dict[str, torch.Tensor]:
    """The model's parameters under the names an exported draft uses."""
    tensors = {
        _EXPORT_NAMES.get(name, name): param.detach().clone()
        for name, param in model.named_parameters()
    }
    # An export carries the teacher's embedding so the draft can be served
    # standalone; the model has no parameter for it.
    tensors["embed_tokens.weight"] = torch.randn(VOCAB, HIDDEN)
    return tensors


def _export(tmp_path, tensors) -> str:
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def test_hf_import_roundtrip_consumes_every_tensor(tmp_path):
    torch.manual_seed(0)
    source = tiny_dspark_model()
    tensors = _exported_tensors(source)
    torch.manual_seed(1)
    target = tiny_dspark_model()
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
    source = tiny_dspark_model()
    tensors = _exported_tensors(source)
    names = sorted(tensors)
    half = len(names) // 2
    save_file({n: tensors[n] for n in names[:half]}, str(tmp_path / "a.safetensors"))
    save_file({n: tensors[n] for n in names[half:]}, str(tmp_path / "b.safetensors"))
    target = tiny_dspark_model()

    assert load_dspark_from_hf(target, str(tmp_path)) == len(tensors) - 1
    assert torch.equal(target.norm.weight, source.norm.weight)


def test_hf_import_rejects_a_tensor_it_cannot_place(tmp_path):
    tensors = _exported_tensors(tiny_dspark_model())
    tensors["layers.0.self_attn.unknown_proj.weight"] = torch.zeros(2, 2)
    target = tiny_dspark_model()
    before = target.fc.weight.detach().clone()

    with pytest.raises(RuntimeError, match="unknown_proj"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))

    assert torch.equal(target.fc.weight, before)


def test_hf_import_rejects_an_export_missing_a_draft_parameter(tmp_path):
    tensors = _exported_tensors(tiny_dspark_model())
    del tensors["markov_head.markov_w2.weight"]
    target = tiny_dspark_model()
    before = target.fc.weight.detach().clone()

    with pytest.raises(RuntimeError, match=r"markov_head\.markov_w2\.weight"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))

    assert torch.equal(target.fc.weight, before)


def test_hf_import_rejects_a_shape_mismatch(tmp_path):
    tensors = _exported_tensors(tiny_dspark_model())
    tensors["context_proj.weight"] = torch.zeros(32, 16)
    target = tiny_dspark_model()

    with pytest.raises(RuntimeError, match=r"shape mismatch for fc\.weight"):
        load_dspark_from_hf(target, _export(tmp_path, tensors))


def test_hf_import_rejects_a_directory_without_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dspark_from_hf(tiny_dspark_model(), str(tmp_path))
