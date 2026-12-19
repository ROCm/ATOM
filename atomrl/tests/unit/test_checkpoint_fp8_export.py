# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer weights exported in the layout of the rollout's block-FP8 checkpoint."""

from __future__ import annotations

import json

import pytest
import torch
from atomrl.engine.inference.checkpoint_fp8_export import (
    CheckpointLayout,
    TensorSpec,
    export_like_checkpoint,
    is_fp8_block_checkpoint,
)
from safetensors.torch import save_file

QUANT_CONFIG = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}


@pytest.fixture
def checkpoint(tmp_path):
    shards = {
        "model-00001-of-00002.safetensors": {
            "layers.0.attn.wq_a.weight": torch.zeros(256, 192).to(torch.float8_e4m3fn),
            "layers.0.attn.wq_a.scale": torch.ones(2, 2),
            "layers.0.attn_norm.weight": torch.ones(192, dtype=torch.bfloat16),
        },
        "model-00002-of-00002.safetensors": {
            "layers.0.ffn.gate.bias": torch.zeros(4),
            "layers.0.ffn.gate.tid2eid": torch.zeros(8, 2, dtype=torch.int32),
            "mtp.0.enorm.weight": torch.ones(192, dtype=torch.bfloat16),
        },
    }
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(tmp_path / shard))
        weight_map.update(dict.fromkeys(tensors, shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": QUANT_CONFIG})
    )
    return tmp_path


def _trainer_tensors(**overrides):
    tensors = {
        "layers.0.attn_norm.weight": torch.ones(192, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias": torch.tensor([1e-3, -2.5e-4, 3.0, 1.0 + 2**-20]),
        "layers.0.ffn.gate.tid2eid": torch.arange(16, dtype=torch.int32).reshape(8, 2),
    }
    tensors.update(overrides)
    return tensors


def test_layout_reads_every_shard_header(checkpoint):
    layout = CheckpointLayout.from_dir(checkpoint)

    assert layout.tensors["layers.0.attn.wq_a.weight"] == TensorSpec(
        (256, 192), torch.float8_e4m3fn
    )
    assert layout.tensors["layers.0.ffn.gate.tid2eid"] == TensorSpec(
        (8, 2), torch.int32
    )
    assert layout.scale_name("layers.0.attn.wq_a.weight") == "layers.0.attn.wq_a.scale"
    assert layout.scale_name("layers.0.attn_norm.weight") is None
    assert "mtp.0.enorm.weight" not in layout.sent_names()


def test_fp8_block_checkpoint_detection(checkpoint, tmp_path_factory):
    assert is_fp8_block_checkpoint(checkpoint)
    other = tmp_path_factory.mktemp("bf16")
    (other / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    assert not is_fp8_block_checkpoint(other)
    assert not is_fp8_block_checkpoint(tmp_path_factory.mktemp("empty"))


def _layout_without_scaled_weights(checkpoint):
    layout = CheckpointLayout.from_dir(checkpoint)
    for name in ("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale"):
        del layout.tensors[name]
    return layout


def test_unscaled_tensors_keep_their_checkpoint_dtype(checkpoint):
    layout = _layout_without_scaled_weights(checkpoint)
    trainer = _trainer_tensors()

    exported = dict(export_like_checkpoint(trainer.items(), layout))

    assert set(exported) == layout.sent_names()
    assert exported["layers.0.ffn.gate.bias"].dtype == torch.float32
    assert torch.equal(
        exported["layers.0.ffn.gate.bias"], trainer["layers.0.ffn.gate.bias"]
    )
    assert exported["layers.0.ffn.gate.tid2eid"].dtype == torch.int32
    assert exported["layers.0.attn_norm.weight"].dtype == torch.bfloat16


def test_bf16_input_is_cast_to_the_checkpoint_dtype(checkpoint):
    layout = _layout_without_scaled_weights(checkpoint)
    trainer = _trainer_tensors(
        **{"layers.0.ffn.gate.bias": torch.ones(4, dtype=torch.bfloat16)}
    )

    exported = dict(export_like_checkpoint(trainer.items(), layout))

    assert exported["layers.0.ffn.gate.bias"].dtype == torch.float32


@pytest.mark.parametrize(
    ("tensors", "error", "match"),
    [
        (
            {**_trainer_tensors(), "layers.0.extra.weight": torch.ones(2)},
            KeyError,
            "not in the rollout",
        ),
        (
            _trainer_tensors(**{"layers.0.ffn.gate.bias": torch.zeros(5)}),
            ValueError,
            "shape",
        ),
        (
            {
                k: v
                for k, v in _trainer_tensors().items()
                if k != "layers.0.ffn.gate.tid2eid"
            },
            RuntimeError,
            "unsent.*tid2eid",
        ),
    ],
)
def test_export_rejects_streams_that_do_not_match_the_checkpoint(
    checkpoint, tensors, error, match
):
    layout = _layout_without_scaled_weights(checkpoint)

    with pytest.raises(error, match=match):
        list(export_like_checkpoint(tensors.items(), layout))


def test_export_rejects_a_tensor_sent_twice(checkpoint):
    layout = _layout_without_scaled_weights(checkpoint)
    bias = ("layers.0.ffn.gate.bias", torch.zeros(4))

    with pytest.raises(RuntimeError, match="twice"):
        list(export_like_checkpoint([bias, bias], layout))


def test_scaled_weights_are_quantized_by_the_training_forward_function(checkpoint):
    blockwise2d_pow2 = pytest.importorskip("atomrl.lumen.ops.quantize.blockwise2d_pow2")
    layout = CheckpointLayout.from_dir(checkpoint)
    weight = torch.randn(256, 192, generator=torch.Generator().manual_seed(0)).to(
        torch.bfloat16
    )
    weight[128:, 128:] = 0
    trainer = _trainer_tensors(**{"layers.0.attn.wq_a.weight": weight})

    exported = list(export_like_checkpoint(trainer.items(), layout))
    names = [name for name, _ in exported]
    tensors = dict(exported)

    assert (
        names.index("layers.0.attn.wq_a.scale")
        == names.index("layers.0.attn.wq_a.weight") + 1
    )
    expected_q, expected_scale = blockwise2d_pow2.quant_fp8_blockwise2d_weight_pow2(
        weight, torch.float8_e4m3fn, 128
    )
    q, scale = tensors["layers.0.attn.wq_a.weight"], tensors["layers.0.attn.wq_a.scale"]
    assert q.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(scale, expected_scale)
    assert torch.equal(torch.exp2(torch.log2(scale).round()), scale)
    assert scale[1, 1] == 1.0
