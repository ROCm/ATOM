# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer weights exported in the layout of the rollout's block-FP8 checkpoint."""

from __future__ import annotations

import json
import struct

import pytest
import torch
from atomrl.engine.inference.checkpoint_fp8_export import (
    CheckpointLayout,
    TensorSpec,
    export_like_checkpoint,
    fp8_checkpoint_refusal,
    is_fp8_block_checkpoint,
)
from safetensors.torch import save_file

from atom.model_loader import weight_utils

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
    layout = CheckpointLayout.from_model(checkpoint)

    assert layout.tensors["layers.0.attn.wq_a.weight"] == TensorSpec(
        (256, 192), torch.float8_e4m3fn
    )
    assert layout.tensors["layers.0.ffn.gate.tid2eid"] == TensorSpec(
        (8, 2), torch.int32
    )
    assert layout.scale_name("layers.0.attn.wq_a.weight") == "layers.0.attn.wq_a.scale"
    assert layout.scale_name("layers.0.attn_norm.weight") is None
    assert "mtp.0.enorm.weight" not in layout.sent_names()


def test_a_hub_id_is_read_from_the_snapshot_it_resolves_to(checkpoint, monkeypatch):
    """`policy.model_name` may be a hub id: ATOM resolves it to its local
    snapshot, and so do the layout and the checkpoint check."""
    resolved = []

    def local_model_dir(model):
        resolved.append(model)
        return str(checkpoint) if model == "org/DeepSeek-V4-Flash-FP8" else model

    monkeypatch.setattr(weight_utils, "local_model_dir", local_model_dir)
    layout = CheckpointLayout.from_model("org/DeepSeek-V4-Flash-FP8")
    assert "layers.0.ffn.gate.tid2eid" in layout.tensors
    assert is_fp8_block_checkpoint("org/DeepSeek-V4-Flash-FP8")
    assert resolved == ["org/DeepSeek-V4-Flash-FP8"] * 2


def test_a_tensor_of_a_dtype_torch_lacks_is_refused(tmp_path):
    header = json.dumps(
        {"x.weight": {"dtype": "NOT_A_DTYPE", "shape": [1], "data_offsets": [0, 1]}}
    ).encode()
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\0"
    )
    with pytest.raises(ValueError, match="NOT_A_DTYPE"):
        CheckpointLayout.from_model(str(tmp_path))


def test_a_layouts_largest_sent_tensor_sizes_the_bucket() -> None:
    layout = CheckpointLayout(
        {
            "embed.weight": TensorSpec((2000, 64), torch.bfloat16),
            "layers.0.attn.wq_a.weight": TensorSpec((512, 128), torch.float8_e4m3fn),
            "layers.0.attn.wq_a.scale": TensorSpec((4, 1), torch.float32),
            # Not sent, so not what the bucket has to hold.
            "mtp.0.emb.weight": TensorSpec((4000, 64), torch.bfloat16),
        }
    )
    assert layout.max_sent_nbytes() == 2000 * 64 * 2


def test_fp8_block_checkpoint_detection(checkpoint, tmp_path_factory):
    assert is_fp8_block_checkpoint(checkpoint)
    other = tmp_path_factory.mktemp("bf16")
    (other / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    assert not is_fp8_block_checkpoint(other)
    assert not is_fp8_block_checkpoint(tmp_path_factory.mktemp("empty"))


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"fmt": None}, True),
        ({"fmt": "e5m2"}, False),
        ({"quant_method": "fp4"}, False),
        ({"weight_block_size": [1, 128]}, False),
        ({"weight_block_size": None}, False),
    ],
    ids=["no_fmt", "e5m2", "not_fp8", "per_channel", "no_blocks"],
)
def test_each_quantization_field_decides_a_block_fp8_checkpoint(
    tmp_path, changes, expected
):
    quant = {**QUANT_CONFIG, **changes}
    quant = {key: value for key, value in quant.items() if value is not None}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quant}))
    assert is_fp8_block_checkpoint(tmp_path) is expected


def test_only_fp8_tensors_the_export_cannot_scale_are_unscaled() -> None:
    layout = CheckpointLayout(
        {
            # DeepSeek-V4's naming: a .weight with its .scale, here in E8M0.
            "a.weight": TensorSpec((128, 128), torch.float8_e4m3fn),
            "a.scale": TensorSpec((1, 1), torch.float8_e8m0fnu),
            # Qwen3 / DeepSeek-V3 FP8 name their scales .weight_scale_inv.
            "b.weight": TensorSpec((128, 128), torch.float8_e4m3fn),
            "b.weight_scale_inv": TensorSpec((1, 1), torch.float32),
            # Not a .weight: nothing to pair a .scale with.
            "c.bias": TensorSpec((4,), torch.float8_e4m3fn),
            # Not FP8: a wider float, or one byte but not a float.
            "d.weight": TensorSpec((4,), torch.bfloat16),
            "f.mask": TensorSpec((4,), torch.uint8),
            # Not sent.
            "mtp.0.e.weight": TensorSpec((128, 128), torch.float8_e4m3fn),
        }
    )
    assert layout.unscaled_fp8_names() == ["b.weight", "c.bias"]


def _checkpoint_dir(path, tensors, quant=QUANT_CONFIG):
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({"quantization_config": quant}))
    return str(path)


def test_a_dsv4_checkpoint_takes_a_checkpoint_format_export(checkpoint) -> None:
    assert fp8_checkpoint_refusal(str(checkpoint)) is None


def test_a_checkpoint_naming_its_scales_otherwise_is_refused(tmp_path) -> None:
    """Qwen3 and DeepSeek-V3 FP8 checkpoints: the export would cast their FP8
    weights without a scale, so they are refused before any is sent."""
    model = _checkpoint_dir(
        tmp_path,
        {
            "q.weight": torch.zeros(128, 128).to(torch.float8_e4m3fn),
            "q.weight_scale_inv": torch.ones(1, 1),
        },
    )
    refusal = fp8_checkpoint_refusal(model)
    assert "1 FP8 tensor(s) are neither a <name>.weight with a <name>.scale" in refusal
    assert "q.weight" in refusal


def test_a_checkpoint_with_scaled_weights_not_in_e4m3_is_refused(tmp_path) -> None:
    """The official DeepSeek-V4-Flash stores its routed experts as FP4 packed in
    I8, each with a .scale: the export quantizes to E4M3 only."""
    model = _checkpoint_dir(
        tmp_path,
        {
            "e.weight": torch.zeros(128, 64, dtype=torch.int8),
            "e.scale": torch.ones(1, 1),
        },
    )
    refusal = fp8_checkpoint_refusal(model)
    assert (
        "1 .weight tensor(s) with a .scale beside them are not stored as FP8 E4M3"
        in refusal
    )
    assert "e.weight" in refusal


def test_a_checkpoint_that_is_not_block_fp8_is_refused(tmp_path) -> None:
    model = _checkpoint_dir(
        tmp_path,
        {"q.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
        {"quant_method": "fp8", "weight_block_size": [1, 128]},
    )
    assert "is not a block-FP8 checkpoint" in fp8_checkpoint_refusal(model)


def _layout_without_scaled_weights(checkpoint):
    layout = CheckpointLayout.from_model(checkpoint)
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
            "absent from the checkpoint, or under mtp",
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


WQ_A = "layers.0.attn.wq_a"


def _wq_a_weight():
    weight = torch.randn(256, 192, generator=torch.Generator().manual_seed(0)).to(
        torch.bfloat16
    )
    weight[128:, 128:] = 0
    return weight


# FP32 as the test checkpoint stores it, and BF16 so that the cast to the
# checkpoint's scale dtype shows.
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
def test_scaled_weights_are_quantized_by_the_training_forward_function(
    checkpoint, blockwise2d_pow2, scale_dtype
):
    layout = CheckpointLayout.from_model(checkpoint)
    layout.tensors[f"{WQ_A}.scale"] = TensorSpec((2, 2), scale_dtype)
    weight = _wq_a_weight()
    trainer = _trainer_tensors(**{f"{WQ_A}.weight": weight})

    exported = list(export_like_checkpoint(trainer.items(), layout))
    names = [name for name, _ in exported]
    tensors = dict(exported)

    assert set(names) == layout.sent_names()
    assert names.index(f"{WQ_A}.scale") == names.index(f"{WQ_A}.weight") + 1
    expected_q, expected_scale = blockwise2d_pow2.quant_fp8_blockwise2d_weight_pow2(
        weight, torch.float8_e4m3fn, 128
    )
    q, scale = tensors[f"{WQ_A}.weight"], tensors[f"{WQ_A}.scale"]
    assert q.dtype == torch.float8_e4m3fn and scale.dtype == scale_dtype
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    # Powers of two, exact in BF16 too.
    assert torch.equal(scale.float(), expected_scale)
    assert torch.equal(torch.exp2(torch.log2(expected_scale).round()), expected_scale)
    assert scale[1, 1] == 1.0


def test_a_scale_of_another_shape_than_the_checkpoints_is_refused(
    checkpoint, blockwise2d_pow2
):
    layout = CheckpointLayout.from_model(checkpoint)
    layout.tensors[f"{WQ_A}.scale"] = TensorSpec((2, 3), torch.float32)
    trainer = _trainer_tensors(**{f"{WQ_A}.weight": _wq_a_weight()})
    with pytest.raises(ValueError, match="came out as"):
        list(export_like_checkpoint(trainer.items(), layout))


def test_a_scaled_weight_the_checkpoint_does_not_store_as_e4m3_is_refused(
    checkpoint,
):
    """Refused before the first tensor goes out, as the setup check refuses it."""
    layout = CheckpointLayout.from_model(checkpoint)
    layout.tensors[f"{WQ_A}.weight"] = TensorSpec((256, 192), torch.bfloat16)
    trainer = _trainer_tensors(**{f"{WQ_A}.weight": _wq_a_weight()})
    stream = export_like_checkpoint(trainer.items(), layout)
    with pytest.raises(ValueError, match="not stored as FP8 E4M3"):
        next(stream)


def test_a_scale_sent_before_its_weight_is_a_scale_sent_twice(checkpoint):
    layout = CheckpointLayout.from_model(checkpoint)
    scale = (f"{WQ_A}.scale", torch.ones(2, 2))
    weight = (f"{WQ_A}.weight", _wq_a_weight())
    with pytest.raises(RuntimeError, match="sent 'layers.0.attn.wq_a.scale' twice"):
        list(export_like_checkpoint([scale, weight], layout))
