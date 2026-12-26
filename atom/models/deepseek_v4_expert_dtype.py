# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The on-disk routed-expert dtype of a DeepSeek-V4 checkpoint.

No serving-framework or AITER import, so the CPU unit job tests it against
index-less and hub-id checkpoints; the plugin that pins ``expert_dtype`` from
it passes in the model path its framework was given.
"""

import logging
import os

logger = logging.getLogger("atom")

# safetensors dtype tags of the two routed-expert storage formats (the same
# sets the plugin's probe accepted before it moved here).
_FP4_PACKED_TAGS = frozenset({"I8", "U8", "UINT8", "INT8"})  # e2m1, 2 per byte
_FP8_E4M3_TAGS = frozenset({"F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"})


def probe_v4_routed_expert_dtype(model_path) -> str | None:
    """Return ``"fp4"`` / ``"fp8"`` / ``None`` for a DeepSeek-V4 checkpoint's
    routed-expert weights, read from the actual on-disk tensor dtype.

    V4 stores routed experts (``ffn.experts.*.w{1,2,3}``) as either FP4 e2m1
    (packed two-per-byte into (u)int8 + per_1x32 UE8M0 scale) or FP8 e4m3
    (per-block 128x128). The checkpoint's global ``quantization_config`` only
    describes the FP8 *projection* scheme, so the routed-expert dtype can only
    be known by reading the weight tensor itself.

    `model_path` is a directory or a hub id; the tensor's shard comes from
    `safetensors_weight_map` (the shard index, else the shard headers) and its
    dtype from that shard's header. ``None`` when there is no checkpoint, it is
    malformed or it has no routed expert; an I/O error reading it is raised.
    """
    from atom.model_loader.weight_utils import (
        local_model_dir,
        safetensors_header,
        safetensors_weight_map,
    )

    if not model_path:
        return None
    model_dir = local_model_dir(str(model_path))
    if not os.path.isdir(model_dir):
        return None
    try:
        wmap = safetensors_weight_map(model_dir)
        probe = next(
            (k for k in wmap if ".ffn.experts." in k and k.endswith(".w1.weight")),
            None,
        )
        if probe is None:
            return None
        _, header = safetensors_header(os.path.join(model_dir, wmap[probe]))
        tag = str(header[probe]["dtype"]).upper()
    # No checkpoint, or no such shard (`FileNotFoundError`); a corrupt index or
    # shard header (`ValueError`); an index or header without the expected
    # entries. A checkpoint that is there and fails to read (an I/O error on a
    # network mount) is not "unknown": that `OSError` is the caller's.
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    if tag in _FP4_PACKED_TAGS:
        return "fp4"
    if tag in _FP8_E4M3_TAGS:
        return "fp8"
    return None


def pin_v4_expert_dtype(hf_config, model_path) -> None:
    """Pin DeepSeek-V4 ``hf_config.expert_dtype`` from the on-disk routed-expert
    dtype so ``make_v4_quant_config`` selects the correct (FP4 vs FP8) spec.

    Checkpoints like DeepSeek-V4-Flash ship FP4 routed experts + FP8
    projections, but their global ``quantization_config`` only declares the FP8
    scheme. The model's parser-based auto-detection therefore mis-classifies the
    routed experts as FP8-block and dequantizes the FP4 expert weights wrongly,
    producing garbage output. ``expert_dtype`` is the model's documented
    override hook; we set it from the real on-disk dtype. An ``expert_dtype``
    already set (explicit config or a prior pin) wins.
    """
    if hf_config is None or getattr(hf_config, "expert_dtype", None):
        return
    dtype = probe_v4_routed_expert_dtype(model_path)
    if dtype:
        hf_config.expert_dtype = dtype
        logger.info(
            "DeepSeek-V4: pinned expert_dtype=%s from on-disk routed-expert "
            "weights (%s)",
            dtype,
            model_path,
        )
