# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The on-disk routed-expert dtype of a DeepSeek-V4 checkpoint.

Moved out of `atom.plugin.vllm.model_wrapper`, which calls
`maybe_set_v4_expert_dtype`, so it has no vLLM or AITER import and the CPU unit
job tests it against index-less and hub-id checkpoints.
"""

import logging
import os

logger = logging.getLogger("atom")


def probe_v4_routed_expert_dtype(model_path) -> str | None:
    """Return ``"fp4"`` / ``"fp8"`` / ``None`` for a DeepSeek-V4 checkpoint's
    routed-expert weights, read from the actual on-disk tensor dtype.

    V4 stores routed experts (``ffn.experts.*.w{1,2,3}``) as either FP4 e2m1
    (packed two-per-byte into (u)int8 + per_1x32 UE8M0 scale) or FP8 e4m3
    (per-block 128x128). The checkpoint's global ``quantization_config`` only
    describes the FP8 *projection* scheme, so the routed-expert dtype can only
    be known by reading the weight tensor itself.

    `model_path` is a directory or a hub id; the tensor is found through
    `safetensors_weight_map` (the shard index, else the shard headers).
    ``None`` when the checkpoint cannot be read or has no routed expert.
    """
    from atom.model_loader.weight_utils import local_model_dir, safetensors_weight_map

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
        from safetensors import safe_open

        with safe_open(os.path.join(model_dir, wmap[probe]), framework="pt") as h:
            dt = str(h.get_slice(probe).get_dtype()).upper()
    except Exception:  # noqa: BLE001 -- a probe: unreadable means "unknown"
        return None
    if dt in ("I8", "U8", "UINT8", "INT8"):
        return "fp4"  # FP4 e2m1 packed two values per byte
    if dt in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"):
        return "fp8"
    return None


def maybe_set_v4_expert_dtype(atom_config, vllm_config) -> None:
    """Pin DeepSeek-V4 ``hf_config.expert_dtype`` from the on-disk routed-expert
    dtype so ``make_v4_quant_config`` selects the correct (FP4 vs FP8) spec.

    Checkpoints like DeepSeek-V4-Flash ship FP4 routed experts + FP8
    projections, but their global ``quantization_config`` only declares the FP8
    scheme. The model's parser-based auto-detection therefore mis-classifies the
    routed experts as FP8-block and dequantizes the FP4 expert weights wrongly,
    producing garbage output. ``expert_dtype`` is the model's documented
    override hook; we set it from the real on-disk dtype.
    """
    hf_config = getattr(atom_config, "hf_config", None)
    if hf_config is None or getattr(hf_config, "expert_dtype", None):
        return  # explicit config / prior setting wins
    model_path = getattr(getattr(vllm_config, "model_config", None), "model", None)
    dtype = probe_v4_routed_expert_dtype(model_path)
    if dtype:
        hf_config.expert_dtype = dtype
        logger.info(
            "DeepSeek-V4: pinned expert_dtype=%s from on-disk routed-expert "
            "weights (%s)",
            dtype,
            model_path,
        )
