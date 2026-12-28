# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check on CPU that the installed atom-mono wheel matches this ATOM.

    python check_atom_mono.py <directory with the DeepSeek V4.1 Flash config.json>

A wheel built for another ATOM stops the V4.1 server at start (its kernel keys or
arguments no longer match), so an image must not enable it without this check."""

import os
import sys

for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ[name] = ""
os.environ.update(
    AITER_AOT_REPLAY="1",
    ARCH="gfx950",
    GPU_ARCHS="gfx950",
    FLYDSL_GPU_ARCH="gfx950",
    CU_NUM="256",
)


def main(model):
    from atom.extensions import load_extensions
    from atom.models.registry import mono_decode_installers

    arch = "DeepseekV41ForCausalLM"
    if "atom_mono" not in load_extensions():
        raise SystemExit("atom_mono is not in ATOM_EXTENSIONS")
    if not mono_decode_installers[arch].startswith("atom_mono."):
        raise SystemExit(f"{arch} still uses {mono_decode_installers[arch]}")

    from aiter.ops.triton.utils._triton import arch_info

    arch_info._CACHED_ARCH = "gfx950"  # there is no device to ask
    from atom.config import get_hf_config
    from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
    from atom.models.deepseek_v41.mono import build_plan as bp
    from atom_mono import deepseek_v41 as release
    from atom_mono.deepseek_v41 import runtime
    from atom_mono.registry import _registry

    (item,) = _registry.snapshot(arch)
    objects = item.bundle.read_objects()
    meta = release.metadata()
    config = get_hf_config(model)
    deploy = bp.Deploy(
        tp=8,
        kv_fp8=True,
        index_fp4=True,
        index_layout=FP4_MFMA,
        max_model_len=1 << 20,
        aux_ids=tuple(config.dspark_target_layer_ids),
        custom_gather=True,
        embed_peer=True,
        num_speculative_tokens=5,
        block_size=128,
    )
    for phase, of in (("target", bp.of_target_config), ("draft", bp.of_draft_config)):
        image = runtime.Image(meta["plan"][phase], meta["specs"], objects)
        plan = runtime.Plan.create(of(config, deploy), image).with_scratch_placed()
        image.validate(plan)
        print("atom-mono", phase, "rows", sorted(image.layers), "match")


if __name__ == "__main__":
    main(sys.argv[1])
