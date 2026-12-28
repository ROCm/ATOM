# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fail unless the installed atom-mono wheel matches this ATOM (CPU only, image build).

A wheel built for another ATOM has other kernel keys or arguments, and the V4.1
server then stops at start instead of using ATOM's own kernels."""

import os

os.environ.update(
    ATOM_EXTENSIONS="atom_mono",
    HIP_VISIBLE_DEVICES="",
    AITER_AOT_REPLAY="1",
    GPU_ARCHS="gfx950",
    FLYDSL_GPU_ARCH="gfx950",
    CU_NUM="256",
)

from aiter.ops.triton.utils._triton import arch_info  # noqa: E402

arch_info._CACHED_ARCH = "gfx950"  # there is no device to ask

from atom.config import get_hf_config  # noqa: E402
from atom.extensions import load_extensions  # noqa: E402
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA  # noqa: E402
from atom.models.deepseek_v41.mono import build_plan as bp  # noqa: E402

load_extensions()

from atom_mono import deepseek_v41 as release  # noqa: E402
from atom_mono.deepseek_v41 import runtime  # noqa: E402
from atom_mono.registry import _registry  # noqa: E402

config = get_hf_config("deepseek-ai/DeepSeek-V4.1-Flash")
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
(item,) = _registry.snapshot("DeepseekV41ForCausalLM")
objects, meta = item.bundle.read_objects(), release.metadata()
for phase, of in (("target", bp.of_target_config), ("draft", bp.of_draft_config)):
    image = runtime.Image(meta["plan"][phase], meta["specs"], objects)
    image.validate(runtime.Plan.create(of(config, deploy), image).with_scratch_placed())
    print("atom-mono", phase, "rows", sorted(image.layers), "match")
