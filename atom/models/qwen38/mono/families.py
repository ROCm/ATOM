# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The checkpoint families Qwen Mono builds programs for. Kept apart from ``kernels.recipe`` so the deployment check
(``config.checkpoint_family``) names them without importing the kernels.

- ``QUARK``: the Quark MXFP4 checkpoint; every FP8 projection is ``Linear(weight_format="mxfp8", row_scale=True)``
  (E4M3 values as stored, the fp32 row scale on the sum), the HC down / up weights real bf16, and Mono keeps its own
  A8W4 copy of the experts.
- ``FP8BLOCK``: the block-FP8 checkpoint (``Qwen/Qwen3.8-Flash-Next-FP8``): routed experts E4M3 with 128 x 128 fp32
  block scales, read in place from ATOM's ``Fp8MoEMethod`` tensors (``moe.FP8BLK``); every other projection as in
  ``QUARK`` (ATOM's online PTPC FP8 rows). The shared expert is the experts' slot E
  (``weights.fp8_experts_in_place``).
"""

QUARK = "quark_attnfp8"
FP8BLOCK = "qwen_fp8block"
FAMILIES = (QUARK, FP8BLOCK)
