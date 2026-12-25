# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The checkpoint families Qwen Mono builds programs for. Kept apart from ``kernels.recipe`` so the deployment check
(``config.checkpoint_family``) names them without importing the kernels.

- ``QUARK``: the Quark MXFP4 checkpoint; every FP8 projection is ``Linear(weight_format="mxfp8", row_scale=True)``
  (E4M3 values as stored, the fp32 row scale on the sum), the HC down / up weights real bf16; the experts are ATOM's
  own MXFP4 tensors read in place (``moe.MXFP4``, aiter's ``GateMode.SEPARATED``: ``weights.native_experts``), or
  Mono's own padded A8W4 copy (``moe.MXFP4``, ``GateMode.INTERLEAVE``) when layer 0's are not in that layout; when a
  later layer's are not, Mono is turned off for the deployment (``MonoUnsupported``; it serves Native).
- ``FP8BLOCK``: the block-FP8 checkpoint (``Qwen/Qwen3.8-Flash-Next-FP8``): routed experts E4M3 with 128 x 128 fp32
  block scales, read in place from ATOM's ``Fp8MoEMethod`` tensors (``moe.FP8BLK``, ``GateMode.SEPARATED``); every
  other projection as in
  ``QUARK`` (ATOM's online PTPC FP8 rows). The shared expert is the experts' slot E
  (``weights.fp8_experts_in_place``).
"""

QUARK = "quark_attnfp8"
FP8BLOCK = "qwen_fp8block"
FAMILIES = (QUARK, FP8BLOCK)
