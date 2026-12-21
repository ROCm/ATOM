# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8-Flash-Next QSA preprocessing as one gfx1250 kernel (``prep_kernel.cu``).

``MonoQSAPrep`` serves the part of ``Qwen4ExpAttention`` between the qkv / index-qk projections and the indexer
scoring on a verify forward: q / k norm and mRoPE, the K / V cache writes, the indexer's q norm and mRoPE, the raw
index key cache and the pooled group keys of the compressed cache.
"""

from atom.models.qwen38.mono.gfx1250_qsa.prep import MonoQSAPrep, mono_qsa_prep_refusal

__all__ = ["MonoQSAPrep", "mono_qsa_prep_refusal"]
