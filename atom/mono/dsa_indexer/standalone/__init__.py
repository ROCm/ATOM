# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The standalone DeepSeek-V4 Mono indexer: one launch a selecting layer (query
projection, FP4 scoring, Top512 selection, candidate blocks), apart from the
layer kernels, with optional candidate selection.

Model adapters supply shuffled projection weights, paged index keys and
the ABI's metadata/buffer views. FULL and candidate-bounded REINDEX share
the scorer and selection trees; this package imports no model modules. What
it shares with the V4.1 layer kernels' fused indexer is ``dsa_indexer.v4_index``.
The current score tiles support 32 heads of 128 dimensions and Top512.
"""
