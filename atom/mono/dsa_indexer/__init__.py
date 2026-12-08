# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSA indexer's decode as one mono launch, for any model whose layers
carry the DeepSeek-V3.2-style ``Indexer``: ``plan`` its shape and per-row
decisions, ``kernel`` the launch, ``select`` its scoring and distributed
top-k, ``bind`` a model's indexers and their per-step arguments.

The DeepSeek V4 indexer lives here too, beside it: the FP4 compressed index cache's scoring,
Top512 selection and candidate blocks (FULL and candidate-bounded REINDEX
layers), next to ``dsa_indexer``'s V3.2-style indexer.

Two forms share these modules. The V4.1 layer kernels' fused indexer
(``deepseek_v41.mono``) imports their common pieces (the step plan, the query
stages, the score and FP4-page helpers, the latent tile); ``kernel`` is the
standalone form, one launch a selecting layer of a native-layer decode step
(query projection, FP4 scoring, selection), with its TP split (``tp_*``) and
wide-step row streams (``rowstream``). Model adapters supply the shuffled
projection weights, the paged index keys and the ABI's metadata and buffer
views; this package imports no model module. The score tiles support 32 heads
of 128 dimensions and Top512.
"""
