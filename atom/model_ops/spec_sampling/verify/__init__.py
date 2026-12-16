# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The probability-ratio verify: lossless acceptance of sampled drafts.

- `ratio_verify`: the host entry (scratch, launch plans, warmup).
- `softmax_tile_stats_from_logits`: the first launch, each tile's softmax
  statistics.
- `renorm`: the second launch, each token's p_f from its tiles, and its
  finish from the floor counts.
- `floor_bin_counts`: the binned counts of a pending token's floor, run by
  the chain launch's helper CTAs.
- `pending_floor_queue`: the renorm launch's queue of pending tokens and its
  sync words.
- `chain_speculative_sampling_from_renorm`: the last launch, the chain's
  outcome and its sample (`residual_inverse_cdf_sampling`, over
  `residual_mass`).
- `logits`: a token's logits as shards and tiles, in its logit format.
- `layout`: the verify's sizes, its scratch regions, the chain launch's grid
  and the logit formats, importable without the GPU compiler.
- `launch_keys`: the launches' build keys, kernel symbols and step
  arguments, importable without the GPU compiler.
"""
