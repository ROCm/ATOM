# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft: each draft position's token sampled from the top
of its Markov logits' softmax, and exactly the q it was sampled from stored
(`sparse_q_store`) for the ratio verify.

- `dspark_markov_sample`: the host entry (checks, work buffers, the TP form)
  and the second launch's host side (its forms, buffers and stage arguments).
- `markov_logits_and_tile_stats`: the first launch, the Markov logits as key
  and low planes plus each tile's softmax statistics.
- `q_select_and_sample`: the second launch, the selection, top-k / top-p,
  the stored q and the sampling.
- `top_k_radix_select`: the second launch's radix selection of a row's n
  largest keys.
- `q_sample_device`: the second launch's steps around the selection (the
  row's head, the weights, top-p, the store and the race).
- `markov_sample_across_ranks`: the second launch over TP ranks, each
  token selected and sampled on its owner rank (a small batch's on every
  rank, the replicated launch, by default on gfx950 only).
- `sample_peer_buffer`: the peer buffer that launch hands each token's
  candidates and q row over, and its layout.
- `unit_plan`: a token's units (its plane row's shards) and the
  selection's sizes, importable without the GPU compiler.
- `kernel_symbols`: both launches' build keys and kernel symbols, importable
  without the GPU compiler.
"""
