# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft: each draft position's token sampled from the top
of its Markov logits' softmax, and exactly the q it was sampled from stored
(`sparse_q_store`) for the ratio verify.

- `dspark_markov_sample`: the host entry, the ops (their registration, the
  fake and the checks of their inputs, the TP form) and a drafter's call of
  them (`sample_position`).
- `markov_sample_plan`: the form a batch's tokens take, the work buffers each
  form hands over, and each form's launches and their arguments.
- `markov_logits_and_tile_stats`: the first launch, the Markov logits as key
  and low planes plus each tile's softmax statistics (the statistics alone
  in the ``survivors`` form).
- `markov_candidate_tiles`, `markov_survivors`, `survivor_select_and_sample`:
  the one-GPU ``survivors`` form's launches past the first: each token's
  floor and candidate tiles, those tiles' logits recomputed and their keys
  at or above the floor kept, and the selection, top-k / top-p, the stored
  q and the sampling from those.
- `markov_tile_gemv`: a wave's tile of the Markov GEMV, its MFMAs in K
  order, so any kernel recomputing a tile's logits gets the first launch's
  bits.
- `q_select_and_sample`: the second launch of the one-GPU ``split`` and
  ``fused`` forms, the selection, top-k / top-p, the stored q and the
  sampling.
- `top_k_radix_select`: the sampling launches' radix selection of a row's n
  largest keys.
- `q_sample_device`: the CTA-level steps the sampling kernels share around
  the selection (the row's head, the weights, top-p, the store and the
  race), read by `q_select_and_sample`, `markov_sample_across_ranks`,
  `markov_candidate_tiles` and `survivor_select_and_sample`.
- `markov_sample_across_ranks`: the second launch over TP ranks, each
  token selected and sampled on its owner rank (a small batch's on every
  rank, the replicated launch, by default on gfx950 only).
- `sample_peer_buffer`: the peer buffer that launch hands each token's
  candidates and q row over, and its layout.
- `unit_plan`: a token's units (its plane row's shards) and the
  selection's sizes, importable without the GPU compiler.
- `kernel_symbols`: every launch's build keys and kernel symbols, importable
  without the GPU compiler.
"""
