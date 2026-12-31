# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025-2026 ATOM Project Contributors

"""Lossless speculative sampling: the sampled draft (a DSpark block's or
an MTP step's) and the probability-ratio verify (`ATOM_SPEC_LOSSLESS_SAMPLING`).

- `draft`: the sampled draft, its token sampled from its Markov logits (an
  MTP step's: its own, the Markov tables zeros) and
  the q it was sampled from stored.
- `verify`: the probability-ratio verify of the stored q against the
  target's logits.
- What both read, here: the stored q (`sparse_q_store`), a request's top-k
  / top-p rules (`sampling_filter`) and their reading in a kernel
  (`sampling_request`), peer mappings and generations (`peer_buffer`),
  and supported GPUs (`targets`). Device reader scopes live in
  `atom.mono.device.hand_off`.

The modules share private kernels, constants and layout rules (the
`SCRATCH_ALIGN` boundary, the Philox key words, the -1 row-base sentinel);
callers import what they use from the modules themselves. It depends on
the default path, not the reverse: what it shares with the greedy draft, the
Markov tables' checks (`dspark_markov_argmax.check_markov_inputs`,
`markov_weights_unsupported`), lives outside it; none of its kernels runs the
greedy draft's or the exact-match verify's Triton code (`dspark_markov_stage1`,
`tile_argmax`, `verify_kernels`), and no default kernel calls into it.
`rejection_sampler` and the DSpark and Eagle proposers import `ratio_verify` /
`dspark_lossless` at module scope only to dispatch to them when the flag arms
them.
"""
