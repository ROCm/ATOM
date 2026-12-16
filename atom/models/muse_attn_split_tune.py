# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Draft-attention KV split: launcher config of the DSpark block read (Muse gfx950).

The draft reads its 8-row block with one query row per sequence
(``DSparkGQABlockAttention``: the folded query ``[bs, HKV*T*G, D]`` with
``max_seqlen_q = 1``, window 2048, bf16 pool).  aiter's ``kv_split`` table has no
bf16 decode row that outranks its bare ``SW`` row for this call: the ``SW`` row
caps ``MAX_SEGMENTS`` at 1, so ``unified_attention`` launches the gfx950 Gluon 3D
kernel with one segment per (sequence, KV head) -- ``bs * HKV`` programs, each
walking the whole 2048-key window (32 tiles) while the rest of the machine idles.
At the Muse draft shape (bs 3, 16 q heads / 2 KV heads / head 128 per rank,
bf16) that is ~42 us per layer, 0.15 TB/s.

Split N ways, the same kernel gets ``bs * HKV * N`` programs of
``32/N`` tiles each, and ``reduce_segments`` merges the partials.  The partials
of this folded read are ``[bs, HKV*T*G, N, 128]`` fp32 -- 0.4 MB * N at bs 3 --
so the split stays launch-latency bound, not bandwidth bound, up to the
32-tile window (one tile per segment).  This changes only the fp32 merge order
of the partials: the output is the unsplit result to bf16 rounding.

The change is launcher config only (no kernel edit, no new environment
variable).  The guard is the draft read itself: a fully-decoded q_len-1 call
with a sliding window, 128-wide bf16 K/V and the plain (not shuffled) page
layout.  The target layers (q_len 8 / head 64 / fp8 / shuffled), prefill and
the single-programs-per-sequence full-attention path keep their own configs.
"""

import logging

# Tuned on MI355X with the production draft shape:
# T=8, HQ=16, HKV=2, D=128, window 2048, 33 pages/sequence, graph replay.
# The partial buffers of the split are [bs, 128, N, 128] fp32, so the best N
# shrinks as the batch grows; measured per-call us (prod -> N=4/8/16):
#   bs 1: 34.3 -> -/10.35/8.55      bs 6: 35.9 -> -/13.63/12.38
#   bs 2: 33.9 -> -/10.46/9.20      bs 8: 35.8 -> 14.89/12.58/14.30
#   bs 3: 34.6 -> -/10.91/9.98      bs16: 40.1 -> 19.82/19.09/26.50
#   bs 4: 34.1 -> -/11.81/11.98     bs24: 40.2 -> 23.60/26.52/30.27
#   bs 5: 34.1 -> -/11.50/11.11     bs28: 41.9 -> 25.34/28.84/32.10
# Three tiers keep every width within ~1 us of its own optimum.
# Narrow batches (low-batch latency point, B=3): two tiles per segment.
DRAFT_SPLIT_SEGMENTS = 16
# 7..19 sequences.
DRAFT_SPLIT_SEGMENTS_MID = 8
# 20+ sequences (full batches): four tiles per segment.
DRAFT_SPLIT_SEGMENTS_WIDE = 4
DRAFT_SPLIT_MID_MIN_SEQS = 7
DRAFT_SPLIT_WIDE_MIN_SEQS = 20
# attn_3d launch knobs for the split launch (aiter's draft row is BLOCK_M 16,
# MFMA_DIM 16, NUM_BUFFERS 2, waves_per_eu 2; BLOCK_M is widened to the 64-row
# folded query group by the launcher either way).
DRAFT_SPLIT_WAVES_PER_EU = 2
DRAFT_SPLIT_MFMA_DIM = 16
DRAFT_SPLIT_NUM_BUFFERS = 2

_logged = False


def _is_draft_read(params):
    """The DSpark block read: one query row per sequence over a bf16 FLASH pool."""
    return (
        params.all_decode
        and params.max_seqlen_q == 1
        and params.sliding_window > 0
        and params.head_size == 128
        and params.q_dtype.itemsize == 2
        and params.kv_cache_dtype == params.q_dtype
        and not params.shuffled_kv_cache
    )


def _split_segments(config, params):
    """Largest useful power-of-two segment count, capped by the window in tiles.

    ``compute_segment_params`` sizes aiter's split from the whole context; the
    draft carves its window, so the bound here is the window (as the aiter
    helper does for a sliding-window call).
    """
    if params.num_seqs < DRAFT_SPLIT_MID_MIN_SEQS:
        target = DRAFT_SPLIT_SEGMENTS
    elif params.num_seqs < DRAFT_SPLIT_WIDE_MIN_SEQS:
        target = DRAFT_SPLIT_SEGMENTS_MID
    else:
        target = DRAFT_SPLIT_SEGMENTS_WIDE
    tile = int(config.get("TILE_SIZE") or params.block_size or 64)
    kv_len = min(
        int(params.max_seqlen_k),
        int(params.sliding_window) + int(params.max_seqlen_q) - 1,
    )
    limit = max(1, -(-kv_len // tile))
    want = max(1, min(int(target), limit))
    return 1 << (want - 1).bit_length()


def install_muse_draft_split(bindings):
    """Wrap the driver's config hook; `bindings` is the aiter unified_attention module globals."""
    config_fn = bindings["get_unified_attention_config"]
    if getattr(config_fn, "_muse_draft_split", False):
        return

    def get_config(name, params, backend="triton", arch=None):
        config = config_fn(name, params, backend=backend, arch=arch)
        if DRAFT_SPLIT_SEGMENTS and backend == "gluon" and _is_draft_read(params):
            if name == "kv_split":
                config = dict(config)  # never mutate a config the driver may cache
                config["NUM_SEGMENTS"] = _split_segments(config, params)
                global _logged
                if not _logged:
                    _logged = True
                    logging.getLogger("atom").info(
                        "Muse draft attention: KV split %d segments (%d sequences, window %d)",
                        config["NUM_SEGMENTS"],
                        params.num_seqs,
                        params.sliding_window,
                    )
            elif name == "attn_3d":
                config = dict(config)
                config["MFMA_DIM"] = int(DRAFT_SPLIT_MFMA_DIM)
                config["NUM_BUFFERS"] = int(DRAFT_SPLIT_NUM_BUFFERS)
                config["waves_per_eu"] = int(DRAFT_SPLIT_WAVES_PER_EU)
        return config

    get_config._muse_draft_split = True
    get_config._inner = config_fn  # the previous hook, for tests / benchmarks
    bindings["get_unified_attention_config"] = get_config
