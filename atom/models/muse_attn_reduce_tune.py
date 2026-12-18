# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Launcher config of the sliding-window verify reduce (Muse gfx950).

`unified_attention` launches `reduce_segments` once per sliding-window layer (46 of the
62 target layers) on every q_len-8 verify step.  A program merges NUM_SEGMENTS (8)
partials of a [NUM_SEGMENTS, 64] fp32 tile for one (query token, query head) and applies
the Muse head-RMSNorm x sigmoid gate.  With the stock two warps Triton splits the 64-wide
head across both warps and merges them through shared memory with narrow loads; one warp
holds the whole tile in a single warp: 5.09 -> 2.98 us per call at B=8 (graph replay,
gate on, production partials), bitwise identical output.

The change is the launcher config only (no kernel edit, no new environment variable).
The guard is the one `_install_long_context_verify_split` already uses for the SWA split
count: sliding-window verify batches of the 32Q/4KV/head-64 target layers.  Prefill
(q_len != 8), the draft (8 KV heads, head 128) and the full layers (window 0, served by
the balanced verify reduce) keep their own configs.
"""

import logging

_logged = False


def install_muse_reduce_tune(bindings):
    """Wrap the driver's config hook; `bindings` is the aiter unified_attention module globals."""
    config_fn = bindings["get_unified_attention_config"]
    if getattr(config_fn, "_muse_reduce_tune", False):
        return

    def get_config(name, params, backend="triton", arch=None):
        config = config_fn(name, params, backend=backend, arch=arch)
        if (
            backend == "triton"
            and name == "reduce"
            and params.sliding_window > 0
            and not params.all_decode
            and params.max_seqlen_q == 8
            and params.head_size == 64
            and params.num_kv_heads == 4
            and getattr(params, "shuffled_kv_cache", False)
        ):
            config = dict(config)  # never mutate a config the driver may cache
            config["num_warps"] = 1
            global _logged
            if not _logged:
                _logged = True
                logging.getLogger("atom").info(
                    "Muse verify attention: SWA reduce launcher num_warps=1 (%d sequences)",
                    params.num_seqs,
                )
        return config

    get_config._muse_reduce_tune = True
    get_config._inner = config_fn  # the previous hook, for tests / benchmarks
    bindings["get_unified_attention_config"] = get_config
