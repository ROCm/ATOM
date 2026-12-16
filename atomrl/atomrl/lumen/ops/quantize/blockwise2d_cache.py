# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One optimizer-step cache for FP8 linear weights and fake-quantized wo_a."""

from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration

_weights = WeightGeneration("_lumen_bw2d_weight_cache")
enabled = False


def set_enabled(value: bool) -> None:
    """Drop all copies after each optimizer step and when disabling the cache."""
    global enabled
    if value:
        _weights.ensure_hook()
    elif enabled:
        _weights.bump()
    enabled = bool(value)


def cached_weight(weight, format_key, build):
    """Reuse a detached weight transform across microbatches and recomputes."""
    if not enabled:
        return build(weight.detach())

    key = (_weights.value, weight.data_ptr(), format_key)
    entry = getattr(weight, _weights.attr, None)
    if entry is None or entry[0] != key:
        value = build(weight.detach())
        # A storage move replaces the entry on the same Parameter. Register it
        # only once: adding it twice to a WeakSet invokes tensor equality.
        if entry is None:
            _weights.track(weight)
        setattr(weight, _weights.attr, (key, value))
        return value
    return entry[1]
