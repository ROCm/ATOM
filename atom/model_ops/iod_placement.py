# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER's IOD placement of MoE weights, optional: ROCm/aiter#8728 added it, and
an AITER from before that (the one in an older ATOM image) places nothing."""

try:
    from aiter.ops.flydsl.iod_locality import is_placed
except ModuleNotFoundError as e:
    # Only the module's own absence means an older AITER.
    if e.name != "aiter.ops.flydsl.iod_locality":
        raise
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    def is_placed(w) -> bool:
        return False

    def moe_shuffle_weight_scale(
        weight,
        weight_scale,
        experts_cnt=None,
        is_guinterleave=False,
        gate_up=False,
        allow_relayout=True,
    ):
        """The shuffled layout, which newer AITERs keep for a pair they do not
        place."""
        layout = {"is_guinterleave": is_guinterleave, "gate_up": gate_up}
        return (
            moe_shuffle_weight(weight, experts_cnt=experts_cnt, **layout),
            moe_shuffle_scale(weight_scale, experts_cnt, **layout),
        )

else:
    from aiter.ops.shuffle import moe_shuffle_weight_scale

__all__ = ["is_placed", "moe_shuffle_weight_scale"]
