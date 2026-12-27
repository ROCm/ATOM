# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which aux layers the vLLM plugin arms on an EAGLE3-style target.

Kept free of vLLM imports so the CPU lane tests the function the wrapper calls.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable


def resolve_eagle3_aux_hidden_state_layers(
    spec_config,
    *,
    profile_layer_ids: tuple[int, ...] | None,
    model_layer_ids: Callable[[], Iterable[int]],
) -> tuple[int, ...]:
    """The draft's configured IDs, else the profile's, else the model's.

    Follows ATOM server mode: the configured IDs are the
    ``eagle3_aux_layer_ids`` ATOM's SpeculativeConfig.__post_init__ resolved
    from the possibly nested eagle_config (none without a ``spec_config``).
    ``model_layer_ids`` -- the target architecture's default -- is called only
    when neither of the others gives layers.
    """
    configured = tuple(
        () if spec_config is None else spec_config.eagle3_aux_layer_ids or ()
    )
    if configured:
        return configured
    if profile_layer_ids is not None:
        return profile_layer_ids
    return tuple(model_layer_ids())
