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
    model_layer_ids: Callable[[], Iterable[int]],
) -> tuple[int, ...]:
    """The draft's configured IDs, else the DFlash2 profile's, else the model's.

    Follows ATOM server mode: the configured IDs are the
    ``eagle3_aux_layer_ids`` ATOM's SpeculativeConfig.__post_init__ resolved
    from the possibly nested eagle_config (none without a ``spec_config``). The
    profile is the one ``Config`` admission stored on ``spec_config``; its taps
    are zero-based layer ids and vLLM's are one-based. ``model_layer_ids`` --
    the target architecture's default -- is called only when neither of the
    others gives layers.
    """
    if spec_config is None:
        return tuple(model_layer_ids())
    configured = tuple(spec_config.eagle3_aux_layer_ids or ())
    if configured:
        return configured
    profile = spec_config.dflash2_profile
    if profile is not None:
        return tuple(layer_id + 1 for layer_id in profile.target_layer_ids)
    return tuple(model_layer_ids())
