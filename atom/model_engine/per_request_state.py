# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whether a config holds per-request state: the model types whose attention
holds it, or a registered provider (a draft keeping its own state)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

#: The model types whose attention builder declares a per-request state pool.
STATE_MODEL_TYPES = frozenset(
    {
        "qwen3_next",
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "kimi_linear",
        "glm5_next_text",
        "deepseek_v4",
        "deepseek_v41_text",
        "qwen4_exp_text",
    }
)

_PROVIDERS: list[Callable[[Any], bool]] = []


def register_state_provider(provider: Callable[[Any], bool]) -> None:
    """Add a config-only answer to "does this config hold per-request state"."""
    _PROVIDERS.append(provider)


def holds_per_request_state(config: Any) -> bool:
    """Sequences get a state slot, the runner may declare a STATE pool and a
    state tier keeps it, all on this one answer."""
    import atom.spec_decode  # noqa: F401  (its draft-state providers register)

    if config.hf_config.model_type in STATE_MODEL_TYPES:
        return True
    return any(provider(config) for provider in _PROVIDERS)
