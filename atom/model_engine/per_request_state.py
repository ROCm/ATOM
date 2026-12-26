# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whether a config holds per-request state: the model types whose attention
holds it, or a registered provider (a draft keeping its own state); and how a
prefill rebuilds that state on a fresh slot, where a provider says it can."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class StateRebuild:
    """A per-request state that holds only a request's trailing positions, so
    a prefill from a fresh slot rebuilds it (a DSpark draft's ring).

    `tokens`: the positions it holds; a forward starting at least this far
    before a prompt's end has written all of it by that end. `resume_read_tokens`:
    the rows a resume reads back from a checkpoint of it, so a rebuilt state
    is whole for a resume this far past where its forward began.
    """

    tokens: int
    resume_read_tokens: int
    # How far past a prompt-end anchor a forward may run and still leave the
    # anchor's state whole in the slot (`BlockManager.late_anchor_tokens`):
    # rows the state keeps beyond what a resume from the anchor reads. 0: the
    # anchor is taken only from a forward that ends on it.
    late_anchor_tokens: int = 0


@dataclass(frozen=True)
class _Provider:
    holds: Callable[[Any], bool]
    rebuild: Callable[[Any], StateRebuild]


_PROVIDERS: list[_Provider] = []


def register_state_provider(
    holds: Callable[[Any], bool],
    rebuild: Callable[[Any], StateRebuild],
) -> None:
    """Add a config-only answer to "does this config hold per-request state",
    and how a prefill rebuilds that state on a fresh slot (`rebuild`, asked
    only where `holds` is True)."""
    _PROVIDERS.append(_Provider(holds, rebuild))


def holds_per_request_state(config: Any) -> bool:
    """Sequences get a state slot, the runner may declare a STATE pool and a
    state tier keeps it, all on this one answer."""
    import atom.spec_decode  # noqa: F401  (its draft-state providers register)

    if config.hf_config.model_type in STATE_MODEL_TYPES:
        return True
    return any(p.holds(config) for p in _PROVIDERS)


def state_rebuild(config: Any) -> StateRebuild | None:
    """How a prefill rebuilds `config`'s per-request state on a fresh slot, or
    None. Only a state one provider holds alone: a target's own
    (`STATE_MODEL_TYPES`) is the request's history, which no prefill from a
    fresh slot writes."""
    if config.hf_config.model_type in STATE_MODEL_TYPES or not (
        holds_per_request_state(config)
    ):
        return None
    (provider,) = [p for p in _PROVIDERS if p.holds(config)]
    return provider.rebuild(config)
