# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Runtime assembly configuration models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RuntimeAssemblyConfig:
    """Top-level runtime composition options."""

    training_backend: str = "fsdp2"
    inference_backend: str = "atom"
    topology: str = "decoupled"
    strict_policy: bool = True
    use_new_assembler: bool = True
    # Role -> worker implementation key, such as {"actor": "actor.jax_titan"}:
    # a built-in binding, a key another package declares under the
    # atomrl.worker_roles entry-point group, or a qualified "module:Class".
    role_impl_keys: dict[str, str] = field(default_factory=dict)
    # Role -> settings passed untouched to that role's worker class, which reads
    # them from its config under assembly.role_options.<role>; an external
    # actor's model, checkpoint and the like.
    role_options: dict[str, dict[str, Any]] = field(default_factory=dict)


DEFAULT_ACTOR_KEY = "actor.default"


def actor_key(config: Any) -> str:
    """The worker-role key of the actor class, assembly.role_impl_keys.actor,
    with an absent or empty one meaning the built-in actor's."""
    keys = getattr(getattr(config, "assembly", None), "role_impl_keys", None) or {}
    return str(keys.get("actor") or DEFAULT_ACTOR_KEY)
