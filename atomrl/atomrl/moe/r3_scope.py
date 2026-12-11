# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Production R3 is hard-assignment expert ids from a vLLM or ATOM rollout.

``assert_supported_r3`` fail-closes any other rollout backend, an ATOM rollout
off the Ray transport and ``replay_mode=distribution``.
Do not import this from ``atomrl.moe`` inside ``atomrl.core.config`` — import
this module directly so config load does not cycle through ``R3Manager``.
"""

from __future__ import annotations

from typing import Any

# vLLM needs the MILES patch; ATOM returns them with enable_return_routed_experts.
SUPPORTED_R3_GENERATION_BACKENDS = ("vllm", "atom")
SUPPORTED_R3_ATOM_TRANSPORT = "ray_http"
SUPPORTED_R3_REPLAY_MODE = "hard_assignment"


def _nested(obj: Any, *keys: str, default: Any = None) -> Any:
    cur: Any = obj
    for key in keys:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(key, default)
        else:
            cur = getattr(cur, key, default)
    return cur


def r3_fields_from_config(config: Any) -> tuple[bool, str, str]:
    """Return ``(enabled, replay_mode, generation_backend)`` from a config tree.

    ``enabled`` is whether the job asks for the rollout's expert ids at all:
    ``moe.r3.enabled`` or ``moe.r3.rollout_replay``.
    """
    enabled = bool(
        _nested(config, "moe", "r3", "enabled", default=False)
        or _nested(config, "moe", "r3", "rollout_replay", default=False)
    )
    replay_mode = str(
        _nested(
            config,
            "moe",
            "r3",
            "replay_mode",
            default=SUPPORTED_R3_REPLAY_MODE,
        )
        or SUPPORTED_R3_REPLAY_MODE
    )
    generation_backend = str(
        _nested(config, "policy", "generation_backend", default="") or ""
    )
    return enabled, replay_mode, generation_backend


def atom_transport_from_config(config: Any) -> str:
    """``policy.generation.atom_cfg.transport`` from a config tree."""
    return str(
        _nested(config, "policy", "generation", "atom_cfg", "transport", default="")
        or "fifo"
    )


def assert_supported_r3(
    *, replay_mode: str, generation_backend: str, atom_transport: str
) -> None:
    """Raise unless this enabled R3 job is vLLM or ATOM hard-assignment, and an
    ATOM rollout runs on the Ray transport.

    ``atom_transport`` is the transport the ATOM rollout runs on; it is read
    only when ``generation_backend`` is ATOM. Call only when
    ``moe.r3.enabled`` (or equivalent) is already true.
    """
    backend = (generation_backend or "").strip().lower()
    mode = (replay_mode or "").strip().lower()
    if backend not in SUPPORTED_R3_GENERATION_BACKENDS:
        raise RuntimeError(
            "moe.r3.enabled=true requires policy.generation_backend in "
            f"{SUPPORTED_R3_GENERATION_BACKENDS}; got {generation_backend!r}."
        )
    # Exact match: the trainer picks the Ray rollout only on this exact value.
    if backend == "atom" and atom_transport != SUPPORTED_R3_ATOM_TRANSPORT:
        raise RuntimeError(
            "moe.r3.enabled=true with an ATOM rollout requires "
            f"policy.generation.atom_cfg.transport={SUPPORTED_R3_ATOM_TRANSPORT}; "
            f"got {atom_transport!r}. Only the Ray ATOM rollout turns on "
            "enable_return_routed_experts; the FIFO AtomEngine returns no routes."
        )
    if mode != SUPPORTED_R3_REPLAY_MODE:
        raise RuntimeError(
            "moe.r3.enabled=true requires moe.r3.replay_mode=hard_assignment; "
            f"got {replay_mode!r}. Distribution replay is not supported yet "
            "(neither vLLM nor ATOM returns router logits)."
        )


def assert_r3_rollout_returns_routes(
    *, generation_backend: str, ray_controller: bool
) -> None:
    """Raise when an R3 job's ATOM rollout would run without the Ray controller.

    ``atom_cfg.transport`` is read only by the Ray controller's setup; without
    the controller the trainer builds the FIFO AtomEngine whatever the
    transport says, and that returns no routes. Call only when R3
    (``enabled`` or ``rollout_replay``) is on.
    """
    if (generation_backend or "").strip().lower() == "atom" and not ray_controller:
        raise RuntimeError(
            "moe.r3 with an ATOM rollout requires the Ray controller "
            "(controller.ray.enabled, ATOMRL_USE_RAY_CONTROLLER=1 or "
            "cluster.ray_address); without it the trainer builds the FIFO "
            "AtomEngine, which returns no routed_experts."
        )
