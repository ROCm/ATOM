# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Production R3 is hard-assignment expert ids from a vLLM or ATOM rollout.

``assert_supported_r3`` fail-closes any other rollout backend and
``replay_mode=distribution``; ``assert_r3_rollout_returns_routes`` an ATOM rollout
that is not the Ray one.
Do not import this from ``atomrl.moe`` inside ``atomrl.core.config`` — import
this module directly so config load does not cycle through ``R3Manager``.
"""

from __future__ import annotations

from typing import Any

# vLLM needs the MILES patch; ATOM returns them with enable_return_routed_experts.
SUPPORTED_R3_GENERATION_BACKENDS = ("vllm", "atom")
SUPPORTED_R3_ATOM_ROLLOUT = "ray_http"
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


def r3_requested(r3: Any) -> bool:
    """Whether the job asks for the rollout's expert ids at all: ``enabled`` (the
    trainer-internal replay) or ``rollout_replay`` (Rollout Routing Replay) on
    a ``moe.r3`` section, a dataclass or a dict. The one place this is decided;
    every caller reads it here."""
    return bool(
        _nested(r3, "enabled", default=False)
        or _nested(r3, "rollout_replay", default=False)
    )


def r3_fields_from_config(config: Any) -> tuple[bool, str, str]:
    """Return ``(requested, replay_mode, generation_backend)`` from a config
    tree (``requested``: ``r3_requested`` of its ``moe.r3``)."""
    requested = r3_requested(_nested(config, "moe", "r3"))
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
    return requested, replay_mode, generation_backend


def assert_supported_r3(*, replay_mode: str, generation_backend: str) -> None:
    """Raise unless this requested R3 job is vLLM or ATOM hard-assignment.

    Only the backend and the replay mode: which rollout an ATOM job runs on is
    the trainer's decision (``RLTrainer._rollout_kind``), checked by
    ``assert_r3_rollout_returns_routes``. Call only when ``r3_requested``.
    """
    backend = (generation_backend or "").strip().lower()
    mode = (replay_mode or "").strip().lower()
    if backend not in SUPPORTED_R3_GENERATION_BACKENDS:
        raise RuntimeError(
            "moe.r3 requires policy.generation_backend in "
            f"{SUPPORTED_R3_GENERATION_BACKENDS}; got {generation_backend!r}."
        )
    if mode != SUPPORTED_R3_REPLAY_MODE:
        raise RuntimeError(
            "moe.r3 requires moe.r3.replay_mode=hard_assignment; "
            f"got {replay_mode!r}. Distribution replay is not supported yet "
            "(neither vLLM nor ATOM returns router logits)."
        )


def assert_r3_rollout_returns_routes(
    *, generation_backend: str, rollout_kind: str
) -> None:
    """Raise when an R3 job's ATOM rollout is not the Ray ``ray_http`` one.

    Only that rollout turns on ``enable_return_routed_experts``; the FIFO
    ``AtomEngine`` returns no routes. ``rollout_kind`` is ``RLTrainer``'s
    (``fifo`` for the FIFO ``AtomEngine`` worker). Call only when
    ``r3_requested``, and before any engine is built.
    """
    if (generation_backend or "").strip().lower() == "atom" and (
        rollout_kind != SUPPORTED_R3_ATOM_ROLLOUT
    ):
        raise RuntimeError(
            "moe.r3 with an ATOM rollout requires the Ray rollout (the Ray "
            "controller with policy.generation.atom_cfg.transport="
            f"{SUPPORTED_R3_ATOM_ROLLOUT}); this run's rollout is "
            f"{rollout_kind!r}, and the FIFO AtomEngine returns no "
            "routed_experts."
        )
