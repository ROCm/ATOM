# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lightweight settings and config validators for the MoRIIO KV connector.

Kept free of ``mori.io``, ``torch``, ``numpy``, and ``msgspec`` imports so
config construction and topology queries never load native HIP/RDMA libraries.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atom.model_engine.capabilities import pcp_group_size_of
from atom.utils import envs

DEFAULT_KV_ROLE = "kv_producer"


def resolve_moriio_mode(
    kv_transfer_config: Mapping[str, Any] | None,
    env_mode: str | None = None,
) -> str:
    """``"read"`` or ``"write"``: which side posts the transfer verbs.

    Only the consumer's mode matters: it either pulls with reads or asks for a
    push, and the producer serves both.
    """
    if env_mode is None:
        env_mode = envs.ATOM_MORIIO_MODE
    mode = env_mode or (kv_transfer_config or {}).get("moriio_mode", "read")
    mode = str(mode).lower()
    if mode not in ("read", "write"):
        raise ValueError(f"moriio_mode must be 'read' or 'write', got {mode!r}")
    return mode


def resolve_backend(kv_transfer_config: Mapping[str, Any] | None) -> str:
    """The backend this ``moriio`` config runs (``KVConnectorFactory``'s
    ``resolve_backend`` hook): ``"moriio_fabric"`` when ``moriio_backend`` is
    ``"fabric"``, else ``"moriio"``.
    """
    cfg = kv_transfer_config or {}
    raw = cfg.get("moriio_backend", "rdma")
    backend = str(raw).lower()
    if backend not in ("rdma", "fabric"):
        raise ValueError(f"moriio_backend must be 'rdma' or 'fabric', got {raw!r}")
    if backend == "rdma":
        return "moriio"
    if (
        cfg.get("kv_role", DEFAULT_KV_ROLE) != "kv_producer"
        and resolve_moriio_mode(cfg) != "write"
    ):
        raise ValueError(
            "moriio_backend fabric consumer requires moriio_mode='write' "
            "(or ATOM_MORIIO_MODE=write)"
        )
    return "moriio_fabric"


def validate_fabric_config(config: Any) -> None:
    """Refuse parallel topologies ``moriio_backend`` ``fabric`` does not serve."""
    if (
        config.pipeline_parallel_size != 1
        or config.decode_context_parallel_size != 1
        or pcp_group_size_of(config) != 1
    ):
        raise ValueError(
            "moriio_backend fabric requires pipeline_parallel_size=1, "
            "decode_context_parallel_size=1, prefill_context_parallel_size=1, "
            "and sequence_parallel_size=1"
        )
