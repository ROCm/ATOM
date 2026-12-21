# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""RL semantic conventions: weight-sync keys as canonical phases.

Stage and span names are in :mod:`atomrl.insight.api.stages`, because AtomRL
code records them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PHASES = ("gather", "pack", "transfer", "install", "verify", "resume")

BACKEND_IPC = "ipc"
BACKEND_RDMA = "rdma"  # the RCCL broadcast, weight_sync.backend: rdma
BACKEND_SHARED_FOLDER = "shared_folder"
BACKEND_MORI_PULL = "mori_pull"  # weight_sync.backend: mori_pull
BACKEND_UNKNOWN = "unknown"

# The keys each weight-sync path merges into _last_weight_sync_metrics, by
# canonical phase. Keys not listed stay in ``raw``.
_PHASE_KEYS = {
    # IPC
    "timing/weight_sync_gather_s": "gather",
    "timing/weight_sync_send_s": "transfer",
    "timing/weight_sync_recv_load_weights_s": "install",
    # RCCL broadcast
    "timing/weight_sync_rdma_sender_gather_s": "gather",
    "timing/weight_sync_rdma_sender_pack_s": "pack",
    "timing/weight_sync_rdma_sender_bcast_s": "transfer",
    "timing/weight_sync_rdma_recv_load_weights_s": "install",
    "timing/weight_sync_rdma_recv_verify_s": "verify",
    # MORI pull (the whole sync, ``timing/weight_sync_mori_pull_s``, stays in ``raw``)
    "timing/weight_sync_mori_pull_transfer_s": "transfer",
    # Shared folder
    "timing/weight_sync_export_s": "transfer",
}
_FIELD_KEYS = {
    "weight_sync/bytes": "bytes",
    "weight_sync/gbps": "gbps",
    "weight_sync/buckets": "buckets",
    "weight_sync/version": "version",
}
_WEIGHT_SYNC_PREFIXES = ("timing/weight_sync", "weight_sync/", "mem/weight_sync")


def weight_sync_backend(metrics: Mapping[str, Any]) -> str:
    """Which path produced a sync's metrics."""
    if metrics.get("weight_sync/backend_rdma"):
        return BACKEND_RDMA
    if metrics.get("weight_sync/backend_shared_folder"):
        return BACKEND_SHARED_FOLDER
    if metrics.get("weight_sync/backend_mori_pull"):
        return BACKEND_MORI_PULL
    if (
        "timing/weight_sync_gather_s" in metrics
        or "timing/weight_sync_send_s" in metrics
    ):
        return BACKEND_IPC
    return BACKEND_UNKNOWN


def map_weight_sync(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Split a sync's metrics into the backend, canonical phases, fields and raw keys.

    Returns:
        ``{"backend": str, "phases": {phase: seconds}, "fields": {...},
        "raw": {key: value}}``. A phase that occurs twice is summed.
    """
    phases: dict[str, float] = {}
    fields: dict[str, Any] = {}
    raw: dict[str, Any] = {}
    for key, value in metrics.items():
        if not key.startswith(_WEIGHT_SYNC_PREFIXES):
            continue
        if key in _PHASE_KEYS:
            phase = _PHASE_KEYS[key]
            phases[phase] = phases.get(phase, 0.0) + float(value)
        elif key in _FIELD_KEYS:
            fields[_FIELD_KEYS[key]] = value
        elif not key.startswith("weight_sync/backend_"):
            raw[key] = value
    return {
        "backend": weight_sync_backend(metrics),
        "phases": phases,
        "fields": fields,
        "raw": raw,
    }
