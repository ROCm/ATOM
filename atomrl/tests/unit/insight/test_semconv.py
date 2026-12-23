# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Weight-sync keys of the sync paths, as canonical phases."""

from __future__ import annotations

import re
from pathlib import Path

from atomrl.insight.api.stages import TIMING_TO_STAGE
from atomrl.insight.core.semconv import (
    BACKEND_IPC,
    BACKEND_RDMA,
    BACKEND_SHARED_FOLDER,
    PHASES,
    map_weight_sync,
)
from atomrl.trainer import rl_trainer

# What RLTrainer._sync_weights_ipc merges for each path (see the
# _last_weight_sync_metrics assignments in rl_trainer.py).
IPC = {
    "timing/weight_sync_gather_s": 0.4,
    "timing/weight_sync_send_s": 2.1,
    "mem/weight_sync_peak_alloc_gb": 30.0,
    "mem/weight_sync_peak_extra_gb": 2.0,
    "timing/weight_sync_sender_setup_s": 0.01,
    "timing/weight_sync_sender_sync_s": 0.02,
    "timing/weight_sync_sender_ack_s": 0.03,
    "timing/weight_sync_sender_cleanup_s": 0.04,
    "timing/weight_sync_recv_wait_s": 0.1,
    "timing/weight_sync_recv_load_weights_s": 0.8,
}
RDMA = {
    "timing/weight_sync_rdma_s": 3.6,
    "weight_sync/bytes": 6.1e10,
    "weight_sync/gbps": 230.0,
    "weight_sync/buckets": 58.0,
    "weight_sync/version": 7.0,
    "weight_sync/backend_rdma": 1.0,
    "weight_sync/fp8_trainer_quantized": 0.0,
    "timing/weight_sync_rdma_sender_gather_s": 0.4,
    "timing/weight_sync_rdma_sender_pack_s": 0.3,
    "timing/weight_sync_rdma_sender_bcast_s": 2.1,
    "timing/weight_sync_rdma_sender_final_sync_s": 0.05,
    "timing/weight_sync_rdma_recv_wait_s": 0.1,
    "timing/weight_sync_rdma_recv_recv_s": 2.0,
    "timing/weight_sync_rdma_recv_host_copy_s": 0.1,
    "timing/weight_sync_rdma_recv_observe_s": 0.0,
    "timing/weight_sync_rdma_recv_route_s": 0.0,
    "timing/weight_sync_rdma_recv_load_weights_s": 0.8,
    "timing/weight_sync_rdma_recv_verify_s": 0.1,
    "timing/weight_sync_rdma_recv_finalize_s": 0.0,
}
SHARED_FOLDER = {
    "timing/weight_sync_export_s": 9.0,
    "weight_sync/bytes": 6.1e10,
    "weight_sync/backend_shared_folder": 1.0,
    "weight_sync/joint_version": 3.0,
}
# What RLTrainer._send_weights_generic records, here for vllm_nccl.
GENERIC = {
    "timing/weight_sync_s": 2.6,
    "timing/weight_sync_prepare_s": 0.2,
    "timing/weight_sync_send_s": 2.3,
    "timing/weight_sync_recv_s": 2.4,
    "weight_sync/bytes": 1.6e10,
    "weight_sync/gbps": 55.0,
    "weight_sync/version": 3.0,
    "weight_sync/backend_vllm_nccl": 1.0,
}


def test_ipc_keys() -> None:
    mapped = map_weight_sync(IPC)
    assert mapped["backend"] == BACKEND_IPC
    assert mapped["phases"] == {"gather": 0.4, "transfer": 2.1, "install": 0.8}
    assert "timing/weight_sync_sender_ack_s" in mapped["raw"]
    assert "mem/weight_sync_peak_alloc_gb" in mapped["raw"]


def test_rdma_keys() -> None:
    mapped = map_weight_sync(RDMA)
    assert mapped["backend"] == BACKEND_RDMA
    assert mapped["phases"] == {
        "gather": 0.4,
        "pack": 0.3,
        "transfer": 2.1,
        "install": 0.8,
        "verify": 0.1,
    }
    assert mapped["fields"] == {
        "bytes": 6.1e10,
        "gbps": 230.0,
        "buckets": 58.0,
        "version": 7.0,
    }
    assert "weight_sync/backend_rdma" not in mapped["raw"]
    assert "timing/weight_sync_rdma_s" in mapped["raw"]


def test_shared_folder_keys() -> None:
    mapped = map_weight_sync(SHARED_FOLDER)
    assert mapped["backend"] == BACKEND_SHARED_FOLDER
    assert mapped["phases"] == {"transfer": 9.0}
    assert mapped["fields"] == {"bytes": 6.1e10}
    assert mapped["raw"] == {"weight_sync/joint_version": 3.0}


def test_generic_backend_keys() -> None:
    mapped = map_weight_sync(GENERIC)
    # Named by its flag, though its send key is IPC's.
    assert mapped["backend"] == "vllm_nccl"
    assert mapped["phases"] == {"pack": 0.2, "transfer": 2.3}
    assert mapped["fields"] == {"bytes": 1.6e10, "gbps": 55.0, "version": 3.0}
    assert set(mapped["raw"]) == {"timing/weight_sync_s", "timing/weight_sync_recv_s"}


def test_other_metrics_are_ignored() -> None:
    assert map_weight_sync({"loss": 1.0})["raw"] == {}
    assert set(PHASES) >= {"gather", "pack", "transfer", "install", "verify"}


def test_the_trainer_emits_no_unlisted_weight_sync_literal() -> None:
    """A new literal key in the trainer must be mapped here or listed as raw."""
    source = Path(rl_trainer.__file__).read_text(encoding="utf-8")
    literals = set(re.findall(r'"((?:timing/|mem/)?weight_sync[\w/]*)"', source))
    known = set(IPC) | set(RDMA) | set(SHARED_FOLDER) | set(GENERIC)
    known_prefixes = (
        "timing/weight_sync_sender_",
        "timing/weight_sync_recv_",
        "timing/weight_sync_rdma_",
    )
    unlisted = sorted(
        key
        for key in literals
        if "/" in key and key not in known and not key.startswith(known_prefixes)
    )
    assert unlisted == []


def test_every_timing_key_has_a_stage() -> None:
    assert set(TIMING_TO_STAGE) == {
        "gen",
        "old_log_prob",
        "ref",
        "reward",
        "adv",
        "update_actor",
        "update_weights",
        "testing",
    }
