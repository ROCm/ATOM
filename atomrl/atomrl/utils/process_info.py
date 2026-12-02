# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A worker's process, host and GPU identity, as plain values.

Insight records it in the manifest, and MORI RAS records join on the GPU UUIDs,
PCI bus IDs and node ids. A value this process can't determine is ``None``.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import torch


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def _start_ticks() -> int | None:
    try:
        stat = Path(f"/proc/{os.getpid()}/stat").read_text()
        # Field 22, after the parenthesized command name, is the start time.
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _ray_node_id() -> str | None:
    try:
        import ray

        if not ray.is_initialized():
            return None
        return ray.get_runtime_context().get_node_id()
    except (ImportError, AttributeError, RuntimeError):
        return None


def _pci_bus_id(props: Any) -> str | None:
    bus = getattr(props, "pci_bus_id", None)
    if bus is None:
        return None
    domain = getattr(props, "pci_domain_id", 0) or 0
    device = getattr(props, "pci_device_id", 0) or 0
    return f"{int(domain):04x}:{int(bus):02x}:{int(device):02x}.0"


def _gpus() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    gpus = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        uuid = getattr(props, "uuid", None)
        gpus.append(
            {
                "index": index,
                "name": getattr(props, "name", None),
                "uuid": str(uuid) if uuid is not None else None,
                "pci_bus_id": _pci_bus_id(props),
            }
        )
    return gpus


def process_info(attempt_dir: str | None = None) -> dict[str, Any]:
    """Describe this process for Insight's manifest.

    Args:
        attempt_dir: Insight's attempt directory. When given, the result says
            whether this process can see it, which is how a node without the
            shared storage multi-node runs need is detected.

    Returns:
        The PID and start time, host name, boot id, Ray node id,
        ``MORI_NODE_ID``, visible devices, and each visible GPU's index,
        name, UUID and PCI bus ID.
    """
    info: dict[str, Any] = {
        "pid": os.getpid(),
        "start_ticks": _start_ticks(),
        "host": socket.gethostname(),
        "boot_id": _boot_id(),
        "ray_node_id": _ray_node_id(),
        "mori_node_id": os.environ.get("MORI_NODE_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": _gpus(),
    }
    if attempt_dir is not None:
        info["attempt_dir_visible"] = os.path.isdir(attempt_dir)
    return info
