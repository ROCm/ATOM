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

from atomrl.insight.api.context import ATTEMPT_MARKER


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


def _sees_attempt(attempt_dir: str, token: str | None) -> bool:
    if token is None:
        return os.path.isdir(attempt_dir)
    try:
        marker = Path(attempt_dir) / ATTEMPT_MARKER
        return marker.read_text(encoding="utf-8").strip() == token
    except OSError:
        return False


def _mapped(library: str | None) -> bool | None:
    """Whether a shared library is mapped into this process; ``None`` if unknown."""
    if not library:
        return None
    try:
        maps = Path("/proc/self/maps").read_text()
    except OSError:
        return None
    return os.path.realpath(library) in maps or library in maps


def process_info(
    attempt_dir: str | None = None, attempt_token: str | None = None
) -> dict[str, Any]:
    """Describe this process for Insight's manifest.

    Args:
        attempt_dir: Insight's attempt directory. When given, the result says
            whether this process can see it, which is how a node without the
            shared storage multi-node runs need is detected.
        attempt_token: The token the controller wrote to the attempt's marker
            file. When given, the directory counts as seen only if this
            process reads the same token, because a profiler can create a
            local directory of the same name.

    Returns:
        The PID and start time, host name, boot id, Ray node id,
        ``MORI_NODE_ID``, visible devices, each visible GPU's index, name,
        UUID and PCI bus ID, and the ``HSA_TOOLS_LIB`` a profiler was
        launched with and whether it's loaded.
    """
    tools_lib = os.environ.get("HSA_TOOLS_LIB")
    info: dict[str, Any] = {
        "pid": os.getpid(),
        "start_ticks": _start_ticks(),
        "host": socket.gethostname(),
        "boot_id": _boot_id(),
        "ray_node_id": _ray_node_id(),
        "mori_node_id": os.environ.get("MORI_NODE_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": _gpus(),
        "hsa_tools_lib": tools_lib,
        "hsa_tools_lib_loaded": _mapped(tools_lib),
    }
    if attempt_dir is not None:
        info["attempt_dir_visible"] = _sees_attempt(attempt_dir, attempt_token)
    return info
