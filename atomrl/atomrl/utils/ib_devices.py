# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which RDMA devices a ``weight_sync.rdma.hca`` value selects."""

from __future__ import annotations

from pathlib import Path

IB_ROOT = Path("/sys/class/infiniband")


def ib_devices_matching(spec: str, root: Path | None = None) -> list[str]:
    """The devices under ``root`` that ``spec``, read as ``NCCL_IB_HCA``, selects.

    The value is exported as ``NCCL_IB_HCA`` for the weight group, so it takes
    that syntax: comma-separated ``name[:port]`` entries matched as prefixes
    (``ionic`` selects ``ionic_0`` .. ``ionic_7``), ``=`` before the list for
    exact names, ``^`` to select every device except the listed ones.
    """
    root = IB_ROOT if root is None else root
    devices = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    spec = spec.strip()
    exclude = spec.startswith("^")
    spec = spec.removeprefix("^")
    exact = spec.startswith("=")
    spec = spec.removeprefix("=")
    entries = [item.strip().partition(":") for item in spec.split(",") if item.strip()]
    if not entries:
        return devices

    def selected(device: str) -> bool:
        ports = {
            port
            for name, _, port in entries
            if (device == name if exact else device.startswith(name))
        }
        if not ports or "" in ports:
            return bool(ports) != exclude
        # A negative filter excludes ports, not the entire HCA. Another
        # physical port can still qualify on the same device.
        directory = root / device / "ports"
        if not directory.is_dir():
            return False
        return any((p.name in ports) != exclude for p in directory.iterdir())

    return [device for device in devices if selected(device)]
