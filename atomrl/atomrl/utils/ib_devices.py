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
    names = [e.split(":")[0].strip() for e in spec.split(",") if e.strip()]
    if not names:
        return devices

    def listed(device: str) -> bool:
        return any(device == n if exact else device.startswith(n) for n in names)

    return [d for d in devices if listed(d) != exclude]
