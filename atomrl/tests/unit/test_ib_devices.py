# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""weight_sync.rdma.hca read the way RCCL reads NCCL_IB_HCA."""

from __future__ import annotations

import pytest
from atomrl.utils.ib_devices import ib_devices_matching


@pytest.fixture
def root(tmp_path):
    for name in ("ionic_0", "ionic_1", "ionic_7", "mlx5_0"):
        (tmp_path / name / "ports" / "1").mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize(
    "spec, devices",
    [
        # A prefix, as the ionic sites give it: every 400G NIC.
        ("ionic", ["ionic_0", "ionic_1", "ionic_7"]),
        ("mlx5_0", ["mlx5_0"]),
        ("ionic_1:1,mlx5_0", ["ionic_1", "mlx5_0"]),
        ("=ionic", []),
        ("=ionic_7", ["ionic_7"]),
        ("^mlx5", ["ionic_0", "ionic_1", "ionic_7"]),
        ("", ["ionic_0", "ionic_1", "ionic_7", "mlx5_0"]),
        ("bnxt", []),
    ],
)
def test_the_value_selects_devices_as_nccl_ib_hca_does(root, spec, devices):
    assert ib_devices_matching(spec, root) == devices


def test_no_rdma_class_selects_nothing(tmp_path):
    assert ib_devices_matching("ionic", tmp_path / "missing") == []


def test_port_filters_match_at_least_one_selected_port(root):
    (root / "mlx5_0" / "ports" / "2").mkdir()
    assert ib_devices_matching("=mlx5_0:3", root) == []
    assert ib_devices_matching("mlx5:2", root) == ["mlx5_0"]
    assert "mlx5_0" in ib_devices_matching("^=mlx5_0:1", root)
    assert "mlx5_0" not in ib_devices_matching("^=mlx5_0:1,mlx5_0:2", root)
