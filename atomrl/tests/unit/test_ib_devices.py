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


@pytest.mark.parametrize("endpoint", ["actor", "atom", "vllm"])
def test_rdma_preflight_checks_device_and_port(endpoint, root, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from atomrl.engine.inference.atom_ray_server import ATOMRayServer
    from atomrl.engine.inference.vllm_ray_server import VLLMRayServer
    from atomrl.utils import ib_devices
    from atomrl.workers.actor_worker import AtomActorWorker

    # Only the host paths and interface address are synthetic.
    servers = {"actor": AtomActorWorker, "atom": ATOMRayServer, "vllm": VLLMRayServer}
    owner = SimpleNamespace(
        replica_rank=0, get_rdma_rendezvous=lambda _: {"address": "127.0.0.1"}
    )
    original_glob = Path.glob

    def glob(path, pattern):
        if str(path) == "/dev/infiniband":
            return iter([path / "uverbs0"])
        return original_glob(path, pattern)

    monkeypatch.setattr(Path, "glob", glob)
    monkeypatch.setattr(
        ib_devices, "ib_devices_matching", lambda spec: ib_devices_matching(spec, root)
    )
    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    check = servers[endpoint].rdma_preflight
    assert check(owner, "lo", "=ionic_1:1")["uverbs"] == 1
    with pytest.raises(RuntimeError, match="RDMA unavailable"):
        check(owner, "lo", "=ionic_1:2")
    # Every endpoint, the actor included, refuses a group RCCL would put on
    # sockets (require_rdma).
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    with pytest.raises(RuntimeError, match="NCCL_IB_DISABLE=1"):
        check(owner, "lo", "=ionic_1:1")


def test_require_rdma_names_the_container_and_returns_the_devices(root, monkeypatch):
    from pathlib import Path

    from atomrl.utils import ib_devices

    original_glob = Path.glob
    found = {"uverbs": []}

    def glob(path, pattern):
        if str(path) == "/dev/infiniband":
            return iter(path / name for name in found["uverbs"])
        return original_glob(path, pattern)

    monkeypatch.setattr(Path, "glob", glob)
    monkeypatch.setattr(
        ib_devices, "ib_devices_matching", lambda spec: ib_devices_matching(spec, root)
    )
    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    with pytest.raises(RuntimeError, match=r"in test container: uverbs=\[\]"):
        ib_devices.require_rdma("ionic", "test container")
    found["uverbs"] = ["uverbs1", "uverbs0"]
    assert ib_devices.require_rdma("ionic", "test container") == [
        Path("/dev/infiniband/uverbs0"),
        Path("/dev/infiniband/uverbs1"),
    ]
