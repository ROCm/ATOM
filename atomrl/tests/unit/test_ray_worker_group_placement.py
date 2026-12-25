# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib

import pytest
from atomrl.controller import ray_worker_group
from atomrl.controller.ray_cluster import ResourcePool
from atomrl.controller.ray_worker_group import RayWorkerGroup, _placement_node_ips


def test_placement_node_ips_assigns_one_ip_per_process_group() -> None:
    tags = {"node_ips": "10.0.0.1, 10.0.0.2"}

    assert _placement_node_ips(tags, 2) == ["10.0.0.1", "10.0.0.2"]


def test_placement_node_ips_preserves_single_node_compatibility() -> None:
    assert _placement_node_ips({"node_ip": "10.0.0.1"}, 1) == ["10.0.0.1"]
    assert _placement_node_ips({}, 2) == ["", ""]


def test_placement_node_ips_rejects_count_mismatch() -> None:
    with pytest.raises(
        ValueError, match="one entry per positive process_on_nodes group"
    ):
        _placement_node_ips({"node_ips": "10.0.0.1"}, 2)


def test_placement_node_ips_rejects_ambiguous_tags() -> None:
    with pytest.raises(ValueError, match="cannot define both"):
        _placement_node_ips(
            {"node_ip": "10.0.0.1", "node_ips": "10.0.0.1,10.0.0.2"},
            2,
        )


class _Worker:
    pass


@pytest.fixture
def launched(monkeypatch):
    """What RayWorkerGroup asks Ray for."""
    seen: dict = {"bundles": []}

    class _Remote:
        def options(self, **options):
            seen["options"] = options
            return self

        def remote(self, **kwargs):
            seen["kwargs"] = kwargs
            return object()

    def remote(*args, **kwargs):
        if args:
            return _Remote()
        seen["remote"] = kwargs
        return lambda cls: _Remote()

    class _Group:
        bundle_count = 1

        def ready(self):
            return None

    def placement_group(bundles, strategy, name):
        seen["bundles"].append(bundles)
        return _Group()

    monkeypatch.setattr(ray_worker_group.ray, "remote", remote)
    monkeypatch.setattr(ray_worker_group.ray, "get", lambda refs: refs)
    module = importlib.import_module("ray.util.placement_group")
    monkeypatch.setattr(module, "placement_group", placement_group)
    return seen


def _group(pool: ResourcePool) -> RayWorkerGroup:
    return RayWorkerGroup(
        worker_cls=_Worker,
        pool=pool,
        num_workers=1,
        worker_kwargs={"config": {}},
        gpus_per_worker=4,
        resources={"jax_trainer": 4},
        runtime_env={"env_vars": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}},
    )


def test_one_worker_can_hold_a_nodes_gpus_on_its_own_image(launched) -> None:
    _group(ResourcePool(name="actor", num_gpus=1)).start()
    assert launched["remote"] == {"num_gpus": 4.0, "num_cpus": 1}
    assert launched["options"] == {
        "resources": {"jax_trainer": 4},
        "runtime_env": {"env_vars": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}},
    }


def test_a_placement_group_bundle_holds_the_workers_gpus_and_resources(
    launched,
) -> None:
    pool = ResourcePool(
        name="actor", num_gpus=1, process_on_nodes=[1], use_placement_groups=True
    )
    _group(pool).start()
    assert launched["bundles"] == [[{"GPU": 4.0, "CPU": 1, "jax_trainer": 4}]]
    assert launched["options"]["num_gpus"] == 4.0
    assert launched["options"]["resources"] == {"jax_trainer": 4}
    assert launched["options"]["runtime_env"]["env_vars"] == {
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"
    }


def test_without_placement_fields_a_worker_keeps_its_share_of_one_gpu(launched) -> None:
    RayWorkerGroup(
        worker_cls=_Worker, pool=ResourcePool(name="actor", num_gpus=2), num_workers=2
    ).start()
    assert launched["remote"] == {"num_gpus": 1.0, "num_cpus": 1}
    assert "options" not in launched


def test_more_than_one_gpu_is_a_whole_number() -> None:
    with pytest.raises(ValueError, match="whole number"):
        RayWorkerGroup(
            worker_cls=_Worker,
            pool=ResourcePool(name="actor", num_gpus=1),
            num_workers=1,
            gpus_per_worker=1.5,
        )
