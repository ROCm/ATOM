# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
from atomrl.mori_pull.session import _by_dst_rank, assign


def _field(topo, key):
    return [[r[key] for r in t["ranks"]] for t in topo]


def test_same_node_is_xgmi():
    topo = assign(["a"] * 4, [["a", "a"], ["a", "a"]], job="j")
    assert [t["transport"] for t in topo] == ["xgmi", "xgmi"]
    assert _field(topo, "node_group") == [[None, None]] * 2
    assert _field(topo, "node_key") == [[None, None]] * 2
    assert topo[0]["groups"] == []
    assert topo[0]["relay_group"] == [0, 1, 2, 3] and topo[0]["relay_key"] == "j-relay"


def test_other_node_is_rdma_grouped_by_node():
    topo = assign(["t"] * 8, [["r1"] * 4, ["r1"] * 4, ["r2"] * 4], job="j")
    assert [t["transport"] for t in topo] == ["rdma"] * 3
    assert topo[0]["groups"] == [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11]]
    assert _field(topo, "node_group")[0] == [[0, 1, 2, 3, 4, 5, 6, 7]] * 4
    assert _field(topo, "node_group")[1] == [[0, 1, 2, 3, 4, 5, 6, 7]] * 4
    assert _field(topo, "node_key")[:2] == [["j-0"] * 4] * 2
    assert _field(topo, "node_group")[2] == [[8, 9, 10, 11]] * 4
    assert _field(topo, "node_key")[2] == ["j-1"] * 4
    assert all(t["relay_group"] is None for t in topo)


def test_trainers_on_two_nodes_make_every_replica_cross_node():
    topo = assign(["a", "b"], [["a"], ["b"]], job="j")
    assert [t["transport"] for t in topo] == ["rdma", "rdma"]
    assert _field(topo, "node_group") == [[[0]], [[1]]]


def test_mixed_local_and_remote_replicas():
    topo = assign(
        ["a"] * 4,
        [["a", "a"], ["b", "b"]],
        job="j",
        replica_ips=[["1.0", "1.0"], ["2.0", "2.0"]],
    )
    assert [t["transport"] for t in topo] == ["xgmi", "rdma"]
    assert topo[1]["groups"] == [[2, 3]]
    assert _field(topo, "host") == [["1.0", "1.0"], ["2.0", "2.0"]]
    assert topo[0]["relay_group"] == [0, 1] and topo[1]["relay_group"] is None


def test_engine_spanning_machines_groups_each_rank_by_its_own_machine():
    topo = assign(
        ["t"] * 8,
        [["b"] * 4 + ["c"] * 4] * 2,
        job="j",
        replica_ips=[["B"] * 4 + ["C"] * 4] * 2,
    )
    assert [t["transport"] for t in topo] == ["rdma", "rdma"]
    b, c = [0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]
    assert topo[0]["groups"] == [b, c]
    assert _field(topo, "node_group") == [[b] * 4 + [c] * 4] * 2
    assert _field(topo, "node_key") == [["j-0"] * 4 + ["j-1"] * 4] * 2
    assert _field(topo, "host") == [["B"] * 4 + ["C"] * 4] * 2


def test_engine_spanning_the_trainer_machine_is_rdma():
    topo = assign(["a"] * 8, [["a"] * 4 + ["b"] * 4], job="j")
    assert topo[0]["transport"] == "rdma" and topo[0]["relay_group"] is None
    assert topo[0]["groups"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert topo[0]["groups_local"] == [list(range(8)), []]
    assert _field(topo, "local_trainers") == [[list(range(8))] * 4 + [[]] * 4]


def test_trainer_sharing_machines_with_rollouts_is_read_locally():
    topo = assign(
        ["a"] * 4 + ["b"] * 4, [["a"] * 2, ["a"] * 2, ["b"] * 2, ["b"] * 2], job="j"
    )
    assert [t["transport"] for t in topo] == ["rdma"] * 4
    assert topo[0]["groups"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert topo[0]["groups_local"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert (
        _field(topo, "local_trainers")
        == [[[0, 1, 2, 3]] * 2] * 2 + [[[4, 5, 6, 7]] * 2] * 2
    )


def test_unequal_replicas_are_rejected():
    with pytest.raises(ValueError):
        assign(["a"], [["a"], ["a", "a"]], job="j")


def test_by_dst_rank_flattens_and_checks():
    rows = _by_dst_rank([[{"dst_rank": 1}, {"dst_rank": 0}], {"dst_rank": 2}])
    assert [r["dst_rank"] for r in rows] == [0, 1, 2]
    with pytest.raises(RuntimeError):
        _by_dst_rank([{"dst_rank": 0}, {"dst_rank": 2}])


def test_staged_checkpoint_plan_on_the_trainer_node_is_refused_before_registering(
    tmp_path,
):
    import asyncio

    import torch
    from atomrl.mori_pull.session import Session
    from mori.pull.plan.plan import Plan

    path = str(tmp_path / "plan.pt")
    Plan(
        [], [], torch.zeros((0, 8), dtype=torch.int64), {"staged_checkpoint": {"w": {}}}
    ).save(path)
    called = []

    class Dispatcher:
        async def trainers(self, method, **kw):
            called.append(method)
            return [{"name": "a"}]

        async def rollouts(self, method, args):
            called.append(method)
            return [[{"name": "a", "ip": "10.0.0.1"}]]

    with pytest.raises(NotImplementedError, match="share a node"):
        asyncio.run(Session(Dispatcher(), 1, plan_path=path).init())
    assert called == ["node", "node"]
