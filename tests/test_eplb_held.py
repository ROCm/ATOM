# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""EPLB over expert weights a weight cache daemon holds: the placement it
starts from, what its move listener hears, and how a `load` and a `restore`
put the placement back. Also which EP layouts redundant slots start on."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

_TRIVIAL, _ELSEWHERE = [0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 3, 2]
# Each wait for the device (torch.cuda.synchronize), as the fixture counts it.
_SYNCED: list = []


@pytest.fixture
def stack():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture
def eplb(stack, monkeypatch):
    eplb = stack("atom.model_ops.eplb")
    groups = stack("aiter.dist.parallel_state")
    ep = SimpleNamespace(device_group="ep", rank_in_group=0)
    dp = SimpleNamespace(device_group="dp", rank_in_group=0, world_size=1)
    monkeypatch.setattr(groups, "get_ep_group", lambda: ep)
    monkeypatch.setattr(groups, "get_dp_group", lambda: dp)
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(dist, "new_group", lambda ranks: "migration")
    monkeypatch.setattr(dist, "barrier", lambda group=None: None)
    del _SYNCED[:]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: _SYNCED.append(1))
    return eplb


class _Held:
    """A move listener, as a weight cache daemon's side is one
    (`weight_cache.client._Experts`), with the placement that daemon kept."""

    def __init__(self, placement=None):
        self.placement, self.said, self.migrated = placement or {}, [], []

    def moving(self, layers):
        self.said.append(("moving", sorted(layers)))
        self._before = len(self.migrated)

    def moved(self, layers, rows, initial):
        # Heard before the first of them moved, and after the last.
        assert len(self.migrated) - self._before == len(layers)
        self.said.append(("moved", rows, initial))


def _manager(eplb, monkeypatch):
    """A manager and the layers it migrates: (manager, migrated)."""
    # The EPLB config the runtime reads (no draft layers placed).
    monkeypatch.setattr(
        eplb,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            eplb_config=SimpleNamespace(
                include_draft_layers=False,
                rebalance_layers_per_chunk=64,
                p2p_batch_chunk_size=32,
            )
        ),
    )
    manager = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
        rebalance_interval=8,
        rebalance_min_balancedness=0.8,
        rebalance_balancedness_agg="min",
    )
    migrated = []

    def migrate(*, layer_ids, new_meta, live_meta, **_):
        migrated.append(list(layer_ids))
        live_meta.update(new_meta, layer_ids)

    monkeypatch.setattr(eplb, "migrate_and_commit_chunk", migrate)
    monkeypatch.setattr(eplb, "_MANAGER", manager)
    return manager, migrated


def _owner():
    """A runner whose model has two EP MoE layers: 4 experts in 6 slots, 3 of
    them on this rank."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for layer_id in (0, 1):
        layer = torch.nn.Module()
        layer.layer_id, layer.use_ep = layer_id, True
        layer.global_num_experts, layer.num_redundant_experts = 6, 2
        layer.ep_size, layer.ep_rank = 2, 0
        layer.moe_parallel_config = SimpleNamespace(use_all2all_kernels=True)
        layer.w13_weight, layer.w2_weight = torch.zeros(3, 1), torch.zeros(3, 1)
        layer.quant_method = SimpleNamespace(places_experts=True)
        model.layers.append(layer)
    return SimpleNamespace(model=model)


def _started(eplb, monkeypatch, held=None):
    manager, migrated = _manager(eplb, monkeypatch)
    monkeypatch.setattr(eplb, "_get_configured_eplb_manager", lambda: manager)
    if held is not None:
        # As a load from a daemon does: before the runtime's first fill.
        held.migrated = migrated
        eplb.add_eplb_move_listener(held.moving, held.moved)
        eplb.set_eplb_start_placement(held.placement)
    assert eplb.initialize_eplb_runtime(_owner()) is manager
    return manager, migrated


def test_eplb_starts_from_where_the_launch_before_left_the_experts(eplb, monkeypatch):
    held = _Held({1: _ELSEWHERE})

    manager, migrated = _started(eplb, monkeypatch, held)

    live = manager.live_metadata
    assert live.physical_to_logical_map.tolist() == [_TRIVIAL, _ELSEWHERE]
    assert live.logical_replica_count.tolist() == [[2, 2, 1, 1], [1, 1, 2, 2]]
    assert live.logical_to_physical_map[1, 3].tolist() == [3, 4, -1]
    # Only the layer a load left gets its replicas filled, as loaded from here.
    assert migrated == [[0]]
    assert held.said == [("moving", [0]), ("moved", {0: _TRIVIAL}, True)]
    # A placement that lacks an expert is no placement of these weights.
    with pytest.raises(RuntimeError, match="an expert has no slot"):
        manager._adopt({1: [0, 1, 2, 0, 1, 2]})


def test_layers_that_all_stay_where_the_launch_before_left_them_are_not_filled(
    eplb, monkeypatch
):
    # The launch after a rebalance of every layer: none is as a load left it.
    held = _Held({0: _ELSEWHERE, 1: _ELSEWHERE})

    manager, migrated = _started(eplb, monkeypatch, held)

    assert manager.live_metadata.physical_to_logical_map.tolist() == [_ELSEWHERE] * 2
    assert not migrated and not held.said


def test_without_a_daemon_every_layer_starts_as_a_load_leaves_it(eplb, monkeypatch):
    manager, migrated = _started(eplb, monkeypatch)
    live = manager.live_metadata
    assert live.physical_to_logical_map.tolist() == [_TRIVIAL] * 2
    assert migrated == [[0], [1]]
    # Nor does a move wait for the device: that is a listener's to do.
    manager._move([1], live, live)
    assert migrated[-1] == [1] and not _SYNCED


def test_a_listener_is_added_only_where_eplb_runs(eplb, monkeypatch):
    monkeypatch.setattr(eplb, "_get_configured_eplb_manager", lambda: None)
    eplb.add_eplb_move_listener(None, None)  # EPLB off: nothing to hear
    eplb.set_eplb_start_placement({1: _ELSEWHERE})  # nor to start from
    manager, _ = _started(eplb, monkeypatch, _Held())
    assert len(manager._move_listeners) == 1


def test_a_load_from_a_daemon_tells_eplb_by_its_own_names(eplb, stack, monkeypatch):
    client = stack("atom.model_loader.weight_cache.client")
    manager, _ = _manager(eplb, monkeypatch)
    monkeypatch.setattr(eplb, "_get_configured_eplb_manager", lambda: manager)
    said = []
    monkeypatch.setattr(client, "_send", lambda sock, what: said.append(what))
    owner = _owner()
    # What `load_from_cache` does with the model it mapped, against EPLB itself.
    client._follow_experts(None, owner.model, {"1": _ELSEWHERE})
    assert eplb.initialize_eplb_runtime(owner) is manager
    live = manager.live_metadata.physical_to_logical_map.tolist()
    assert live == [_TRIVIAL, _ELSEWHERE]
    # The daemon hears of the layer a load left, by its place in the model.
    assert said == [
        {"moving": {0: "layers.0"}},
        {"moved": {0: "layers.0"}, "rows": {0: _TRIVIAL}, "initial": True},
    ]


def test_a_rebalance_tells_the_daemon_of_each_chunk_it_moves(eplb, monkeypatch):
    held = _Held()
    manager, migrated = _started(eplb, monkeypatch, held)
    del migrated[:], held.said[:]
    live = manager.live_metadata
    # A plan that puts both layers' experts elsewhere, a layer a chunk.
    p2l = torch.tensor([_ELSEWHERE] * 2, dtype=live.physical_to_logical_map.dtype)
    rows = [eplb._rebuild_placement_from_p2l(row, 4) for row in p2l]
    phyrank, logcnt = (torch.stack(x) for x in list(zip(*rows))[1:])
    l2p = eplb._build_logical_to_physical_map(p2l, phyrank, logcnt)
    plan = eplb.PlacementPlan(
        physical_to_logical=p2l,
        logical_to_physical=l2p,
        replica_count=logcnt,
        layer_ids=[0, 1],
    )
    manager._rebalance_layers_per_chunk = 1

    chunks = manager._execute_runtime_rebalance(plan)
    next(chunks)  # a forward runs before each chunk moves
    assert not migrated and not held.said
    next(chunks)
    assert migrated == [[0]]
    assert held.said == [("moving", [0]), ("moved", {0: _ELSEWHERE}, False)]
    assert next(chunks, "done") == "done"
    assert migrated == [[0], [1]]
    assert held.said[2:] == [("moving", [1]), ("moved", {1: _ELSEWHERE}, False)]


def test_a_restore_moves_the_experts_back_and_tells_the_daemon(eplb, monkeypatch):
    held = _Held()
    manager, migrated = _started(eplb, monkeypatch, held)
    del migrated[:], held.said[:]
    # A rebalance had moved layer 1's experts, with another one under way.
    assert manager._adopt({1: _ELSEWHERE}) == {1}
    gen = manager._gen
    manager.target.rebalance_count, manager._rebalancing_stopped = 2, True
    heard, p2l = [], manager.live_metadata.physical_to_logical_map
    manager.add_commit_listener(lambda i: heard.append((i, p2l[i].tolist())))

    undone = eplb.restore_eplb_placement()

    # Only the layer that moved, by the migration a rebalance uses; the
    # daemon heard before and after, with where its experts are now.
    assert migrated == [[1]] and len(undone) == 1
    assert held.said == [("moving", [1]), ("moved", {1: _TRIVIAL}, False)]
    # As after a rebalance's commit: what follows a layer's placement hears.
    assert heard == [(1, _TRIVIAL)]
    assert manager.live_metadata.physical_to_logical_map.tolist() == [_TRIVIAL] * 2
    assert manager._gen is not gen and manager.rebalance_count == 0
    assert not manager.rebalancing_stopped
    # Nothing moved since: nothing to undo.
    assert eplb.restore_eplb_placement() == [] and migrated == [[1]]


def test_a_reset_puts_the_placement_back_where_a_load_leaves_the_experts(
    eplb, monkeypatch
):
    held = _Held()
    manager, migrated = _started(eplb, monkeypatch, held)
    del migrated[:], held.said[:]
    live, monitor = manager.live_metadata, manager.monitor
    maps = (
        "physical_to_logical_map",
        "logical_to_physical_map",
        "logical_replica_count",
        "logical_to_rank_dispatch_physical_map",
    )
    at = {name: getattr(live, name).data_ptr() for name in maps}
    # A rebalance moved experts, with load seen and another migration under way.
    for name in maps:
        getattr(live, name).copy_(getattr(live, name).flip(-1))
    monitor.on_forward_start()
    monitor._cur_pass_count.fill_(3)
    monitor.on_forward_end(is_dummy_run=False)
    gen = manager._gen
    manager.target.rebalance_count, manager._rebalancing_stopped = 2, True
    heard, p2l = [], live.physical_to_logical_map
    manager.add_commit_listener(
        lambda i: heard.append((i, p2l[i].tolist(), len(migrated)))
    )

    eplb.reset_eplb_placement()

    fresh = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=2,
        num_logical_experts=4,
        num_physical_experts=6,
        ep_size=2,
        ep_rank=0,
    )
    for name in maps:
        assert torch.equal(getattr(live, name), getattr(fresh, name))
        assert getattr(live, name).data_ptr() == at[name]  # graphs hold these
    assert monitor._filled == 0 and not monitor._expert_load_window.any()
    assert manager._gen is not gen and manager.rebalance_count == 0
    assert not manager.rebalancing_stopped
    # Commit listeners hear each layer once its placement is back, before
    # anything is copied, and again as its replicas are.
    assert [(i, copied) for i, _, copied in heard] == [(0, 0), (1, 0), (0, 1), (1, 2)]
    assert all(row == _TRIVIAL for _, row, _ in heard)
    # The redundant slots are copied anew, as loaded from here for the daemon.
    assert migrated == [[0], [1]]
    assert held.said[-1] == ("moved", {0: _TRIVIAL, 1: _TRIVIAL}, True)


def test_no_manager_or_eplb_off_leaves_nothing_to_undo(eplb, monkeypatch):
    monkeypatch.setattr(eplb, "_MANAGER", None)
    eplb.reset_eplb_placement()
    assert eplb.restore_eplb_placement() == []
    manager, _ = _manager(eplb, monkeypatch)
    manager.enabled = False
    eplb.reset_eplb_placement()
    assert eplb.restore_eplb_placement() == []


@pytest.mark.parametrize(
    "backend, has_mori, ep_ranks, dp_ranks, starts",
    [
        pytest.param("rccl", False, [0, 1], [0, 1], True, id="dp-attention-rccl"),
        pytest.param("auto", True, [0, 1], [0, 1], True, id="dp-attention-mori"),
        pytest.param("auto", False, [0, 1], [0, 1], False, id="dp-attention-no-mori"),
        pytest.param("none", True, [0, 1], [0, 1], False, id="dp-attention-gather"),
        pytest.param("rccl", False, [0, 1], [0], False, id="tp-attention"),
        # -dp 2 -tp 2: all-to-all, but a DP rank's TP ranks hold the same rows.
        pytest.param(
            "rccl", False, [0, 1, 2, 3], [0, 2], False, id="tp-in-each-dp-rank"
        ),
    ],
)
def test_redundant_slots_need_every_ep_rank_to_route_its_own_rows(
    eplb, stack, monkeypatch, backend, has_mori, ep_ranks, dp_ranks, starts
):
    moe = stack("atom.model_ops.moe")
    monkeypatch.setattr(moe, "_has_module", lambda name: has_mori)
    monkeypatch.delenv("ATOM_DISABLE_MORI_EP", raising=False)
    config = moe.FusedMoEParallelConfig(
        tp_size=1,
        dp_size=len(dp_ranks),
        ep_size=2,
        tp_rank=0,
        dp_rank=0,
        ep_rank=0,
        use_ep=True,
        local_ep_size=2,
        requested_all2all_backend=backend,
    )
    ranks = {"ep": ep_ranks, "dp": dp_ranks}
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", ranks.get)

    def start(num_redundant):
        """The layers whose redundant slots a start fills."""
        manager, migrated = _manager(eplb, monkeypatch)
        owner = _owner()
        for layer in owner.model.layers:
            layer.num_redundant_experts = num_redundant
            layer.moe_parallel_config = config
        manager.bind_runtime_owner(owner)
        return migrated

    # No redundant slots, nothing to refuse.
    assert start(num_redundant=0) == []
    if starts:
        assert start(num_redundant=2) == [[0], [1]]
        return
    with pytest.raises(
        RuntimeError, match=r"redundant experts \(2 slots a layer"
    ) as err:
        start(num_redundant=2)
    group = "is" if ep_ranks == dp_ranks else "is not"
    assert f"the DP group {group} the EP group" in str(err.value)
    assert f"backend is {config.selected_all2all_backend}." in str(err.value)
    assert "with --enable-dp-attention" in str(err.value)
    # Refused before anything is placed: a second start is refused again.
    assert eplb._MANAGER.live_metadata is None
