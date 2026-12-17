# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for EPLB on a drafter's MoE layers (eplb_config.include_draft_layers,
# `DraftPlacement` in atom/model_ops/eplb.py), CPU: the config field, the
# placement plan, the logical -> physical map and load record of a draft
# layer, the forward-window hooks, and the draft MoE's output across a
# migration over a 4-rank gloo EP group.

import os
import socket
import sys
import types

import pytest
from aiter_stub import atom_without_aiter

torch = pytest.importorskip("torch")

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")
    atom_config = _load("atom.config")

NUM_EXPERTS = 16
HIDDEN = 8
DRAFT_IDS = (43, 44)


def _draft_layer(layer_id, ep_size=1, ep_rank=0, seed=0):
    """A draft MoE layer as `DraftPlacement` reads it: EP layout, no redundant
    slots, its local experts' weights (expert e's rows hold its own values)."""
    local = NUM_EXPERTS // ep_size
    g = torch.Generator().manual_seed(1000 * layer_id + seed)
    full13 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, HIDDEN, generator=g)
    full2 = torch.randn(NUM_EXPERTS, HIDDEN, HIDDEN, generator=g)
    base = ep_rank * local
    return types.SimpleNamespace(
        layer_id=layer_id,
        use_ep=True,
        global_num_experts=NUM_EXPERTS,
        num_redundant_experts=0,
        ep_size=ep_size,
        ep_rank=ep_rank,
        gathers_dp_rows=False,
        expert_layout=types.SimpleNamespace(num_logical=NUM_EXPERTS),
        w13_weight=full13[base : base + local].clone(),
        w2_weight=full2[base : base + local].clone(),
        full=(full13, full2),
    )


def _placement(layers, group=None, rank=0):
    # The load group as aiter's coordinator shows it (world_size,
    # device_group); one rank: no reduction.
    load_group = (
        types.SimpleNamespace(world_size=1)
        if group is None
        else types.SimpleNamespace(world_size=EP, device_group=group)
    )
    return eplb.DraftPlacement(
        {layer.layer_id: layer for layer in layers},
        window_size=4,
        count_all_steps=True,
        load_group=load_group,
        migration_group=group,
        ep_rank=rank,
        nnodes=1,
        p2p_batch_chunk_size=32,
    )


def _skewed_load(num_layers):
    """[layers, logical] load: a few hot experts, the same on every rank."""
    load = torch.zeros(num_layers, NUM_EXPERTS)
    for row in range(num_layers):
        g = torch.Generator().manual_seed(row)
        load[row] = torch.rand(NUM_EXPERTS, generator=g) * 10
        load[row, row % NUM_EXPERTS] += 200
        load[row, (row + 1) % NUM_EXPERTS] += 120
    return load


@pytest.fixture
def manager(monkeypatch):
    """Install a manager whose only state these paths read: the draft
    placement, the replica spread; the target placement is absent."""
    fake = types.SimpleNamespace(draft=None, replica_spread=(1, 0))
    monkeypatch.setattr(eplb, "_MANAGER", fake)
    monkeypatch.setattr(eplb, "get_live_expert_location_metadata", lambda: None)
    monkeypatch.setattr(
        eplb,
        "get_current_atom_config",
        lambda: types.SimpleNamespace(
            eplb_enable=True, eplb_config=types.SimpleNamespace(load_window_size=4)
        ),
    )
    return fake


# --- config ---------------------------------------------------------------


def test_config_default_off_and_parsed():
    assert atom_config.EPLBConfig().include_draft_layers is False
    cfg = atom_config.EPLBConfig.from_dict({"include_draft_layers": True})
    assert cfg.include_draft_layers is True


def test_config_refuses_non_bool():
    with pytest.raises(TypeError):
        atom_config.EPLBConfig.from_dict({"include_draft_layers": "yes"})


# --- construction ----------------------------------------------------------


def test_refuses_redundant_slots():
    layer = _draft_layer(DRAFT_IDS[0])
    layer.num_redundant_experts = 4
    with pytest.raises(RuntimeError, match="permutation"):
        _placement([layer])


def test_refuses_mixed_layouts():
    a, b = _draft_layer(DRAFT_IDS[0]), _draft_layer(DRAFT_IDS[1])
    b.ep_size = 2
    with pytest.raises(RuntimeError, match="one MoE layout"):
        _placement([a, b])


def test_starts_trivial_and_owns_by_identity():
    layers = [_draft_layer(i) for i in DRAFT_IDS]
    dp = _placement(layers)
    for layer_id in DRAFT_IDS:
        assert dp.meta.physical_to_logical_map[layer_id].tolist() == list(
            range(NUM_EXPERTS)
        )
    assert dp.owns(layers[0])
    # Same layer id, another module (a target layer): not the draft's.
    assert not dp.owns(types.SimpleNamespace(layer_id=DRAFT_IDS[0]))
    assert not dp.owns(types.SimpleNamespace(layer_id=None))


# --- plan ------------------------------------------------------------------


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_plan_is_a_balanced_permutation(ep_size):
    layers = [_draft_layer(i, ep_size=ep_size) for i in DRAFT_IDS]
    dp = _placement(layers)
    load = torch.zeros(dp.meta.num_layers, NUM_EXPERTS)
    load[list(DRAFT_IDS)] = _skewed_load(len(DRAFT_IDS))
    new, moved, before, after = dp.plan(load)
    local = NUM_EXPERTS // ep_size
    for layer_id in DRAFT_IDS:
        p2l = new.physical_to_logical_map[layer_id]
        # Every expert exactly once: a permutation over the loaded slots.
        assert sorted(p2l.tolist()) == list(range(NUM_EXPERTS))
        assert new.logical_replica_count[layer_id].tolist() == [1] * NUM_EXPERTS
        l2p = new.logical_to_physical_map[layer_id, :, 0]
        assert p2l[l2p.long()].tolist() == list(range(NUM_EXPERTS))
        # Rows the draft does not own stay as they were (never migrated).
        assert torch.equal(
            new.physical_to_logical_map[0], dp.meta.physical_to_logical_map[0]
        )
        # This rank's dispatch: its own slot where it holds the expert, -1 else.
        dispatch = new.logical_to_rank_dispatch_physical_map[layer_id]
        for e in range(NUM_EXPERTS):
            slot = int(l2p[e])
            assert int(dispatch[e]) == (slot if slot // local == 0 else -1)
    assert after[0] >= before[0] - 1e-6
    if ep_size > 1:
        # The skewed trivial placement is off balance; the plan fixes it.
        assert after[0] > before[0]
        assert set(moved) == set(DRAFT_IDS)


def test_plan_of_a_balanced_load_on_one_rank_keeps_balancedness_one():
    layers = [_draft_layer(DRAFT_IDS[0])]
    dp = _placement(layers)
    load = torch.ones(dp.meta.num_layers, NUM_EXPERTS)
    _, _, before, after = dp.plan(load)
    assert before == pytest.approx((1.0, 1.0))
    assert after == pytest.approx((1.0, 1.0))


# --- map + record through the routing entry points -------------------------


def _commit(dp, new):
    dp.meta.update(new, dp.layer_ids)


def test_map_and_record_route_draft_layers_by_their_placement(manager):
    layers = [_draft_layer(i, ep_size=4, ep_rank=1) for i in DRAFT_IDS]
    dp = _placement(layers, rank=1)
    manager.draft = dp
    load = torch.zeros(dp.meta.num_layers, NUM_EXPERTS)
    load[list(DRAFT_IDS)] = _skewed_load(len(DRAFT_IDS))
    new, _, _, _ = dp.plan(load)
    _commit(dp, new)

    layer = layers[0]
    topk = torch.tensor([[0, 5, 9], [15, 1, 2], [-1, -1, -1]], dtype=torch.int32)
    physical = eplb.eplb_map_logical_to_physical(layer, topk)
    l2p = new.logical_to_physical_map[layer.layer_id, :, 0]
    expected = torch.where(topk >= 0, l2p[topk.clamp(min=0).long()], topk)
    assert physical.tolist() == expected.tolist()
    # Physical ids name the logical experts the router picked.
    p2l = new.physical_to_logical_map[layer.layer_id]
    assert p2l[physical[:2].long()].tolist() == topk[:2].tolist()

    # The record lands in the draft window's row, not the target's.
    dp.monitor.on_forward_start()
    eplb.record_eplb_expert_load(layer, physical)
    row = dp.monitor._cur_pass_count[layer.layer_id]
    assert int(row.sum()) == 6
    for p in physical[:2].flatten().tolist():
        assert int(row[p]) >= 1

    # The route tables are the draft metadata's live rows (fixed addresses).
    tables = eplb.eplb_route_tables(layer, torch.device("cpu"))
    assert tables is not None
    assert (
        tables.dispatch.data_ptr()
        == dp.meta.logical_to_rank_dispatch_physical_map[layer.layer_id].data_ptr()
    )
    assert tables.load.data_ptr() == row.data_ptr()
    assert tables.num_logical == NUM_EXPERTS and tables.id_delta == 0


def test_non_draft_layer_with_a_draft_id_passes_through(manager):
    layers = [_draft_layer(DRAFT_IDS[0])]
    manager.draft = _placement(layers)
    other = types.SimpleNamespace(layer_id=DRAFT_IDS[0])
    topk = torch.tensor([[3, 4]], dtype=torch.int32)
    assert eplb.eplb_map_logical_to_physical(other, topk) is topk
    assert eplb.eplb_route_tables(other, torch.device("cpu")) is None


def test_without_draft_placement_draft_layers_pass_through(manager):
    layer = _draft_layer(DRAFT_IDS[0])
    topk = torch.tensor([[3, 4]], dtype=torch.int32)
    assert eplb.eplb_map_logical_to_physical(layer, topk) is topk
    assert eplb.eplb_route_tables(layer, torch.device("cpu")) is None


# --- schedule hooks --------------------------------------------------------


def test_draft_window_commits_on_the_target_passes(manager, monkeypatch):
    layer = _draft_layer(DRAFT_IDS[0])
    dp = _placement([layer])
    target = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    target.initialize(num_layers=1, num_physical=4, device=torch.device("cpu"))
    target.count_all_steps = True
    manager.draft = dp
    manager.monitor = target
    manager.live_metadata = object()
    manager.decode_stats = False
    manager.on_forward_pass_end = lambda *a, **k: None
    monkeypatch.setattr(eplb, "_MANAGER", manager)

    class Runner:
        step_dp_sync = types.SimpleNamespace(
            any_rank_has_prefill=False,
            scheduled_tokens_per_dp_rank=torch.tensor([3, 0]),
        )

        @eplb.with_eplb_forward_monitor
        def forward(self, batch):
            eplb.record_eplb_expert_load(
                layer, torch.tensor([[1, 2, 3]], dtype=torch.int32)
            )

    batch = types.SimpleNamespace(
        is_dummy_run=False, total_tokens_num_prefill=0, total_tokens_num_decode=3
    )
    # A real decode pass the group ran tokens in: the draft's load commits
    # beside the target's, in the draft layer's row.
    manager.decode_stats = True
    Runner().forward(batch)
    assert dp.monitor._filled == 1 and target._filled == 1
    row = dp.monitor._expert_load_window[0, layer.layer_id]
    assert row[[1, 2, 3]].tolist() == [1, 1, 1] and int(row.sum()) == 3
    # A dummy pass commits nothing, in either window.
    batch.is_dummy_run = True
    Runner().forward(batch)
    assert dp.monitor._filled == 1 and target._filled == 1


def test_rebalance_skips_an_empty_window(manager):
    dp = _placement([_draft_layer(DRAFT_IDS[0])])
    steps = list(dp.rebalance(1))
    assert steps == []
    assert dp.rebalance_count == 0


def test_rebalance_on_one_rank_moves_and_keeps_output():
    """ep_size 1: the plan still permutes the slots (packing orders them by
    load); every move is a local copy, no process group needed."""
    layer = _draft_layer(DRAFT_IDS[0])
    dp = _placement([layer])
    before13 = layer.w13_weight.clone()
    for _ in range(3):
        dp.monitor.on_forward_start()
        dp.monitor.record(
            layer_id=layer.layer_id,
            topk_physical=torch.tensor([[7, 7, 7, 3, 3, 1]], dtype=torch.int32),
            num_physical=NUM_EXPERTS,
        )
        dp.monitor.on_forward_end(False, True, 1)
    for _ in dp.rebalance(1):
        pass
    assert dp.rebalance_count == 1
    p2l = dp.meta.physical_to_logical_map[layer.layer_id]
    assert sorted(p2l.tolist()) == list(range(NUM_EXPERTS))
    # Slot s holds the weights of the expert the placement says it does.
    assert torch.equal(layer.w13_weight, before13[p2l.long()])
    # And the window restarted on the new slots.
    assert dp.monitor._filled == 0
    dp.restore()
    assert dp.meta.physical_to_logical_map[layer.layer_id].tolist() == list(
        range(NUM_EXPERTS)
    )
    assert torch.equal(layer.w13_weight, before13)


# --- output equivalence across a real migration (4 ranks, gloo) ------------

EP = 4


def _moe_out(x, ids, weights, w13_of, w2_of):
    """A toy MoE: sum_k w_k * W2[e] silu-and-mul(W13[e] x) with the experts
    read through ``*_of(id)`` (logical or physical)."""
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64)
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            h = w13_of(e).double() @ x[t].double()
            a = torch.nn.functional.silu(h[:HIDDEN]) * h[HIDDEN:]
            out[t] += weights[t, k].double() * (w2_of(e).double() @ a)
    return out


def _ep_worker(rank, port, result_dir):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group("gloo", rank=rank, world_size=EP)
    try:
        group = torch.distributed.group.WORLD
        layers = [_draft_layer(i, ep_size=EP, ep_rank=rank) for i in DRAFT_IDS]
        dp = _placement(layers, group=group, rank=rank)
        eplb._MANAGER = types.SimpleNamespace(draft=dp, replica_spread=(EP, rank))
        # Every rank routes its own tokens: rank-skewed load toward experts
        # 0..3 (all on rank 0 in the loaded placement).
        g = torch.Generator().manual_seed(rank)
        x = torch.randn(6, HIDDEN, generator=g)
        ids = torch.stack([torch.randperm(4, generator=g)[:3] for _ in range(6)]).to(
            torch.int32
        )
        ids[0] = torch.tensor([9, 13, 2], dtype=torch.int32)
        w = torch.rand(6, 3, generator=g)
        for _ in range(2):
            dp.monitor.on_forward_start()
            for layer in layers:
                dp.monitor.record(
                    layer_id=layer.layer_id,
                    topk_physical=eplb.eplb_map_logical_to_physical(layer, ids),
                    num_physical=NUM_EXPERTS,
                )
            dp.monitor.on_forward_end(False, False, 6 * EP)
        for _ in dp.rebalance(1):
            pass
        ok = dp.rebalance_count == 1
        for layer in layers:
            full13, full2 = layer.full
            ref = _moe_out(x, ids, w, full13.__getitem__, full2.__getitem__)
            # The live weights after migration, gathered over the EP group.
            parts13 = [torch.empty_like(layer.w13_weight) for _ in range(EP)]
            parts2 = [torch.empty_like(layer.w2_weight) for _ in range(EP)]
            torch.distributed.all_gather(parts13, layer.w13_weight, group=group)
            torch.distributed.all_gather(parts2, layer.w2_weight, group=group)
            live13, live2 = torch.cat(parts13), torch.cat(parts2)
            phys = eplb.eplb_map_logical_to_physical(layer, ids)
            got = _moe_out(x, phys, w, live13.__getitem__, live2.__getitem__)
            ok = ok and torch.allclose(got, ref, atol=1e-9, rtol=0)
            # The loaded placement kept experts 0..3 on rank 0: moved off.
            p2l = dp.meta.physical_to_logical_map[layer.layer_id]
            on_rank0 = set(p2l[: NUM_EXPERTS // EP].tolist())
            ok = ok and len(on_rank0 & {0, 1, 2, 3}) < 4
        lo, _ = dp.last_balancedness
        ok = ok and lo > 0.5
        with open(os.path.join(result_dir, f"r{rank}"), "w") as f:
            f.write("ok" if ok else "bad")
    finally:
        torch.distributed.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="needs torch.distributed with gloo",
)
def test_migration_over_ep4_keeps_the_draft_moe_output(tmp_path):
    torch.multiprocessing.spawn(
        _ep_worker, args=(_free_port(), str(tmp_path)), nprocs=EP, join=True
    )
    assert [(tmp_path / f"r{r}").read_text() for r in range(EP)] == ["ok"] * EP


# --- the runtime wiring: bind_runtime_owner / initialize_eplb_runtime ------

TARGET_IDS = (0, 1)


def _target_layer(layer_id):
    return types.SimpleNamespace(
        layer_id=layer_id,
        use_ep=True,
        w13_weight=torch.zeros(4, 4),
        w2_weight=torch.zeros(4, 4),
        global_num_experts=4,
        num_redundant_experts=0,
        num_expert_group=1,
        ep_size=1,
        ep_rank=0,
        gathers_dp_rows=False,
    )


def _modules(layers):
    return types.SimpleNamespace(modules=lambda: list(layers))


def _owner(drafter_layers=None, target=None):
    owner = types.SimpleNamespace(
        model=_modules(target or [_target_layer(i) for i in TARGET_IDS])
    )
    if drafter_layers is not None:
        owner.drafter = types.SimpleNamespace(model=_modules(drafter_layers))
    return owner


@pytest.fixture
def runtime(monkeypatch):
    """One-rank EP group and DP group (the same ranks), the collectives
    faked, and the ATOM config EPLB reads; ``runtime(flag)`` sets
    include_draft_layers and returns the config. The manager singleton is
    fresh per test."""
    group = types.SimpleNamespace(device_group=[0], world_size=1, rank_in_group=0)
    groups = types.ModuleType("aiter.dist.parallel_state")
    groups.get_ep_group = lambda: group
    groups.get_dp_group = lambda: group
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", groups)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", list)
    monkeypatch.setattr(torch.distributed, "new_group", lambda ranks: object())
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    cfg = types.SimpleNamespace(
        eplb_enable=True,
        enable_dp_attention=True,
        eplb_config=types.SimpleNamespace(
            load_window_size=2,
            rebalance_interval=4,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="naive",
            rebalance_layers_per_chunk=64,
            p2p_batch_chunk_size=32,
            include_draft_layers=False,
        ),
    )
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)

    def configure(flag):
        cfg.eplb_config.include_draft_layers = flag
        return cfg

    return configure


@pytest.mark.parametrize("flag", [False, True])
def test_initialize_places_the_draft_layers_only_when_asked(runtime, flag):
    runtime(flag)
    draft = [_draft_layer(i) for i in DRAFT_IDS]
    manager = eplb.initialize_eplb_runtime(_owner(draft))
    assert manager is not None and manager.live_metadata is not None
    tables = eplb.eplb_route_tables(draft[0], torch.device("cpu"))
    topk = torch.tensor([[3, 7]], dtype=torch.int32)
    if not flag:
        assert manager.draft is None
        assert tables is None
        assert eplb.eplb_map_logical_to_physical(draft[0], topk) is topk
        return
    assert isinstance(manager.draft, eplb.DraftPlacement)
    assert manager.draft.layer_ids == list(DRAFT_IDS)
    assert manager.draft.owns(draft[0]) and manager.draft.owns(draft[1])
    # The draft layer routes and records by the draft placement, a target
    # layer by the target's.
    assert tables is not None and tables.num_logical == NUM_EXPERTS
    assert tables.load.data_ptr() == (
        manager.draft.monitor._cur_pass_count[DRAFT_IDS[0]].data_ptr()
    )
    target = manager._moe_layers[TARGET_IDS[0]]
    assert eplb.eplb_route_tables(target, torch.device("cpu")).num_logical == 4


def test_initialize_refuses_a_runner_without_a_drafter(runtime):
    runtime(True)
    with pytest.raises(RuntimeError, match="no drafter model"):
        eplb.initialize_eplb_runtime(_owner(None))


def test_initialize_refuses_a_drafter_without_ep_moe_layers(runtime):
    runtime(True)
    dense = types.SimpleNamespace(layer_id=DRAFT_IDS[0], use_ep=False)
    with pytest.raises(RuntimeError, match="no EP MoE layers"):
        eplb.initialize_eplb_runtime(_owner([dense]))


def test_initialize_refuses_draft_layers_with_redundant_slots(runtime):
    runtime(True)
    layer = _draft_layer(DRAFT_IDS[0])
    layer.num_redundant_experts = 4
    with pytest.raises(RuntimeError, match="permutation"):
        eplb.initialize_eplb_runtime(_owner([layer]))


def test_initialize_refuses_draft_ids_of_target_layers(runtime):
    runtime(True)
    clash = _draft_layer(TARGET_IDS[1])
    with pytest.raises(RuntimeError, match="apart from the target's EPLB layers"):
        eplb.initialize_eplb_runtime(_owner([clash]))


def _load_draft_window(manager, steps=3):
    """Hot experts 7 and 3 on every draft layer, committed as real passes."""
    mon = manager.draft.monitor
    for _ in range(steps):
        mon.on_forward_start()
        for layer_id in manager.draft.layer_ids:
            mon.record(
                layer_id=layer_id,
                topk_physical=torch.tensor([[7, 7, 7, 3, 3, 1]], dtype=torch.int32),
                num_physical=NUM_EXPERTS,
            )
        mon.on_forward_end(False, True, 6)


def test_draft_moves_are_told_to_the_move_listeners(runtime):
    runtime(True)
    heard = []
    eplb.add_eplb_move_listener(
        lambda layers: heard.append(("before", sorted(layers))),
        lambda layers, rows, initial: heard.append(
            ("after", sorted(layers), sorted(rows), initial)
        ),
    )
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    _load_draft_window(manager)
    for _ in manager.draft.rebalance(1):
        pass
    ids = list(DRAFT_IDS)
    assert ("before", ids) in heard and ("after", ids, ids, False) in heard
    heard.clear()
    manager.restore_placement()
    assert heard == [("before", ids), ("after", ids, ids, True)]


def test_the_draft_starts_from_the_placement_given(runtime):
    runtime(True)
    row = list(reversed(range(NUM_EXPERTS)))
    # A target layer's row in the same placement is the target's business.
    eplb.set_eplb_draft_start_placement(
        {DRAFT_IDS[0]: row, TARGET_IDS[0]: [0, 1, 2, 3]}
    )
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    meta = manager.draft.meta
    assert meta.physical_to_logical_map[DRAFT_IDS[0]].tolist() == row
    assert meta.logical_to_physical_map[DRAFT_IDS[0], :, 0].tolist() == row
    assert meta.physical_to_logical_map[DRAFT_IDS[1]].tolist() == list(
        range(NUM_EXPERTS)
    )
    with pytest.raises(RuntimeError, match="not a permutation"):
        manager.draft._placed({DRAFT_IDS[0]: [0] * NUM_EXPERTS})


def test_max_rebalances_counts_the_draft_placements(runtime, monkeypatch):
    cfg = runtime(True)
    # The target's gate always skips: its own count never moves.
    cfg.eplb_config.rebalance_min_balancedness = 0.0
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    for _ in range(3):
        _load_draft_window(manager)
        for _ in manager._rebalance():
            pass
    assert manager.draft.rebalance_count == 1
    assert manager.rebalance_count == 0
    # Starting again (a load wrote the weights) counts from zero.
    manager.reset_placement()
    assert manager.draft.rebalance_count == 0


def _load_target_window(manager, steps=3):
    """Real passes on the target layers' window (a hot expert 1)."""
    mon = manager.monitor
    for _ in range(steps):
        mon.on_forward_start()
        for layer_id in TARGET_IDS:
            mon.record(
                layer_id=layer_id,
                topk_physical=torch.tensor([[1, 1, 1, 0, 2, 3]], dtype=torch.int32),
                num_physical=4,
            )
        mon.on_forward_end(False, True, 6)


def test_schedule_waits_for_a_draft_skipped_on_an_empty_window(runtime, monkeypatch):
    """MAX_REBALANCES=1 through the forward scheduler: the target's one
    rebalance point finds the draft window empty (a draft point skipped is
    not counted), so the schedule goes on to the next point, which places
    the draft only, and then stops."""
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    assert manager.armed and manager.rebalance_interval == 4

    def step():
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)

    def run_until(cond, limit=4 * manager.rebalance_interval):
        for _ in range(limit):
            if cond():
                return
            step()
        raise AssertionError("the schedule never got there")

    _load_target_window(manager)
    assert manager.draft.monitor._filled == 0
    run_until(lambda: manager.rebalance_count == 1)
    # The target is done, the draft was skipped: the schedule must not end.
    assert manager.draft.rebalance_count == 0
    assert not manager.rebalancing_stopped
    _load_draft_window(manager)
    _load_target_window(manager)
    run_until(lambda: manager.rebalancing_stopped)
    assert manager.draft.rebalance_count == 1
    # The target, at its own limit, did not rebalance again.
    assert manager.rebalance_count == 1
    # Stopped: further passes neither place nor count anything.
    for _ in range(3 * manager.rebalance_interval):
        step()
    assert (manager.rebalance_count, manager.draft.rebalance_count) == (1, 1)


def test_a_stopped_target_policy_leaves_the_draft_its_points(runtime, monkeypatch):
    """The target's policy stops (nothing more to place) at a point whose
    draft window is empty: the draft still gets its placement, then the
    schedule ends with the policy's reason."""
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    plans = []

    def converged():
        plans.append(1)
        return types.SimpleNamespace(layer_ids=[], stop_reason="converged")

    monkeypatch.setattr(manager, "_plan", converged)
    stops = []
    monkeypatch.setattr(manager.policy, "stop", lambda monitor: stops.append(1))
    _load_target_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert plans == [1] and stops == [1]
    assert manager.draft.rebalance_count == 0 and not manager.rebalancing_stopped
    _load_draft_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    # The target's policy was not asked again; the draft was placed once.
    assert plans == [1]
    assert manager.draft.rebalance_count == 1 and manager.rebalancing_stopped
    assert manager.rebalance_count == 0


def test_schedule_without_draft_still_stops_at_the_target_limit(runtime, monkeypatch):
    runtime(False)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    assert manager.draft is None
    _load_target_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert manager.rebalance_count == 1 and manager.rebalancing_stopped


def test_arming_drops_the_draft_window_too(runtime, monkeypatch):
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_FORWARDS", "2")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    _load_draft_window(manager)
    assert manager.draft.monitor._filled > 0 and not manager.armed
    for _ in range(2):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert manager.armed
    assert manager.draft.monitor._filled == 0
    assert int(manager.draft.monitor._expert_load_window.sum()) == 0
