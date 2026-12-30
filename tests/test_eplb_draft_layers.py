# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for EPLB on a drafter's MoE layers (eplb_config.include_draft_layers:
# a second `ExpertPlacement` in atom/model_ops/eplb.py), CPU, through
# `initialize_eplb_runtime`: the config field, the startup refusals, the
# layer -> placement map routes resolve by, the placement plan, the forward
# window hooks and the schedule, and the draft MoE's output across a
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
TARGET_IDS = (0, 1)
PLACES = types.SimpleNamespace(places_experts=True)


class _Layer(types.SimpleNamespace):
    """A MoE layer stand-in hashing by identity, as an nn.Module does (EPLB
    keys its placements by the module)."""

    __hash__ = object.__hash__


def _draft_layer(layer_id, ep_size=1, ep_rank=0, seed=0):
    """A draft MoE layer as EPLB reads it: EP layout, no redundant slots, a
    method that places experts, its local experts' weights (expert e's rows
    hold its own values)."""
    local = NUM_EXPERTS // ep_size
    g = torch.Generator().manual_seed(1000 * layer_id + seed)
    full13 = torch.randn(NUM_EXPERTS, 2 * HIDDEN, HIDDEN, generator=g)
    full2 = torch.randn(NUM_EXPERTS, HIDDEN, HIDDEN, generator=g)
    base = ep_rank * local
    return _Layer(
        layer_id=layer_id,
        use_ep=True,
        global_num_experts=NUM_EXPERTS,
        num_redundant_experts=0,
        num_expert_group=1,
        ep_size=ep_size,
        ep_rank=ep_rank,
        gathers_dp_rows=False,
        quant_method=PLACES,
        expert_layout=types.SimpleNamespace(
            num_logical=NUM_EXPERTS, shared_is_routed=False
        ),
        w13_weight=full13[base : base + local].clone(),
        w2_weight=full2[base : base + local].clone(),
        full=(full13, full2),
    )


def _target_layer(layer_id, ep_size=1, ep_rank=0):
    return _Layer(
        layer_id=layer_id,
        use_ep=True,
        w13_weight=torch.zeros(4 // ep_size, 4),
        w2_weight=torch.zeros(4 // ep_size, 4),
        global_num_experts=4,
        num_redundant_experts=0,
        num_expert_group=1,
        ep_size=ep_size,
        ep_rank=ep_rank,
        gathers_dp_rows=False,
        quant_method=PLACES,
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


def _config(include_draft_layers):
    return types.SimpleNamespace(
        eplb_enable=True,
        enable_dp_attention=True,
        eplb_config=types.SimpleNamespace(
            load_window_size=2,
            rebalance_interval=4,
            rebalance_min_balancedness=2.0,
            rebalance_balancedness_agg="min",
            placement_policy="naive",
            slot_order="none",
            rebalance_layers_per_chunk=64,
            p2p_batch_chunk_size=32,
            include_draft_layers=include_draft_layers,
            communicator="rccl",
            use_async=False,
        ),
    )


@pytest.fixture
def runtime(monkeypatch):
    """One-rank EP group and DP group (the same ranks), the collectives
    faked, and the ATOM config EPLB reads; ``runtime(flag)`` sets
    include_draft_layers and returns the config. The manager singleton and
    the layer -> placement map are fresh per test."""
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
    monkeypatch.setattr(eplb, "_PLACED_LAYERS", {})
    cfg = _config(False)
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)

    def configure(flag):
        cfg.eplb_config.include_draft_layers = flag
        return cfg

    return configure


def _draft(manager):
    """The manager's draft placement (the second one)."""
    target, draft = manager.placements
    assert target is manager.target and draft.label == "draft "
    return draft


def _record(placement, topk_physical, steps=3, tokens=6):
    """``steps`` real passes of these routes on every layer of ``placement``."""
    mon = placement.monitor
    for _ in range(steps):
        mon.on_forward_start()
        for layer_id in sorted(placement.layers):
            mon.record(
                layer_id=layer_id,
                topk_physical=topk_physical,
                num_physical=placement.meta.num_physical_experts,
            )
        mon.on_forward_end(False, True, tokens)


def _load_draft_window(manager, steps=3):
    """Hot experts 7 and 3 on every draft layer, committed as real passes."""
    hot = torch.tensor([[7, 7, 7, 3, 3, 1]], dtype=torch.int32)
    _record(_draft(manager), hot, steps)


def _load_target_window(manager, steps=3):
    """Real passes on the target layers' window (a hot expert 1)."""
    hot = torch.tensor([[1, 1, 1, 0, 2, 3]], dtype=torch.int32)
    _record(manager.target, hot, steps)


def _drain(gen):
    for _ in gen:
        pass


def _skewed(num_layers):
    """[layers, experts] routes: a few hot experts per layer."""
    rows = []
    for row in range(num_layers):
        g = torch.Generator().manual_seed(row)
        ids = torch.randint(0, NUM_EXPERTS, (64,), generator=g).tolist()
        ids += [row % NUM_EXPERTS] * 200 + [(row + 1) % NUM_EXPERTS] * 120
        rows.append(torch.tensor(ids, dtype=torch.int32).view(-1, 1))
    return rows


def _rank_balancedness(load, p2l, ep_size):
    """Worst layer's mean / max rank load of ``load`` [logical] per layer
    placed by ``p2l`` [physical] (one slot an expert)."""
    worst = 1.0
    for layer_load, row in zip(load, p2l):
        per_rank = layer_load[row.long()].view(ep_size, -1).sum(dim=1).float()
        worst = min(worst, float(per_rank.mean() / per_rank.max()))
    return worst


# --- config ---------------------------------------------------------------


def test_config_default_off_and_parsed():
    assert atom_config.EPLBConfig().include_draft_layers is False
    cfg = atom_config.EPLBConfig.from_dict({"include_draft_layers": True})
    assert cfg.include_draft_layers is True


def test_config_refuses_non_bool():
    with pytest.raises(TypeError):
        atom_config.EPLBConfig.from_dict({"include_draft_layers": "yes"})


# --- the runtime: what it places, and how a route finds it -----------------


@pytest.mark.parametrize("flag", [False, True])
def test_initialize_places_the_draft_layers_only_when_asked(runtime, flag):
    runtime(flag)
    draft_layers = [_draft_layer(i) for i in DRAFT_IDS]
    manager = eplb.initialize_eplb_runtime(_owner(draft_layers))
    assert manager is not None and manager.live_metadata is not None
    target_layers = manager.target.layers
    # Every placed layer resolves to its placement in one lookup, by identity.
    for layer in target_layers.values():
        assert eplb._PLACED_LAYERS[layer] is manager.target
        assert eplb.eplb_places(layer)
    # A draft layer is placed only with include_draft_layers.
    assert eplb.eplb_places(draft_layers[0]) is flag
    tables = eplb.eplb_route_tables(draft_layers[0], torch.device("cpu"))
    topk = torch.tensor([[3, 7]], dtype=torch.int32)
    if not flag:
        assert manager.placements == [manager.target]
        assert len(eplb._PLACED_LAYERS) == len(TARGET_IDS)
        assert tables is None
        assert eplb.eplb_map_logical_to_physical(draft_layers[0], topk) is topk
        return
    draft = _draft(manager)
    assert sorted(draft.layers) == list(DRAFT_IDS)
    assert len(eplb._PLACED_LAYERS) == len(TARGET_IDS) + len(DRAFT_IDS)
    for layer in draft_layers:
        assert eplb._PLACED_LAYERS[layer] is draft
    # The draft layer routes and records by the draft placement, a target
    # layer by the target's.
    assert tables is not None and tables.num_logical == NUM_EXPERTS
    assert tables.load.data_ptr() == (
        draft.monitor._cur_pass_count[DRAFT_IDS[0]].data_ptr()
    )
    target = target_layers[TARGET_IDS[0]]
    assert eplb.eplb_route_tables(target, torch.device("cpu")).num_logical == 4


def test_eplb_off_places_nothing_and_routes_return_at_once(runtime):
    cfg = runtime(True)
    cfg.eplb_enable = False
    layer = _draft_layer(DRAFT_IDS[0])
    assert eplb.initialize_eplb_runtime(_owner([layer])) is None
    assert eplb._PLACED_LAYERS == {}
    weights, topk = torch.ones(1, 2), torch.tensor([[3, 4]], dtype=torch.int32)
    out_w, out_ids = eplb._eplb_route(layer, weights, topk)
    assert out_w is weights and out_ids is topk
    assert eplb.eplb_map_and_record_fused(layer, topk) is topk
    assert eplb.eplb_route_tables(layer, torch.device("cpu")) is None


def test_a_module_with_a_placed_layer_id_but_not_placed_passes_through(runtime):
    runtime(True)
    eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    topk = torch.tensor([[3, 4]], dtype=torch.int32)
    for layer_id in (DRAFT_IDS[0], TARGET_IDS[0]):
        other = _Layer(layer_id=layer_id)
        assert eplb.eplb_map_logical_to_physical(other, topk) is topk
        assert eplb.eplb_route_tables(other, torch.device("cpu")) is None
        assert not eplb.eplb_places(other) and not eplb.eplb_records(other)
        eplb.record_eplb_expert_load(other, topk)  # nothing to record into


def test_a_new_manager_drops_the_layers_the_one_before_placed(runtime):
    cfg = runtime(True)
    eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    assert eplb._PLACED_LAYERS
    cfg.eplb_config.rebalance_interval = 8
    eplb._get_configured_eplb_manager()
    assert eplb._PLACED_LAYERS == {}


# --- startup refusals --------------------------------------------------------


def test_initialize_refuses_a_runner_without_a_drafter(runtime):
    runtime(True)
    with pytest.raises(RuntimeError, match="no drafter model"):
        eplb.initialize_eplb_runtime(_owner(None))


def test_initialize_refuses_a_drafter_without_ep_moe_layers(runtime):
    runtime(True)
    dense = _Layer(layer_id=DRAFT_IDS[0], use_ep=False)
    with pytest.raises(RuntimeError, match="no EP MoE layers"):
        eplb.initialize_eplb_runtime(_owner([dense]))


def test_initialize_refuses_draft_layers_with_redundant_slots(runtime):
    runtime(True)
    layer = _draft_layer(DRAFT_IDS[0])
    layer.num_redundant_experts = 4
    with pytest.raises(RuntimeError, match="permutation"):
        eplb.initialize_eplb_runtime(_owner([layer]))


def test_initialize_refuses_routed_shared_experts_without_redundant_slots(runtime):
    """A fused shared expert EPLB routes among the experts, where the
    experts already divide by ep_size: no slot is padded, so num_logical ==
    global_num_experts; still refused by the layout's own flag."""
    runtime(True)
    layer = _draft_layer(DRAFT_IDS[0])
    layer.expert_layout.shared_is_routed = True
    assert layer.num_redundant_experts == 0
    assert layer.expert_layout.num_logical == layer.global_num_experts
    with pytest.raises(RuntimeError, match="shared expert routed"):
        eplb.initialize_eplb_runtime(_owner([layer]))
    assert eplb._PLACED_LAYERS == {}


def test_initialize_refuses_draft_ids_of_target_layers(runtime):
    runtime(True)
    clash = _draft_layer(TARGET_IDS[1])
    with pytest.raises(RuntimeError, match="apart from the target's EPLB layers"):
        eplb.initialize_eplb_runtime(_owner([clash]))


def test_initialize_refuses_mixed_draft_layouts(runtime):
    runtime(True)
    a, b = _draft_layer(DRAFT_IDS[0]), _draft_layer(DRAFT_IDS[1], ep_size=2)
    with pytest.raises(RuntimeError, match="uniform MoE layout"):
        eplb.initialize_eplb_runtime(_owner([a, b]))


def test_initialize_refuses_a_drafter_whose_moe_method_does_not_place_experts(
    runtime,
):
    """An FP8 / BF16 drafter: its method's `place_experts` neither maps the
    routes nor records their load, so its window would stay empty and its
    points never count. Refused at startup, with nothing routed by EPLB."""
    runtime(True)
    fp8 = types.SimpleNamespace(places_experts=False)
    draft = [_draft_layer(i) for i in DRAFT_IDS]
    draft[1].quant_method = fp8
    with pytest.raises(RuntimeError, match="does not place experts") as refused:
        eplb.initialize_eplb_runtime(_owner(draft))
    assert f"[{DRAFT_IDS[1]}]" in str(refused.value)
    assert "include_draft_layers" in str(refused.value)
    assert eplb._PLACED_LAYERS == {}


def test_initialize_refuses_target_layers_whose_moe_method_does_not_place_experts(
    runtime,
):
    runtime(False)
    target = [_target_layer(i) for i in TARGET_IDS]
    target[0].quant_method = types.SimpleNamespace(places_experts=False)
    with pytest.raises(RuntimeError, match="does not place experts"):
        eplb.initialize_eplb_runtime(_owner(None, target))


def test_initialize_refuses_slot_order_on_a_moe_method_that_does_not_read_it(
    runtime,
):
    """`slot_order` serves a kernel that reads a GPU's slot order (MegaMoE,
    `reads_slot_order`); on any other method's layers it is refused at
    startup, and taken where every placed layer's method reads it."""
    cfg = runtime(False)
    cfg.eplb_config.slot_order = "remote_first"
    reads = types.SimpleNamespace(places_experts=True, reads_slot_order=True)
    target = [_target_layer(i) for i in TARGET_IDS]
    for layer in target:
        layer.quant_method = reads
    target[-1].quant_method = types.SimpleNamespace(
        places_experts=True, reads_slot_order=False
    )
    with pytest.raises(RuntimeError, match="slot_order") as refused:
        eplb.initialize_eplb_runtime(_owner(None, target))
    assert f"[{TARGET_IDS[-1]}]" in str(refused.value)
    # Refused before anything is placed: a second start is refused again.
    assert eplb._MANAGER.live_metadata is None
    with pytest.raises(RuntimeError, match="slot_order"):
        eplb.initialize_eplb_runtime(_owner(None, target))
    assert eplb._MANAGER.live_metadata is None
    target[-1].quant_method = reads
    assert eplb.initialize_eplb_runtime(_owner(None, target)) is not None
    assert eplb._MANAGER.live_metadata is not None


# --- the draft placement's plan, map and record ----------------------------


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_plan_is_a_balanced_permutation(runtime, ep_size):
    runtime(True)
    manager = eplb.initialize_eplb_runtime(
        _owner([_draft_layer(i, ep_size=ep_size) for i in DRAFT_IDS])
    )
    draft = _draft(manager)
    for layer_id, ids in zip(DRAFT_IDS, _skewed(len(DRAFT_IDS))):
        draft.monitor.on_forward_start()
        draft.monitor.record(
            layer_id=layer_id, topk_physical=ids, num_physical=NUM_EXPERTS
        )
        draft.monitor.on_forward_end(False, True, 1)
    before = draft.meta.physical_to_logical_map.clone()
    plan = manager._plan(placement=draft)
    assert plan.layer_ids == list(DRAFT_IDS)
    new = manager._new_metadata(
        plan.physical_to_logical,
        plan.logical_to_physical,
        plan.replica_count,
        placement=draft,
    )
    local = NUM_EXPERTS // ep_size
    load = draft.monitor.dump_global_logical_load()
    for layer_id in DRAFT_IDS:
        p2l = new.physical_to_logical_map[layer_id]
        # Every expert exactly once: a permutation over the loaded slots.
        assert sorted(p2l.tolist()) == list(range(NUM_EXPERTS))
        assert new.logical_replica_count[layer_id].tolist() == [1] * NUM_EXPERTS
        l2p = new.logical_to_physical_map[layer_id, :, 0]
        assert p2l[l2p.long()].tolist() == list(range(NUM_EXPERTS))
        # This rank's dispatch: its own slot where it holds the expert, -1 else.
        dispatch = new.logical_to_rank_dispatch_physical_map[layer_id]
        for e in range(NUM_EXPERTS):
            slot = int(l2p[e])
            assert int(dispatch[e]) == (slot if slot // local == 0 else -1)
    rows = list(DRAFT_IDS)
    was = _rank_balancedness(load[rows], before[rows], ep_size)
    now = _rank_balancedness(load[rows], new.physical_to_logical_map[rows], ep_size)
    assert now >= was - 1e-6
    if ep_size > 1:
        # The skewed trivial placement is off balance; the plan fixes it.
        assert now > was


def test_map_and_record_route_draft_layers_by_their_placement(runtime):
    runtime(True)
    layers = [_draft_layer(i, ep_size=4, ep_rank=1) for i in DRAFT_IDS]
    manager = eplb.initialize_eplb_runtime(_owner(layers))
    draft = _draft(manager)
    for layer_id, ids in zip(DRAFT_IDS, _skewed(len(DRAFT_IDS))):
        draft.monitor.record(
            layer_id=layer_id, topk_physical=ids, num_physical=NUM_EXPERTS
        )
    draft.monitor.on_forward_end(False, True, 1)
    plan = manager._plan(placement=draft)
    new = manager._new_metadata(
        plan.physical_to_logical,
        plan.logical_to_physical,
        plan.replica_count,
        placement=draft,
    )
    draft.meta.update(new, list(DRAFT_IDS))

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
    draft.monitor.on_forward_start()
    manager.monitor.on_forward_start()
    eplb.record_eplb_expert_load(layer, physical)
    row = draft.monitor._cur_pass_count[layer.layer_id]
    assert int(row.sum()) == 6
    for p in physical[:2].flatten().tolist():
        assert int(row[p]) >= 1
    assert not manager.monitor._cur_pass_count.any()

    # The route tables are the draft metadata's live rows (fixed addresses).
    tables = eplb.eplb_route_tables(layer, torch.device("cpu"))
    assert tables is not None
    assert (
        tables.dispatch.data_ptr()
        == draft.meta.logical_to_rank_dispatch_physical_map[layer.layer_id].data_ptr()
    )
    assert tables.load.data_ptr() == row.data_ptr()
    assert tables.num_logical == NUM_EXPERTS and tables.id_delta == 0


# --- schedule hooks --------------------------------------------------------


def test_draft_window_commits_on_the_target_passes(runtime, monkeypatch):
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    layer = _draft_layer(DRAFT_IDS[0])
    manager = eplb.initialize_eplb_runtime(_owner([layer]))
    draft = _draft(manager)

    class Runner:
        step_dp_sync = types.SimpleNamespace(
            any_rank_has_prefill=False,
            scheduled_tokens_per_dp_rank=torch.tensor([3]),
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
    Runner().forward(batch)
    assert draft.monitor._filled == 1 and manager.monitor._filled == 1
    row = draft.monitor._expert_load_window[0, layer.layer_id]
    assert row[[1, 2, 3]].tolist() == [1, 1, 1] and int(row.sum()) == 3
    # A dummy pass commits nothing, in either window.
    batch.is_dummy_run = True
    Runner().forward(batch)
    assert draft.monitor._filled == 1 and manager.monitor._filled == 1


@pytest.mark.parametrize("agg", ["mean", "min"])
def test_balancedness_counts_only_the_placements_rows(agg):
    """Draft ids 40-42 on EP4: the window has rows 0..42, of which 0..39
    hold no load. All draft load on one rank is balancedness 0.25 for
    'mean' as for 'min' (not 40 rows of 1.0 averaged in: ~0.948)."""
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=True, window_size=2),
        rebalance_interval=4,
        rebalance_min_balancedness=0.9,
        rebalance_balancedness_agg=agg,
    )
    draft = eplb.ExpertPlacement(mgr.monitor, None, "draft ")
    draft.meta = types.SimpleNamespace(ep_size=4)
    draft.layers = {i: None for i in (40, 41, 42)}
    load = torch.zeros(43, NUM_EXPERTS, dtype=torch.int32)
    load[40:, 0] = 100  # every draft row: all load on rank 0's slots
    bal, has_load = mgr._compute_balancedness_stats(load, placement=draft)
    assert (bal, has_load) == (0.25, True)
    assert mgr._balancedness_needs_rebalance(bal, placement=draft)
    # Row 41 loads rank 1 too (0.5): 'mean' averages rows 40..42 only.
    load[41, 4] = 100
    bal, _ = mgr._compute_balancedness_stats(load, placement=draft)
    assert bal == pytest.approx(0.25 if agg == "min" else (0.25 + 0.5 + 0.25) / 3)


def test_rebalance_skips_an_empty_window(runtime):
    runtime(True)
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(DRAFT_IDS[0])]))
    draft = _draft(manager)
    assert list(manager._rebalance(placement=draft)) == []
    assert draft.rebalance_count == 0 and draft.last_balancedness is None


def test_rebalance_on_one_rank_moves_and_restores(runtime):
    """ep_size 1: the plan still permutes the slots (packing orders them by
    load); every move is a local copy. The move listeners hear the draft's
    moves as the target's, and a restore puts the weights back."""
    runtime(True)
    heard = []
    eplb.add_eplb_move_listener(
        lambda layers: heard.append(("before", sorted(layers))),
        lambda layers, rows, initial: heard.append(
            ("after", sorted(layers), sorted(rows), initial)
        ),
    )
    layers = [_draft_layer(i) for i in DRAFT_IDS]
    before13 = {layer.layer_id: layer.w13_weight.clone() for layer in layers}
    manager = eplb.initialize_eplb_runtime(_owner(layers))
    draft = _draft(manager)
    _load_draft_window(manager)
    _drain(manager._rebalance(placement=draft))
    assert draft.rebalance_count == 1 and manager.rebalance_count == 0
    ids = list(DRAFT_IDS)
    assert heard == [("before", ids), ("after", ids, ids, False)]
    for layer in layers:
        p2l = draft.meta.physical_to_logical_map[layer.layer_id]
        assert sorted(p2l.tolist()) == list(range(NUM_EXPERTS))
        assert p2l.tolist() != list(range(NUM_EXPERTS))
        # Slot s holds the weights of the expert the placement says it does.
        assert torch.equal(layer.w13_weight, before13[layer.layer_id][p2l.long()])
    heard.clear()
    undone = manager.restore_placement()
    assert undone == [
        f"EPLB: the experts of {len(ids)} draft layers are back where loaded"
    ]
    assert heard == [("before", ids), ("after", ids, ids, False)]
    for layer in layers:
        assert draft.meta.physical_to_logical_map[layer.layer_id].tolist() == list(
            range(NUM_EXPERTS)
        )
        assert torch.equal(layer.w13_weight, before13[layer.layer_id])
    assert draft.rebalance_count == 0


def test_the_draft_starts_from_the_placement_given(runtime):
    runtime(True)
    row = list(reversed(range(NUM_EXPERTS)))
    # One placement for every placed layer, each taking its own layers' rows.
    eplb.set_eplb_start_placement({DRAFT_IDS[0]: row, TARGET_IDS[0]: [3, 2, 1, 0]})
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    meta = _draft(manager).meta
    assert meta.physical_to_logical_map[DRAFT_IDS[0]].tolist() == row
    assert meta.logical_to_physical_map[DRAFT_IDS[0], :, 0].tolist() == row
    assert meta.physical_to_logical_map[DRAFT_IDS[1]].tolist() == list(
        range(NUM_EXPERTS)
    )
    target = manager.live_metadata.physical_to_logical_map
    assert target[TARGET_IDS[0]].tolist() == [3, 2, 1, 0]
    assert target[TARGET_IDS[1]].tolist() == [0, 1, 2, 3]
    with pytest.raises(RuntimeError, match="an expert has no slot"):
        manager._adopt({DRAFT_IDS[0]: [0] * NUM_EXPERTS}, placement=_draft(manager))


def test_max_rebalances_counts_each_placement(runtime, monkeypatch):
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    draft = _draft(manager)
    # The target's window stays empty: its points are skipped, not counted.
    for _ in range(3):
        _load_draft_window(manager)
        for p in manager.placements:
            if not p.done(manager.max_rebalances):
                _drain(manager._rebalance(placement=p))
    assert draft.rebalance_count == 1 and draft.done(manager.max_rebalances)
    assert manager.rebalance_count == 0
    # Starting again (a load wrote the weights) counts from zero.
    manager.reset_placement()
    assert draft.rebalance_count == 0 and not draft.done(manager.max_rebalances)


def test_schedule_waits_for_a_draft_skipped_on_an_empty_window(runtime, monkeypatch):
    """MAX_REBALANCES=1 through the forward scheduler: the target's one
    rebalance point finds the draft window empty (a skipped point is not
    counted), so the schedule goes on to the next point, which places the
    draft only, and then stops."""
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    draft = _draft(manager)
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
    assert draft.monitor._filled == 0
    run_until(lambda: manager.rebalance_count == 1)
    # The target is done, the draft was skipped: the schedule must not end.
    assert draft.rebalance_count == 0
    assert not manager.rebalancing_stopped
    _load_draft_window(manager)
    _load_target_window(manager)
    run_until(lambda: manager.rebalancing_stopped)
    assert draft.rebalance_count == 1
    # The target, at its own limit, did not rebalance again.
    assert manager.rebalance_count == 1
    # Stopped: further passes neither place nor count anything.
    for _ in range(3 * manager.rebalance_interval):
        step()
    assert (manager.rebalance_count, draft.rebalance_count) == (1, 1)


def test_a_stopped_target_policy_leaves_the_draft_its_points(runtime, monkeypatch):
    """The target's policy stops (nothing more to place) at a point whose
    draft window is empty: the draft still gets its placement, then the
    schedule ends."""
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    draft = _draft(manager)
    plans = []
    plan = manager._plan

    def converged(*, placement=None):
        if placement is not manager.target:
            return plan(placement=placement)
        plans.append(1)
        return types.SimpleNamespace(layer_ids=[], stop_reason="converged")

    monkeypatch.setattr(manager, "_plan", converged)
    stops = []
    monkeypatch.setattr(manager.policy, "stop", lambda monitor: stops.append(1))
    _load_target_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert plans == [1] and stops == [1]
    assert manager.target.stop_reason == "converged"
    assert draft.rebalance_count == 0 and not manager.rebalancing_stopped
    _load_draft_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    # The target's policy was not asked (nor stopped) again; the draft was
    # placed once.
    assert plans == [1] and stops == [1]
    assert draft.rebalance_count == 1 and manager.rebalancing_stopped
    assert manager.rebalance_count == 0


def test_schedule_without_draft_still_stops_at_the_target_limit(runtime, monkeypatch):
    runtime(False)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_MAX_REBALANCES", "1")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    assert manager.placements == [manager.target]
    _load_target_window(manager)
    for _ in range(2 * manager.rebalance_interval):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert manager.rebalance_count == 1 and manager.rebalancing_stopped


def test_arming_drops_the_draft_window_too(runtime, monkeypatch):
    runtime(True)
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    monkeypatch.setenv("ATOM_EPLB_DECODE_ARM_FORWARDS", "2")
    manager = eplb.initialize_eplb_runtime(_owner([_draft_layer(i) for i in DRAFT_IDS]))
    draft = _draft(manager)
    _load_draft_window(manager)
    assert draft.monitor._filled > 0 and not manager.armed
    for _ in range(2):
        manager.on_forward_pass_end(False, None, dp_group_tokens=8)
    assert manager.armed
    assert draft.monitor._filled == 0
    assert int(draft.monitor._expert_load_window.sum()) == 0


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
        world = torch.distributed.group.WORLD
        # The EP and DP groups as aiter's coordinator shows them; EPLB's own
        # migration group is a real gloo group over the same ranks.
        group = types.SimpleNamespace(
            device_group=world, world_size=EP, rank_in_group=rank
        )
        groups = types.ModuleType("aiter.dist.parallel_state")
        groups.get_ep_group = lambda: group
        groups.get_dp_group = lambda: group
        sys.modules["aiter.dist.parallel_state"] = groups
        cfg = _config(True)
        eplb.get_current_atom_config = lambda: cfg
        eplb._MANAGER = eplb._MONITOR = None
        layers = [_draft_layer(i, ep_size=EP, ep_rank=rank) for i in DRAFT_IDS]
        target = [_target_layer(i, ep_size=EP, ep_rank=rank) for i in TARGET_IDS]
        manager = eplb.initialize_eplb_runtime(_owner(layers, target))
        draft = _draft(manager)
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
            draft.monitor.on_forward_start()
            for layer in layers:
                eplb.record_eplb_expert_load(
                    layer, eplb.eplb_map_logical_to_physical(layer, ids)
                )
            draft.monitor.on_forward_end(False, True, 6 * EP)
        _drain(manager._rebalance(placement=draft))
        ok = draft.rebalance_count == 1 and manager.rebalance_count == 0
        for layer in layers:
            full13, full2 = layer.full
            ref = _moe_out(x, ids, w, full13.__getitem__, full2.__getitem__)
            # The live weights after migration, gathered over the EP group.
            parts13 = [torch.empty_like(layer.w13_weight) for _ in range(EP)]
            parts2 = [torch.empty_like(layer.w2_weight) for _ in range(EP)]
            torch.distributed.all_gather(parts13, layer.w13_weight, group=world)
            torch.distributed.all_gather(parts2, layer.w2_weight, group=world)
            live13, live2 = torch.cat(parts13), torch.cat(parts2)
            phys = eplb.eplb_map_logical_to_physical(layer, ids)
            got = _moe_out(x, phys, w, live13.__getitem__, live2.__getitem__)
            ok = ok and torch.allclose(got, ref, atol=1e-9, rtol=0)
            # The loaded placement kept experts 0..3 on rank 0: moved off.
            p2l = draft.meta.physical_to_logical_map[layer.layer_id]
            on_rank0 = set(p2l[: NUM_EXPERTS // EP].tolist())
            ok = ok and len(on_rank0 & {0, 1, 2, 3}) < 4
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
