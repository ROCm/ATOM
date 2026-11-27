# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Tests for atom/model_ops/eplb.py: startup placement from a file, static mode

import importlib
import json
from types import SimpleNamespace

import pytest
from import_guard import skip_if_dependency_missing

torch = pytest.importorskip("torch")

try:
    from atom.config import EPLBConfig
    from atom.model_ops import eplb

    # `aiter.dist` the attribute is torch.distributed; take the module itself.
    aiter_ps = importlib.import_module("aiter.dist.parallel_state")
except ImportError as _e:  # aiter/triton absent under bare non-GPU pytest
    skip_if_dependency_missing(_e, "requires full atom import env")

# Layer 0 dense, layers 1..2 MoE; 6 experts + 2 redundant = 8 slots.
NUM_LAYERS, NUM_LOGICAL, NUM_PHYSICAL = 3, 6, 8
MOE_IDS = [1, 2]
# Each MoE row holds every expert; the dense row is never read.
P2L = [
    [-1] * NUM_PHYSICAL,
    [5, 0, 5, 1, 2, 3, 4, 0],
    [3, 3, 3, 2, 1, 0, 4, 5],
]


def _write(tmp_path, rows, suffix=".json"):
    path = str(tmp_path / f"placement{suffix}")
    if suffix == ".json":
        with open(path, "w") as f:
            json.dump({"physical_to_logical_map": rows}, f)
    else:
        torch.save({"physical_to_logical_map": torch.tensor(rows)}, path)
    return path


def _load(path):
    return eplb.load_placement_file(
        path,
        num_layers=NUM_LAYERS,
        num_logical=NUM_LOGICAL,
        num_physical=NUM_PHYSICAL,
        moe_layer_ids=MOE_IDS,
    )


@pytest.mark.parametrize("suffix", [".json", ".pt"])
def test_load_valid_file(tmp_path, suffix):
    p2l = _load(_write(tmp_path, P2L, suffix))
    assert p2l.dtype == torch.int32
    assert p2l.tolist() == P2L


def _with(layer, slot, value):
    rows = [list(r) for r in P2L]
    rows[layer][slot] = value
    return rows


@pytest.mark.parametrize(
    "rows, match",
    [
        (P2L[:2], r"shape \(2, 8\), expected \(3 layers, 8 slots"),
        ([r[:7] for r in P2L], r"8 slots = 6 experts \+ 2 redundant"),
        (_with(1, 3, 6), "layer 1 slot 3 holds logical id 6"),
        (_with(2, 5, -1), "layer 2 slot 5 holds logical id -1"),
        (_with(2, 6, 3), "layer 2 has no slot for logical expert 4"),
        ([[float(x) for x in r] for r in P2L], "must be integers"),
    ],
)
def test_load_rejects_bad_map(tmp_path, rows, match):
    with pytest.raises(ValueError, match=match):
        _load(_write(tmp_path, rows))


def test_load_rejects_missing_key(tmp_path):
    path = str(tmp_path / "placement.json")
    with open(path, "w") as f:
        json.dump({"logical_count": P2L}, f)
    with pytest.raises(ValueError, match="physical_to_logical_map"):
        _load(path)


def test_metadata_from_placement():
    p2l = torch.tensor(P2L[1:], dtype=torch.int32)
    meta = eplb.ExpertLocationMetadata.from_physical_to_logical_map(
        p2l, num_logical_experts=NUM_LOGICAL, ep_size=2, ep_rank=1, max_num_replicas=3
    )
    assert meta.physical_to_logical_map.tolist() == P2L[1:]
    assert meta.logical_replica_count.tolist() == [
        [2, 1, 1, 1, 1, 2],
        [1, 1, 1, 3, 1, 1],
    ]
    l2p, cnt = meta.logical_to_physical_map, meta.logical_replica_count
    for layer in range(2):
        for e in range(NUM_LOGICAL):
            slots = l2p[layer, e, : cnt[layer, e]].tolist()
            assert sorted(slots) == [p for p, x in enumerate(P2L[layer + 1]) if x == e]
            assert (l2p[layer, e, cnt[layer, e] :] == -1).all()
    # Rank 1 owns slots 4..7: a local replica where one exists, else -1.
    assert meta.logical_to_rank_dispatch_physical_map.tolist() == [
        [7, -1, 4, 5, 6, -1],
        [5, 4, -1, -1, 6, 7],
    ]


def _loaded_layout(rank, num_local):
    """A rank's slots as the checkpoint loader leaves them: logical e in slot e,
    redundant slots unfilled (-1)."""
    base = torch.arange(NUM_PHYSICAL)
    return torch.where(base < NUM_LOGICAL, base, -1)[
        rank * num_local : (rank + 1) * num_local
    ].float()


@pytest.mark.parametrize("layer", MOE_IDS)
def test_startup_migration_plan_covers_every_slot(layer):
    # EP=2, the P2P layer replaced by a direct read of the planned peer slot.
    world, num_local = 2, NUM_PHYSICAL // 2
    old = torch.tensor([e if e < NUM_LOGICAL else -1 for e in range(NUM_PHYSICAL)])
    new = torch.tensor(P2L[layer])
    weights = [_loaded_layout(r, num_local) for r in range(world)]
    plans = [
        eplb._plan_single_layer_migration(
            old_p2l_layer=old,
            new_p2l_layer=new,
            num_local_physical_experts=num_local,
            num_gpu_per_node=world,
            rank=r,
            world_size=world,
        )
        for r in range(world)
    ]
    sends = {
        (r, a.peer_rank, a.logical_expert_id): a.local_slot
        for r, (_, _, ss, _) in enumerate(plans)
        for a in ss
    }
    recvs = {
        (a.peer_rank, r, a.logical_expert_id)
        for r, (_, _, _, rs) in enumerate(plans)
        for a in rs
    }
    assert set(sends) == recvs  # every receive has its matching send
    moved = []
    for r, (plan, local, _, rs) in enumerate(plans):
        temp = torch.full((num_local,), float("nan"))
        for a in local:
            temp[a.dst_slot] = weights[r][a.src_slot]
        for a in rs:
            src = sends[(a.peer_rank, r, a.logical_expert_id)]
            temp[a.local_slot] = weights[a.peer_rank][src]
        moved.append((plan, temp))
    for r, (plan, temp) in enumerate(moved):
        changed = {
            s
            for s in range(num_local)
            if old[r * num_local + s] != new[r * num_local + s]
        }
        assert {dst for _, dst in plan} == changed
        eplb.move_from_buffer(plan, [temp.unsqueeze(1)], [weights[r].unsqueeze(1)])
    assert torch.cat(weights).tolist() == [float(x) for x in P2L[layer]]


class _Dist:
    """torch.distributed calls of the placement path, for one rank of `world`."""

    def __init__(self, monkeypatch, peers=()):
        self.gathered = []
        monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None)
        monkeypatch.setattr(
            torch.distributed, "get_world_size", lambda group=None: 1 + len(peers)
        )

        def _all_gather_object(out, obj, group=None):
            self.gathered.append(obj)
            out[:] = [obj, *peers]

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
        monkeypatch.setattr(
            aiter_ps, "get_ep_group", lambda: SimpleNamespace(cpu_group=None)
        )


def _manager(path, *, static=False):
    """An EP=1 manager over loaded weights (slot value = its expert; redundant
    slots unfilled), as _maybe_initialize_runtime leaves it before placement."""
    mgr = eplb.EPLBManager(
        enabled=True,
        monitor=eplb.ExpertLoadMonitor(enabled=not static, window_size=1),
        rebalance_interval=1,
        rebalance_min_balancedness=0.0,
        rebalance_balancedness_agg="min",
        placement_file=path,
        static=static,
    )
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=NUM_LAYERS,
        num_logical_experts=NUM_LOGICAL,
        num_physical_experts=NUM_PHYSICAL,
        ep_size=1,
        ep_rank=0,
    )
    mgr._moe_layers = {i: object() for i in MOE_IDS}
    mgr._expert_weights_of_layer = {
        i: [_loaded_layout(0, NUM_PHYSICAL).unsqueeze(1).repeat(1, 2)] for i in MOE_IDS
    }
    mgr._reusable_temp_buffers = [torch.empty_like(mgr._expert_weights_of_layer[1][0])]
    mgr._ep_group = object()
    return mgr


def test_apply_placement_file_moves_weights_and_commits_in_place(tmp_path, monkeypatch):
    mgr = _manager(_write(tmp_path, P2L))
    _Dist(monkeypatch)
    live = mgr.live_metadata
    addrs = [t.data_ptr() for t in vars(live).values() if isinstance(t, torch.Tensor)]
    dense_row = live.physical_to_logical_map[0].clone()

    mgr.apply_placement_file()

    for i in MOE_IDS:
        w = mgr._expert_weights_of_layer[i][0]
        assert w[:, 0].tolist() == [float(x) for x in P2L[i]]
        assert torch.equal(w[:, 0], w[:, 1])
        assert live.physical_to_logical_map[i].tolist() == P2L[i]
    assert torch.equal(live.physical_to_logical_map[0], dense_row)
    # Fixed addresses: the live maps were updated in place (cudagraph-safe).
    assert addrs == [
        t.data_ptr() for t in vars(live).values() if isinstance(t, torch.Tensor)
    ]
    assert live.logical_to_rank_dispatch_physical_map[1, 5].item() == 0


def test_placement_must_match_on_every_rank(tmp_path, monkeypatch):
    mgr = _manager(_write(tmp_path, P2L))
    _Dist(monkeypatch, peers=[("0" * 64, None)])
    with pytest.raises(RuntimeError, match="differs across EP ranks"):
        mgr.apply_placement_file()


def test_placement_failure_elsewhere_raises_here(tmp_path, monkeypatch):
    mgr = _manager(_write(tmp_path, P2L))
    _Dist(monkeypatch, peers=[(None, "FileNotFoundError('x')")])
    with pytest.raises(RuntimeError, match=r"failed on EP rank\(s\) \{1:"):
        mgr.apply_placement_file()


def test_local_failure_still_joins_the_exchange(tmp_path, monkeypatch):
    mgr = _manager(str(tmp_path / "missing.json"))
    dist = _Dist(monkeypatch, peers=[("0" * 64, None)])
    with pytest.raises(RuntimeError, match=r"failed on EP rank\(s\) \{0:") as info:
        mgr.apply_placement_file()
    assert isinstance(info.value.__cause__, FileNotFoundError)
    assert len(dist.gathered) == 1 and dist.gathered[0][0] is None


def _cfg(**eplb_cfg):
    return SimpleNamespace(eplb_enable=True, eplb_config=EPLBConfig(**eplb_cfg))


def test_config_placement_keys():
    cfg = EPLBConfig.from_dict({"placement_file": "p.pt", "static": True})
    assert (cfg.placement_file, cfg.static) == ("p.pt", True)
    assert EPLBConfig().placement_file is None and not EPLBConfig().static
    with pytest.raises(AssertionError, match="static requires"):
        EPLBConfig(static=True)
    with pytest.raises(AssertionError, match=".json or .pt"):
        EPLBConfig(placement_file="p.npz")
    with pytest.raises(AssertionError, match="must be a bool"):
        EPLBConfig(placement_file="p.pt", static="false")


def test_static_manager_never_rebalances(monkeypatch):
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    cfg = _cfg(placement_file="p.json", static=True)
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)
    mgr = eplb._get_configured_eplb_manager()
    assert mgr.static and mgr.rebalancing_stopped and not mgr.monitor.enabled

    def _fail(*args, **kwargs):
        raise AssertionError("static mode must not rebalance or reduce")

    mgr._execute_runtime_rebalance = _fail
    monkeypatch.setattr(torch.distributed, "all_reduce", _fail)
    for has_prefill in (True, False) * 50:
        mgr.on_forward_pass_end(local_has_prefill=has_prefill)
    assert mgr.rebalance_count == 0


@pytest.mark.parametrize("static", [False, True])
def test_static_mode_does_not_record(monkeypatch, static):
    monkeypatch.setattr(eplb, "_MANAGER", None)
    monkeypatch.setattr(eplb, "_MONITOR", None)
    cfg = _cfg(placement_file="p.json", static=static, load_window_size=1)
    monkeypatch.setattr(eplb, "get_current_atom_config", lambda: cfg)
    mgr = eplb._get_configured_eplb_manager()
    mgr.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=NUM_LAYERS, num_logical_experts=NUM_LOGICAL, ep_size=1, ep_rank=0
    )
    mgr.monitor.initialize_for_metadata(mgr.live_metadata)
    layer = SimpleNamespace(layer_id=1)
    topk = torch.tensor([[0, 3], [1, 2]], dtype=torch.int32)

    # Fused route: RECORD follows the config.
    launches = []

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append(kwargs)

    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", True)
    monkeypatch.setattr(eplb, "_eplb_route_kernel", _Kernel(), raising=False)
    eplb.eplb_map_and_record_fused(layer, topk)
    assert launches[0]["MAP"] and launches[0]["RECORD"] is (not static)

    # Torch route: record_eplb_expert_load.
    monkeypatch.setattr(eplb, "_EPLB_HAS_TRITON", False)
    mgr.monitor.on_forward_start()
    eplb.eplb_map_and_record_fused(layer, topk)
    assert eplb._MONITOR is mgr.monitor  # the call sites agree on the monitor
    recorded = mgr.monitor._cur_pass_count
    if static:
        assert recorded is None
    else:
        assert int(recorded[1].sum()) == topk.numel()
