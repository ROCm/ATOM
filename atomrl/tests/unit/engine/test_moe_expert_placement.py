# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""megatron_cfg.moe_expert_placement / moe_expert_load_dump (see moe_expert_placement)."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest
import torch
from atomrl.engine.training import megatron_native_engine as eng
from atomrl.engine.training import moe_expert_placement as mep
from atomrl.workers.actor_worker import AtomActorWorker

# Two hot experts (0 and 1) that a contiguous EP=4 layout puts on the same rank.
SKEWED = [60, 50, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1]


def test_balanced_placement_is_a_balanced_permutation() -> None:
    perm = mep.balanced_placement(SKEWED, 4)
    assert sorted(perm) == list(range(16))
    for r in range(4):
        assert perm[r * 4 : (r + 1) * 4] == sorted(perm[r * 4 : (r + 1) * 4])
    assert perm == mep.balanced_placement(SKEWED, 4)
    before = mep.busiest_rank_share(SKEWED, list(range(16)), 4)
    after = mep.busiest_rank_share(SKEWED, perm, 4)
    assert perm == [0, 13, 14, 15, 1, 10, 11, 12, 2, 4, 6, 8, 3, 5, 7, 9]
    assert before == pytest.approx(120 / 36)
    # expert 0 alone is 60 of a 36 mean; its rank's three others add at least 3
    assert after == pytest.approx(63 / 36)


def test_balanced_placement_needs_whole_ranks() -> None:
    with pytest.raises(ValueError, match="do not divide"):
        mep.balanced_placement(SKEWED, 3)
    assert mep.balanced_placement(SKEWED, 1) == list(range(16))


def test_placement_must_be_a_permutation() -> None:
    with pytest.raises(ValueError, match="not a permutation"):
        mep.ExpertPlacement({0: [0, 0, 1, 2]}, 4)
    placement = mep.ExpertPlacement({3: [2, 0, 3, 1]}, 4)
    assert placement.expert(3, 0) == 2
    with pytest.raises(ValueError, match="no MoE layer 0"):
        placement.expert(0, 0)


def test_counts_dump_and_read_back(tmp_path) -> None:
    counter = mep.ExpertLoadCounter(num_layers=3, num_experts=4)
    rmap = torch.tensor([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    counter.add(2, rmap)
    counter.add(2, rmap)
    counter.add(0, rmap[:1])
    path = tmp_path / "sub" / "load.json"
    counter.dump(str(path))
    assert json.loads(path.read_text())["layers"].keys() == {"0", "2"}
    assert mep.read_load_file(str(path), 4) == {0: [1, 0, 1, 0], 2: [4, 2, 2, 0]}
    with pytest.raises(ValueError, match="for 4 experts, the model has 8"):
        mep.read_load_file(str(path), 8)
    path.write_text(json.dumps({"num_experts": 4, "layers": {"0": [1, 2, 3]}}))
    with pytest.raises(ValueError, match="has 3 counts"):
        mep.read_load_file(str(path), 4)


def _row_id_map(
    slots_per_token: list[list[int]], num_experts: int, topk: int
) -> torch.Tensor:
    """TE's layout: rows (descending), their slots, then the count."""
    rim = torch.full((len(slots_per_token), 2 * num_experts + 1), -7, dtype=torch.int32)
    for t, slots in enumerate(slots_per_token):
        slots = sorted(slots, reverse=True)
        rim[t, : len(slots)] = torch.tensor([100 * s + t for s in slots])
        rim[t, num_experts : num_experts + len(slots)] = torch.tensor(slots)
        rim[t, 2 * num_experts] = len(slots)
    return rim


def test_row_id_map_is_resorted_by_expert() -> None:
    perm = torch.tensor([3, 0, 2, 1])  # slot -> expert
    rim = _row_id_map([[0, 1, 3], [2, 1]], num_experts=4, topk=3)
    mep.sort_row_id_map_by_expert(rim, perm, num_experts=4, topk=3)
    # token 0: slots 0, 1, 3 hold experts 3, 0, 1; experts 3, 1, 0 are slots 0, 3, 1
    assert rim[0, :3].tolist() == [0, 300, 100]
    assert rim[0, 4:7].tolist() == [0, 3, 1]
    # token 1 routes to two experts only; slots 2, 1 hold experts 2, 0
    assert rim[1, :2].tolist() == [201, 101]
    assert rim[1, 4:6].tolist() == [2, 1]
    assert rim[:, 8].tolist() == [3, 2]

    same = _row_id_map([[0, 1, 3], [2, 1]], num_experts=4, topk=3)
    expect = same.clone()
    mep.sort_row_id_map_by_expert(same, torch.arange(4), num_experts=4, topk=3)
    assert torch.equal(same[:, :3], expect[:, :3]) and torch.equal(
        same[0, 4:7], expect[0, 4:7]
    )


class _Router(torch.nn.Module):
    def __init__(self, probs: torch.Tensor):
        super().__init__()
        self.probs = probs

    def forward(self, x):
        p = self.probs * x.sum()
        return p, p > 0


def _model(router: torch.nn.Module) -> torch.nn.Module:
    mlp = torch.nn.Module()
    mlp.router = router
    layer = torch.nn.Module()
    layer.mlp = mlp
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), layer])
    model = torch.nn.Module()
    model.decoder = decoder
    return model


@pytest.fixture
def no_te(monkeypatch):
    """The row_id_map re-sort patches TE; it has a GPU test of its own."""
    monkeypatch.setattr(mep, "_patch_make_row_id_map", lambda: None)


def test_router_outputs_are_relabelled_to_slots_and_counted(no_te) -> None:
    probs = torch.tensor(
        [[0.5, 0.0, 0.3, 0.2], [0.0, 0.6, 0.4, 0.0]], dtype=torch.float64
    )
    router = _Router(probs)
    placement = mep.ExpertPlacement({5: [2, 0, 3, 1]}, 4)
    counter = mep.ExpertLoadCounter(num_layers=6, num_experts=4)
    model = _model(router)
    assert mep.install_router_hooks(model, 4, 2, placement, counter) == 1
    assert mep.install_router_hooks(model, 4, 2, placement, counter) == 0

    x = torch.ones(2, dtype=torch.float64, requires_grad=True)
    p, rmap = router(x)
    assert torch.equal(p, 2 * probs[:, [2, 0, 3, 1]])
    assert torch.equal(rmap, probs[:, [2, 0, 3, 1]] > 0)
    assert counter.counts[5].tolist() == [1, 1, 2, 1]
    perm, topk = mep._PENDING[0]
    assert perm.tolist() == [2, 0, 3, 1] and topk == 2
    mep._PENDING[0] = None
    p.sum().backward()
    assert torch.allclose(x.grad, torch.full((2,), 2.0, dtype=torch.float64))


def test_counting_alone_leaves_the_router_outputs_alone() -> None:
    probs = torch.tensor([[0.5, 0.0, 0.5]])
    router = _Router(probs)
    counter = mep.ExpertLoadCounter(num_layers=2, num_experts=3)
    mep.install_router_hooks(_model(router), 0, 2, None, counter)
    p, _ = router(torch.ones(1))
    assert torch.equal(p, probs)
    assert counter.counts[1].tolist() == [1, 0, 1]
    assert mep._PENDING[0] is None


def test_a_placement_must_cover_every_router(no_te) -> None:
    with pytest.raises(ValueError, match="no MoE layer 1"):
        mep.install_router_hooks(
            _model(_Router(torch.ones(1, 4))),
            0,
            2,
            mep.ExpertPlacement({0: [0, 1, 2, 3]}, 4),
        )


def _engine(**over) -> eng.MegatronNativeEngine:
    e = eng.MegatronNativeEngine.__new__(eng.MegatronNativeEngine)
    e._is_moe = True
    e._spec = SimpleNamespace(caps=SimpleNamespace(supports_hf_bridge=True))
    e._num_experts = 16
    e._r3_enabled = False
    e._rank = lambda: 0
    for k, v in over.items():
        setattr(e, k, v)
    return e


def _tfcfg(**over):
    cfg = {
        "num_layers": 2,
        "moe_token_dispatcher_type": "alltoall",
        "moe_permute_fusion": True,
    }
    cfg.update(over)
    return SimpleNamespace(**cfg)


def _counts_file(tmp_path) -> str:
    path = tmp_path / "load.json"
    path.write_text(
        json.dumps({"num_experts": 16, "layers": {"0": SKEWED, "1": SKEWED[::-1]}})
    )
    return str(path)


def test_engine_builds_the_placement_from_counts(tmp_path, capsys) -> None:
    e = _engine()
    placement, counter = e._moe_expert_placement(
        {"moe_expert_placement": _counts_file(tmp_path)}, _tfcfg(), 4
    )
    assert counter is None
    assert placement.perms[0] == mep.balanced_placement(SKEWED, 4)
    assert "busiest rank's share of the counted load (median layer) 3.333 -> 1.750" in (
        capsys.readouterr().out
    )
    e._expert_placement = placement
    assert e._global_expert(0, 0) == placement.perms[0][0]
    assert _engine()._global_expert(1, 7) == 7
    with pytest.raises(NotImplementedError, match="dist checkpoints"):
        e._dist_sharded_state_dict(is_loading=False)


def test_engine_counts_without_placing(tmp_path) -> None:
    placement, counter = _engine()._moe_expert_placement(
        {"moe_expert_load_dump": str(tmp_path / "x.json")}, _tfcfg(), 4
    )
    assert placement is None and counter.num_layers == 2 and counter.num_experts == 16
    assert _engine()._moe_expert_placement({}, _tfcfg(), 4) == (None, None)


@pytest.mark.parametrize(
    ("over", "tf", "what"),
    [
        ({}, {"moe_token_dispatcher_type": "flex"}, "a dispatcher other than alltoall"),
        ({}, {"moe_permute_fusion": False}, "moe_permute_fusion off"),
        ({"_r3_enabled": True}, {}, "routing replay"),
        ({}, {"moe_router_enable_expert_bias": True}, "a router expert bias"),
        ({}, {"moe_router_padding_for_fp8": True}, "FP8 routing-map padding"),
    ],
)
def test_engine_refuses_what_the_placement_cannot_keep_exact(
    tmp_path, over, tf, what
) -> None:
    with pytest.raises(ValueError, match=what):
        _engine(**over)._moe_expert_placement(
            {"moe_expert_placement": _counts_file(tmp_path)}, _tfcfg(**tf), 4
        )


def test_engine_needs_a_moe_loaded_from_hf(tmp_path) -> None:
    with pytest.raises(ValueError, match="need a MoE model"):
        _engine(_is_moe=False)._moe_expert_placement(
            {"moe_expert_load_dump": "x.json"}, _tfcfg(), 4
        )


def test_actor_passes_the_placement_options_to_the_engine() -> None:
    src = inspect.getsource(AtomActorWorker)
    assert '"moe_expert_load_dump": meg_cfg.get("moe_expert_load_dump", None)' in src
    assert '"moe_expert_placement": meg_cfg.get("moe_expert_placement", None)' in src
