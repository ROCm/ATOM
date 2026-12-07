# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The generic trainer probe under torchrun, with a toy framework factory (CPU, gloo)."""

import os
import shutil

import pytest
import torch
import torch.distributed as dist
from atomrl.weight_sync.adapters.protocols import Replicas
from atomrl.weight_sync.derive.trainer_ranks import SimulatedTrainer
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(not shutil.which("torchrun"), reason="needs torchrun")
# The atomrl project directory, so torchrun's workers can import this module.
_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_FACTORY = "tests.unit.weight_sync.test_trainer_worker:ToyFactory"

TP = 2


class ToyFactory:
    """``W [4, 6]`` split by columns over TP=2; ranks with the same TP rank are
    data-parallel copies."""

    def setup(self, model_dir, engine_config):
        self.tp_rank = dist.get_rank() % TP

    def replicas(self):
        return Replicas(
            leaders={"dense": self.tp_rank}, coords={"tp_rank": self.tp_rank}
        )

    def build(self):
        return {"w": torch.empty(4, 6 // TP, dtype=torch.bfloat16)}

    def load_hf(self, model, hf):
        cols = 6 // TP
        model["w"].copy_(hf["W"][:, self.tp_rank * cols : (self.tp_rank + 1) * cols])

    def tensors(self, model):
        return model.items()

    def replica_kind(self, name):
        return "dense"


@pytest.mark.parametrize("all_ranks", [False, True])
def test_framework_factory_builds_each_rank(tmp_path, monkeypatch, all_ranks):
    model = tmp_path / "model"
    model.mkdir()
    w = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
    save_file({"W": w}, str(model / "m.safetensors"))
    monkeypatch.setenv("PYTHONPATH", _ROOT)

    trainer = SimulatedTrainer(
        str(model),
        str(tmp_path / "out"),
        {},
        4,
        _FACTORY,
        all_ranks=all_ranks,
    )
    smap = trainer.capture()

    assert sorted(smap.params) == ["w@0", "w@1"]
    assert trainer.holders(smap.params) == {"w@0": [0, 2], "w@1": [1, 3]}
    assert [c["built"] for c in trainer.coords] == [True, True, all_ranks, all_ranks]
    assert trainer.coords[3]["leaders"] == {"dense": 1}
    real = trainer.real_states()
    for r in range(4):
        tp = r % TP
        name = f"w@{tp}"
        assert torch.equal(real[r][name], w[:, tp * 3 : (tp + 1) * 3])


def test_any_framework_plans_through_the_factory_adapter(tmp_path, monkeypatch):
    from atomrl.weight_sync import registry
    from atomrl.weight_sync.build.builder import build_plan
    from mori.pull.plan.plan import Plan

    from tests.unit.weight_sync.test_registry import StubRollout

    w = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)

    class Rollout(StubRollout):
        def verify_reference(self, layout, model_dir, out, threads=32, prepare=()):
            return None, {"w": w}

    model = tmp_path / "model"
    model.mkdir()
    save_file({"W": w}, str(model / "m.safetensors"))
    monkeypatch.setenv("PYTHONPATH", _ROOT)
    registry.register("rollouts", "stub-rollout", Rollout)
    try:
        res = build_plan(
            model_dir=str(model),
            trainer=("factory", {"tp": TP}),
            rollout=("stub-rollout", {}),
            n_trainer=4,
            cache_dir=str(tmp_path / "cache"),
            device="cpu",
            round_mb=1,
            verify=True,
            trainer_factory=_FACTORY,
        )
    finally:
        registry.unregister("rollouts", "stub-rollout")

    plan = Plan.load(res["plan"])
    assert plan.meta["src_local_names"] == {"w@0": "w", "w@1": "w"}
    assert sum(plan.meta["traffic"]["per_src"]) == 48
    assert res["report"]["trainer"]["layout"]["factory"] == _FACTORY
    assert res["report"]["verify"]["equal"] == res["report"]["verify"]["params"] == 1


def test_factory_adapter_needs_a_factory(tmp_path):
    from atomrl.weight_sync import registry

    adapter = registry.get("trainers", "factory")()
    with pytest.raises(ValueError, match="trainer_factory"):
        adapter.capture_maps(str(tmp_path), {}, 1, str(tmp_path))
