# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Engine adapters are found by name; build_plan names no engine (CPU only)."""

import json
import os
from typing import ClassVar

import pytest
import torch
from atomrl.weight_sync import registry
from atomrl.weight_sync.build.builder import build_plan
from atomrl.weight_sync.derive.source_map import CheckpointIndex, capture
from mori.pull.plan.plan import Plan
from safetensors.torch import save_file


def test_built_ins_resolve_lazily():
    assert registry.names("trainers") == ["factory", "megatron"]
    assert registry.names("rollouts") == ["vllm"]
    assert registry.get("trainers", "megatron").__name__ == "MegatronAdapter"
    assert registry.get("rollouts", "vllm").__name__ == "VllmAdapter"


def test_unknown_names_list_what_is_available():
    with pytest.raises(NotImplementedError, match=r"rollout 'sglang'.*\['vllm'\]"):
        registry.get("rollouts", "sglang")
    with pytest.raises(NotImplementedError, match="trainer 'fsdp'"):
        registry.get("trainers", "fsdp")
    with pytest.raises(ValueError):
        registry.get("engines", "x")


def test_registered_adapter_wins_and_loads_from_a_string():
    class Mine:
        pass

    registry.register("rollouts", "mine", Mine)
    registry.register("rollouts", "lazy", "collections:OrderedDict")
    try:
        assert registry.get("rollouts", "mine") is Mine
        assert registry.get("rollouts", "lazy").__name__ == "OrderedDict"
        assert {"mine", "lazy", "vllm"} <= set(registry.names("rollouts"))
    finally:
        registry.unregister("rollouts", "mine")
        registry.unregister("rollouts", "lazy")
    assert "mine" not in registry.names("rollouts")


def test_entry_points_are_discovered(monkeypatch):
    monkeypatch.setattr(
        registry,
        "_entry_points",
        lambda kind: {"viaep": "collections:Counter"} if kind == "rollouts" else {},
    )
    assert "viaep" in registry.names("rollouts")
    assert registry.get("rollouts", "viaep").__name__ == "Counter"


class StubTrainer:
    """Two column shards of W [4, 6], held by trainer ranks 0 and 1."""

    name = "stub-trainer"
    factories: ClassVar[list] = []
    code_paths = ()

    def versions(self):
        return {"stub_trainer": "1"}

    def layout_key(self, cfg, n_trainer, model_dir=None):
        return {"n_trainer": n_trainer, "cfg": cfg}

    def capture_maps(
        self, model_dir, cfg, n_trainer, out, all_ranks=False, factory=None
    ):
        self.factories.append(factory)
        index = CheckpointIndex.from_dir(model_dir)

        def load(k):
            w = index.id_state(k)["W"]
            return {
                "loader": {"w@0": w[:, :3].contiguous(), "w@1": w[:, 3:].contiguous()}
            }

        smap = capture(index, load, log=lambda s: None)[0]["loader"]
        meta = {
            "holders": {"w@0": [0], "w@1": [1]},
            "local_names": {"w@0": "w", "w@1": "w"},
            "layout": {"stub": True},
        }
        return smap, meta


class StubRollout:
    name = "stub-rollout"
    code_paths = ()
    validated: ClassVar[list] = []
    prepared: ClassVar[list] = []

    def versions(self):
        return {}

    def validate(self, cfg, model_dir):
        self.validated.append(cfg)

    def layout_key(self, cfg, model_dir=None):
        return {"ranks": 1}

    def world_size(self, layout):
        return layout["ranks"]

    def online_quantization(self, cfg):
        return None

    def capture_maps(self, model_dir, cfg, out, threads=32, prepare=()):
        self.prepared.append(list(prepare))
        index = CheckpointIndex.from_dir(model_dir)
        loader = lambda k: {"loader": {"w": index.id_state(k)["W"].clone()}}
        rmap = capture(index, loader, log=lambda s: None)[0]["loader"]
        return [{"ranks": [0], "map": rmap, "classes": {"w": "identity"}}]


def test_build_plan_runs_on_adapters_it_knows_only_by_name(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    save_file(
        {"W": torch.zeros(4, 6, dtype=torch.bfloat16)}, str(model / "m.safetensors")
    )
    registry.register("trainers", "stub-trainer", StubTrainer)
    registry.register("rollouts", "stub-rollout", StubRollout)
    try:
        res = build_plan(
            model_dir=str(model),
            trainer=("stub-trainer", {"tp": 2}),
            rollout=("stub-rollout", {"marker": 1}),
            n_trainer=2,
            cache_dir=str(tmp_path / "cache"),
            device="cpu",
            round_mb=1,
        )
    finally:
        registry.unregister("trainers", "stub-trainer")
        registry.unregister("rollouts", "stub-rollout")

    assert StubRollout.validated == [{"marker": 1}]
    plan = Plan.load(res["plan"])
    assert plan.meta["traffic"]["per_src"] == [24, 24]
    assert plan.meta["src_local_names"] == {"w@0": "w", "w@1": "w"}
    with open(os.path.join(os.path.dirname(res["plan"]), "report.json")) as f:
        report = json.load(f)
    assert report["rollout"]["groups"][0]["ranks"] == [0]
    assert report["trainer"]["layout"] == {"stub": True}


def test_rollout_prepare_hooks_reach_the_probe_and_key_the_cache(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    save_file(
        {"W": torch.zeros(4, 6, dtype=torch.bfloat16)}, str(model / "m.safetensors")
    )
    registry.register("trainers", "stub-trainer", StubTrainer)
    registry.register("rollouts", "stub-rollout", StubRollout)
    StubRollout.prepared.clear()

    def build(prepare):
        return build_plan(
            model_dir=str(model),
            trainer=("stub-trainer", {"tp": 2}),
            rollout=("stub-rollout", {}),
            n_trainer=2,
            cache_dir=str(tmp_path / "cache"),
            device="cpu",
            round_mb=1,
            rollout_prepare=prepare,
        )

    hook = "atomrl.weight_sync.registry:names"
    try:
        plain, patched, again = build(()), build((hook,)), build((hook,))
    finally:
        registry.unregister("trainers", "stub-trainer")
        registry.unregister("rollouts", "stub-rollout")

    assert StubRollout.prepared == [[], [hook]]
    assert plain["key"] != patched["key"] == again["key"]
    assert again["cached"]
    assert patched["report"]["rollout"]["prepare"] == [hook]


def test_trainer_factory_reaches_the_probe_and_keys_the_cache(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    save_file(
        {"W": torch.zeros(4, 6, dtype=torch.bfloat16)}, str(model / "m.safetensors")
    )
    registry.register("trainers", "stub-trainer", StubTrainer)
    registry.register("rollouts", "stub-rollout", StubRollout)
    StubTrainer.factories.clear()

    def build(factory):
        return build_plan(
            model_dir=str(model),
            trainer=("stub-trainer", {"tp": 2}),
            rollout=("stub-rollout", {}),
            n_trainer=2,
            cache_dir=str(tmp_path / "cache"),
            device="cpu",
            round_mb=1,
            trainer_factory=factory,
        )

    factory = "atomrl.weight_sync.adapters.trainers.megatron.factory:MegatronFactory"
    try:
        default, framework = build(None), build(factory)
    finally:
        registry.unregister("trainers", "stub-trainer")
        registry.unregister("rollouts", "stub-rollout")

    assert StubTrainer.factories == [None, factory]
    assert default["key"] != framework["key"]
