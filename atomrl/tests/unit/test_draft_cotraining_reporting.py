# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Reported-loss and final-export behaviour of online draft co-training."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers import actor_worker


class _Group:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def execute_all_sync(self, method: str, **kwargs) -> None:
        self.calls.append((method, kwargs))


def _trainer(
    group: _Group | None, draft_enabled: bool, exports_files: bool = True
) -> SimpleNamespace:
    return SimpleNamespace(
        _actor_wg=group,
        _actor_exports_files=exports_files,
        config=SimpleNamespace(
            policy=SimpleNamespace(draft=SimpleNamespace(enabled=draft_enabled))
        ),
    )


def test_final_export_is_off_unless_requested(monkeypatch, tmp_path):
    monkeypatch.delenv("ATOMRL_FINAL_EXPORT_DIR", raising=False)
    group = _Group()
    RLTrainer._export_final_weights(_trainer(group, True), 100)
    assert group.calls == []
    assert list(tmp_path.iterdir()) == []


def test_final_export_writes_policy_and_draft(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMRL_FINAL_EXPORT_DIR", str(tmp_path))
    group = _Group()
    RLTrainer._export_final_weights(_trainer(group, True), 100)
    assert [c[0] for c in group.calls] == [
        "export_state_dict_safetensors",
        "export_draft_state_dict_safetensors",
    ]
    assert group.calls[0][1] == {
        "sync_dir": str(tmp_path / "policy"),
        "publish_http": False,
    }
    assert group.calls[1][1] == {"sync_dir": str(tmp_path / "draft")}
    assert (tmp_path / "DONE").read_text(encoding="utf-8") == "100"


def test_final_export_skips_draft_for_plain_rl(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMRL_FINAL_EXPORT_DIR", str(tmp_path))
    group = _Group()
    RLTrainer._export_final_weights(_trainer(group, False), 10)
    assert [c[0] for c in group.calls] == ["export_state_dict_safetensors"]


def test_final_export_skips_an_actor_that_exports_no_files(monkeypatch, tmp_path):
    """One that does not declare weight_sync:shared_folder has no
    export_state_dict_safetensors."""
    monkeypatch.setenv("ATOMRL_FINAL_EXPORT_DIR", str(tmp_path))
    group = _Group()
    RLTrainer._export_final_weights(_trainer(group, False, exports_files=False), 10)
    assert group.calls == []
    assert list(tmp_path.iterdir()) == []


def test_both_train_loops_export_before_the_end_callbacks():
    src = inspect.getsource(RLTrainer)
    assert src.count("self._export_final_weights(total_steps)") == 2


def test_reported_loss_is_policy_only_with_the_total_kept_separately():
    """The draft term is not normalized per unit, so ``loss`` is rebuilt from
    the per-unit policy loss and the optimized total goes to ``loss_with_draft``."""
    update = inspect.getsource(actor_worker.AtomActorWorker.update_policy)
    assert 'metrics["loss_with_draft"] = metrics["loss"]' in update
    assert "reduce_reported_loss(policy_units)" in update
    assert 'metrics.pop("policy_loss_unit", None)' in update
    module = inspect.getsource(actor_worker)
    assert 'metrics["policy_loss_unit"] = float(policy_loss.detach())' in module
