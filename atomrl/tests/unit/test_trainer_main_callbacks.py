# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The callbacks ``main`` gives the trainer carry the config's settings."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from atomrl.core.config import AtomRLConfig
from atomrl.trainer import main as trainer_main
from atomrl.trainer import spec_distill_trainer
from atomrl.trainer.callbacks import EvalCallback


@pytest.mark.parametrize("on_completed_steps", [False, True])
def test_main_passes_the_eval_schedule_to_the_callback(
    monkeypatch, on_completed_steps
) -> None:
    built = []

    class _Trainer:
        def __init__(self, config: AtomRLConfig) -> None:
            self.callbacks: list = []
            built.append(self)

        def setup(self) -> None:
            pass

        def train(self) -> None:
            pass

        def cleanup(self) -> None:
            pass

    config = AtomRLConfig()
    config.algorithm.name = "spec_distill"
    config.assembly.use_new_assembler = False
    config.eval.enabled = True
    config.eval.interval = 7
    config.eval.interval_on_completed_steps = on_completed_steps
    monkeypatch.setattr(AtomRLConfig, "from_cli", staticmethod(lambda: config))
    monkeypatch.setattr(trainer_main, "_setup_logging", lambda: None)
    monkeypatch.setattr(trainer_main, "_setup_distributed", lambda **_: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(spec_distill_trainer, "SpecDistillTrainer", _Trainer)

    trainer_main.main()

    [trainer] = built
    [callback] = [cb for cb in trainer.callbacks if isinstance(cb, EvalCallback)]
    assert callback.interval == 7
    assert callback.interval_on_completed_steps is on_completed_steps
