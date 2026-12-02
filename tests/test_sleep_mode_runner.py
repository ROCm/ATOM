# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sleep / wake on the serving runner (``enable_sleep_mode``).

``AsyncLLMEngine.sleep`` / ``wake_up`` run ``release_memory`` / ``resume_memory`` /
``clear_kv_cache`` on every runner; those are ``MemoryManagerMixin``'s and only the RL
runner had them (and that runner switches V4.1 mono decode off). The flag selects a
runner with the memory manager and nothing else.
"""

from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

from atom.config import Config
from atom.rollout.async_engine import AsyncLLMEngine

DEFAULT = "atom.model_engine.model_runner.ModelRunner"
SLEEP = "atom.rollout.model_runner_ext.SleepModelRunner"
RLHF = "atom.rollout.model_runner_ext.RLHFModelRunner"


def _config(**fields):
    base = {
        "enable_sleep_mode": False,
        "weight_sync_runner": False,
        "enable_rapidserve": False,
        "runner_qualname": DEFAULT,
    }
    config = SimpleNamespace(**{**base, **fields})
    config.select = lambda: Config._select_sleep_runner(config)
    return config


def test_the_flag_selects_the_sleep_runner_in_place_of_the_default():
    config = _config(enable_sleep_mode=True)
    config.select()
    assert config.runner_qualname == SLEEP


def test_without_the_flag_nothing_changes():
    config = _config()
    config.select()
    assert config.runner_qualname == DEFAULT


def test_a_runner_that_was_asked_for_is_kept():
    config = _config(enable_sleep_mode=True, runner_qualname="my.Runner")
    config.select()
    assert config.runner_qualname == "my.Runner"


@pytest.mark.parametrize(
    "field, match",
    [("weight_sync_runner", "weight sync"), ("enable_rapidserve", "RapidServe")],
)
def test_it_refuses_what_it_cannot_serve_with(field, match):
    config = _config(enable_sleep_mode=True, **{field: True})
    with pytest.raises(ValueError, match=match):
        config.select()


def test_the_flag_is_an_engine_argument_and_a_cli_flag():
    with stubbed_aiter():
        from atom.model_engine.arg_utils import EngineArgs
    import argparse

    parser = argparse.ArgumentParser()
    EngineArgs.add_cli_args(parser)

    assert parser.parse_args(["--model", "m", "--enable-sleep-mode"]).enable_sleep_mode
    assert not parser.parse_args(["--model", "m"]).enable_sleep_mode
    assert EngineArgs(model="m", enable_sleep_mode=True).enable_sleep_mode


def _async_engine_kwargs(monkeypatch, **kwargs):
    seen = {}
    monkeypatch.setattr(
        AsyncLLMEngine.__mro__[1],
        "__init__",
        lambda self, model, **kw: seen.update(kw),
    )
    AsyncLLMEngine("m", **kwargs)
    return seen


def test_async_engine_injects_the_rl_runner_by_default(monkeypatch):
    seen = _async_engine_kwargs(monkeypatch)
    assert seen["runner_qualname"] == RLHF and seen["weight_sync_runner"] is True


def test_async_engine_leaves_the_runner_to_the_flag(monkeypatch):
    seen = _async_engine_kwargs(monkeypatch, enable_sleep_mode=True)
    assert seen == {"enable_sleep_mode": True}  # Config selects SleepModelRunner


class TestRunner:
    @pytest.fixture(scope="class")
    def classes(self):
        pytest.importorskip("aiter", reason="the runner module reaches AITER")
        try:
            from atom.model_engine.model_runner import ModelRunner
            from atom.rollout.memory_manager import MemoryManagerMixin
            from atom.rollout.model_runner_ext import RLHFModelRunner, SleepModelRunner
        except Exception as exc:  # noqa: BLE001 - the GPU stack fails in many ways
            pytest.skip(f"needs a GPU stack: {type(exc).__name__}")
        return ModelRunner, MemoryManagerMixin, RLHFModelRunner, SleepModelRunner

    def test_it_is_the_serving_runner_with_the_memory_manager_only(self, classes):
        ModelRunner, MemoryManagerMixin, RLHFModelRunner, SleepModelRunner = classes
        assert issubclass(SleepModelRunner, ModelRunner)
        assert issubclass(SleepModelRunner, MemoryManagerMixin)
        assert not issubclass(SleepModelRunner, RLHFModelRunner)
        for name in ("release_memory", "resume_memory", "clear_kv_cache"):
            assert callable(getattr(SleepModelRunner, name))
            assert not hasattr(ModelRunner, name)

    def test_mono_decode_stays_on_for_it(self, classes):
        # atom/mono/runtime/deployment.py refuses any runner that takes weight updates.
        from atom.mono.runtime.deployment import _takes_weight_updates

        sleep = _takes_weight_updates(SimpleNamespace(runner_qualname=SLEEP))
        rl = _takes_weight_updates(SimpleNamespace(runner_qualname=RLHF))
        assert sleep is False and rl is True


def test_sleep_level_2_is_refused_with_the_flag_before_anything_is_sent():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.config = SimpleNamespace(enable_sleep_mode=True)
    engine.core_mgr = SimpleNamespace(
        broadcast_utility_command_sync=lambda cmd, **kw: sent.append(cmd)
    )

    with pytest.raises(ValueError, match="weight sync"):
        engine.sleep(level=2)

    assert sent == [], "nothing was released"
    engine.sleep(level=1)
    assert sent == ["clear_kv_cache", "release_memory"]


def test_sleep_level_2_still_releases_the_weights_on_the_rl_runner():
    sent = []
    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine.config = SimpleNamespace(enable_sleep_mode=False)
    engine.core_mgr = SimpleNamespace(
        broadcast_utility_command_sync=lambda cmd, **kw: sent.append((cmd, kw))
    )

    engine.sleep(level=2)

    assert sent[-1] == ("release_memory", {"tags": ["weights"]})
