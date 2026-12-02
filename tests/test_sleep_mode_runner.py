# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sleep / wake on the serving runner (``enable_sleep_mode``).

``AsyncLLMEngine.sleep`` / ``wake_up`` run ``release_memory`` / ``resume_memory`` /
``clear_kv_cache`` on every runner; those are ``MemoryManagerMixin``'s and only the RL
runner had them (and that runner switches V4.1 mono decode off). The flag selects a
runner with the memory manager and nothing else.
"""

import queue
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


# -- with the weight-cache daemon (ATOM_PRELOAD) ------------------------------------


def _launch(**fields):
    base = {
        "runner_qualname": DEFAULT,
        "eplb_enable": False,
        "fake_eplb": False,
        "online_quant_config": None,
        "pipeline_parallel_size": 1,
        "sequence_parallel_size": 1,
        "is_multinode_tp": False,
        "parallel_config": SimpleNamespace(
            data_parallel_size=1, data_parallel_size_local=1
        ),
    }
    return SimpleNamespace(**{**base, **fields})


@pytest.mark.parametrize("runner", [DEFAULT, SLEEP])
def test_the_weight_cache_serves_the_runners_that_write_no_weights(runner):
    from atom.model_loader.weight_cache import preload

    assert preload.unsupported(_launch(runner_qualname=runner)) == []


@pytest.mark.parametrize(
    "runner",
    [RLHF, "atom.model_engine.model_runner.RapidServeModelRunner", "my.Runner"],
)
def test_the_weight_cache_still_refuses_a_runner_that_may_write_weights(runner):
    from atom.model_loader.weight_cache import preload

    assert preload.unsupported(_launch(runner_qualname=runner)) == [runner]


class _Runners:
    def __init__(self, reply):
        self.reply = reply

    def utility_rpc(self, method, payload, timeout=300.0):
        return [self.reply(payload, rank) for rank in range(2)]


def _release(reply, tags):
    from atom.model_engine.engine_utility import EngineUtilityHandler

    engine = SimpleNamespace(
        _has_pending_utility=True,
        _is_rl_weights_offloaded=False,
        _weight_sync_fenced=False,
        _rl_weights_inconsistent=False,
        prepare_kv_change=lambda **kw: None,
        prepare_weight_sync=lambda deadline: None,
    )
    out = queue.Queue()
    handler = EngineUtilityHandler(_Runners(reply), out, label="test")
    pending = queue.Queue()
    pending.put_nowait(("release_memory", {"tags": tags}))
    handler.process_queue(pending, engine)
    return engine, out.get_nowait()[1]


def test_a_release_every_rank_refused_leaves_the_engine_serving():
    from atom.model_engine.collective_rpc import RpcResult

    refused = lambda payload, rank: RpcResult(
        payload.request_id,
        rank,
        error="held by the daemon",
        refused_before_writing=True,
    )

    engine, reply = _release(refused, ["weights"])

    assert reply["refused_before_writing"] is True and "daemon" in reply["error"]
    assert (
        not engine._is_rl_weights_offloaded
    ), "nothing was released: nothing to resume"


def test_a_release_that_failed_on_a_rank_still_holds_the_engine():
    from atom.model_engine.collective_rpc import RpcResult

    def failed(payload, rank):
        return RpcResult(payload.request_id, rank, error="boom")

    engine, reply = _release(failed, ["weights"])

    assert "refused_before_writing" not in reply
    assert (
        engine._is_rl_weights_offloaded
    ), "a rank may have released: held until resumed"


class TestSleepRunner:
    @pytest.fixture(scope="class")
    def runner_class(self):
        pytest.importorskip("aiter", reason="the runner module reaches AITER")
        try:
            from atom.rollout.model_runner_ext import SleepModelRunner
        except Exception as exc:  # noqa: BLE001 - the GPU stack fails in many ways
            pytest.skip(f"needs a GPU stack: {type(exc).__name__}")
        return SleepModelRunner

    @pytest.mark.parametrize("tags", [None, ["weights"], ["weights", "kv_cache"]])
    def test_it_refuses_to_release_weights_a_daemon_holds(self, runner_class, tags):
        from atom.model_engine.collective_rpc import MemoryReleaseRefused

        runner = runner_class.__new__(runner_class)
        runner._weights_held_by_daemon = True

        with pytest.raises(MemoryReleaseRefused, match="weight-cache daemon"):
            runner.release_memory(tags)

    def test_the_kv_pool_is_released_with_a_daemon(self, runner_class, monkeypatch):
        from atom.rollout.memory_manager import MemoryManagerMixin

        released = []
        monkeypatch.setattr(
            MemoryManagerMixin,
            "release_memory",
            lambda self, tags=None: released.append(tags)
            or {"weights_discarded": False},
        )
        runner = runner_class.__new__(runner_class)
        runner._weights_held_by_daemon = True

        runner.release_memory(["kv_cache"])

        assert released == [["kv_cache"]]

    def test_without_a_daemon_it_releases_what_it_is_asked(
        self, runner_class, monkeypatch
    ):
        from atom.rollout.memory_manager import MemoryManagerMixin

        released = []
        monkeypatch.setattr(
            MemoryManagerMixin,
            "release_memory",
            lambda self, tags=None: released.append(tags)
            or {"weights_discarded": True},
        )
        runner = runner_class.__new__(runner_class)
        runner._weights_held_by_daemon = False

        runner.release_memory(["weights"])

        assert released == [["weights"]]


def test_the_flag_makes_create_engine_build_the_engine_that_can_sleep(monkeypatch):
    with stubbed_aiter():
        from atom.model_engine import arg_utils
    built = []

    class _Engine:
        def __init__(self, model, **kwargs):
            built.append((type(self).__name__, model, kwargs.get("enable_sleep_mode")))

    monkeypatch.setattr(arg_utils, "LLMEngine", type("LLMEngine", (_Engine,), {}))
    monkeypatch.setattr(
        "atom.rollout.async_engine.AsyncLLMEngine",
        type("AsyncLLMEngine", (_Engine,), {}),
    )
    monkeypatch.setattr(
        arg_utils.EngineArgs,
        "_get_engine_kwargs",
        lambda self: {"enable_sleep_mode": self.enable_sleep_mode},
    )

    with stubbed_aiter():
        arg_utils.EngineArgs(model="m").create_engine()
        arg_utils.EngineArgs(model="m", enable_sleep_mode=True).create_engine()

    assert built == [("LLMEngine", "m", False), ("AsyncLLMEngine", "m", True)]
