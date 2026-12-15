# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`runner_hooks`: the runner and the config reach a MoE backend's runtime
state only through it; a backend without a module is a no-op."""

import sys
import types
from types import SimpleNamespace

from atom.model_engine import runner_hooks


def _backend(monkeypatch, calls, hook=True):
    module = types.ModuleType("fake_backend")
    module.validate_config = lambda config: calls.append(("validate", config))

    class Hook:
        def before_step(self, running_tokens):
            calls.append(("before_step", running_tokens))

        def begin_warmup(self):
            calls.append(("begin_warmup",))

        def after_warmup(self, stage=None):
            calls.append(("after_warmup", stage))

        def close(self):
            calls.append(("close",))

    module.runner_hook = lambda model, config: Hook() if hook else None
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(runner_hooks._BACKEND_MODULES, "fake", module.__name__)


def test_calls_reach_the_backend_of_the_config(monkeypatch):
    calls = []
    _backend(monkeypatch, calls)
    config = SimpleNamespace(moe_backend="fake")
    runner_hooks.validate_config(config)
    hooks = runner_hooks.RunnerHooks(object(), config)
    hooks.begin_warmup()
    hooks.before_step(7)
    hooks.after_warmup()
    hooks.after_warmup("capture")
    hooks.close()
    assert calls == [
        ("validate", config),
        ("begin_warmup",),
        ("before_step", 7),
        ("after_warmup", None),
        ("after_warmup", "capture"),
        ("close",),
    ]


def test_no_backend_or_no_hook_is_a_no_op(monkeypatch):
    calls = []
    _backend(monkeypatch, calls, hook=False)
    for backend in ("standard", "fake"):
        hooks = runner_hooks.RunnerHooks(object(), SimpleNamespace(moe_backend=backend))
        hooks.before_step(1)
        hooks.begin_warmup()
        hooks.after_warmup()
        hooks.close()
    runner_hooks.validate_config(SimpleNamespace(moe_backend="standard"))
    assert calls == []
