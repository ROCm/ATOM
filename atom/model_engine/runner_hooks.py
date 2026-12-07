# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model-wide runtime state a MoE backend owns, behind backend-agnostic calls.

A ``--moe-backend`` whose kernels keep state across layers (a shared runtime
built after weight processing, told about every step, every warmup and the
teardown) lives in its own module, named below by the backend. That module
may define:

* ``validate_config(config)``: raise for settings the backend cannot serve
  (called while the config is built);
* ``runner_hook(model, config)``: after weight processing, before warmup and
  capture, an object with ``before_step(running_tokens)``, ``begin_warmup()``,
  ``after_warmup(stage=None)`` and ``close()``, or None when it does not apply.

The model runner and the config call only this module.
"""

import importlib

# --moe-backend -> the module that owns its runtime state
_BACKEND_MODULES = {"mega": "atom.model_ops.fused_moe.sp_mega_moe"}


def _backend_module(config):
    path = _BACKEND_MODULES.get(getattr(config, "moe_backend", None))
    return None if path is None else importlib.import_module(path)


def validate_config(config) -> None:
    module = _backend_module(config)
    if module is not None and hasattr(module, "validate_config"):
        module.validate_config(config)


class RunnerHooks:
    """The backend's hook for a loaded model, or nothing: every call a no-op."""

    def __init__(self, model, config):
        module = _backend_module(config)
        make = getattr(module, "runner_hook", None)
        self._hook = None if make is None else make(model, config)

    def before_step(self, running_tokens: int) -> None:
        if self._hook is not None:
            self._hook.before_step(running_tokens)

    def begin_warmup(self) -> None:
        if self._hook is not None:
            self._hook.begin_warmup()

    def after_warmup(self, stage: str | None = None) -> None:
        if self._hook is not None:
            self._hook.after_warmup(stage)

    def close(self) -> None:
        if self._hook is not None:
            self._hook.close()
