# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Framework code the offline probe runs, named as ``"package.module:attr"`` strings.

Strings, because the probes run them again in each torchrun process, and the cache
key records each one's source (``identity``). Two kinds: rollout prepare hooks (below)
and the trainer's ``TrainerModelFactory`` (``build_plan(trainer_factory=...)``).

An RL framework patches its rollout engine before the engine loads weights (verl's
``apply_vllm_quant_patches``, Lumen-RL's ``apply_vllm_fp8_per_block_patches``). The probe
must load through the same patched engine, or its maps describe a layout the job never
has. A framework passes those functions to ``build_plan(rollout_prepare=...)`` as
``"package.module:function"`` strings. Each takes no arguments.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import sys
from collections.abc import Callable, Sequence

_applied: set[str] = set()


def resolve(hook: str) -> Callable[[], object]:
    """The object ``"module:attr"`` names."""
    module, _, attr = hook.partition(":")
    if not module or not attr:
        raise ValueError(f"{hook!r} must be 'module:function'")
    return getattr(importlib.import_module(module), attr)


def apply(hooks: Sequence[str]) -> None:
    """Call each hook once per process, in order. Patches usually wrap engine functions,
    and calling one twice would wrap them twice."""
    for hook in hooks:
        if hook not in _applied:
            resolve(hook)()
            _applied.add(hook)


def identity(hooks: Sequence[str]) -> list[dict]:
    """What the cache key records for ``hooks``: each hook, a hash of the source file that
    defines it, and its top-level package's version. Code the hook calls in other files is
    not hashed; a framework that patches from several files should bump its version."""
    out = []
    for hook in hooks:
        fn = resolve(hook)
        path = inspect.getsourcefile(fn)
        with open(path, "rb") as f:
            source = hashlib.sha1(f.read()).hexdigest()
        top = sys.modules.get(hook.split(".", 1)[0].split(":", 1)[0])
        out.append(
            {
                "hook": hook,
                "source": source,
                "version": getattr(top, "__version__", None),
            }
        )
    return out
