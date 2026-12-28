# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Cache-invalidation counter for per-module FP8 weight copies.

A module that keeps a quantized copy of its weights stores it under one
attribute of its ``__dict__`` together with the generation it was built in.
``optimizer.step()`` bumps the generation, so every stored copy is stale and
dropped at once: each holds a full, unsharded copy of its weight, and rollout
must not run next to them.
"""

from __future__ import annotations

import threading
import weakref


class WeightGeneration:
    """One generation counter, the modules holding entries, and the optimizer hook.

    ``attr`` is the ``__dict__`` key under which owners keep ``(generation, ...)``.
    Owners are held weakly, so tracking a module does not keep it alive. A lock
    covers ``track`` and ``bump``: the autograd engine can re-run a forward
    (activation recompute) on its own thread, and iterating the owner set while
    another thread adds to it raises ``RuntimeError``.
    """

    def __init__(self, attr: str) -> None:
        self.attr = attr
        self.value = 0
        self.owners: weakref.WeakSet = weakref.WeakSet()
        self._hook = None
        self._lock = threading.Lock()

    def bump(self, *_args, **_kwargs) -> None:
        """Invalidate every entry and free it. Signature fits an optimizer post-hook."""
        with self._lock:
            self.value += 1
            for owner in list(self.owners):
                owner.__dict__.pop(self.attr, None)
            self.owners.clear()

    def ensure_hook(self) -> None:
        """Register :meth:`bump` after every ``optimizer.step()``, once."""
        with self._lock:
            if self._hook is None:
                from torch.optim.optimizer import register_optimizer_step_post_hook

                self._hook = register_optimizer_step_post_hook(self.bump)

    def track(self, owner) -> None:
        """Remember ``owner`` so the next :meth:`bump` can drop its entry."""
        with self._lock:
            self.owners.add(owner)
