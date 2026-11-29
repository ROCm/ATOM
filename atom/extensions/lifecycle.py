# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The model runner's lifecycle events and the model-install step a plugin wraps.

Events (``fn(runner)``, in a model runner, in this order at startup):

- ``post_model_build``: the target and the drafter are built and loaded (before the
  forward buffers and the attention builder exist);
- the model-install step (below);
- ``pre_warmup``: before warmup, and so before the memory profile that sizes the KV
  cache: what a plugin allocates here is counted in it;
- ``pre_capture`` / ``post_capture``: the start and the end of ``capture_cudagraph``
  (each call: the engine's, and a recapture after the graphs were released).

The documented attributes of ``runner``: ``model``, ``drafter`` (None without one;
``drafter.model``), ``device``, ``config``, ``attn_metadata_builder`` (from
``post_model_build`` on).

The model-install step. After the model is built, loaded and wrapped (TBO, sequence
parallel), the runner installs what the model serves a step with (a model's fused
decode, where it has one): ATOM's own step is the *native* install. A plugin wraps
it with ``fn(native_install, model, config, drafter, **kwargs) -> model`` and may
run the native install, replace the model, or return it unchanged. Wrappers nest in
registration order, a later one outside an earlier one. With none registered the
native install is called as it was.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from atom.extensions import api_method, declare_event, register_owner_dropper
from atom.extensions.hooks import HookError

for _event, _doc in (
    (
        "post_model_build",
        "fn(runner): the target and the drafter are built and loaded",
    ),
    ("pre_warmup", "fn(runner): before warmup, and so before the KV sizing"),
    ("pre_capture", "fn(runner): the start of capture_cudagraph (each call)"),
    ("post_capture", "fn(runner): the end of capture_cudagraph (each call)"),
):
    declare_event(_event, "notify", _doc)

Install = Callable[..., Any]

_wrappers: list[tuple[str, Install]] = []


def add_model_install_wrapper(fn: Install, *, owner: str = "") -> None:
    """`ExtensionAPI.wrap_model_install` for code that has no plugin API object."""
    if not callable(fn):
        raise TypeError(f"model install wrapper is not callable: {fn!r}")
    _wrappers.append((owner, fn))


@api_method
def wrap_model_install(api, fn: Install) -> None:
    """Wrap the model-install step: ``fn(native_install, model, config, drafter,
    **kwargs) -> model``."""
    add_model_install_wrapper(fn, owner=api.name)


def drop_owner(owner: str) -> None:
    _wrappers[:] = [w for w in _wrappers if w[0] != owner]


register_owner_dropper(drop_owner)


def _guarded(owner: str, wrapper: Install, inner: Install) -> Install:
    @functools.wraps(wrapper)
    def call(model, config, drafter, **kwargs):
        try:
            return wrapper(inner, model, config, drafter, **kwargs)
        except HookError:
            raise
        except Exception as error:  # refused with the plugin named
            raise HookError(
                f"plugin {owner or '?'}: model install failed: {error!r}"
            ) from error

    return call


def model_install(native: Install, model, config, drafter, **kwargs):
    """The model to serve with: ``native(model, config, drafter, **kwargs)``
    through the registered wrappers."""
    install = native
    for owner, wrapper in _wrappers:
        install = _guarded(owner, wrapper, install)
    return install(model, config, drafter, **kwargs)


def _reset_for_testing() -> None:
    _wrappers.clear()
