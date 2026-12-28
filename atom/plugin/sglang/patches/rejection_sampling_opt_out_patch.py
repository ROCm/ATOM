# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Default-off opt-out from SGLang's automatic HIP EAGLE rejection sampling.

SGLang verifies an EAGLE batch greedily when all of its requests are greedy
(temperature 0 or top-k 1); see ``eagle_utils._verify_uses_greedy``. On HIP,
``_handle_eagle_family`` also turns ``speculative_use_rejection_sampling`` on
at startup when ``_should_auto_enable_hip_rejection_sampling`` passes (EAGLE
with top-k 1, no token map, default accept thresholds, not deterministic), so
that sampled requests keep their temperature/top-p semantics. With
ATOM_SGLANG_DISABLE_REJECTION_SAMPLING=1 that auto-enable is skipped, and
requests that ask for sampling are verified greedily too: their temperature,
top-p, top-k and min-p are not applied during verification. Restart the
server after changing the variable.

The hook installs only on the plugin's ``SUPPORTED_SGLANG_VERSIONS``. It is
temporary: https://github.com/sgl-project/sglang/issues/56971 asks SGLang to
honour an explicit ``speculative_use_rejection_sampling=False``. Delete this
module once the plugin's SGLang supports that.
"""

import importlib
import inspect
import logging

from atom.plugin.sglang.patches.sglang_version_guard import (
    missing_source_needles,
    refuse_unsupported_sglang,
)

_ENV = "ATOM_SGLANG_DISABLE_REJECTION_SAMPLING"
_MODULE = "sglang.srt.arg_groups.speculative_hook"
_AUTO = _MODULE + "._should_auto_enable_hip_rejection_sampling"
_HANDLE = _MODULE + ".handle_speculative_decoding"
# The predicate this hook overrides must still be the HIP auto-enable gate.
_AUTO_NEEDLES = ("is_hip", "use_rejection_sampling")
logger = logging.getLogger(__name__)


def _reject_conflicts(cfg):
    for field in (
        "speculative_use_rejection_sampling",
        "speculative_use_block_verification",
    ):
        if getattr(cfg, field):
            raise ValueError(f"{_ENV}=1 conflicts with {field}=True.")


def _disable_auto_enable(original_fn, **kwargs):
    # Keep signature validation even though this arm intentionally skips the
    # original predicate. An upstream call-site change must not go unnoticed.
    inspect.signature(original_fn).bind(**kwargs)
    return False


def _resolve_without_rejection(original_fn, server_args):
    from sglang.srt.arg_groups.overrides import resolved_view, resolving_view

    _reject_conflicts(server_args)
    _reject_conflicts(resolving_view(server_args))
    result = original_fn(server_args)
    # declare_resolution writes a stash, not the raw dataclass. Inspect the
    # effective view, including already-resolved parent/child argument copies.
    _reject_conflicts(resolved_view(server_args))
    logger.info(
        "%s=1: resolved rejection sampling=False, block verification=False.",
        _ENV,
    )
    return result


def register_rejection_sampling_opt_out():
    from atom.utils import envs

    if not envs.ATOM_SGLANG_DISABLE_REJECTION_SAMPLING:
        return False

    # Plugin registration and apply_hooks catch Exception and merely log it.
    # An explicitly requested but incompatible opt-out must abort startup.
    try:
        refuse_unsupported_sglang(f"{_ENV}=1")
        registry_module = importlib.import_module("sglang.srt.plugins.hook_registry")
        overrides = importlib.import_module("sglang.srt.arg_groups.overrides")
        for name in ("resolved_view", "resolving_view"):
            inspect.signature(getattr(overrides, name)).bind(object())
        registry = registry_module.HookRegistry
        around = registry_module.HookType.AROUND
        desired = ((_AUTO, _disable_auto_enable), (_HANDLE, _resolve_without_rejection))
        if all(
            len(registry._hooks.get(target, ())) == 1
            and registry._hooks[target][0][:2] == (around, hook)
            for target, hook in desired
        ):
            return True
        if any(
            target in registry._patched or registry._hooks.get(target)
            for target, _ in desired
        ):
            raise RuntimeError("Conflicting or partially installed rejection hooks")

        module = importlib.import_module(_MODULE)
        for target, _ in desired:
            if not inspect.isfunction(getattr(module, target.rsplit(".", 1)[1], None)):
                raise RuntimeError(f"Missing hook target: {target}")
        missing = missing_source_needles(
            module._should_auto_enable_hip_rejection_sampling, _AUTO_NEEDLES
        )
        if missing is None or missing:
            raise RuntimeError(
                f"{_AUTO} no longer looks like the HIP auto-enable gate "
                f"(missing {missing or 'its source'})"
            )
        for target, hook in desired:
            registry.register(target, hook, around)
    except Exception as exc:
        raise SystemExit(f"Cannot install requested {_ENV}=1: {exc}") from exc
    return True
