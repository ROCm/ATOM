# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Controlled, default-off rejection opt-out for SGLang HIP EAGLE.

Supports the v0.5.22 source at baa9befa381511cd4d56f83980951e5a45fffc6d;
the source and live-function checks below reject other implementations.
Set ATOM_SGLANG_DISABLE_REJECTION_SAMPLING=1 before starting the server; a restart
is required. This can select greedy verification and changes temperature/top-p
sampling semantics. SGLang source stays unchanged.
"""

import hashlib
import importlib
import inspect
import logging
import sys
from pathlib import Path

_ENV = "ATOM_SGLANG_DISABLE_REJECTION_SAMPLING"
_MODULE = "sglang.srt.arg_groups.speculative_hook"
_AUTO = _MODULE + "._should_auto_enable_hip_rejection_sampling"
_HANDLE = _MODULE + ".handle_speculative_decoding"
_SOURCE_SHA256 = "8a9a3da01a9e800c99f7330cbb85135fb261e1e136b3c7a53a2b29522e71a3c5"
_REGISTRY_SHA256 = "0144d8c3e5ee294322894f88b8ad3bd49edad15c124650e4e834d0366815dc7d"
_OVERRIDES_SHA256 = "df96b411469e6177ae97372d5ae1ccb88ca0056403b505421d41bd2aa2652de5"
_FLAGS = (
    "--speculative-use-rejection-sampling",
    "--speculative-use-block-verification",
)
logger = logging.getLogger(__name__)


def _reject_conflicts(cfg, *, check_cli=False):
    if check_cli:
        for arg in sys.argv[1:]:
            if arg.split("=", 1)[0] in _FLAGS:
                raise ValueError(f"{_ENV}=1 conflicts with explicit {arg}.")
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

    _reject_conflicts(server_args, check_cli=True)
    _reject_conflicts(resolving_view(server_args))
    result = original_fn(server_args)
    # declare_resolution writes a stash, not the raw dataclass. Inspect the
    # effective view, including already-resolved parent/child argument copies.
    _reject_conflicts(resolved_view(server_args))
    logger.info(
        "%s=1: resolved rejection sampling=False, block verification=False; "
        "HIP EAGLE may now use greedy verification.",
        _ENV,
    )
    return result


def _check_source(module, expected_sha):
    path = Path(module.__file__)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_sha:
        raise RuntimeError(f"Unsupported frozen source: {path}")
    return source


def register_rejection_sampling_opt_out():
    from atom.utils import envs

    try:
        enabled = envs.ATOM_SGLANG_DISABLE_REJECTION_SAMPLING
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not enabled:
        return False

    # Plugin registration and apply_hooks catch Exception and merely log it.
    # An explicitly requested but incompatible opt-out must abort startup.
    try:
        registry_module = importlib.import_module("sglang.srt.plugins.hook_registry")
        _check_source(registry_module, _REGISTRY_SHA256)
        overrides = importlib.import_module("sglang.srt.arg_groups.overrides")
        _check_source(overrides, _OVERRIDES_SHA256)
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
        source = _check_source(module, _SOURCE_SHA256)
        # Bind live functions to the pinned source, not just their on-disk file.
        compiled = compile(source, module.__file__, "exec", dont_inherit=True)
        code_by_name = {
            item.co_name: item for item in compiled.co_consts if inspect.iscode(item)
        }
        for target, _ in desired:
            name = target.rsplit(".", 1)[1]
            function = getattr(module, name)
            if (
                not inspect.isfunction(function)
                or function.__code__ != code_by_name[name]
            ):
                raise RuntimeError(
                    f"Live function differs from pinned source: {target}"
                )
        for target, hook in desired:
            registry.register(target, hook, around)
    except Exception as exc:
        raise SystemExit(f"Cannot install requested {_ENV}=1: {exc}") from exc
    return True
