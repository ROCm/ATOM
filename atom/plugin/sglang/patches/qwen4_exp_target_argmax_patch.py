# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Use AITER for Qwen4Exp's greedy EAGLE target selection on gfx942.

SGLang exposes a function hook, not an inner argmax hook. Run its unchanged
EAGLE body with a private torch view; keep all other globals live so later
verify-kernel hooks remain effective. No process-global torch binding changes.
"""

import dis
import hashlib
import inspect
import logging
import sys
from functools import partial
from pathlib import Path
from types import CodeType, FunctionType

import torch

from atom.plugin.sglang.patches import qwen4_exp_rocm_patch

logger = logging.getLogger(__name__)
_TARGET = "sglang.srt.speculative.eagle_utils.eagle_sample"
# Audited eagle_sample from SGLang v0.5.23. Against v0.5.22 the signature,
# defaults and both greedy `torch.argmax(next_token_logits, dim=-1)` sites are
# unchanged; the only difference is that the in-function imports of
# chain_speculative_sampling_triton, tree_speculative_sampling_target_only and
# top_k/top_p_renorm_prob moved to module-level globals, which the private
# globals forward read-only (no STORE_GLOBAL).
# On SGLang upgrades, manually review the function body, globals and hook contract
# before updating this pin; changing only the hash is not a compatibility check.
# Unknown bodies fall back to upstream. For the optional local source test, point
# ATOM_TEST_SGLANG_EAGLE_SOURCE at that version's eagle_utils.py and run
# test_supported_sglang_eagle_body_matches_pin.
# TODO(ROCm/ATOM#4030): replace this bridge with a HIP route in
# sglang.kernels.ops.sampling.argmax once SGLANG_REF includes it.
# Upstream route: https://github.com/sgl-project/sglang/pull/52766
_EAGLE_SOURCE_SHA256 = (
    "b497c62acadc5e7105795ba587b99276fecbb8cbe79e4a79ed975e1e1123147b"
)
_registered = False


def greedy_target_ids(logits, dim=-1, *, _topk_select):
    """Preserve torch.argmax's int64 IDs, including lowest-index ties and NaNs."""
    if (
        dim != -1
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.shape[0] == 0
        or not 0 < logits.shape[1] < 2**31
        or not logits.is_contiguous()
    ):
        return torch.argmax(logits, dim=dim)

    return _topk_select(logits, 1, tie="low")[1].view(-1).to(torch.int64)


class _EagleTorch:
    def __getattr__(self, name):
        return getattr(torch, name)


class _EagleGlobals(dict):
    """CPython LOAD_GLOBAL reads the original module rather than a snapshot."""

    def __init__(self, original):
        super().__init__(__builtins__=original.__builtins__)
        self.source = original.__globals__
        self.torch_view = _EagleTorch()

    def __getitem__(self, name):
        if name == "torch":
            return self.torch_view
        return self.source[name]


def _writes_module_globals(code):
    """Private globals forward reads only, including in nested code objects."""
    return any(
        instruction.opname in {"STORE_GLOBAL", "DELETE_GLOBAL"}
        for instruction in dis.get_instructions(code)
    ) or any(
        _writes_module_globals(value)
        for value in code.co_consts
        if isinstance(value, CodeType)
    )


def _specialize_eagle_sample(original):
    """Bind the audited original code once, without copying the verify algorithm."""
    if (
        not isinstance(original, FunctionType)
        or original.__closure__
        or "__wrapped__" in original.__dict__
        or "__signature__" in original.__dict__
        or original.__defaults__ != (None, None)
        or original.__kwdefaults__
        != {"watermark_state": None, "watermark_full_mask": True}
        or original.__globals__.get("torch") is not torch
    ):
        return None
    try:
        source = inspect.getsource(original)
        if hashlib.sha256(source.encode()).hexdigest() != _EAGLE_SOURCE_SHA256:
            return None
        module = compile(
            Path(original.__code__.co_filename).read_text(encoding="utf-8"),
            original.__code__.co_filename,
            "exec",
            dont_inherit=True,
            optimize=sys.flags.optimize,
        )
        expected = next(
            code
            for code in module.co_consts
            if isinstance(code, CodeType) and code.co_name == "eagle_sample"
        )
        if original.__code__ != expected or _writes_module_globals(expected):
            return None
    except (OSError, TypeError, SyntaxError, StopIteration):
        return None
    private = FunctionType(
        original.__code__,
        _EagleGlobals(original),
        original.__name__,
        original.__defaults__,
    )
    private.__kwdefaults__ = original.__kwdefaults__.copy()
    return private


def register_qwen4_exp_target_argmax():
    """Register during load_plugins, before apply_hooks and model recognition."""
    global _registered
    if _registered:
        return
    try:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        from sglang.srt.speculative import eagle_utils
    except ImportError:
        logger.warning(
            "Qwen4Exp target argmax: SGLang hooks unavailable; using upstream"
        )
        return
    _registered = True
    if not getattr(eagle_utils, "_is_hip", False):
        return
    original = getattr(eagle_utils, "eagle_sample", None)
    patched = getattr(HookRegistry, "_patched", None)
    hooks = getattr(HookRegistry, "_hooks", None)
    if patched is None or hooks is None:
        logger.warning("Qwen4Exp target argmax: hook state unavailable; using upstream")
        return
    if _TARGET in patched or hooks.get(_TARGET):
        logger.warning("Qwen4Exp target argmax: existing EAGLE hook; using upstream")
        return
    private = _specialize_eagle_sample(original)
    if private is None:
        logger.warning("Qwen4Exp target argmax: unaudited EAGLE body; using upstream")
        return
    warned = False
    resolved = False
    supported = False

    def around(current, verify_input, batch, logits_output, *args, **kwargs):
        nonlocal warned, resolved, supported
        if current is not original or current.__code__ is not private.__code__:
            if not warned:
                logger.warning(
                    "Qwen4Exp target argmax: EAGLE hook changed; using upstream"
                )
                warned = True
            return current(verify_input, batch, logits_output, *args, **kwargs)
        if (
            not qwen4_exp_rocm_patch._qwen4_exp_loaded
            or batch.forward_mode.is_idle()
            or not batch.sampling_info.is_all_greedy
            or verify_input.tree_topk != 1
        ):
            return current(verify_input, batch, logits_output, *args, **kwargs)
        if not resolved:
            # Registration can run without a GPU; live verification has device
            # logits. Resolve once here, then bypass the private body on
            # unsupported architectures.
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            supported = arch == "gfx942"
            if supported:
                from aiter import topk_select

                private.__globals__.torch_view.argmax = partial(
                    greedy_target_ids, _topk_select=topk_select
                )
            resolved = True
            logger.info(
                "Qwen4Exp greedy target argmax: arch=%s; path=%s",
                arch,
                "AITER topk_select" if supported else "upstream torch.argmax",
            )
        if not supported:
            return current(verify_input, batch, logits_output, *args, **kwargs)
        # This branch necessarily sets target_predict in the normal greedy
        # path. The later simulated non-greedy bonus argmax is never reached.
        return private(verify_input, batch, logits_output, *args, **kwargs)

    HookRegistry.register(_TARGET, around, HookType.AROUND)
    logger.info("Registered Qwen4Exp greedy target argmax hook (AITER on gfx942 only)")
