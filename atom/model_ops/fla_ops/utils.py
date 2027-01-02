# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
import contextlib
import functools
import logging
import os
from collections.abc import Callable
from enum import Enum
from typing import Any

import torch
import triton
from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes

logger = logging.getLogger(__name__)

COMPILER_MODE = os.getenv("FLA_COMPILER_MODE") == "1"
FLA_CI_ENV = os.getenv("FLA_CI_ENV") == "1"
FLA_GDN_FIX_BT = os.getenv("FLA_GDN_FIX_BT", "0") == "1"

SUPPRESS_LEVEL = int(os.getenv("GDN_RECOMPUTE_SUPPRESS_LEVEL", "0"))


def tensor_cache(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches the most recent results of a function with tensor inputs.

    This decorator will store the output of the decorated function for the most recent set of input tensors.
    The cache is limited to a fixed size (default is 4). When the cache is full, the oldest entry will be removed.

    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. It should take tensor inputs and return tensor outputs.

    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of the input function with single-entry caching.
    """

    cache_entries: tuple[tuple | None, dict | None, Any] = []
    cache_size = 8

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_entries, cache_size
        for i, entry in enumerate(cache_entries):
            last_args, last_kwargs, last_result = entry
            if (
                len(args) == len(last_args)
                and len(kwargs) == len(last_kwargs)
                and all(a is b for a, b in zip(args, last_args))
                and all(
                    k in last_kwargs and v is last_kwargs[k] for k, v in kwargs.items()
                )
            ):
                cache_entries = (
                    cache_entries[:i]
                    + cache_entries[i + 1 :]
                    + [(args, kwargs, last_result)]
                )
                return last_result

        result = fn(*args, **kwargs)

        if len(cache_entries) >= cache_size:
            cache_entries = cache_entries[1:]
        cache_entries.append((args, kwargs, result))
        return result

    return wrapper


def input_guard(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (
            i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args
        )
        contiguous_kwargs = {
            k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
            for k, v in kwargs.items()
        }

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = torch.cuda.device(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper


# ATOM runs on ROCm alone, so the vendor is fixed rather than asked of a
# device.
is_amd = True
is_nvidia_hopper = False
use_cuda_graph = False
is_gather_supported = hasattr(triton.language, "gather")
is_tma_supported = False

# Validated AMD RDNA4 Wave32 architectures for FLA/GDN Wave32 launch configs.
# Checked via a single SSOT helper that short-circuits on get_gfx_runtime()
# (pure rocminfo, no HIP context init) BEFORE querying torch.cuda so CDNA
# multi-GPU workers remain 100% fork-safe at module import time.
_VALIDATED_AMD_WAVE32_ARCHS = frozenset({"gfx1201"})
_IS_VALIDATED_AMD_WAVE32: bool | None = None


def is_validated_amd_wave32() -> bool:
    """Return True iff the active GPU is a validated AMD RDNA4 Wave32 device."""
    global _IS_VALIDATED_AMD_WAVE32
    if _IS_VALIDATED_AMD_WAVE32 is None:
        import subprocess

        try:
            if (
                not is_amd
                or get_gfx_runtime() not in _VALIDATED_AMD_WAVE32_ARCHS
                or not torch.cuda.is_available()
            ):
                _IS_VALIDATED_AMD_WAVE32 = False
            else:
                dev = torch.cuda.current_device()
                _IS_VALIDATED_AMD_WAVE32 = (
                    torch.cuda.get_device_properties(dev).warp_size == 32
                )
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError):
            _IS_VALIDATED_AMD_WAVE32 = False
    return _IS_VALIDATED_AMD_WAVE32


class Backend(Enum):
    ADA = 101376  # RTX 4090
    AMPERE = 166912  # A100
    HOPPER = 232448  # H100
    DEFAULT = 102400  # Default

    @classmethod
    def get_shared_memory(cls, arch: str) -> int:
        try:
            return cls[arch.upper()].value
        except KeyError:
            return cls.DEFAULT.value


@functools.cache
def check_shared_mem(arch: str = "none") -> bool:
    lds_bytes = get_lds_capacity_bytes(get_gfx_runtime())
    return lds_bytes >= Backend.get_shared_memory(arch)
