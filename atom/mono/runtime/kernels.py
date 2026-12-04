# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A mono build key's builder and argument list, bound once.

Every mono kernel module keys its builds by a frozen dataclass (``AttnPreBuild``,
``K2Build``, ``LmHeadBuild`` ...) and declares, on its builder, which key type it
builds and with which ``KernelAbi`` (``@builds(XxxBuild, ABI)``). From a key
alone, ``launcher(key)`` is its launcher (built once a key, then held) and
``abi(key)`` the arguments it takes: no caller pairs a launcher with an ABI by
hand. A key whose type no module registered is an error, never a default.
"""

import functools
from collections.abc import Callable

from atom.mono.runtime.abi import KernelAbi

# key type -> (its builder, its ABI)
_BINDINGS: dict[type, tuple[Callable, KernelAbi]] = {}


def builds(key_type: type, abi_of_key: KernelAbi):
    """Register the decorated builder as the one that builds ``key_type``'s
    keys, whose launchers take ``abi_of_key``; returns the builder unchanged.
    A key type registers once."""

    def register(builder: Callable) -> Callable:
        if key_type in _BINDINGS:
            raise ValueError(f"{key_type.__qualname__} already has a builder")
        _BINDINGS[key_type] = (builder, abi_of_key)
        return builder

    return register


def _binding(key) -> tuple[Callable, KernelAbi]:
    binding = _BINDINGS.get(type(key))
    if binding is None:
        raise TypeError(
            f"no mono kernel builder registered for {type(key).__qualname__}"
        )
    return binding


@functools.cache
def launcher(key):
    """``key``'s launcher, built on its first call and held after."""
    builder, _ = _binding(key)
    return builder(key)


def abi(key) -> KernelAbi:
    """The arguments ``key``'s launcher takes."""
    return _binding(key)[1]
