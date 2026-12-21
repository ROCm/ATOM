# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A mono build key's builder and argument list, bound once.

Every mono kernel module keys its builds by a frozen dataclass (``AttnPreBuild``,
``K2Build``, ``LmHeadBuild`` ...) and declares, on its builder, which key type it
builds and with which ``KernelAbi`` (``@builds(XxxBuild, ABI)``), or, for a key
type whose builds take different arguments, the function of a key that names
its ``KernelAbi`` (``@builds(K2Build, AbiOfKey(abi_for))``). From a key
alone, ``launcher(key)`` is its launcher (built once a key, then held) and
``abi(key)`` the arguments it takes: no caller pairs a launcher with an ABI by
hand. A key whose type no module registered is an error, never a default.
"""

import functools
from collections.abc import Callable

from atom.mono.runtime.abi import KernelAbi


class AbiOfKey:
    """A key type's ABI that differs between its keys: ``of_key(key)``."""

    def __init__(self, of_key: Callable) -> None:
        self.of_key = of_key


# key type -> (its builder, its ABI or ``AbiOfKey``)
_BINDINGS: dict[type, tuple[Callable, KernelAbi | AbiOfKey]] = {}


def builds(key_type: type, abi_of_key: KernelAbi | AbiOfKey):
    """Register the decorated builder as the one that builds ``key_type``'s
    keys, whose launchers take ``abi_of_key``: one ``KernelAbi``, or an
    ``AbiOfKey`` naming each key's. Returns the builder unchanged. A key type
    registers once."""

    def register(builder: Callable) -> Callable:
        if key_type in _BINDINGS:
            raise ValueError(f"{key_type.__qualname__} already has a builder")
        _BINDINGS[key_type] = (builder, abi_of_key)
        return builder

    return register


def _binding(key) -> tuple[Callable, KernelAbi | AbiOfKey]:
    binding = _BINDINGS.get(type(key))
    if binding is None:
        raise TypeError(
            f"no mono kernel builder registered for {type(key).__qualname__}"
        )
    return binding


def build(key):
    """``key``'s launcher, built afresh (its registered builder's): an AOT
    build's (``aot_keys``), which holds its own."""
    builder, _ = _binding(key)
    return builder(key)


@functools.cache
def launcher(key):
    """``key``'s launcher, built on its first call and held after."""
    return build(key)


def abi(key) -> KernelAbi:
    """The arguments ``key``'s launcher takes."""
    abi_of_key = _binding(key)[1]
    if isinstance(abi_of_key, AbiOfKey):
        return abi_of_key.of_key(key)
    return abi_of_key
