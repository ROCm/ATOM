# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""roctx ranges for ``stage_marker``, recorded by RTL and rocprofiler-sdk.

When RTL is preloaded its roctx shim provides the symbols process-wide, so
they're looked up in the global namespace first, then in ROCm's libroctx64.
"""

from __future__ import annotations

import ctypes
from typing import Any

# Where roctxRangePushA and roctxRangePop are looked for, in order. None is
# the process's global namespace, which a preloaded library is part of.
LIBRARY_CANDIDATES: tuple[str | None, ...] = (
    None,
    "libroctx64.so",
    "libroctx64.so.4",
    "/opt/rocm/lib/libroctx64.so",
)


class RoctxBackend:
    """Pushes and pops roctx ranges through a loaded library."""

    def __init__(self, library: Any) -> None:
        self._push = library.roctxRangePushA
        self._push.argtypes = [ctypes.c_char_p]
        self._push.restype = ctypes.c_int
        self._pop = library.roctxRangePop
        self._pop.argtypes = []
        self._pop.restype = ctypes.c_int

    def push(self, name: str) -> None:
        """Open a range."""
        self._push(name.encode("utf-8"))

    def pop(self) -> None:
        """Close the innermost range."""
        self._pop()


def load_library(candidates: tuple[str | None, ...] = LIBRARY_CANDIDATES) -> Any:
    """The first candidate that provides both roctx symbols.

    Raises:
        OSError: If none does.
    """
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
            library.roctxRangePushA  # noqa: B018 -- resolve the symbol or fail
            library.roctxRangePop  # noqa: B018
            return library
        except (OSError, AttributeError):
            continue
    raise OSError("no library provides roctxRangePushA and roctxRangePop")


def create_backend() -> RoctxBackend:
    """The backend ``stage_marker`` uses when this module is named."""
    return RoctxBackend(load_library())
