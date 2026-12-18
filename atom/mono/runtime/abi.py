# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A kernel's argument list, named once.

A FlyDSL kernel and its launcher each spell out their positional parameters, and
the host passes them by position: an argument out of order is a pointer read as
another, silently. ``KernelAbi`` is the one list of names; the build checks the
kernel's and the launcher's parameters against it, and the host packs by name.
"""

import inspect
from dataclasses import dataclass


def python_signature(fn) -> inspect.Signature:
    """The signature of a ``@flyc.kernel`` / ``@flyc.jit`` object's Python
    function (FlyDSL keeps it as ``_func`` / ``func``)."""
    py = getattr(fn, "func", None) or getattr(fn, "_func", None)
    if py is None:
        raise TypeError(f"no Python function behind {fn!r}")
    return inspect.signature(py)


def kernarg_fields(signature: inspect.Signature) -> dict[str, tuple[int, bool]]:
    """Each parameter's (byte offset in the kernel's argument segment, wide):
    from its annotation, an ``Int64`` 8 bytes (wide), an ``Int32`` or a
    ``Float32`` 4, each aligned to its size, in order
    (``kernargs.kernarg_load``)."""
    out, at = {}, 0
    for name, param in signature.parameters.items():
        size = {"Int64": 8, "Int32": 4, "Float32": 4}[
            getattr(param.annotation, "__name__", param.annotation)
        ]
        at = -(-at // size) * size
        out[name] = (at, size == 8)
        at += size
    return out


def _python_params(fn) -> tuple[str, ...]:
    """Parameter names of ``python_signature``'s."""
    return tuple(python_signature(fn).parameters)


@dataclass(frozen=True)
class KernelAbi:
    names: tuple[str, ...]

    @classmethod
    def of_launcher(cls, launcher) -> "KernelAbi":
        """The names a ``@flyc.jit`` launcher's own parameters spell, its
        ``stream`` last (a kernel without an ABI of its own)."""
        names = _python_params(launcher)
        if names[-1:] != ("stream",):
            raise TypeError(f"launcher parameters {names} do not end with stream")
        return cls(names[:-1])

    def check(self, kernel, launcher) -> None:
        """The kernel takes exactly ``names``; the launcher too, then ``stream``."""
        got = _python_params(kernel)
        if got != self.names:
            raise TypeError(f"kernel parameters {got} != ABI {self.names}")
        got = _python_params(launcher)
        if got != (*self.names, "stream"):
            raise TypeError(f"launcher parameters {got} != ABI {self.names} + stream")

    def pack(self, values: dict) -> list:
        """``values`` (every name, nothing else) in ABI order."""
        try:
            if len(values) == len(self.names):
                return [values[n] for n in self.names]
        except KeyError:
            pass
        extra = sorted(set(values) - set(self.names))
        missing = sorted(set(self.names) - set(values))
        raise TypeError(f"ABI mismatch: missing {missing}, unexpected {extra}")

    def zeros(self) -> list:
        """Every argument 0: what a compile-only call passes."""
        return [0] * len(self.names)
