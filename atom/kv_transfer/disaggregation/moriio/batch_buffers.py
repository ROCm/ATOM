# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``IOEngineSession.BatchWrite`` from numpy buffers, off the GIL.

mori binds ``BatchWrite(const std::vector<size_t>&, ...)``. pybind11 fills the
three vectors from Python lists, one int at a time, under the GIL, after the
lists were built from arrays the same way: 0.1-0.2 us a segment, and a push of
400 scattered blocks is 150K segments. Every other thread of the engine, the
one that launches the forward too, stands still for it.

`batch_write` calls the same C++ member function through ctypes, which drops
the GIL first, with vectors that point into the arrays. Same function, same
arguments, no copy. What it takes for granted is checked, or `batch_write`
returns None and the caller hands over lists:

* the signature: the mangled name looked up spells every parameter type;
* the C++ object behind a Python one: asked of pybind11 by C++ type
  (``_pybind11_conduit_v1_``, pybind11 >= 2.12), not read out of the object;
* libstdc++'s ``std::vector`` is ``{begin, end, end of storage}``: pybind11's
  platform ABI id names libstdc++;
* all of it together: the first call of a process is an empty batch, which
  moves nothing and has to report success.

A C++ exception cannot cross ctypes: where pybind11 would raise, this ends the
process. The FABRIC session reports its errors in the status and throws only
when the host is out of memory.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

import numpy as np

logger = logging.getLogger("atom")

_BATCH_WRITE = (
    "_ZN4mori2io15IOEngineSession10BatchWriteE"
    "RKSt6vectorImSaImEES6_S6_PNS0_14TransferStatusEm"
)
_SESSION = b"N4mori2io15IOEngineSessionE"
_STATUS = b"N4mori2io14TransferStatusE"
_TYPE_INFO = b"St9type_info"
_PYBIND_ABI = b"system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1"


class _Vector(ctypes.Structure):
    """A libstdc++ ``std::vector<size_t>`` over memory it does not own. Only
    ever passed by const reference, so nothing frees or grows it."""

    _fields_ = [
        ("begin", ctypes.c_void_p),
        ("end", ctypes.c_void_p),
        ("end_of_storage", ctypes.c_void_p),
    ]


def _vector(values: np.ndarray) -> _Vector:
    start = values.ctypes.data
    end = start + values.nbytes
    return _Vector(start, end, end)


class _BatchWrite:
    """The C++ entry point of the loaded mori; raises when it cannot be used."""

    def __init__(self):
        module = sys.modules["libmori_pybinds"]
        self._status_type = module.TransferStatus
        lib = ctypes.CDLL(module.__file__)
        self._call = getattr(lib, _BATCH_WRITE)
        self._call.restype = None
        self._call.argtypes = [
            ctypes.c_void_p,
            *[ctypes.POINTER(_Vector)] * 3,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        api = ctypes.pythonapi
        new = ctypes.PYFUNCTYPE(
            ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
        )(("PyCapsule_New", api))
        self._name = ctypes.PYFUNCTYPE(ctypes.c_char_p, ctypes.py_object)(
            ("PyCapsule_GetName", api)
        )
        self._pointer = ctypes.PYFUNCTYPE(
            ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
        )(("PyCapsule_GetPointer", api))
        self._types = {
            name: new(
                ctypes.addressof(ctypes.c_char.in_dll(lib, "_ZTI" + name.decode())),
                _TYPE_INFO,
                None,
            )
            for name in (_SESSION, _STATUS)
        }

    def _address(self, obj: Any, cpp_type: bytes) -> int:
        """Address of the ``cpp_type`` behind a pybind11 object, valid while
        ``obj`` lives."""
        capsule = obj._pybind11_conduit_v1_(
            _PYBIND_ABI, self._types[cpp_type], b"raw_pointer_ephemeral"
        )
        if capsule is None or self._name(capsule) != cpp_type:
            raise TypeError(f"{type(obj)!r} is not a {cpp_type!r} of this build")
        return self._pointer(capsule, cpp_type)

    def __call__(self, session: Any, columns: list[np.ndarray], uid: int) -> Any:
        status = self._status_type()
        this = self._address(session, _SESSION)
        out = self._address(status, _STATUS)
        vectors = [_vector(column) for column in columns]
        # Without the GIL. This frame holds the session, the status and the arrays.
        self._call(this, *map(ctypes.byref, vectors), out, uid)
        return status


_batch_write: _BatchWrite | None = None
_unusable = False


def _checked(session: Any, uid: int) -> _BatchWrite:
    call = _BatchWrite()
    empty = np.empty(0, dtype=np.int64)
    if not call(session, [empty] * 3, uid).Succeeded():
        raise RuntimeError("an empty batch did not succeed")
    return call


def batch_write(
    session: Any,
    local_offsets: np.ndarray,
    remote_offsets: np.ndarray,
    sizes: np.ndarray,
    allocate_uid: Any,
) -> Any:
    """Post one batch on a ``mori.io`` session and return its status, or None,
    nothing posted, when this mori cannot be called this way."""
    global _batch_write, _unusable
    if _unusable:
        return None
    raw = getattr(session, "_sess", None)
    if _batch_write is None:
        try:
            _batch_write = _checked(raw, allocate_uid())
        except Exception as error:  # noqa: BLE001 - whatever is off, lists work
            _unusable = True
            logger.warning(
                "MoRIIO: pushes hand over lists, under the GIL: %s: %s",
                type(error).__name__,
                error,
            )
            return None
        logger.info("MoRIIO: pushes hand over their segment arrays without the GIL")
    columns = [
        np.ascontiguousarray(column, dtype=np.int64)
        for column in (local_offsets, remote_offsets, sizes)
    ]
    if len({column.shape for column in columns}) != 1 or columns[0].ndim != 1:
        raise ValueError("a batch needs one local offset, remote offset and size each")
    return _batch_write(raw, columns, allocate_uid())
