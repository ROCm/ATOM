# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the device gate asks the runtime instead of assuming: the target ISA and wave width the step's code object
was built for (read from the code object) and how many CTAs of the step the device keeps resident (HIP occupancy of the
loaded code object). No sysfs path and no device constant.
"""

import ctypes

from atom.mono.runtime.compile import _note_uint

_HIP_SONAMES = ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6")


def _load(sonames):
    for name in sonames:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError(f"none of {sonames} loads")


def _str_after(elf: bytes, key: bytes) -> str | None:
    """The msgpack str value that follows ``key`` in the code object's metadata, or None."""
    at = elf.find(key)
    if at < 0:
        return None
    v = elf[at + len(key) :]
    if 0xA0 <= v[0] <= 0xBF:  # fixstr
        n, v = v[0] & 0x1F, v[1:]
    elif v[0] == 0xD9:  # str8
        n, v = v[1], v[2:]
    elif v[0] == 0xDA:  # str16
        n, v = int.from_bytes(v[1:3], "big"), v[3:]
    else:
        return None
    return v[:n].decode(errors="replace")


def entry_symbol(elf: bytes) -> str:
    """The kernel's HIP entry name (its ``.symbol``, without the descriptor's ``.kd``)."""
    name = _str_after(elf, b".symbol")
    if name is None:
        raise RuntimeError("no .symbol in the code object")
    return name.removesuffix(".kd")


def code_object_target(elf: bytes) -> tuple[str | None, int | None]:
    """``(isa, wave)`` a code object was built for: its ISA name (``amdhsa.target``'s processor, without feature
    suffixes: "gfx1250") and the wave width of its kernel (``.wavefront_size``); None for one it does not say.
    """
    target = _str_after(elf, b"amdhsa.target")
    # "amdgcn-amd-amdhsa--gfx1250:sramecc+": the processor follows the triple's fourth '-' (and may itself hold a '-':
    # "gfx1250-strict")
    isa = None
    if target is not None and target.count("-") >= 4:
        isa = target.split("-", 4)[-1].split(":")[0]
    return isa, _note_uint(elf, b".wavefront_size", optional=True)


def blocks_per_cu(elf: bytes, symbol: str, threads: int, dyn_smem: int) -> int:
    """How many CTAs of ``threads`` threads and ``dyn_smem`` bytes of dynamic LDS the loaded code object ``elf``'s
    kernel ``symbol`` keeps resident on one CU (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor). Raises when the
    runtime cannot load the code object or answer."""
    hip = _load(_HIP_SONAMES)
    vp, ip = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(vp), vp]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
    hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ip,
        vp,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    hip.hipModuleUnload.argtypes = [vp]
    module, function, active = vp(), vp(), ctypes.c_int()
    buf = ctypes.create_string_buffer(elf, len(elf))
    status = hip.hipModuleLoadData(ctypes.byref(module), buf)
    if status:
        raise RuntimeError(f"hipModuleLoadData: error {status}")
    try:
        status = hip.hipModuleGetFunction(
            ctypes.byref(function), module, symbol.encode()
        ) or hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(active), function, threads, dyn_smem
        )
        if status:
            raise RuntimeError(f"hip module occupancy: error {status}")
        return active.value
    finally:
        hip.hipModuleUnload(module)
