# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the device gate asks the runtime instead of assuming: the target ISA and wave width the step's code object
was built for (read from the code object), the device's ASIC revision (HSA agent info) and how many CTAs of the step
the device keeps resident (HIP occupancy of the loaded code object). No sysfs path and no device constant.
"""

import ctypes

from atom.mono.runtime.compile import _note_uint

# HSA (hsa.h, hsa_ext_amd.h): agent attributes. hsa_agent_get_info takes the agent handle (a uint64) by value.
_HSA_AGENT_INFO_DEVICE = 17
_HSA_DEVICE_TYPE_GPU = 1
_HSA_AMD_AGENT_INFO_BDFID = 0xA006  # bus << 8 | device << 3 | function
_HSA_AMD_AGENT_INFO_DOMAIN = 0xA00F
_HSA_AMD_AGENT_INFO_ASIC_REVISION = 0xA012
_HSA_SONAMES = ("libhsa-runtime64.so.1", "libhsa-runtime64.so")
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


def asic_revision(props) -> int | None:
    """The ASIC revision of the GPU ``props`` (``torch.cuda.get_device_properties``) describes, from the HSA agent
    (HSA_AMD_AGENT_INFO_ASIC_REVISION) matched by PCI domain and location; None when the runtime does not say.
    """
    try:
        hsa = _load(_HSA_SONAMES)
        found = []
        want_loc = (int(props.pci_bus_id) << 8) | (int(props.pci_device_id) << 3)
        want_dom = int(props.pci_domain_id)
        cb_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
        hsa.hsa_agent_get_info.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        hsa.hsa_iterate_agents.argtypes = [cb_t, ctypes.c_void_p]

        def info(agent, attr, ctype):
            out = ctype()
            if hsa.hsa_agent_get_info(agent, attr, ctypes.byref(out)):
                raise OSError(f"hsa_agent_get_info {attr:#x}")
            return out.value

        def visit(agent, _):
            try:
                if (
                    info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.c_int)
                    != _HSA_DEVICE_TYPE_GPU
                ):
                    return 0
                if (
                    info(agent, _HSA_AMD_AGENT_INFO_DOMAIN, ctypes.c_uint32) == want_dom
                    and info(agent, _HSA_AMD_AGENT_INFO_BDFID, ctypes.c_uint32) & ~0x7
                    == want_loc
                ):
                    found.append(
                        info(agent, _HSA_AMD_AGENT_INFO_ASIC_REVISION, ctypes.c_uint32)
                    )
            except OSError:
                pass
            return 0

        cb = cb_t(visit)
        if hsa.hsa_iterate_agents(cb, None):
            return None
        return found[0] if found else None
    except (OSError, AttributeError, ValueError, TypeError):
        return None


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
