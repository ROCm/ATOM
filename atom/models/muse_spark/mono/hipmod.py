# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""muse_spark.mono's prebuilt HIP code objects: loaded through ``_muse_mono_rt``,
resource-gated on their kernel metadata, and launched on torch's current stream.

The GPU code objects (``muse_v2``, ``muse_lm_head``, ``muse_draft``) and their
kernel metadata ship inside ``_muse_mono_rt.abi3.so``.
``_load_prebuilt_kernels`` asks that runtime for a module's handle and metadata,
decodes every ``KernelMeta`` and holds the object to the persistent-grid rules
(no scratch or spills; each entry's wavefront, block size, register and LDS
budgets, kernarg segment limit and ``abi`` mirror size). A gate refusal is
``GateRefused``; a missing module or failed module load is ``MonoUnsupported``.
A ``_muse_mono_rt`` load failure raises ``RuntimeError``, which
``consensus.bind_agreed`` turns into an agreed refusal logged once, leaving the
model on the original path.

``Module`` and ``Kernel`` wrap the loaded functions: a launch is
``hipModuleLaunchKernel`` with the kernarg bytes on
``torch.cuda.current_stream()``; inside a graph capture HIP records it into the
graph and copies the buffer into the node. Modules stay loaded until the
process exits (no unload, no finalizer: an unload during a capture aborts it).
A launch failing after binding is a ``HipError``.
"""

from __future__ import annotations

import ctypes
import json
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

# gfx950 (CDNA4): the resources a CTA asks of one CU
WAVE = 64
SIMDS_PER_CU = 4
REGS_PER_SIMD_LANE = 512  # the unified VGPR / AGPR file, per lane of a wave64
REG_GRANULE = 8
LDS_PER_CU = 163840  # 160 KiB
KERNARG_MAX = 4096

# hip_runtime_api.h
_PARAM_BUFFER_POINTER, _PARAM_BUFFER_SIZE, _PARAM_END = 0x01, 0x02, 0x03
_V = ctypes.c_void_p
_PV = ctypes.POINTER(ctypes.c_void_p)


class HipError(RuntimeError):
    """A HIP call that failed after the runner was created (a launch)."""


@dataclass(frozen=True)
class ArgMeta:
    offset: int
    size: int
    value_kind: str


@dataclass(frozen=True)
class KernelMeta:
    """One kernel of a code object, as its metadata states it."""

    name: str
    symbol: str  # the entry hipModuleGetFunction takes (the descriptor's, less ".kd")
    vgpr: int
    agpr: int
    sgpr: int | None
    vgpr_spill: int | None
    sgpr_spill: int | None
    scratch: int  # private segment bytes a lane
    dynamic_stack: bool
    lds: int  # static group segment bytes
    kernarg_size: int  # the whole segment, hidden arguments included
    max_threads: int
    wavefront: int
    args: tuple[ArgMeta, ...]

    @property
    def explicit_args(self) -> tuple[ArgMeta, ...]:
        return tuple(a for a in self.args if not a.value_kind.startswith("hidden_"))

    @property
    def explicit_bytes(self) -> int:
        """The bytes a launch passes: the explicit arguments' extent."""
        return max((a.offset + a.size for a in self.explicit_args), default=0)


@dataclass(frozen=True)
class EntryRequirement:
    """An entry's block size (``threads``) and, when given, the size of its
    by-value ``abi`` mirror struct."""

    threads: int
    kernarg_size: int | None = None


def register_budget(threads: int) -> int:
    """Registers (VGPRs + AGPRs) a wave may hold for a ``threads`` CTA on one CU."""
    waves = -(-threads // WAVE)
    per_simd = -(-waves // SIMDS_PER_CU)
    return REGS_PER_SIMD_LANE // per_simd // REG_GRANULE * REG_GRANULE


def registers(meta: KernelMeta) -> int:
    """A wave's allocated registers: AGPRs after 4-aligned VGPRs, rounded up."""
    total = (-(-meta.vgpr // 4) * 4 + meta.agpr) if meta.agpr else meta.vgpr
    return -(-total // REG_GRANULE) * REG_GRANULE


def _resource_refusals(m: KernelMeta) -> list[str]:
    """The rules every kernel of the object is held to."""
    why = []
    if m.scratch:
        why.append(f"{m.name}: needs {m.scratch} B of scratch a lane")
    if m.vgpr_spill is None:
        why.append(f"{m.name}: metadata has no .vgpr_spill_count")
    elif m.vgpr_spill:
        why.append(f"{m.name}: {m.vgpr_spill} VGPR spills")
    if m.dynamic_stack:
        why.append(f"{m.name}: uses a dynamic stack")
    return why


class HipApi:
    """The HIP module calls on a HIP runtime library (ATOM's
    ``hip_ipc.HipRuntime`` finds the one torch uses); any object with the same
    functions works (the CPU tests pass a recording fake)."""

    _SIGS: ClassVar[dict] = {
        "hipGetDevice": (ctypes.c_int, [ctypes.POINTER(ctypes.c_int)]),
        "hipModuleLoadData": (ctypes.c_int, [_PV, _V]),
        "hipModuleGetFunction": (ctypes.c_int, [_PV, _V, ctypes.c_char_p]),
        "hipModuleLaunchKernel": (
            ctypes.c_int,
            [_V] + [ctypes.c_uint] * 7 + [_V, _PV, _PV],
        ),
        "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor": (
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_int), _V, ctypes.c_int, ctypes.c_size_t],
        ),
        "hipGetErrorString": (ctypes.c_char_p, [ctypes.c_int]),
    }

    def __init__(self, lib=None):
        if lib is None:
            from atom.mono.runtime.hip_ipc import HipRuntime

            lib = HipRuntime().library()
        self.lib = lib
        for fname, (res, args) in self._SIGS.items():
            f = getattr(lib, fname)
            f.restype, f.argtypes = res, args

    def _check(self, status: int, what: str, error=MonoUnsupported) -> None:
        if status:
            try:
                text = self.lib.hipGetErrorString(status)
                text = (
                    text.decode(errors="replace")
                    if isinstance(text, bytes)
                    else str(text)
                )
            except (AttributeError, OSError, TypeError, ValueError):
                text = "?"
            raise error(f"{what} failed: {text} ({status})")

    def device(self) -> int:
        d = ctypes.c_int(-1)
        self._check(self.lib.hipGetDevice(ctypes.byref(d)), "hipGetDevice")
        return d.value

    def load(self, image) -> int:
        h = ctypes.c_void_p()
        self._check(
            self.lib.hipModuleLoadData(ctypes.byref(h), image), "hipModuleLoadData"
        )
        return h.value

    def function(self, module: int, symbol: str) -> int:
        f = ctypes.c_void_p()
        self._check(
            self.lib.hipModuleGetFunction(
                ctypes.byref(f), ctypes.c_void_p(module), symbol.encode()
            ),
            f"hipModuleGetFunction({symbol})",
        )
        return f.value

    def occupancy(self, function: int, threads: int, lds_bytes: int) -> int:
        n = ctypes.c_int(0)
        self._check(
            self.lib.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(n), ctypes.c_void_p(function), threads, lds_bytes
            ),
            "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
        )
        return n.value

    def launch(self, function, grid, block, lds_bytes, stream, extra) -> None:
        status = self.lib.hipModuleLaunchKernel(
            ctypes.c_void_p(function),
            *grid,
            *block,
            lds_bytes,
            ctypes.c_void_p(stream),
            None,
            extra,
        )
        self._check(status, "hipModuleLaunchKernel", HipError)


_API: HipApi | None = None
_STATE_LOCK = threading.Lock()
# (sha256 of the module, device) -> Module: loaded once a process, never unloaded
_LOADED: dict[tuple[str, int], Module] = {}


def hip_api() -> HipApi:
    """The process's ``HipApi`` on the real HIP runtime (made on first use);
    ``MonoUnsupported`` where that runtime cannot be opened or lacks a call."""
    global _API
    with _STATE_LOCK:
        if _API is None:
            try:
                _API = HipApi()
            except (OSError, RuntimeError, AttributeError) as e:
                raise MonoUnsupported(
                    f"muse_mono: no HIP runtime to load code objects with: {e}"
                ) from e
        return _API


def _capturing() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _dim3(v) -> tuple[int, int, int]:
    t = (v,) if isinstance(v, int) else tuple(int(x) for x in v)
    if not 1 <= len(t) <= 3 or min(t) < 1:
        raise ValueError(f"bad launch dimensions {v}")
    return t + (1,) * (3 - len(t))


class Module:
    """A code object loaded on one device, kept until the process exits."""

    def __init__(
        self,
        handle: int,
        device: int,
        module_sha256: str,
        metas: dict,
        origin: str,
        api: HipApi,
    ):
        self.handle, self.device, self.sha256 = handle, device, module_sha256
        self.metas, self.origin, self._api = metas, origin, api
        self._kernels: dict[str, Kernel] = {}

    def kernel(self, name: str) -> Kernel:
        """``name``'s function (``hipModuleGetFunction`` once a name)."""
        with _STATE_LOCK:
            k = self._kernels.get(name)
            if k is None:
                meta = self.metas.get(name)
                if meta is None:
                    raise MonoUnsupported(
                        f"no kernel {name} in module {self.sha256[:16]}"
                    )
                k = Kernel(self, meta, self._api.function(self.handle, meta.symbol))
                self._kernels[name] = k
            return k


class Kernel:
    """One entry of a loaded module."""

    def __init__(self, module: Module, meta: KernelMeta, handle: int):
        self.module, self.meta, self.handle = module, meta, handle
        self.name = meta.name
        self.arg_bytes = meta.explicit_bytes

    def launch(self, kernarg, grid, block, *, stream=None, lds_bytes: int = 0) -> None:
        """``hipModuleLaunchKernel`` with ``kernarg`` (a ctypes struct -- the
        ``abi`` mirror -- or bytes) on ``stream`` (a raw hipStream_t; default:
        torch's current stream)."""
        g, b = _dim3(grid), _dim3(block)
        threads = b[0] * b[1] * b[2]
        if threads > self.meta.max_threads:
            raise ValueError(
                f"{self.name}: {threads} threads > max_flat_workgroup_size {self.meta.max_threads}"
            )
        if self.meta.lds + lds_bytes > LDS_PER_CU:
            raise ValueError(
                f"{self.name}: {self.meta.lds} + {lds_bytes} B of LDS > {LDS_PER_CU} B"
            )
        if isinstance(kernarg, (ctypes.Structure, ctypes.Union, ctypes.Array)):
            buf = kernarg
        else:
            raw = bytes(kernarg)
            buf = ctypes.create_string_buffer(raw, len(raw))
        n = ctypes.sizeof(buf)
        if n != self.arg_bytes:
            raise ValueError(
                f"{self.name}: {n} B of arguments, the kernel takes {self.arg_bytes} B"
            )
        size = ctypes.c_size_t(n)
        extra = (ctypes.c_void_p * 5)(
            _PARAM_BUFFER_POINTER,
            ctypes.addressof(buf),
            _PARAM_BUFFER_SIZE,
            ctypes.addressof(size),
            _PARAM_END,
        )
        if stream is None:
            import torch

            stream = torch.cuda.current_stream().cuda_stream
        self.module._api.launch(self.handle, g, b, lds_bytes, stream, extra)


def _cu_count() -> int:
    import torch

    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


def require_resident(
    kernel: Kernel,
    grid: int,
    threads: int,
    *,
    lds_bytes: int = 0,
    cu_count: int | None = None,
) -> int:
    """Every CTA of a ``grid`` x ``threads`` launch resident at once: occupancy
    times the CU count must hold the grid; returns the occupancy."""
    active = kernel.module._api.occupancy(kernel.handle, threads, lds_bytes)
    cus = _cu_count() if cu_count is None else cu_count
    if active < 1 or grid > cus * active:
        raise MonoUnsupported(
            f"{kernel.name}: persistent grid {grid} x {threads} cannot be resident: "
            f"{cus} CUs x {active} CTAs a CU"
        )
    return active


def _prebuilt_rt():
    """The prebuilt ``_muse_mono_rt`` runtime; a load failure raises with the cause."""
    try:
        from atom.models.muse_spark.mono import _muse_mono_rt as rt
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"_muse_mono_rt failed to load: {exc}") from exc
    return rt


def _decode_metas(meta_json: str) -> dict[str, KernelMeta]:
    raw = json.loads(meta_json)
    out: dict[str, KernelMeta] = {}
    for kname, d in raw.items():
        args_t = tuple(
            ArgMeta(int(a["offset"]), int(a["size"]), str(a["value_kind"]))
            for a in d["args"]
        )
        out[kname] = KernelMeta(
            name=str(d["name"]),
            symbol=str(d["symbol"]),
            vgpr=int(d["vgpr"]),
            agpr=int(d["agpr"]),
            sgpr=None if d["sgpr"] is None else int(d["sgpr"]),
            vgpr_spill=None if d["vgpr_spill"] is None else int(d["vgpr_spill"]),
            sgpr_spill=None if d["sgpr_spill"] is None else int(d["sgpr_spill"]),
            scratch=int(d["scratch"]),
            dynamic_stack=bool(d["dynamic_stack"]),
            lds=int(d["lds"]),
            kernarg_size=int(d["kernarg_size"]),
            max_threads=int(d["max_threads"]),
            wavefront=int(d["wavefront"]),
            args=args_t,
        )
    return out


def _load_prebuilt_kernels(
    name: str,
    entries: Mapping[str, EntryRequirement],
    *,
    resident: Mapping[str, int] | None = None,
    api: HipApi | None = None,
    cu_count: int | None = None,
) -> dict[str, Kernel] | None:
    rt = _prebuilt_rt()
    if not rt.has_module(name):
        return None
    if _capturing():
        raise MonoUnsupported(
            "muse_mono: a code object cannot be loaded during a graph capture"
        )
    api = api or hip_api()
    device = api.device()
    try:
        handle, meta_json, sha_hex = rt.load_module_and_meta(name)
    except (KeyError, RuntimeError) as e:
        raise MonoUnsupported(f"prebuilt module load failed for {name}: {e}") from e
    all_metas = _decode_metas(meta_json)
    why = []
    for m in all_metas.values():
        why += _resource_refusals(m)
    for ename, req in entries.items():
        m = all_metas.get(ename)
        if m is None:
            why.append(f"no kernel {ename} in prebuilt module {name}")
            continue
        if m.wavefront != WAVE:
            why.append(f"{ename}: wavefront {m.wavefront}, not {WAVE}")
        if m.max_threads < req.threads:
            why.append(
                f"{ename}: max_flat_workgroup_size {m.max_threads} < {req.threads}"
            )
        regs, budget = registers(m), register_budget(req.threads)
        if regs > budget:
            why.append(
                f"{ename}: {regs} registers a wave ({m.vgpr} VGPR + {m.agpr} AGPR) > {budget} "
                f"for {req.threads} threads on one CU"
            )
        if m.lds > LDS_PER_CU:
            why.append(f"{ename}: LDS {m.lds} > {LDS_PER_CU}")
        if m.kernarg_size > KERNARG_MAX:
            why.append(f"{ename}: kernarg segment {m.kernarg_size} B > {KERNARG_MAX} B")
        if req.kernarg_size is not None:
            ex = m.explicit_args
            if len(ex) != 1 or ex[0].offset != 0 or ex[0].size != req.kernarg_size:
                why.append(f"{ename}: kernarg mismatch (expected {req.kernarg_size} B)")
    if why:
        raise GateRefused("; ".join(why))
    with _STATE_LOCK:
        mod = _LOADED.get((sha_hex, device))
        if mod is None:
            mod = Module(
                int(handle), device, sha_hex, dict(all_metas), "prebuilt-bin", api
            )
            _LOADED[(sha_hex, device)] = mod
            logger.info(
                "muse_mono: loaded prebuilt code object %s (%s) on device %d (%s)",
                name,
                sha_hex[:16],
                device,
                ", ".join(sorted(all_metas)),
            )
    try:
        kernels = {n: mod.kernel(n) for n in entries}
        for n, grid in (resident or {}).items():
            require_resident(kernels[n], grid, entries[n].threads, cu_count=cu_count)
    except HipError as e:
        raise MonoUnsupported(str(e)) from e
    return kernels


def load_kernels(
    name: str,
    entries: Mapping[str, EntryRequirement],
    *,
    resident: Mapping[str, int] | None = None,
    api: HipApi | None = None,
    cu_count: int | None = None,
) -> dict[str, Kernel]:
    """``entries`` of prebuilt module ``name``, gated, loaded and checked
    resident for each entry in ``resident`` (entry -> grid)."""
    kernels = _load_prebuilt_kernels(
        name, entries, resident=resident, api=api, cu_count=cu_count
    )
    if kernels is None:
        raise MonoUnsupported(f"no prebuilt module {name} in _muse_mono_rt")
    return kernels
