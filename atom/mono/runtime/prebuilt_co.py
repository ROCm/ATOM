# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prebuilt code objects (``.co``: gfx1250 device ELFs) and the metadata that describes them.

A package that ships no kernel source runs a mono step from code objects built ahead of time. Each object's metadata records
what it was built for and how it is launched; this module checks that against the running process, hands the code object to
the HIP runtime the process already uses and launches it (no compiler, no trace). A mismatch of any kind raises
``MonoUnsupported``: the caller serves the native path, never a stale object.

The layout (schema 5: loose files, nothing packed, nothing unpacked, no cache directory)::

    prebuilt/index.json                  schema, kind, toolchain, target, abi_constants (by TP), count
    prebuilt/<name>_<digest>.co          one code object (the device ELF, as ``hipModuleLoadData`` takes it)
    prebuilt/<name>_<digest>.json        its metadata: build key, gate, launch shape and parameters, sha256 / size of the
                                         .co, toolchain (a record of what built it), target, abi reference

``<digest>`` is the first 10 hex of the sha256 of the build key (canonical JSON), so a name says which specialization it is.
The objects are found by scanning the directory (the index lists none): a ``.json`` and its ``.co`` always come as a pair, the
count in the index catches a truncated checkout.

- ``load_manifest(directory)``: reads ``index.json`` and every object ``.json`` (schema, kind, name, digest, target and launch
  block, the abi reference is an int TP), refuses a directory with an unpaired file;
- ``Manifest.abi_block(tp)`` / ``tps()`` / ``has_tp(tp)``: ``abi_constants`` is one block (``{"tp": 4, ...}``) or one block a TP
  (``{"by_tp": {"4": {"tp": 4, ...}, "8": {...}}}``); a TP is served only if its block exists and at least one object
  carries ``build_key.tp`` == that TP;
- ``Manifest.prep_scope(tp)``: the extra lookup field of a prep object (``tp``, when the prep objects carry one);
- ``Manifest.find(**build_key)``: the one entry whose build key equals the arguments (none or several: refused);
- ``Manifest.code_object(entry)``: the ``.co``'s bytes, its size / sha256 checked against the entry;
- ``Manifest.load(entry)``: the entry's abi block exists in the index, then the code object loaded on the current device: a
  ``Launcher``, called with the kernel's arguments and the stream;
- ``Manifest.gate(entry)``: the build gate's verdict, recorded at export (refused unless it passed or the exporter marked it allowed);
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib.util
import json
import os
import re
import struct
import threading

from atom.mono.runtime.consensus import MonoUnsupported

SCHEMA, KIND, OBJECT_KIND = 5, "atom-gfx1250-co", "atom-gfx1250-co-object"
INDEX = "index.json"
DIGEST_LEN = 10
_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# a kernel parameter's type in the ``launch`` block -> its struct code
_PARAM = {"int64": "q", "int32": "i", "float": "f"}


def source_present(package: str) -> bool:
    """Whether ``package`` (the kernel source package of a model) is importable: a tree with the kernel source builds from it,
    one without runs the prebuilt objects. A directory left with no source (its ``__pycache__`` after an update) is a
    namespace package, which has no ``origin``: not a source tree."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return False
    return spec is not None and spec.origin is not None


class _LaunchAttribute(ctypes.Structure):
    """``hipLaunchAttribute``: an id and its value (the cluster's block counts here; the union is 64 bytes)."""

    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("value", ctypes.c_uint * 16),
    ]


class _LaunchConfig(ctypes.Structure):
    """``HIP_LAUNCH_CONFIG`` (``hipDrvLaunchKernelEx``)."""

    _fields_ = [
        ("grid", ctypes.c_uint * 3),
        ("block", ctypes.c_uint * 3),
        ("smem_dynamic", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_LaunchAttribute)),
        ("num_attrs", ctypes.c_uint),
    ]


_ATTR_CLUSTER = 4  # hipLaunchAttributeClusterDimension


@functools.cache
def _hip():
    """The HIP runtime this process already runs (torch's: its streams and device memory are what a launch names)."""
    from atom.model_ops.engram.host_memory import _mapped_libraries

    paths = _mapped_libraries("libamdhip64.so")
    if not paths:
        raise MonoUnsupported("prebuilt objects: no HIP runtime in this process")
    hip = ctypes.CDLL(paths[0])  # (a handle of its own: the signatures below stay here)
    vp, u = ctypes.c_void_p, ctypes.c_uint
    vpp = ctypes.POINTER(vp)
    hip.hipModuleLoadData.argtypes = [vpp, ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [vpp, vp, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [vp, *[u] * 7, vp, vpp, vpp]
    hip.hipDrvLaunchKernelEx.argtypes = [ctypes.POINTER(_LaunchConfig), vp, vpp, vpp]
    hip.hipGetErrorName.restype = ctypes.c_char_p
    return hip


def _checked(hip, status: int, what: str) -> None:
    if status:
        name = (hip.hipGetErrorName(status) or b"?").decode()
        raise RuntimeError(f"{what}: {name} ({status})")


class Launcher:
    """A code object loaded on the current device, launched with ``launch`` (the entry's block: ``symbol``, ``grid``, ``block``,
    ``smem_dynamic``, ``params``, and ``cluster`` for a kernel of block clusters). Called with the kernel's arguments in
    order, then the stream (a ``torch.cuda.Stream``, a raw handle, or None: the default stream). The module stays loaded for
    the process's life: an unload inside a graph capture would abort the capture."""

    def __init__(self, elf: bytes, launch: dict) -> None:
        self._hip, self._elf = _hip(), elf
        self.symbol = launch["symbol"]
        module, self._function = ctypes.c_void_p(), ctypes.c_void_p()
        _checked(
            self._hip,
            self._hip.hipModuleLoadData(ctypes.byref(module), elf),
            "hipModuleLoadData",
        )
        _checked(
            self._hip,
            self._hip.hipModuleGetFunction(
                ctypes.byref(self._function), module, self.symbol.encode()
            ),
            f"hipModuleGetFunction({self.symbol})",
        )
        self._shape = (*launch["grid"], *launch["block"], launch["smem_dynamic"])
        self._attr = None
        if launch.get("cluster"):
            self._attr = _LaunchAttribute(_ATTR_CLUSTER, 0, tuple(launch["cluster"]))
        self._codes = [_PARAM[p] for p in launch["params"]]
        self._pack = struct.Struct("@" + "".join(self._codes)).pack_into
        self._tls = threading.local()  # (a launch's storage, one a thread: no lock)

    def _storage(self):
        """``(arguments, pointers to each, launch config)`` of this thread's launches, reused: HIP reads them before a
        launch returns."""
        fmt = ["@" + "".join(self._codes[: i + 1]) for i in range(len(self._codes))]
        buf = ctypes.create_string_buffer(struct.calcsize(fmt[-1]))
        base = ctypes.addressof(buf)
        # (each argument naturally aligned, as the struct packs it)
        pointers = (ctypes.c_void_p * len(fmt))(
            *[
                base + struct.calcsize(f) - struct.calcsize(c)
                for f, c in zip(fmt, self._codes)
            ]
        )
        config = None
        if self._attr is not None:
            s = self._shape
            config = _LaunchConfig(
                s[:3], s[3:6], s[6], None, ctypes.pointer(self._attr), 1
            )
        self._tls.storage = buf, pointers, config
        return self._tls.storage

    def __call__(self, *args) -> None:
        *values, stream = args
        buf, pointers, config = getattr(self._tls, "storage", None) or self._storage()
        self._pack(buf, 0, *values)
        stream = getattr(stream, "cuda_stream", stream)
        if config is None:
            status = self._hip.hipModuleLaunchKernel(
                self._function, *self._shape, stream, pointers, None
            )
        else:
            config.stream = stream
            status = self._hip.hipDrvLaunchKernelEx(
                config, self._function, pointers, None
            )
        if status:
            _checked(self._hip, status, f"launch of {self.symbol}")


def spec_digest(build_key: dict) -> str:
    """The specialization digest in an object's file name: sha256 of the build key as canonical JSON (sorted keys, no
    spaces), first ``DIGEST_LEN`` hex."""
    raw = json.dumps(build_key, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:DIGEST_LEN]


class Manifest:
    """The prebuilt directory: ``data`` is ``index.json``, ``objects`` the entries (each an object's ``.json``, with its
    ``file`` the ``.co`` beside it)."""

    def __init__(self, directory: str, data: dict, objects: list) -> None:
        self.dir, self.data = directory, data
        self.abi_constants = data.get("abi_constants") or {}
        self.objects = objects

    def abi_block(self, tp: int) -> dict | None:
        """The ``abi_constants`` block of ``tp`` (one block a TP under ``by_tp``, or the single legacy block), or None."""
        ac = self.abi_constants
        by_tp = ac.get("by_tp")
        block = by_tp.get(str(tp)) if isinstance(by_tp, dict) else ac
        if not isinstance(block, dict) or not block or int(block.get("tp", 0)) != tp:
            return None
        return block

    def tps(self) -> list[int]:
        """The TPs the objects carry (``build_key.tp`` of every object that has one), sorted."""
        return sorted(
            {
                int(o["build_key"]["tp"])
                for o in self.objects
                if "tp" in (o.get("build_key") or {})
            }
        )

    def has_tp(self, tp: int) -> bool:
        """Whether this manifest serves ``tp``: objects built for it and the constants block they were built with."""
        return tp in self.tps() and self.abi_block(tp) is not None

    def prep_scope(self, tp: int) -> dict:
        """The lookup fields a ``part="prep"`` object is found with besides its own key: ``{"tp": tp}`` when the prep
        objects carry ``build_key.tp`` (several TPs: the prep kernel is built with the TP's buffer bounds, so each TP has
        its own), else ``{}`` (a single-TP set, whose prep objects carry no TP)."""
        has = any(
            "tp" in (o.get("build_key") or {})
            for o in self.objects
            if (o.get("build_key") or {}).get("part") == "prep"
        )
        return {"tp": tp} if has else {}

    def object_dir(self) -> str:
        """The directory holding the objects: the prebuilt directory itself."""
        return self.dir

    def find(self, **build_key) -> dict:
        hits = [
            o
            for o in self.objects
            if all((o.get("build_key") or {}).get(k) == v for k, v in build_key.items())
        ]
        if len(hits) != 1:
            raise MonoUnsupported(
                f"prebuilt objects: {len(hits)} entries for {build_key} in {self.dir}"
            )
        return hits[0]

    def gate(self, entry: dict) -> None:
        gate = entry.get("gate") or {}
        verdict = gate.get("build_gate")
        # (the step kernels address scratch, spilled registers, which ``build_gate`` refuses: the exporter marks the ones it
        # accepts, and the verdict stays in the .json)
        if verdict != "pass" and not gate.get("production_allows"):
            raise MonoUnsupported(
                f"prebuilt object {entry.get('name')}: build gate {verdict!r}"
            )

    def code_object(self, entry: dict) -> bytes:
        """The device code object (an ELF): what the runtime loads, and what it is asked about the kernel before it runs.
        Its size and sha256 are the ``.json``'s."""
        name, file = entry.get("name"), entry.get("file") or ""
        try:
            with open(os.path.join(self.object_dir(), file), "rb") as f:
                elf = f.read()
        except OSError as ex:
            raise MonoUnsupported(f"prebuilt object {name}: {ex}") from ex
        if len(elf) != entry.get("co_bytes"):
            raise MonoUnsupported(
                f"prebuilt object {name}: size differs from its .json ({file})"
            )
        if hashlib.sha256(elf).hexdigest() != entry.get("co_sha256"):
            raise MonoUnsupported(
                f"prebuilt object {name}: sha256 differs from its .json ({file})"
            )
        return elf

    def load(self, entry: dict) -> Launcher:
        name = entry.get("name")
        tp = (entry.get("abi") or {}).get("tp")
        if (
            self.abi_block(tp) is None
        ):  # (the entry's reference into index.json's abi_constants)
            raise MonoUnsupported(
                f"prebuilt object {name}: abi block for TP {tp} is not in {INDEX}"
            )
        elf = self.code_object(entry)
        try:
            return Launcher(elf, entry["launch"])
        # no HIP runtime, one without cluster launches, or the device refuses the code object
        except (MonoUnsupported, AttributeError, RuntimeError, OSError) as ex:
            raise MonoUnsupported(
                f"prebuilt object {name}: load failed: {type(ex).__name__}: {ex}"
            ) from ex


_CACHE: dict = {}


def _check_target(path: str, data: dict) -> None:
    target = (data.get("target") or {}).get("arch")
    if target != "gfx1250":
        raise MonoUnsupported(f"prebuilt objects: {path}: built for {target}")


def _launch_ok(launch) -> bool:
    """Whether an entry's ``launch`` block says everything a ``Launcher`` reads."""

    def dims(v):
        return isinstance(v, list) and len(v) == 3 and all(type(x) is int for x in v)

    return (
        isinstance(launch, dict)
        and isinstance(launch.get("symbol"), str)
        and dims(launch.get("grid"))
        and dims(launch.get("block"))
        and (launch.get("cluster") is None or dims(launch["cluster"]))
        and type(launch.get("smem_dynamic")) is int
        and isinstance(launch.get("params"), list)
        and all(p in _PARAM for p in launch["params"])
    )


def _read_json(path: str):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read())
    except (OSError, ValueError) as ex:
        raise MonoUnsupported(f"prebuilt objects: no usable {path}: {ex}") from ex


def _check_entry(directory: str, stem: str, ent: dict) -> None:
    """One object's metadata against its file name."""
    where = f"{stem}.json"
    if (
        not isinstance(ent, dict)
        or ent.get("schema") != SCHEMA
        or ent.get("kind") != OBJECT_KIND
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {where} is not a schema {SCHEMA} {OBJECT_KIND} entry"
        )
    name, bk = ent.get("name"), ent.get("build_key")
    if (
        not isinstance(name, str)
        or not isinstance(bk, dict)
        or stem != f"{name}_{spec_digest(bk)}"
        or ent.get("file") != stem + ".co"
    ):
        raise MonoUnsupported(
            f"prebuilt objects: {where}: name / build key / file do not give the file name "
            f"(<name>_<{DIGEST_LEN} hex of the build key>)"
        )
    if not ent.get("co_sha256") or not isinstance(ent.get("co_bytes"), int):
        raise MonoUnsupported(f"prebuilt objects: {where}: no co_sha256 / co_bytes")
    _check_target(where, ent)
    if not _launch_ok(ent.get("launch")):
        raise MonoUnsupported(f"prebuilt objects: {where}: no usable launch block")
    if not isinstance((ent.get("abi") or {}).get("tp"), int):
        raise MonoUnsupported(f"prebuilt objects: {where}: no abi reference (abi.tp)")
    try:
        size = os.stat(os.path.join(directory, stem + ".co")).st_size
    except OSError as ex:
        raise MonoUnsupported(f"prebuilt objects: {stem}.co: {ex}") from ex
    if size != ent["co_bytes"]:
        raise MonoUnsupported(f"prebuilt objects: {stem}.co: size differs from {where}")


def load_manifest(directory: str) -> Manifest:
    """The prebuilt directory's index and object entries (read once a directory), every inconsistency ``MonoUnsupported``."""
    if directory in _CACHE:
        return _CACHE[directory]
    index_path = os.path.join(directory, INDEX)
    index = _read_json(index_path)
    if index.get("schema") != SCHEMA or index.get("kind") != KIND:
        raise MonoUnsupported(
            f"prebuilt objects: {index_path} is schema {index.get('schema')} kind {index.get('kind')!r} "
            f"(schema {SCHEMA} / {KIND} expected)"
        )
    _check_target(index_path, index)
    jsons, objs = set(), set()
    try:
        names = os.listdir(directory)
    except OSError as ex:
        raise MonoUnsupported(f"prebuilt objects: {directory}: {ex}") from ex
    for fn in names:
        stem, ext = os.path.splitext(fn)
        if ext == ".json" and fn != INDEX:
            jsons.add(stem)
        elif ext == ".co":
            objs.add(stem)
    odd = sorted((jsons ^ objs) | {s for s in jsons | objs if not _STEM.match(s)})
    if odd:
        raise MonoUnsupported(
            f"prebuilt objects: {len(odd)} object(s) without their .co / .json pair or with a bad name, e.g. {odd[0]}"
        )
    if len(jsons) != index.get("count"):
        raise MonoUnsupported(
            f"prebuilt objects: {len(jsons)} objects in {directory}, {INDEX} counts {index.get('count')}"
        )
    objects = []
    for stem in sorted(jsons):
        ent = _read_json(os.path.join(directory, stem + ".json"))
        _check_entry(directory, stem, ent)
        objects.append(ent)
    _CACHE[directory] = man = Manifest(directory, index, objects)
    return man
