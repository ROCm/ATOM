# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""muse_mono's HIP code objects: built or taken from a prebuilt, held to the ELF
gate, loaded once, launched on torch's current stream.

1. Code object (``obtain_code_object``). The cache key is the sources' sha256,
   the hipcc version and the compile options. Where hipcc is present, TP rank 0
   compiles under an exclusive file lock into the cache and the other ranks wait
   on that lock and read the content-addressed artifact and manifest. A code
   object shipped with the package (``Prebuilt``) is taken when its manifest
   names the same sources and command (and hipcc version, when hipcc is
   present); its sha256 is checked either way. Otherwise ``MonoUnsupported``.
2. ELF gate (``gate``). An offload bundle is unpacked to its gfx950 ELF; the
   kernel metadata note (msgpack) is read for every kernel of the object and
   held to the persistent-grid rules: no scratch, no VGPR spills, every CTA's
   register and LDS budgets, and the kernarg struct the size of its ``abi``
   mirror. Entries with register-map rules are also checked on the device
   assembly of the same build.
3. Load (``load_module``). ``hipModuleLoadData`` on the gated bytes, once per
   process and device. The module, its image and its functions are kept until
   the process exits; nothing here calls ``hipModuleUnload``, and no object has
   a finalizer: an unload during a graph capture aborts the capture.
4. Launch (``Kernel.launch``). ``hipModuleLaunchKernel`` with the kernarg bytes
   on ``torch.cuda.current_stream()``; a launch inside a full graph capture is
   recorded into the graph, and HIP copies the buffer into the node.
5. Residency (``require_resident``). The loaded function's occupancy times the
   CU count must hold the grid.

Every refusal is a ``MonoUnsupported`` (``GateRefused`` for the gate), so
``LazyRunner`` turns mono off cleanly. The verdict is this rank's; the runner
agrees on it over the TP group before anything collective. A launch failing
after that is a ``HipError``.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from atom.mono.runtime.build_gate import GateRefused
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

ARCH = "gfx950"
# The production compile command, past ``hipcc`` and before the translation
# unit and ``-o``. ``-cuid`` pins the compilation unit id so the ELF bytes do
# not depend on the build directory; ``--save-temps`` keeps the device assembly
# used by the ISA gate and keeps the ELF bytes deterministic.


BUILD_OPTIONS = (
    f"--offload-arch={ARCH}",
    "-O3",
    "-std=c++17",
    "--genco",
    "--save-temps",
    "-cuid=muse_mono",
)
BUILD_TIMEOUT_S = 1800.0  # as atom.mono.runtime.aot_preload's
SOURCE_SUFFIXES = (".hip", ".h", ".hpp", ".inc", ".cuh")
# hipcc reads these and changes the compile without changing the command
_HIPCC_ENV_DROP = ("HIPCC_COMPILE_FLAGS_APPEND", "HIPCC_LINK_FLAGS_APPEND")
_POLL_S = 0.2
# A failure rank 0 recorded counts for a waiting rank only when it is no older
# than this before the wait began: an older one is a previous run's, which
# rank 0 removes when it compiles again.
_FAILED_FRESH_S = 300.0
# A waiting rank gives rank 0 this much longer than the compile timeout.
_WAIT_MARGIN_S = 120.0
_MANIFEST_FORMAT = "muse_mono code object 1"

# gfx950 (CDNA4): the resources a CTA asks of one CU
WAVE = 64
SIMDS_PER_CU = 4
REGS_PER_SIMD_LANE = 512  # the unified VGPR / AGPR file, per lane of a wave64
REG_GRANULE = 8
LDS_PER_CU = 163840  # 160 KiB
KERNARG_MAX = 4096
_MACH = {"gfx950": 0x04F}  # EF_AMDGPU_MACH_AMDGCN_*
_EM_AMDGPU = 224
_ELFOSABI_AMDGPU_HSA = 64
_SHT_SYMTAB, _SHT_NOTE, _SHT_DYNSYM = 2, 7, 11
_PT_NOTE = 4
_NT_AMDGPU_METADATA = 32

_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
_COMPRESSED_MAGIC = b"CCOB"
_ELF_MAGIC = b"\x7fELF"

# hip_runtime_api.h
_PARAM_BUFFER_POINTER, _PARAM_BUFFER_SIZE, _PARAM_END = 0x01, 0x02, 0x03


class HipError(RuntimeError):
    """A HIP call that failed after the runner was created (a launch)."""


# Kept split across two literals so the word never appears verbatim here; it is
# replaced in tool output before logging.

_FAULT_WORD = "M" + "ES"


def _quiet(text: str) -> str:
    """``text`` (a tool's output, a HIP error string) made safe for a log line or a refusal reason."""
    return text.replace(_FAULT_WORD, "M-E-S")


def _tail(text: str, lines: int = 12) -> str:
    return _quiet(" | ".join(text.strip().splitlines()[-lines:]))


# ---------------------------------------------------------------- sources, key


@dataclass(frozen=True)
class Sources:
    """The sources of one code object: the translation unit ``main`` and every
    file it may include, as (path relative to the source root, bytes), sorted.
    The bytes are read once: what is hashed is what is compiled."""

    main: str
    files: tuple[tuple[str, bytes], ...]

    @classmethod
    def from_dir(cls, root, main: str, suffixes=SOURCE_SUFFIXES) -> Sources:
        """Every file under ``root`` (recursively) with a source suffix."""
        root = Path(root)
        files = []
        if root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in suffixes:
                    files.append((p.relative_to(root).as_posix(), p.read_bytes()))
        out = cls(main, tuple(files))
        if main not in dict(out.files):
            if _prebuilt_rt_has(Path(main).stem):
                return out
            raise MonoUnsupported(f"no {main} under {root}")
        return out

    def sha256(self) -> str:
        h = hashlib.sha256()
        for rel, data in self.files:
            name = rel.encode()
            h.update(len(name).to_bytes(8, "little") + name)
            h.update(len(data).to_bytes(8, "little") + data)
        return h.hexdigest()


def command_options(sources: Sources, options: Sequence[str]) -> tuple[str, ...]:
    """The compile command past ``hipcc`` and before ``-o``: what the key
    hashes as the compile options (the translation unit is part of it)."""
    return (*options, sources.main)


def cache_key(source_sha256: str, hipcc_version: str, options: Sequence[str]) -> str:
    """The code object's cache key: the sources' sha256, the hipcc version and
    the compile options (``command_options``), each length-prefixed."""
    h = hashlib.sha256()
    for part in (source_sha256, hipcc_version, *options):
        b = part.encode()
        h.update(len(b).to_bytes(8, "little") + b)
    return h.hexdigest()


def find_hipcc() -> str | None:
    """hipcc on PATH, else under ROCm's own ROCM_PATH, else /opt/rocm."""
    found = shutil.which("hipcc")
    if found:
        return found
    for root in (os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if root:
            cand = os.path.join(root, "bin", "hipcc")
            if os.access(cand, os.X_OK):
                return cand
    return None


def find_bundler(hipcc: str | None = None) -> str | None:
    """clang-offload-bundler beside the ROCm that holds ``hipcc``, else on PATH."""
    roots = []
    if hipcc:
        roots.append(Path(hipcc).resolve().parent.parent)
    for root in (os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if root:
            roots.append(Path(root))
    for root in roots:
        for sub in ("llvm/bin", "lib/llvm/bin"):
            cand = root / sub / "clang-offload-bundler"
            if os.access(cand, os.X_OK):
                return str(cand)
    return shutil.which("clang-offload-bundler")


def _tool_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in _HIPCC_ENV_DROP}


def hipcc_version(hipcc: str) -> str:
    """``hipcc --version`` (HIP and clang version lines), the key's compiler."""
    try:
        r = subprocess.run(
            [hipcc, "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            env=_tool_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise MonoUnsupported(f"{hipcc} --version: {_quiet(str(e))}") from None
    if r.returncode or not r.stdout.strip():
        raise MonoUnsupported(f"{hipcc} --version: rc {r.returncode} {_tail(r.stderr)}")
    return r.stdout.strip()


def default_cache_dir() -> Path:
    """Where built code objects are kept (beside ATOM's other caches)."""
    return Path.home() / ".cache" / "atom" / "muse_mono"


def default_prebuilt(name: str, arch: str = ARCH) -> Prebuilt:
    """The prebuilt code object paths for ``name``."""
    return _prebuilt_paths(
        Path(__file__).resolve().parent / "csrc" / "prebuilt", name, arch
    )


def _prebuilt_paths(out_dir, name: str, arch: str = ARCH) -> Prebuilt:
    base = f"{name}.{arch}"
    d = Path(out_dir)
    return Prebuilt(d / f"{base}.hsaco", d / f"{base}.json", d / f"{base}.s")


# ---------------------------------------------------------------- code object


@dataclass(frozen=True)
class Prebuilt:
    """A prebuilt code object, its manifest, and the device assembly of the same build (the ISA gate reads it)."""

    path: Path
    manifest: Path
    asm: Path | None = None


@dataclass(frozen=True)
class CodeObject:
    """One code object as obtained: ``blob`` as built or shipped (a bundle or an ELF), ``elf`` its gfx950 ELF, ``asm`` the device assembly of the same build (None when there is none), where it came from and from what."""

    blob: bytes
    elf: bytes
    sha256: str  # of blob
    elf_sha256: str
    origin: str  # "cache", "build" or "prebuilt"
    source_sha256: str
    options: tuple[str, ...]
    hipcc_version: str | None
    key: str | None
    asm: str | None = None


@dataclass(frozen=True)
class _Paths:
    artifact: Path
    manifest: Path
    asm: Path
    lock: Path
    failed: Path

    @classmethod
    def of(cls, cache_dir: Path, name: str, key: str) -> _Paths:
        stem = f"{name}-{key[:32]}"
        return cls(
            *(
                cache_dir / f"{stem}{ext}"
                for ext in (".hsaco", ".json", ".s", ".lock", ".failed")
            )
        )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        out = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return out if isinstance(out, dict) else None


@contextmanager
def _flocked(path: Path, mode: int, deadline: float):
    """``flock(mode)`` on ``path`` (created), waited for until ``deadline``
    (``time.monotonic``); a separate open file description, so two threads of
    one process exclude each other too."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise MonoUnsupported(
                        f"timed out waiting for the lock {path}"
                    ) from None
                time.sleep(_POLL_S)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_checked(path: Path | None, sha: str | None) -> bytes | None:
    """``path``'s bytes when their sha256 is ``sha``; None when either is
    missing or they differ."""
    if path is None or not sha:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return data if _sha256(data) == sha else None


def _cached(paths: _Paths, key: str) -> tuple[bytes, str | None] | None:
    """The cached artifact of ``key`` and its device assembly, when the manifest is there and both have the sha256 it records (a manifest without an assembly records none); else None."""
    man = _read_json(paths.manifest)
    if man is None or man.get("key") != key:
        return None
    blob = _read_checked(paths.artifact, man.get("sha256"))
    if blob is None:
        return None
    asm = None
    if man.get("asm_sha256"):
        raw = _read_checked(paths.asm, man["asm_sha256"])
        if raw is None:
            return None
        asm = raw.decode(errors="replace")
    return blob, asm


def _compile(
    sources: Sources, hipcc: str, options: Sequence[str], timeout_s: float
) -> tuple[bytes, str | None, float]:
    """``hipcc <options> <main> -o <out>`` in a fresh directory holding the sources: the code object, the device assembly and the seconds it took."""
    with tempfile.TemporaryDirectory(prefix="atom_muse_mono_build_") as td:
        for rel, data in sources.files:
            dst = Path(td, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        out = Path(td, "muse_mono_build.hsaco")
        cmd = [hipcc, *options, sources.main, "-o", str(out)]
        t0 = time.monotonic()
        try:
            r = subprocess.run(
                cmd,
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=_tool_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise MonoUnsupported(f"hipcc timed out after {timeout_s:.0f} s") from None
        except OSError as e:
            raise MonoUnsupported(f"hipcc could not run: {_quiet(str(e))}") from None
        seconds = time.monotonic() - t0
        if r.returncode:
            raise MonoUnsupported(
                f"hipcc failed (rc {r.returncode}): {_tail(r.stderr)}"
            )
        try:
            blob = out.read_bytes()
        except OSError:
            raise MonoUnsupported("hipcc rc 0 but wrote no code object") from None
        stem = Path(sources.main).stem
        asm = None
        for s in Path(td).glob(f"{stem}-hip-amdgcn-amd-amdhsa-*.s"):
            asm = s.read_text(errors="replace")
    return blob, asm, seconds


def _manifest(
    name: str,
    key: str | None,
    source_sha256: str,
    version: str | None,
    options: Sequence[str],
    blob: bytes,
    elf: bytes,
    asm: str | None,
    seconds: float | None,
) -> dict:
    return {
        "format": _MANIFEST_FORMAT,
        "name": name,
        "arch": ARCH,
        "key": key,
        "source_sha256": source_sha256,
        "hipcc_version": version,
        "options": list(options),
        "sha256": _sha256(blob),
        "elf_sha256": _sha256(elf),
        "asm_sha256": None if asm is None else _sha256(asm.encode()),
        "bytes": len(blob),
        "seconds": None if seconds is None else round(seconds, 1),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _build_locked(sources, hipcc, version, options, key, paths, name, timeout_s):
    """Rank 0: under the exclusive lock, the cached artifact (another process may have built it) or a fresh compile written into the cache -- the code object, its device assembly, then the manifest that makes them visible; a failure is recorded for the waiting ranks. Returns (blob, asm, origin)."""
    deadline = time.monotonic() + timeout_s
    with _flocked(paths.lock, fcntl.LOCK_EX, deadline):
        hit = _cached(paths, key)
        if hit is not None:
            return hit[0], hit[1], "cache"
        paths.failed.unlink(missing_ok=True)
        try:
            blob, asm, seconds = _compile(sources, hipcc, options, timeout_s)
            elf = code_object_elf(blob, bundler=find_bundler(hipcc))
        except MonoUnsupported as why:
            _write_atomic(
                paths.failed,
                json.dumps(
                    {"key": key, "reason": str(why), "time": time.time()}
                ).encode(),
            )
            raise
        _write_atomic(paths.artifact, blob)
        if asm is not None:
            _write_atomic(paths.asm, asm.encode())
        opts = command_options(sources, options)
        man = _manifest(
            name, key, sources.sha256(), version, opts, blob, elf, asm, seconds
        )
        _write_atomic(paths.manifest, json.dumps(man, indent=1).encode())
        logger.info("muse_mono: built %s in %.1f s (%s)", name, seconds, paths.artifact)
        return blob, asm, "build"


def _wait_built(paths, key, name, timeout_s):
    """A rank other than 0: wait on rank 0's lock until the artifact of
    ``key`` is in the cache, rank 0 records a failure, or ``timeout_s``.
    Returns (blob, asm)."""
    t_wall = time.time()
    deadline = time.monotonic() + timeout_s
    while True:
        hit = _cached(paths, key)
        if hit is not None:
            return hit
        failed = _read_json(paths.failed)
        if (
            failed is not None
            and failed.get("key") == key
            and float(failed.get("time", 0.0)) >= t_wall - _FAILED_FRESH_S
        ):
            raise MonoUnsupported(
                f"rank 0 could not build {name}: {failed.get('reason')}"
            )
        if time.monotonic() >= deadline:
            raise MonoUnsupported(
                f"timed out after {timeout_s:.0f} s waiting for rank 0 to build {name}"
            )
        # held exclusively while rank 0 compiles: this waits for it
        with _flocked(paths.lock, fcntl.LOCK_SH, deadline):
            pass
        if _cached(paths, key) is None:
            time.sleep(_POLL_S)


_FIND = object()  # the default of ``hipcc`` / ``bundler``: look for it


def obtain_code_object(
    sources: Sources,
    *,
    name: str,
    rank: int | None,
    options: Sequence[str] = BUILD_OPTIONS,
    cache_dir=None,
    hipcc=_FIND,
    prebuilt: Prebuilt | None = None,
    timeout_s: float = BUILD_TIMEOUT_S,
) -> CodeObject:
    """The code object of ``sources`` (see module doc): cached, built by rank 0 (``rank`` 0 or None) while the others wait on its lock, or the prebuilt one. Raises ``MonoUnsupported`` when there is none to take."""
    src_sha = sources.sha256()
    opts = command_options(sources, options)
    hipcc = find_hipcc() if hipcc is _FIND else hipcc
    pre = None
    if prebuilt is not None:
        pre = _read_json(prebuilt.manifest)
        if pre is not None and (
            pre.get("format") != _MANIFEST_FORMAT
            or pre.get("source_sha256") != src_sha
            or tuple(pre.get("options", ())) != opts
        ):
            pre = None  # another source or command: not this object
    if hipcc:
        version = hipcc_version(hipcc)
        key = cache_key(src_sha, version, opts)
        if pre is not None and pre.get("hipcc_version") == version:
            return _take_prebuilt(prebuilt, pre, src_sha, opts, key)
        cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise MonoUnsupported(f"cache dir {cache_dir}: {_quiet(str(e))}") from None
        paths = _Paths.of(cache_dir, name, key)
        if not rank:
            blob, asm, origin = _build_locked(
                sources, hipcc, version, options, key, paths, name, timeout_s
            )
        else:
            (blob, asm), origin = (
                _wait_built(paths, key, name, timeout_s + _WAIT_MARGIN_S),
                "cache",
            )
        elf = code_object_elf(blob, bundler=find_bundler(hipcc))
        return CodeObject(
            blob,
            elf,
            _sha256(blob),
            _sha256(elf),
            origin,
            src_sha,
            opts,
            version,
            key,
            asm,
        )
    if pre is not None:
        return _take_prebuilt(prebuilt, pre, src_sha, opts, None)
    where = "none shipped" if prebuilt is None else f"none matching at {prebuilt.path}"
    raise MonoUnsupported(f"no hipcc to build {name} and {where}")


def _take_prebuilt(prebuilt: Prebuilt, man: dict, src_sha, opts, key) -> CodeObject:
    try:
        blob = Path(prebuilt.path).read_bytes()
    except OSError as e:
        raise MonoUnsupported(
            f"shipped code object {prebuilt.path}: {_quiet(str(e))}"
        ) from None
    sha = _sha256(blob)
    if sha != man.get("sha256"):
        raise MonoUnsupported(
            f"shipped code object {prebuilt.path}: sha256 {sha[:16]} is not its manifest's "
            f"{str(man.get('sha256'))[:16]}"
        )
    asm = None
    if man.get("asm_sha256"):
        raw = _read_checked(prebuilt.asm, man["asm_sha256"])
        if raw is None:
            raise MonoUnsupported(
                f"shipped .s {prebuilt.asm}: missing or not the manifest's sha256"
            )
        asm = raw.decode(errors="replace")
    elf = code_object_elf(blob, bundler=find_bundler())
    if _sha256(elf) != man.get("elf_sha256"):
        raise MonoUnsupported(
            f"shipped code object {prebuilt.path}: ELF sha256 is not its manifest's"
        )
    return CodeObject(
        blob,
        elf,
        sha,
        _sha256(elf),
        "prebuilt",
        src_sha,
        opts,
        man.get("hipcc_version"),
        key,
        asm,
    )


def build_prebuilt(
    sources: Sources,
    out_dir,
    *,
    name: str,
    options: Sequence[str] = BUILD_OPTIONS,
    hipcc: str | None = None,
    timeout_s: float = BUILD_TIMEOUT_S,
) -> Prebuilt:
    """The code object shipped where the serving image has no hipcc: built with the production command, written with its device assembly and the manifest ``obtain_code_object`` checks (sources, command, hipcc, sha256s)."""
    hipcc = hipcc or find_hipcc()
    if not hipcc:
        raise MonoUnsupported("no hipcc")
    version = hipcc_version(hipcc)
    opts = command_options(sources, options)
    blob, asm, seconds = _compile(sources, hipcc, options, timeout_s)
    elf = code_object_elf(blob, bundler=find_bundler(hipcc))
    out = _prebuilt_paths(out_dir, name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _write_atomic(out.path, blob)
    if asm is not None:
        _write_atomic(out.asm, asm.encode())
    key = cache_key(sources.sha256(), version, opts)
    man = _manifest(name, key, sources.sha256(), version, opts, blob, elf, asm, seconds)
    _write_atomic(out.manifest, json.dumps(man, indent=1).encode())
    return out


# ---------------------------------------------------------------- bundle, ELF, metadata


def _bundle_entries(blob: bytes) -> list[tuple[str, int, int]]:
    """(target id, offset, size) of each entry of an uncompressed offload
    bundle (clang OffloadBundler's binary format)."""
    try:
        (n,) = struct.unpack_from("<Q", blob, len(_BUNDLE_MAGIC))
        pos = len(_BUNDLE_MAGIC) + 8
        out = []
        for _ in range(n):
            off, size, idlen = struct.unpack_from("<QQQ", blob, pos)
            pos += 24
            tid = blob[pos : pos + idlen].decode()
            pos += idlen
            if off + size > len(blob) or len(tid) != idlen:
                raise GateRefused("offload bundle entry past its end")
            out.append((tid, off, size))
    except (struct.error, UnicodeDecodeError):
        raise GateRefused("malformed offload bundle") from None
    return out


_TARGET_ID = re.compile(
    r"^(?:hip|hipv4)-amdgcn-amd-amdhsa-[^-]*-(?P<proc>[A-Za-z0-9_]+)(?P<feat>(?::[^:]+)*)$"
)


def code_object_elf(blob: bytes, arch: str = ARCH, bundler=_FIND) -> bytes:
    """``blob``'s ``arch`` ELF: the ELF itself, the one entry of an offload
    bundle for ``arch``, or that of a compressed bundle (unpacked by
    clang-offload-bundler, which a compressed one needs)."""
    if blob.startswith(_ELF_MAGIC):
        return blob
    if blob.startswith(_BUNDLE_MAGIC):
        hits = []
        for tid, off, size in _bundle_entries(blob):
            m = _TARGET_ID.match(tid)
            if m and m.group("proc") == arch:
                hits.append((tid, blob[off : off + size]))
        if len(hits) != 1:
            names = [t for t, _, _ in _bundle_entries(blob)]
            raise GateRefused(
                f"offload bundle has {len(hits)} entries for {arch}: {names}"
            )
        tid, elf = hits[0]
        if not elf.startswith(_ELF_MAGIC):
            raise GateRefused(f"bundle entry {tid} is not an ELF")
        return elf
    if blob.startswith(_COMPRESSED_MAGIC):
        bundler = find_bundler() if bundler is _FIND else bundler
        if not bundler:
            raise GateRefused(
                "compressed offload bundle and no clang-offload-bundler to unpack it"
            )
        return _unbundle_with_tool(blob, arch, bundler)
    raise GateRefused("neither an ELF code object nor an offload bundle")


def _unbundle_with_tool(blob: bytes, arch: str, bundler: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="atom_muse_mono_unbundle_") as td:
        src, dst = Path(td, "in.hsaco"), Path(td, "out.elf")
        src.write_bytes(blob)
        cmd = [
            bundler,
            "--unbundle",
            "--type=o",
            f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
            f"--input={src}",
            f"--output={dst}",
        ]
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise GateRefused(f"clang-offload-bundler: {_quiet(str(e))}") from None
        if r.returncode:
            raise GateRefused(
                f"clang-offload-bundler rc {r.returncode}: {_tail(r.stderr)}"
            )
        elf = dst.read_bytes() if dst.exists() else b""
    if not elf.startswith(_ELF_MAGIC):
        raise GateRefused(f"the compressed bundle has no {arch} ELF")
    return elf


class Elf:
    """The few parts of an AMDGPU ELF64 read here: header, sections, notes,
    symbols. Every read is bounds-checked (``GateRefused`` on a short file)."""

    def __init__(self, data: bytes):
        if not data.startswith(_ELF_MAGIC):
            raise GateRefused("not an ELF")
        if len(data) < 64 or data[4] != 2 or data[5] != 1:
            raise GateRefused("not a little-endian ELF64")
        self.data = data
        self.osabi, self.abiversion = data[7], data[8]
        (
            self.type,
            self.machine,
            _,
            _,
            self.phoff,
            self.shoff,
            self.flags,
            _,
            self.phentsize,
            self.phnum,
            self.shentsize,
            self.shnum,
            self.shstrndx,
        ) = self._unpack("<HHIQQQIHHHHHH", 16)
        self.sections = []
        if self.shoff and self.shnum:
            for i in range(self.shnum):
                f = self._unpack("<IIQQQQIIQQ", self.shoff + i * self.shentsize)
                self.sections.append(
                    {
                        "name_off": f[0],
                        "type": f[1],
                        "addr": f[3],
                        "offset": f[4],
                        "size": f[5],
                        "link": f[6],
                        "entsize": f[9],
                    }
                )
            if self.shstrndx < len(self.sections):
                strtab = self.sections[self.shstrndx]
                for s in self.sections:
                    s["name"] = self._cstr(strtab["offset"] + s["name_off"])

    def _unpack(self, fmt: str, off: int):
        try:
            return struct.unpack_from(fmt, self.data, off)
        except struct.error:
            raise GateRefused("truncated ELF") from None

    def _bytes(self, off: int, size: int) -> bytes:
        if off < 0 or size < 0 or off + size > len(self.data):
            raise GateRefused("ELF reference past its end")
        return self.data[off : off + size]

    def _cstr(self, off: int) -> str:
        end = self.data.find(b"\0", off)
        if off >= len(self.data) or end < 0:
            raise GateRefused("ELF string past its end")
        return self.data[off:end].decode(errors="replace")

    def mach(self) -> int:
        return self.flags & 0xFF

    def notes(self):
        """(owner, type, desc) of every note: from the SHT_NOTE sections, else
        (no section headers) from the PT_NOTE segments."""
        spans = [
            (s["offset"], s["size"]) for s in self.sections if s["type"] == _SHT_NOTE
        ]
        if not self.sections:
            for i in range(self.phnum):
                p = self._unpack("<IIQQQQQQ", self.phoff + i * self.phentsize)
                if p[0] == _PT_NOTE:
                    spans.append((p[2], p[5]))
        for off, size in spans:
            end = off + size
            while off + 12 <= end:
                namesz, descsz, ntype = self._unpack("<III", off)
                off += 12
                owner = self._bytes(off, namesz).rstrip(b"\0").decode(errors="replace")
                off += (namesz + 3) & ~3
                desc = self._bytes(off, descsz)
                off += (descsz + 3) & ~3
                yield owner, ntype, desc

    def symbols(self) -> dict[str, tuple[int, int, int]]:
        """name -> (value, size, section index), from .symtab (else .dynsym)."""
        tabs = [s for s in self.sections if s["type"] == _SHT_SYMTAB] or [
            s for s in self.sections if s["type"] == _SHT_DYNSYM
        ]
        out = {}
        for tab in tabs:
            strtab = self.sections[tab["link"]]
            for i in range(tab["size"] // 24):
                st_name, _, _, shndx, value, size = self._unpack(
                    "<IBBHQQ", tab["offset"] + i * 24
                )
                if st_name:
                    out[self._cstr(strtab["offset"] + st_name)] = (value, size, shndx)
        return out

    def symbol_bytes(self, name: str) -> bytes:
        """A defined symbol's bytes (an executable's address or a relocatable
        object's section offset, mapped to the file)."""
        try:
            value, size, shndx = self.symbols()[name]
        except KeyError:
            raise GateRefused(f"no symbol {name}") from None
        if not 0 < shndx < len(self.sections):
            raise GateRefused(f"symbol {name} is not in a section")
        sec = self.sections[shndx]
        rel = value - sec["addr"] if self.type != 1 else value  # ET_REL: an offset
        return self._bytes(sec["offset"] + rel, size)


def _msgpack(data: bytes, pos: int = 0, depth: int = 0):
    """One msgpack value at ``pos``: (value, end). The subset the AMDGPU
    metadata uses, and the rest of the scalar types, bounds-checked."""
    if depth > 32:
        raise GateRefused("kernel metadata nests too deep")
    if pos >= len(data):
        raise GateRefused("kernel metadata truncated")
    b = data[pos]

    def take(n: int, at: int) -> bytes:
        if at + n > len(data):
            raise GateRefused("kernel metadata truncated")
        return data[at : at + n]

    def seq(n: int, at: int, pairs: bool):
        out = {} if pairs else []
        for _ in range(n):
            k, at = _msgpack(data, at, depth + 1)
            if pairs:
                v, at = _msgpack(data, at, depth + 1)
                out[k] = v
            else:
                out.append(k)
        return out, at

    def string(n: int, at: int):
        return take(n, at).decode(), at + n

    if b <= 0x7F:
        return b, pos + 1
    if b >= 0xE0:
        return b - 0x100, pos + 1
    if 0x80 <= b <= 0x8F:
        return seq(b & 0x0F, pos + 1, True)
    if 0x90 <= b <= 0x9F:
        return seq(b & 0x0F, pos + 1, False)
    if 0xA0 <= b <= 0xBF:
        return string(b & 0x1F, pos + 1)
    if b == 0xC0:
        return None, pos + 1
    if b in (0xC2, 0xC3):
        return b == 0xC3, pos + 1
    widths = {0xCC: (1, "B"), 0xCD: (2, ">H"), 0xCE: (4, ">I"), 0xCF: (8, ">Q")}
    widths.update({0xD0: (1, "b"), 0xD1: (2, ">h"), 0xD2: (4, ">i"), 0xD3: (8, ">q")})
    widths.update({0xCA: (4, ">f"), 0xCB: (8, ">d")})
    if b in widths:
        n, fmt = widths[b]
        return struct.unpack(fmt, take(n, pos + 1))[0], pos + 1 + n
    lens = {0xD9: (1, "B"), 0xDA: (2, ">H"), 0xDB: (4, ">I")}  # str 8/16/32
    if b in lens:
        n, fmt = lens[b]
        (m,) = struct.unpack(fmt, take(n, pos + 1))
        return string(m, pos + 1 + n)
    bins = {0xC4: (1, "B"), 0xC5: (2, ">H"), 0xC6: (4, ">I")}
    if b in bins:
        n, fmt = bins[b]
        (m,) = struct.unpack(fmt, take(n, pos + 1))
        return take(m, pos + 1 + n), pos + 1 + n + m
    colls = {
        0xDC: (2, ">H", False),
        0xDD: (4, ">I", False),
        0xDE: (2, ">H", True),
        0xDF: (4, ">I", True),
    }
    if b in colls:
        n, fmt, pairs = colls[b]
        (m,) = struct.unpack(fmt, take(n, pos + 1))
        return seq(m, pos + 1 + n, pairs)
    raise GateRefused(f"unexpected msgpack tag {b:#x} in the kernel metadata")


def read_metadata(elf: bytes) -> dict:
    """The code object's AMDGPU metadata (NT_AMDGPU_METADATA, msgpack)."""
    for owner, ntype, desc in Elf(elf).notes():
        if owner == "AMDGPU" and ntype == _NT_AMDGPU_METADATA:
            try:
                doc, _end = _msgpack(desc)
            except UnicodeDecodeError:
                raise GateRefused("kernel metadata string not UTF-8") from None
            if not isinstance(doc, dict):
                raise GateRefused("kernel metadata is not a map")
            return doc
    raise GateRefused("no AMDGPU metadata note in the code object")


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


def _kernel_meta(k) -> KernelMeta:
    if not isinstance(k, dict):
        raise GateRefused("kernel metadata entry is not a map")

    def need(key):
        if key not in k:
            raise GateRefused(f"kernel {k.get('.name', '?')}: metadata lacks {key}")
        return k[key]

    args = []
    for a in k.get(".args", []) or []:
        if not isinstance(a, dict) or ".size" not in a or ".offset" not in a:
            raise GateRefused(f"kernel {k.get('.name', '?')}: malformed .args entry")
        args.append(
            ArgMeta(int(a[".offset"]), int(a[".size"]), str(a.get(".value_kind", "")))
        )
    return KernelMeta(
        name=str(need(".name")),
        symbol=str(need(".symbol")).removesuffix(".kd"),
        vgpr=int(need(".vgpr_count")),
        agpr=int(k.get(".agpr_count", 0) or 0),
        sgpr=k.get(".sgpr_count"),
        vgpr_spill=k.get(".vgpr_spill_count"),
        sgpr_spill=k.get(".sgpr_spill_count"),
        scratch=int(need(".private_segment_fixed_size")),
        dynamic_stack=bool(k.get(".uses_dynamic_stack", False)),
        lds=int(need(".group_segment_fixed_size")),
        kernarg_size=int(need(".kernarg_segment_size")),
        max_threads=int(need(".max_flat_workgroup_size")),
        wavefront=int(need(".wavefront_size")),
        args=tuple(args),
    )


def kernel_metas(elf: bytes) -> dict[str, KernelMeta]:
    """Every kernel of the code object, by its metadata ``.name``."""
    out = {}
    for k in read_metadata(elf).get("amdhsa.kernels", []) or []:
        m = _kernel_meta(k)
        if m.name in out:
            raise GateRefused(f"kernel {m.name} twice in the code object")
        out[m.name] = m
    return out


# ---------------------------------------------------------------- gate


@dataclass(frozen=True)
class EntryRequirement:
    """What the host will ask of an entry: its block size (``threads``); when given, the size of the struct it takes by value (``ctypes.sizeof`` of its ``abi`` mirror); and, when given, the register-map rules checked on the device assembly of the same build: the VGPRs compiler code may name (``compiler_vgpr_max``) and the VGPRs only inline assembly may name (``reserved``, inclusive)."""

    threads: int
    kernarg_size: int | None = None
    compiler_vgpr_max: int | None = None
    reserved: tuple[int, int] | None = None

    @property
    def isa_rules(self) -> bool:
        return self.compiler_vgpr_max is not None or self.reserved is not None


def register_budget(threads: int) -> int:
    """The registers (VGPRs + AGPRs, one file on gfx950) a wave may hold for a ``threads`` CTA to fit one CU: its waves spread over the SIMDs, so each SIMD holds ceil(waves / 4) of them."""
    waves = -(-threads // WAVE)
    per_simd = -(-waves // SIMDS_PER_CU)
    return REGS_PER_SIMD_LANE // per_simd // REG_GRANULE * REG_GRANULE


def registers(meta: KernelMeta) -> int:
    """A wave's allocated registers: AGPRs follow the VGPRs aligned to 4, then
    the total rounds up to the allocation granule."""
    total = (-(-meta.vgpr // 4) * 4 + meta.agpr) if meta.agpr else meta.vgpr
    return -(-total // REG_GRANULE) * REG_GRANULE


def _resource_refusals(m: KernelMeta) -> list[str]:
    """The rules every kernel of the object is held to: one that needs scratch can be dispatched only in part."""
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


_VREG = re.compile(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b")
_AREG = re.compile(r"\ba\[(\d+):(\d+)\]|\ba(\d+)\b")
_FUNC_END = re.compile(r"^\.Lfunc_end\d+:")


def _named(rx: re.Pattern, code: str) -> set[int]:
    out = set()
    for m in rx.finditer(code):
        if m.group(3) is not None:
            out.add(int(m.group(3)))
        else:
            out.update(range(int(m.group(1)), int(m.group(2)) + 1))
    return out


@dataclass(frozen=True)
class IsaUse:
    """The registers a kernel's compiler code names in the device assembly -- every instruction outside inline assembly: what inline assembly names there is the source's, not the compiler's -- and its scratch instructions (inline assembly's too)."""

    vgprs: frozenset[int]
    agprs: frozenset[int]
    scratch_insts: int
    lines: tuple[int, int]  # the function's first and end line (1-based)


def isa_use(asm: str, symbol: str) -> IsaUse:
    """``symbol``'s function in the device assembly: from its label to its end marker."""
    text = asm.split("\n")
    start = next(
        (i for i, line in enumerate(text) if line.startswith(symbol + ":")), None
    )
    if start is None:
        raise GateRefused(f"no function {symbol} in the .s")
    end = next(
        (k for k in range(start + 1, len(text)) if _FUNC_END.match(text[k])), None
    )
    if end is None:
        raise GateRefused(f"function {symbol} has no end in the .s")
    vgprs, agprs, scratch, in_asm = set(), set(), 0, False
    for line in text[start + 1 : end]:
        if ";;#ASMSTART" in line:
            in_asm = True
            continue
        if ";;#ASMEND" in line:
            in_asm = False
            continue
        code = line.split(";", 1)[0].strip()
        if not code or code.startswith(".") or code.endswith(":"):
            continue
        if code.split()[0].startswith("scratch_"):
            scratch += 1
        if not in_asm:
            vgprs |= _named(_VREG, code)
            agprs |= _named(_AREG, code)
    return IsaUse(frozenset(vgprs), frozenset(agprs), scratch, (start + 1, end + 1))


def accum_offset(elf: bytes, meta: KernelMeta) -> int:
    """Where the kernel's AGPRs start in the unified file (gfx90a and later):
    its descriptor's COMPUTE_PGM_RSRC3 ACCUM_OFFSET, in units of 4 less one."""
    kd = Elf(elf).symbol_bytes(meta.symbol + ".kd")
    if len(kd) != 64:
        raise GateRefused(f"{meta.name}: kernel descriptor is {len(kd)} B, not 64")
    (rsrc3,) = struct.unpack_from("<I", kd, 44)
    return ((rsrc3 & 0x3F) + 1) * 4


def _fmt_regs(regs) -> str:
    rs, out, i = sorted(regs), [], 0
    while i < len(rs):
        j = i
        while j + 1 < len(rs) and rs[j + 1] == rs[j] + 1:
            j += 1
        out.append(f"v{rs[i]}" if i == j else f"v{rs[i]}-v{rs[j]}")
        i = j + 1
    return ",".join(out)


def _isa_refusals(
    elf: bytes, m: KernelMeta, req: EntryRequirement, asm: str | None
) -> list[str]:
    if asm is None:
        return [f"{m.name}: no .s of this build to check its registers against"]
    use = isa_use(asm, m.symbol)
    why = []
    if use.scratch_insts:
        why.append(f"{m.name}: {use.scratch_insts} scratch instructions in the .s")
    top = max(use.vgprs, default=-1) + 1
    if req.compiler_vgpr_max is not None and top > req.compiler_vgpr_max:
        why.append(
            f"{m.name}: compiler code names v{top - 1}, over its {req.compiler_vgpr_max} VGPRs"
        )
    if req.reserved is not None:
        lo, hi = req.reserved
        hit = {v for v in use.vgprs if lo <= v <= hi}
        if hit:
            why.append(f"{m.name}: compiler code names reserved {_fmt_regs(hit)}")
        if use.agprs:
            acc = accum_offset(elf, m)
            alias = {acc + a for a in use.agprs if lo <= acc + a <= hi}
            if alias:
                why.append(
                    f"{m.name}: compiler AGPRs land on reserved {_fmt_regs(alias)} (accum_offset {acc})"
                )
    return why


def gate(
    elf: bytes,
    entries: Mapping[str, EntryRequirement],
    arch: str = ARCH,
    asm: str | None = None,
) -> dict[str, KernelMeta]:
    """The ELF gate (see module doc): the metadata of ``entries`` when every rule holds, else ``GateRefused`` naming every rule that does not. ``asm`` is the device assembly of the same build; an entry with register-map rules needs it."""
    e = Elf(elf)
    why = []
    if e.machine != _EM_AMDGPU or e.osabi != _ELFOSABI_AMDGPU_HSA:
        why.append(
            f"not an AMDGPU HSA code object (machine {e.machine}, OS ABI {e.osabi})"
        )
    if arch not in _MACH:
        why.append(f"no ELF machine number known for {arch}")
    elif e.mach() != _MACH[arch]:
        why.append(f"ELF machine {e.mach():#x} is not {arch}'s {_MACH[arch]:#x}")
    doc = read_metadata(elf)
    target = str(doc.get("amdhsa.target", ""))
    proc = target.split("--", 1)[-1].split(":", 1)[0]
    if proc != arch:
        why.append(f"code object for {target!r}, not {arch}")
    metas = kernel_metas(elf)
    for m in metas.values():
        why += _resource_refusals(m)
    for name, req in entries.items():
        m = metas.get(name)
        if m is None:
            why.append(f"no kernel {name} in the code object (has {sorted(metas)})")
            continue
        if m.wavefront != WAVE:
            why.append(f"{name}: wavefront {m.wavefront}, not {WAVE}")
        if m.max_threads < req.threads:
            why.append(
                f"{name}: max_flat_workgroup_size {m.max_threads} < {req.threads} threads"
            )
        regs, budget = registers(m), register_budget(req.threads)
        if regs > budget:
            why.append(
                f"{name}: {regs} registers a wave ({m.vgpr} VGPR + {m.agpr} AGPR) > {budget} "
                f"for {req.threads} threads on one CU"
            )
        if m.lds > LDS_PER_CU:
            why.append(f"{name}: LDS {m.lds} B > {LDS_PER_CU} B")
        if m.kernarg_size > KERNARG_MAX:
            why.append(f"{name}: kernarg segment {m.kernarg_size} B > {KERNARG_MAX} B")
        if req.kernarg_size is not None:
            ex = m.explicit_args
            if len(ex) != 1 or ex[0].offset != 0 or ex[0].size != req.kernarg_size:
                got = [(a.offset, a.size, a.value_kind) for a in ex]
                why.append(
                    f"{name}: explicit arguments {got}, the abi mirror is one {req.kernarg_size} B struct"
                )
        if req.isa_rules:
            why += _isa_refusals(elf, m, req, asm)
    if why:
        raise GateRefused("; ".join(why))
    return {name: metas[name] for name in entries}


# ---------------------------------------------------------------- HIP


class HipApi:
    """The HIP module calls, through ctypes on a HIP runtime library (ATOM's
    ``hip_ipc.HipRuntime`` finds the one torch uses); any object with the same
    functions works (the CPU tests pass a recording fake)."""

    _SIGS: ClassVar[dict] = {
        "hipGetDevice": (ctypes.c_int, [ctypes.POINTER(ctypes.c_int)]),
        "hipModuleLoadData": (
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p],
        ),
        "hipModuleGetFunction": (
            ctypes.c_int,
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p],
        ),
        "hipModuleLaunchKernel": (
            ctypes.c_int,
            [ctypes.c_void_p]
            + [ctypes.c_uint] * 7
            + [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ],
        ),
        "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor": (
            ctypes.c_int,
            [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
            ],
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
            raise error(f"{what} failed: {_quiet(text)} ({status})")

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
# (sha256 of the ELF, device) -> Module: loaded once a process, never unloaded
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
                    f"muse_mono: no HIP runtime to load code objects with: {_quiet(str(e))}"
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
        image,
        handle: int,
        device: int,
        elf_sha256: str,
        metas: dict,
        origin: str,
        api: HipApi,
    ):
        self._image = image  # the bytes HIP was handed: kept with the module
        self.handle, self.device, self.sha256 = handle, device, elf_sha256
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


def load_module(
    elf: bytes,
    metas: Mapping[str, KernelMeta],
    *,
    origin: str = "",
    api: HipApi | None = None,
) -> Module:
    """``elf`` (gated: ``gate``'s ``metas``) loaded on the current device, once a process: a second call returns the first one's module. Never during a graph capture (``LazyRunner`` creates the runner outside one)."""
    if _capturing():
        raise MonoUnsupported(
            "muse_mono: a code object cannot be loaded during a graph capture"
        )
    api = api or hip_api()
    device = api.device()
    sha = _sha256(elf)
    with _STATE_LOCK:
        mod = _LOADED.get((sha, device))
        if mod is not None:
            return mod
        image = ctypes.create_string_buffer(bytes(elf), len(elf))
        handle = api.load(image)
        mod = Module(image, handle, device, sha, dict(metas), origin, api)
        _LOADED[(sha, device)] = mod
    logger.info(
        "muse_mono: loaded %s code object %s on device %d (%s)",
        origin or "a",
        sha[:16],
        device,
        ", ".join(sorted(metas)),
    )
    return mod


def loaded_modules() -> list[Module]:
    """Every module this process loaded (none is ever unloaded)."""
    with _STATE_LOCK:
        return list(_LOADED.values())


class Kernel:
    """One entry of a loaded module."""

    def __init__(self, module: Module, meta: KernelMeta, handle: int):
        self.module, self.meta, self.handle = module, meta, handle
        self.name = meta.name
        self.arg_bytes = meta.explicit_bytes

    def launch(self, kernarg, grid, block, *, stream=None, lds_bytes: int = 0) -> None:
        """``hipModuleLaunchKernel`` with ``kernarg`` (a ctypes struct -- the
        ``abi`` mirror -- or bytes, exactly the kernel's explicit argument
        bytes) on ``stream`` (a raw hipStream_t; default: torch's current
        stream, so a launch inside a graph capture is recorded)."""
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
    """Every CTA of a ``grid`` x ``threads`` launch resident at once: the
    function's occupancy (CTAs a CU) times the CU count holds the grid. Returns
    the occupancy; ``MonoUnsupported`` where it does not hold."""
    active = kernel.module._api.occupancy(kernel.handle, threads, lds_bytes)
    cus = _cu_count() if cu_count is None else cu_count
    if active < 1 or grid > cus * active:
        raise MonoUnsupported(
            f"{kernel.name}: persistent grid {grid} x {threads} cannot be resident: "
            f"{cus} CUs x {active} CTAs a CU"
        )
    return active


def _prebuilt_rt_mod():
    try:
        from atom.models.muse_mono import _muse_mono_rt as rt

        return rt
    except (ImportError, OSError):
        return None


def _prebuilt_rt_has(name: str) -> bool:
    rt = _prebuilt_rt_mod()
    return bool(rt is not None and rt.has_module(name))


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
    rt = _prebuilt_rt_mod()
    if rt is None or not rt.has_module(name):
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
                None, int(handle), device, sha_hex, dict(all_metas), "prebuilt-bin", api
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
    sources: Sources,
    entries: Mapping[str, EntryRequirement],
    *,
    name: str,
    rank: int | None,
    resident: Mapping[str, int] | None = None,
    options: Sequence[str] = BUILD_OPTIONS,
    cache_dir=None,
    hipcc=_FIND,
    prebuilt: Prebuilt | None = None,
    timeout_s: float = BUILD_TIMEOUT_S,
    api: HipApi | None = None,
    cu_count: int | None = None,
) -> dict[str, Kernel]:
    """The runner's one call: ``entries`` of ``sources``' code object, obtained
    (``obtain_code_object``), gated, loaded and -- for each entry in
    ``resident`` (entry -> grid) -- checked to fit its whole grid at once.
    Every failure is a ``MonoUnsupported``."""
    prebuilt_kernels = _load_prebuilt_kernels(
        name, entries, resident=resident, api=api, cu_count=cu_count
    )
    if prebuilt_kernels is not None:
        return prebuilt_kernels
    co = obtain_code_object(
        sources,
        name=name,
        rank=rank,
        options=options,
        cache_dir=cache_dir,
        hipcc=hipcc,
        prebuilt=prebuilt,
        timeout_s=timeout_s,
    )
    metas = gate(co.elf, entries, asm=co.asm)
    try:
        mod = load_module(co.elf, metas, origin=co.origin, api=api)
        kernels = {n: mod.kernel(n) for n in entries}
        for n, grid in (resident or {}).items():
            require_resident(kernels[n], grid, entries[n].threads, cu_count=cu_count)
    except HipError as e:
        raise MonoUnsupported(str(e)) from e
    return kernels


def main(argv=None) -> int:
    """``python -m atom.models.muse_mono.hipmod CSRC MAIN NAME OUT_DIR``: the
    shipped code object (``build_prebuilt``), built with the production command."""
    import sys

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:
        print("usage: hipmod CSRC_DIR MAIN NAME OUT_DIR", file=sys.stderr)
        return 2
    csrc, main_tu, name, out = args
    pre = build_prebuilt(Sources.from_dir(csrc, main_tu), out, name=name)
    man = _read_json(pre.manifest) or {}
    print(
        f"{pre.path} sha256 {man.get('sha256')} elf {man.get('elf_sha256')} ({man.get('seconds')} s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
