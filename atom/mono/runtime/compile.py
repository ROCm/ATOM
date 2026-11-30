# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Building a FlyDSL launcher without launching it, what its binary asks of the
GPU, and its hand-offs traced while it builds (``plan.check`` holds them to the
contract)."""

import re

from atom.mono.plan.check import RegionDecl, check
from atom.mono.plan.trace import Record, recording
from atom.mono.runtime.isa import disassemble, launcher_code_objects, objdump_path
from atom.process_env import scoped_env

# the code object's kernel metadata (msgpack): a key, then its value. The
# spill counts are absent from older code objects
_RESOURCE_KEYS = {
    "vgpr": b".vgpr_count",
    "sgpr": b".sgpr_count",
    "scratch": b".private_segment_fixed_size",
    "lds": b".group_segment_fixed_size",
    "vgpr_spill": b".vgpr_spill_count",
    "sgpr_spill": b".sgpr_spill_count",
}
_OPTIONAL = ("vgpr_spill", "sgpr_spill")
_SYMBOL_KEY = b".symbol"
_MANGLED = re.compile(r"_ZN((?:\d+\w+?)+)E")


def compile_only():
    """Launcher calls inside this block compile and do not run: FlyDSL's
    compile-only switch (flydsl.utils.env CompileEnvManager.compile_only), read
    at every call, makes a launcher compile, keep the binary in its in-memory
    cache and return without launching. A ``scoped_env``, so for one thread at
    a time: threads that compile together share one block around all of them."""
    return scoped_env(COMPILE_ONLY="1")


def compile_kernels(kernels) -> list:
    """Each ``(launcher, abi)`` of ``kernels`` compiled without a launch (its
    arguments ``abi.zeros()``); returns the launchers."""
    with compile_only():
        for launcher, abi in kernels:
            launcher(*abi.zeros())
    return [launcher for launcher, _ in kernels]


def compile_recorded(launcher, abi) -> Record:
    """``launcher`` compiled without a launch, and what its trace recorded
    (``plan.trace``: its hand-offs and its whole-wave reductions). FlyDSL
    traces a build before it looks it up, so a build in its disk cache is
    recorded too."""
    with recording() as rec:
        compile_kernels([(launcher, abi)])
    return rec


def trace(launcher, abi) -> Record:
    """``launcher``'s hand-offs, traced compile-only (no launch, no GPU needed
    with ``ARCH`` set); raises if no stage was traced."""
    rec = compile_recorded(launcher, abi)
    if not rec.stages:
        raise RuntimeError("nothing traced")
    return rec


def check_traced(
    launcher, abi, decls: list[RegionDecl], require_epoch: bool = False
) -> Record:
    """``trace`` ``launcher`` and ``check`` its hand-offs against ``decls``
    (raises ``plan.check.ContractError``; ``require_epoch``: ``check``'s);
    returns the trace."""
    rec = trace(launcher, abi)
    check(rec, decls, require_epoch)
    return rec


def used_scratch_bytes(launcher) -> int:
    """A compiled ``launcher``'s scratch (private segment) bytes a lane, the most
    of its code objects (``isa.launcher_code_objects``: raises if there is none,
    an unread size must not pass for none). A binary whose code never addresses
    its private segment counts 0: LLVM can leave one that no instruction
    touches (an SGPR spill slot whose spill code all went away, kept as a stack
    object, and the emergency scavenging slot it brings). Only a scratch access
    makes a dispatch depend on the scratch the runtime holds. Without the
    disassembler a private segment counts as used."""
    sizes = []
    for elf in launcher_code_objects(launcher):
        n = _note_uint(elf, _RESOURCE_KEYS["scratch"])
        sizes.append(n if n and _addresses_scratch(elf) else 0)
    return max(sizes)


def _addresses_scratch(elf: bytes) -> bool:
    """Whether the code object's code has a scratch instruction (gfx9.4+
    addresses its private segment through ``scratch_*`` alone: architected
    flat scratch, and a mono kernel has no alloca a flat access could reach);
    True without a disassembler."""
    if objdump_path() is None:
        return True
    return any(insn.op.startswith("scratch_") for insn in disassemble(elf))


def kernel_names(launcher) -> list[str]:
    """The kernel name of each code object a compiled ``launcher`` holds: a
    mono kernel's name spells its build's parameters."""
    return [_symbol(elf) for elf in launcher_code_objects(launcher)]


def launcher_resources(launcher) -> list[dict]:
    """``kernel_resources`` of each code object a compiled ``launcher`` holds
    (its ``_mem_cache``): what this process runs, unlike FlyDSL's disk cache,
    whose entries do not say which source tree built them."""
    return [kernel_resources(elf) for elf in launcher_code_objects(launcher)]


def kernel_resources(elf: bytes) -> dict:
    """What a code object's kernel asks of the GPU, from its metadata: ``name``
    (demangled when it is a plain nested name), ``vgpr``, ``sgpr``, ``scratch``
    (private segment bytes a lane), ``lds`` (bytes), and ``vgpr_spill`` /
    ``sgpr_spill`` (None when the code object predates them)."""
    out = {"name": _symbol(elf)}
    for field, key in _RESOURCE_KEYS.items():
        out[field] = _note_uint(elf, key, optional=field in _OPTIONAL)
    return out


def _note_uint(elf: bytes, key: bytes, optional: bool = False) -> int | None:
    """The kernel metadata's unsigned value under ``key`` (msgpack)."""
    at = elf.find(key)
    if at < 0:
        if optional:
            return None
        raise RuntimeError(f"no {key.decode()} in the code object")
    v = elf[at + len(key) :]
    if v[0] < 0x80:  # positive fixint
        return v[0]
    width = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}.get(v[0])
    if width is None:
        raise RuntimeError(f"unexpected msgpack tag {v[0]:#x} for {key.decode()}")
    return int.from_bytes(v[1 : 1 + width], "big")


def _symbol(elf: bytes) -> str:
    """The kernel's name from its ``.symbol`` (a msgpack str, ``<name>.kd``)."""
    at = elf.find(_SYMBOL_KEY)
    if at < 0:
        raise RuntimeError("no .symbol in the code object")
    v = elf[at + len(_SYMBOL_KEY) :]
    if 0xA0 <= v[0] <= 0xBF:  # fixstr
        n, v = v[0] & 0x1F, v[1:]
    elif v[0] == 0xD9:  # str8
        n, v = v[1], v[2:]
    elif v[0] == 0xDA:  # str16
        n, v = int.from_bytes(v[1:3], "big"), v[3:]
    else:
        raise RuntimeError(f"unexpected msgpack tag {v[0]:#x} for .symbol")
    name = v[:n].decode().removesuffix(".kd")
    m = _MANGLED.fullmatch(name)
    if m is None:
        return name
    parts, rest = [], m.group(1)
    while rest:
        digits = re.match(r"\d+", rest).group()
        size = int(digits)
        parts.append(rest[len(digits) : len(digits) + size])
        rest = rest[len(digits) + size :]
    return "::".join(parts)
