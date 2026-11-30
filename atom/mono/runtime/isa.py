# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A compiled launcher's code objects and their instructions, read whole or not
at all: every check that reads a kernel's code (its scratch accesses, its
whole-wave reductions, its MFMA hazards) reads it here.

``launcher_code_objects``: every object of every binary FlyDSL holds for a
launcher (its in-memory cache, ``_mem_cache``, each artifact's module text
``_ir_text``: FlyDSL keeps no public handle on them). ``disassemble``: an
object's instructions, from ROCm's ``llvm-objdump`` for the object's own
target (``--mcpu`` from its ELF header) with each instruction's encoding,
held to the code it came from: the instructions tile every executable
section from its first byte to its last, every line is one the reader knows,
and a direct branch's target is its encoded offset (LLVM's long branch, an
``s_setpc_b64`` of ``s_getpc_b64`` plus an immediate, is a direct branch
too). Any other indirect jump raises: no check here can follow it. The one
word ROCm 7.1.1's llvm-objdump fails to decode in our kernels, a scaled
MFMA's after its ``v_mfma_ld_scale_b32`` prefix, is read back as that MFMA
(``_splits_scaled_mfma``); any other undecoded word raises.
"""

import functools
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass

# the ELF header's machine flags (EF_AMDGPU_MACH) -> the target llvm names
_MACH = {0x3F: "gfx90a", 0x4C: "gfx942", 0x4F: "gfx950", 0x49: "gfx1250"}
_EF_AMDGPU_MACH = 0xFF
_SHF_EXECINSTR = 0x4

_FILE = re.compile(r"^\S.*:\s+file format \S+$")
_SECTION = re.compile(r"^Disassembly of section (\S+):$")
_SYMBOL = re.compile(r"^[0-9a-f]+ <[^>]+>:$")
_INSN = re.compile(
    r"^\s+(?P<op>\S+)(?:\s+(?P<args>.*?))?\s*"
    r"// (?P<addr>[0-9A-F]+): (?P<words>[0-9A-F]{8}(?: [0-9A-F]{8})*)(?: <[^>]*>)?$"
)
_DIRECT_BRANCH = re.compile(
    r"^s_(branch|cbranch_(scc[01]|vccz|vccnz|execz|execnz|cdbg\w+))$"
)
_INDIRECT = (
    "s_swappc_b64", "s_rfe_b64", "s_cbranch_join", "s_cbranch_g_fork",
    "s_cbranch_i_fork",
)  # fmt: skip
_SOPP = (0xFF800000, 0xBF800000)  # (mask, value): a SOPP word, simm16 its low half
# LLVM's branch past simm16's reach (SIInstrInfo::insertIndirectBranch):
# s_getpc_b64 s[a:b], the offset from the next address added to it (or
# subtracted) as s_add_u32 sa / s_addc_u32 sb, then s_setpc_b64 s[a:b]
LONG_BRANCH = "s_setpc_b64"
_OFFSET_OPS = {("s_add_u32", "s_addc_u32"): 1, ("s_sub_u32", "s_subb_u32"): -1}
_SGPR_PAIR = re.compile(r"s\[(\d+):(\d+)\]")
# a scaled MFMA ROCm 7.1.1's llvm-objdump splits (``_splits_scaled_mfma``):
# its prefix's name and its MFMA half's high word
_MFMA_SCALE_PREFIX = "v_mfma_ld_scale_b32"
_SCALED_MFMA_OPCODE = 0xD3AD
# VOP3P-MAI opcode -> (name, accumulator VGPRs); the f8f6f4 source formats
# (cbsz / blgp) -> VGPRs a source spans
_SCALED_MFMA_OPS = {
    0x2D: ("v_mfma_scale_f32_16x16x128_f8f6f4", 4),
    0x2E: ("v_mfma_scale_f32_32x32x64_f8f6f4", 16),
}
_F8F6F4_REGS = {0: 8, 1: 8, 2: 6, 3: 6, 4: 4}


class IsaError(RuntimeError):
    """Code the reader cannot vouch it read in full."""


@dataclass(frozen=True)
class Insn:
    addr: int
    size: int  # bytes
    op: str
    args: str  # the operand text, comma separated
    target: int | None  # a direct branch's target address, else None
    words: tuple[int, ...] = ()  # the encoding


def code_objects(module_text: str) -> list[bytes]:
    """Every object of every ``gpu.binary`` (Binary or Fatbin) of a compiled
    module, each an ELF code object; raises if there is none."""
    # FlyDSL's MLIR bindings are loaded on first use: host-only readers of
    # metadata and disassembly text import this module without FlyDSL
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu

    out = []

    def visit(op):
        if op.name == "gpu.binary":
            for obj in ir.ArrayAttr(op.attributes["objects"]):
                out.append(gpu.ObjectAttr(obj).object)
        return ir.WalkResult.ADVANCE

    with ir.Context() as ctx:
        ctx.enable_multithreading(False)
        ctx.load_all_available_dialects()
        ir.Module.parse(module_text).operation.walk(visit)
    if not out:
        raise IsaError("no gpu.binary object in the compiled module")
    for obj in out:
        if not isinstance(obj, (bytes, bytearray)) or not obj.startswith(b"\x7fELF"):
            raise IsaError("a gpu.binary object is not an ELF code object")
    return [bytes(obj) for obj in out]


def launcher_code_objects(launcher) -> list[bytes]:
    """``code_objects`` of every artifact a compiled launcher holds; raises if
    it holds none: an unread binary must not pass for a clean one."""
    out = [
        elf
        for artifact in launcher._mem_cache.values()
        for elf in code_objects(artifact._ir_text)
    ]
    if not out:
        raise IsaError(f"{launcher!r}: no compiled binary to read")
    return out


def mcpu(elf: bytes) -> str:
    """The target a code object was built for (its ELF header's e_flags)."""
    flags = struct.unpack_from("<I", elf, 0x30)[0]
    name = _MACH.get(flags & _EF_AMDGPU_MACH)
    if name is None:
        raise IsaError(f"unknown AMDGPU machine {flags & _EF_AMDGPU_MACH:#x}")
    return name


def executable_sections(elf: bytes) -> dict[str, tuple[int, int]]:
    """{name: (address, bytes)} of a code object's executable sections."""
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)

    def header(i):
        return struct.unpack_from("<IIQQQQ", elf, shoff + i * shentsize)

    names_at = header(shstrndx)[4]
    out = {}
    for i in range(shnum):
        name, _, flags, addr, _, size = header(i)
        if flags & _SHF_EXECINSTR and size:
            end = elf.index(b"\0", names_at + name)
            out[elf[names_at + name : end].decode()] = (addr, size)
    if not out:
        raise IsaError("no executable section in the code object")
    return out


def objdump_path() -> str | None:
    """ROCm's llvm-objdump: under ``ROCM_PATH`` (or /opt/rocm when unset:
    serving environments often do not set it), else the one on ``PATH``;
    None when there is none."""
    for root in dict.fromkeys(
        r for r in (os.environ.get("ROCM_PATH"), "/opt/rocm") if r
    ):
        for sub in (("lib", "llvm", "bin"), ("llvm", "bin")):
            path = os.path.join(root, *sub, "llvm-objdump")
            if os.access(path, os.X_OK):
                return path
    return shutil.which("llvm-objdump")


def objdump(elf: bytes, *flags: str) -> str:
    """``llvm-objdump -d`` of a code object for its own target, zero words
    disassembled too (no ``...`` gaps), plus ``flags``."""
    tool = objdump_path()
    if tool is None:
        raise IsaError("llvm-objdump: not under $ROCM_PATH or /opt/rocm nor on PATH")
    with tempfile.NamedTemporaryFile(suffix=".co") as f:
        f.write(elf)
        f.flush()
        cmd = [
            tool,
            "-d",
            "--disassemble-zeroes",
            f"--mcpu={mcpu(elf)}",
            *flags,
            f.name,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


@functools.lru_cache(maxsize=4)
def disassemble(elf: bytes) -> tuple[Insn, ...]:
    """A code object's instructions in address order (``parse`` of its
    ``objdump``). Kept for the last few objects: the checks of one build each
    read its code."""
    return parse(objdump(elf), executable_sections(elf))


def parse(text: str, sections: dict[str, tuple[int, int]]) -> tuple[Insn, ...]:
    """The instructions of ``llvm-objdump -d`` text (with the encodings),
    each section's tiling its ``sections`` entry (address, bytes) exactly;
    raises ``IsaError`` on any line it does not know, an undecoded word, an
    indirect jump, a gap or overlap, or no instruction."""
    out, section, at, split = [], None, {}, None
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or _FILE.match(line) or _SYMBOL.match(line):
            continue
        m = _SECTION.match(line)
        if m:
            section = m.group(1)
            if section not in sections or section in at:
                raise IsaError(f"line {n}: section {section} unexpected")
            at[section] = sections[section][0]
            continue
        m = _INSN.match(line)
        if m is None or section is None:
            raise IsaError(f"line {n}: not an instruction: {line.strip()!r}")
        if split is None and _splits_scaled_mfma(m, out, at[section]):
            split = (out.pop(), int(m.group("words"), 16))
            at[section] = split[0].addr
            continue
        insn = _insn(m, n, out)
        if split is not None:
            insn, split = _rejoined_mfma(*split, insn, n), None
        if insn.addr != at[section]:
            raise IsaError(
                f"line {n}: {insn.op} at {insn.addr:#x}, the code before it ends at"
                f" {at[section]:#x}"
            )
        at[section] = insn.addr + insn.size
        out.append(insn)
    if not out:
        raise IsaError("no instruction in the disassembly")
    for name, (addr, size) in sections.items():
        if at.get(name) != addr + size:
            raise IsaError(
                f"section {name} [{addr:#x}, {addr + size:#x}) read to"
                f" {at.get(name, addr):#x}"
            )
    return tuple(out)


def _insn(m, n: int, before: list[Insn]) -> Insn:
    """The instruction of a matched line, ``before`` the ones read so far."""
    op, args = m.group("op"), (m.group("args") or "").strip()
    addr = int(m.group("addr"), 16)
    words = [int(w, 16) for w in m.group("words").split()]
    if op == "<unknown>" or not re.fullmatch(r"[a-z][a-z0-9_]*", op):
        raise IsaError(f"line {n}: undecoded instruction {op!r} at {addr:#x}")
    if op in _INDIRECT:
        raise IsaError(f"line {n}: indirect jump {op} at {addr:#x}")
    target = None
    if _DIRECT_BRANCH.match(op):
        if words[0] & _SOPP[0] != _SOPP[1]:
            raise IsaError(f"line {n}: branch {op} at {addr:#x} not a SOPP word")
        simm16 = words[0] & 0xFFFF
        target = addr + 4 + 4 * (simm16 - (simm16 >> 15 << 16))
    elif op == LONG_BRANCH:
        target = _long_branch_target(before, args)
        if target is None:
            raise IsaError(f"line {n}: indirect jump {op} {args} at {addr:#x}")
    return Insn(addr, 4 * len(words), op, args, target, tuple(words))


def _splits_scaled_mfma(m, before: list[Insn], at: int) -> bool:
    """Whether a ``.long`` line is the one place ROCm 7.1.1's llvm-objdump
    loses a scaled MFMA: after the ``v_mfma_ld_scale_b32`` prefix it fails to
    decode the MFMA's first word (opcode 0xD3AD, e.g. ``v_mfma_scale_f32_16x16x128_f8f6f4
    v[18:21], v[250:253], ...``), prints it as ``.long`` and reads the MFMA's
    second word as an instruction of its own; LLVM's own disassembler (the
    compiler's) decodes the whole MFMA."""
    words = m.group("words").split()
    return (
        m.group("op") == ".long"
        and len(words) == 1
        and int(words[0], 16) >> 16 == _SCALED_MFMA_OPCODE
        and int(m.group("addr"), 16) == at
        and bool(before)
        and before[-1].op == _MFMA_SCALE_PREFIX
    )


def _rejoined_mfma(prefix: Insn, word: int, tail: Insn, n: int) -> Insn:
    """The scaled MFMA ``_splits_scaled_mfma`` found, decoded from its 16
    bytes (its prefix's two words, the undecoded ``word``, ``tail``'s one)
    to the text LLVM's disassembler prints for it."""
    if tail.addr != prefix.addr + prefix.size + 4 or len(tail.words) != 1:
        raise IsaError(f"line {n}: the scaled MFMA at {prefix.addr:#x} is not rejoined")
    words = (*prefix.words, word, tail.words[0])
    op, args = scaled_mfma_text(words)
    return Insn(prefix.addr, 16, op, args, None, words)


def scaled_mfma_text(words: tuple[int, ...]) -> tuple[str, str]:
    """(op, operands) of a gfx950 scaled f8f6f4 MFMA's four words (LLVM's
    VOP3PX encoding: the ld_scale half, then the MFMA's VOP3P-MAI half), as
    LLVM's disassembler prints them; raises ``IsaError`` on an encoding this
    reader does not spell out (AGPRs, scale byte selects, other opcodes)."""
    s0, s1, m0, m1 = words
    shape = _SCALED_MFMA_OPS.get((m0 >> 16) & 0x7F)
    fields_ok = (
        s0 == 0xD3AC0000  # no scale byte select (op_sel), no neg
        and s1 >> 18 == 0  # no op_sel_hi, no neg
        and m0 >> 23 == 0x1A7
        and (m0 >> 11) & 0x1F == 0b00001  # abid 1, no acc_cd
        and (m1 >> 27) & 3 == 0  # src0 / src1 VGPRs
    )
    cbsz, blgp = (m0 >> 8) & 7, m1 >> 29
    if (
        shape is None
        or not fields_ok
        or cbsz not in _F8F6F4_REGS
        or blgp not in _F8F6F4_REGS
    ):
        raise IsaError(
            f"scaled MFMA {' '.join(f'{w:08X}' for w in words)} not spelled out"
        )
    name, acc = shape
    c = (m1 >> 18) & 0x1FF
    operands = [
        _vgprs(0x100 + (m0 & 0xFF), acc),
        _vgprs(m1 & 0x1FF, _F8F6F4_REGS[cbsz]),
        _vgprs((m1 >> 9) & 0x1FF, _F8F6F4_REGS[blgp]),
        "0" if c == 0x80 else _vgprs(c, acc),
        _vgprs(s1 & 0x1FF, 1),
        _vgprs((s1 >> 9) & 0x1FF, 1),
    ]
    mods = (
        " op_sel_hi:[0,0,0]"
        + f" cbsz:{cbsz}" * (cbsz != 0)
        + f" blgp:{blgp}" * (blgp != 0)
    )
    return name, ", ".join(operands) + mods


def _vgprs(field: int, count: int) -> str:
    """A 9-bit source field's VGPRs, ``count`` of them."""
    first = field - 0x100
    if not 0 <= first <= 256 - count:
        raise IsaError(f"operand field {field:#x} is not {count} VGPRs")
    return f"v{first}" if count == 1 else f"v[{first}:{first + count - 1}]"


def _long_branch_target(before: list[Insn], pair: str) -> int | None:
    """The target of a ``LONG_BRANCH`` through ``pair``, None unless the three
    instructions before it are its s_getpc_b64 and the offset's add / sub."""
    regs = _SGPR_PAIR.fullmatch(pair)
    if regs is None or len(before) < 3:
        return None
    getpc, low, high = before[-3:]
    sign = _OFFSET_OPS.get((low.op, high.op))
    lo_reg, hi_reg = f"s{regs.group(1)}", f"s{regs.group(2)}"
    low_args = [a.strip() for a in low.args.split(",")]
    high_args = [a.strip() for a in high.args.split(",")]
    if (getpc.op, getpc.args) != ("s_getpc_b64", pair) or sign is None:
        return None
    if low_args[:2] != [lo_reg, lo_reg] or high_args[:2] != [hi_reg, hi_reg]:
        return None
    try:
        lo, hi = (int(a[2], 0) & 0xFFFFFFFF for a in (low_args, high_args))
    except (IndexError, ValueError):
        return None
    offset = hi << 32 | lo
    offset -= (offset >> 63) << 64
    return getpc.addr + getpc.size + sign * offset
