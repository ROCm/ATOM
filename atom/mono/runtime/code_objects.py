# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A compiled launcher's code objects: the ELF objects of the binary a
launcher compiled last, read through FlyDSL's MLIR bindings, and what is read
from them per launcher -- its kernels' names and resources, its scratch, the
mono build gate's verdict (``build_gate``'s, on these objects).

``launcher_code_objects``: every object of the binary a launcher compiled
last (``compiled_artifact``: the artifact FlyDSL records for its last compile
or cache hit, ``_last_compiled``, its module text ``_ir_text``: FlyDSL keeps
no public handle on them), so a reader right after a compile reads that
compile's code objects and no other specialization's.

The host-only side (``compile``'s and ``build_gate``'s ELF readers,
``step_kernels``) takes ELF bytes or ``CompiledCode``, so it imports without
FlyDSL.
"""

from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from atom.mono.runtime import kernels
from atom.mono.runtime.build_gate import GateRefused, elf_refusal
from atom.mono.runtime.compile import (
    compile_kernels,
    kernel_name,
    kernel_resources,
    scratch_bytes,
)


class CodeObjectError(RuntimeError):
    """A compiled binary the reader cannot find or read."""


def code_objects(module_text: str) -> list[bytes]:
    """Every object of every ``gpu.binary`` (Binary or Fatbin) of a compiled
    module, each an ELF code object; raises if there is none."""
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
        raise CodeObjectError("no gpu.binary object in the compiled module")
    for obj in out:
        if not isinstance(obj, (bytes, bytearray)) or not obj.startswith(b"\x7fELF"):
            raise CodeObjectError("a gpu.binary object is not an ELF code object")
    return [bytes(obj) for obj in out]


def compiled_artifact(launcher):
    """The artifact of a launcher's last compile (or cache hit): FlyDSL's
    ``_last_compiled`` (key, artifact). Every call of the launcher sets it,
    so a reader right after the compile reads that compile's binary, not
    another specialization the launcher holds. Raises if the launcher
    compiled none: an unread binary must not pass for a clean one."""
    last = getattr(launcher, "_last_compiled", None)
    if last is None:
        raise CodeObjectError(f"{launcher!r}: no compiled binary to read")
    return last[1]


def launcher_code_objects(launcher) -> list[bytes]:
    """``code_objects`` of a launcher's last compiled artifact
    (``compiled_artifact``)."""
    return code_objects(compiled_artifact(launcher)._ir_text)


def used_scratch_bytes(launcher) -> int:
    """A compiled ``launcher``'s scratch bytes a lane, the most of its last
    compile's code objects (``compile.scratch_bytes``;
    ``launcher_code_objects`` raises if there is none: an unread size must
    not pass for none)."""
    return max(scratch_bytes(elf) for elf in launcher_code_objects(launcher))


def kernel_names(launcher) -> list[str]:
    """The kernel name of each code object of a ``launcher``'s last compile:
    a mono kernel's name spells its build's parameters."""
    return [kernel_name(elf) for elf in launcher_code_objects(launcher)]


def launcher_resources(launcher) -> list[dict]:
    """``compile.kernel_resources`` of each code object of a ``launcher``'s
    last compile: what this process runs, unlike FlyDSL's disk cache, whose
    entries do not say which source tree built them."""
    return [kernel_resources(elf) for elf in launcher_code_objects(launcher)]


def launcher_refusal(launcher, abi) -> str | None:
    """``launcher`` (taking ``abi``) compiled without a launch, then each code
    object of that compile held to the build gate (``build_gate.elf_refusal``):
    None, it may run; else why not."""
    compile_kernels([(launcher, abi)])
    return elf_refusal(launcher_code_objects(launcher))


def gate_refusal(key) -> str | None:
    """Build ``key``'s verdict: its launcher and arguments (``kernels``) held
    to the gate (``launcher_refusal``). Raises where it cannot build or read
    the code: no verdict."""
    return launcher_refusal(kernels.launcher(key), kernels.abi(key))


def compile_gated(launcher, abi) -> None:
    """``launcher`` (taking ``abi``) held to the gate, raising
    ``GateRefused`` with the reason where it refuses (GLM-5.2's ops, whose
    runner takes it as a failed build)."""
    why = launcher_refusal(launcher, abi)
    if why:
        raise GateRefused(why)


class CompiledCode:
    """Reads a launcher's compiled code for ``StepKernels``: a build key's
    gate verdict (``gate_refusal``) and a launcher's kernel names
    (``kernel_names``) -- the one thing ``StepKernels`` needs FlyDSL for."""

    gate_refusal = staticmethod(gate_refusal)
    kernel_names = staticmethod(kernel_names)


COMPILED_CODE = CompiledCode()
