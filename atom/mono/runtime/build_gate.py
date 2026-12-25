# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a mono build's binary is held to before it runs: its code
addressing no scratch, read from the metadata of the code objects of one
compile (``compile.scratch_bytes``: a private segment counts only with VGPRs
spilled, so the one LLVM leaves no instruction touches does not).

A mono kernel needs every CTA resident at once, and one whose waves need
scratch can be dispatched only in part (the scratch the runtime holds for the
grid), its resident CTAs then waiting for ever on the rest. Its VGPRs also
keep only their active lanes across a spill to scratch, so a lane table
(``LaneTableAddr``) reloaded under a partial exec mask hands its readers another
lane's garbage.

``elf_refusal`` is the verdict on a compile's code objects: None, or why it
may not run. A launcher's or a build key's is ``code_objects``' (it reads
the objects through FlyDSL): ``gate_refusal``, which ``StepKernels`` takes
(a refused step takes its original path), and ``compile_gated``, which
raises ``GateRefused`` so the binding code can decline an unsupported build."""

from atom.mono.runtime.compile import kernel_name, scratch_bytes
from atom.mono.runtime.consensus import MonoUnsupported


class GateRefused(MonoUnsupported):
    """A build the gate refuses: it takes the original path."""


def elf_refusal(elfs) -> str | None:
    """A compile's code objects ``elfs`` held to addressing no scratch: None,
    they may run; else why not (per kernel, the scratch it addresses)."""
    why = [
        f"{kernel_name(elf)} needs {n} B of scratch a lane"
        for elf in elfs
        if (n := scratch_bytes(elf))
    ]
    return "; ".join(why) or None
