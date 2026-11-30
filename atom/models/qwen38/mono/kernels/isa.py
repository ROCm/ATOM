# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The final ISA of a built kernel: disassembly, its normalized text, a summary.

Used to check a change on the assembly (did the intended instruction change happen, and did nothing else move:
waits, cache bits, barriers, spills):

    from atom.models.qwen38.mono.kernels.isa import disassemble, normalize, summary
    text = disassemble(kern)          # kern: MonoKernel
    print(summary(text))
"""

import re
from collections import Counter

from atom.mono.runtime.isa import launcher_code_objects, objdump


def disassemble(kern) -> str:
    """Disassembly of every code object of ``kern`` (a ``MonoKernel``), each for its own target, without the
    encodings (the checks read the code through ``atom.mono.runtime.isa.disassemble``).
    """
    return "".join(
        objdump(elf, "--no-show-raw-insn")
        for elf in launcher_code_objects(kern.launcher)
    )


_ADDR = re.compile(r"^\s*[0-9a-f]+:\s*", re.MULTILINE)
_LABEL = re.compile(r"<[^>]+>")
_COMMENT = re.compile(r"\s*//.*$")


def normalize(text: str) -> str:
    """Instruction text without addresses or label names: stable across relinks."""
    lines = [
        _COMMENT.sub("", _LABEL.sub("<L>", _ADDR.sub("", ln))).strip()
        for ln in text.splitlines()
    ]
    return "\n".join(
        ln
        for ln in lines
        if ln and not ln.startswith(("Disassembly", "/")) and not ln.endswith(":")
    )


def summary(text: str) -> dict:
    """Instruction mix: totals and the counts that matter for a resident kernel (the keys from
    ``wmma`` on count other-architecture instructions: zero on gfx950)."""
    ops = Counter(ln.split()[0] for ln in normalize(text).splitlines() if ln.split())
    waits = {
        k: v for k, v in ops.items() if k.startswith("s_wait_") and k != "s_waitcnt"
    }
    return {
        "instructions": sum(ops.values()),
        "mfma": sum(v for k, v in ops.items() if "mfma" in k),
        "global_or_buffer_loads": sum(
            v for k, v in ops.items() if k.startswith(("buffer_load", "global_load"))
        ),
        "stores": sum(
            v for k, v in ops.items() if k.startswith(("buffer_store", "global_store"))
        ),
        "lds": sum(v for k, v in ops.items() if k.startswith("ds_")),
        "s_waitcnt": ops.get("s_waitcnt", 0),
        "s_barrier": ops.get("s_barrier", 0),
        "scratch": sum(v for k, v in ops.items() if k.startswith("scratch_")),
        "wmma": sum(v for k, v in ops.items() if "wmma" in k),
        "tdm": sum(v for k, v in ops.items() if k.startswith("tensor_")),
        "async_lds": sum(
            v for k, v in ops.items() if "async" in k and not k.startswith("s_wait")
        ),
        "s_wait": sum(waits.values()),
        "s_wait_kinds": dict(sorted(waits.items())),
        "s_barrier_split": ops.get("s_barrier_wait", 0),
    }
