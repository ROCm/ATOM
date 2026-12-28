# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A synthetic compiled mono launcher, shared by the mono runtime's CPU tests
(``tests/test_mono_runtime.py``) and its FlyDSL tests
(``tests/compile_only/test_mono_runtime.py``)."""


class CompiledLauncher:
    """A compiled launcher's complete MLIR module and synthetic metadata:
    ``value`` its private segment, ``vgpr_spill`` its VGPR spill count (None:
    a code object without one)."""

    def __init__(
        self,
        value: bytes,
        name: bytes = b"k_s6",
        object_format="bin",
        vgpr_spill: bytes | None = b"\x01",
    ):
        spill = b"" if vgpr_spill is None else b"\xb1.vgpr_spill_count" + vgpr_spill
        self.elf = (
            b"\x7fELF\x02\x01"
            + b"\x9b.private_segment_fixed_size"
            + value
            + spill
            + b"\xa7.symbol"
            + bytes([0xA0 | len(name) + 3])
            + name
            + b".kd\x00"
        )
        escaped = "".join(f"\\{byte:02X}" for byte in self.elf)
        prefix = "bin = " if object_format == "bin" else ""
        self.object_text = (
            f'#gpu.object<#rocdl.target<chip = "gfx950">, {prefix}"{escaped}">'
        )
        self.module_text = f"module {{ gpu.binary @m [{self.object_text}] }}"
        self._last_compiled = (
            "key",
            type("Artifact", (), {"_ir_text": self.module_text})(),
        )

    def __call__(self, *args):  # already compiled: the compile-only call is a no-op
        pass
