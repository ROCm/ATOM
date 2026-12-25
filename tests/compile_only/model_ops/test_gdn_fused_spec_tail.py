# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GDN_FUSED_SPEC_TAIL's one-launch GDN spec decode tail against the
separate launches, on the CPU: Triton's interpreter, in a child process (the
flag must precede the triton import) that runs the checks of
tests/gpu/model_ops/test_gdn_fused_spec_tail.py, where the GPU variant runs
the compiled kernel."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKS = ROOT / "tests" / "gpu" / "model_ops" / "test_gdn_fused_spec_tail.py"


def test_the_fused_tail_writes_what_the_separate_launches_write_on_the_cpu():
    code = (
        # aiter's arch probe finds no device here; gdn_attn's import runs it
        "from aiter.ops.triton.utils._triton import arch_info;"
        "arch_info._CACHED_ARCH = arch_info._CACHED_ARCH or 'gfx950';"
        "import importlib.util;"
        f"s = importlib.util.spec_from_file_location('probe', {str(CHECKS)!r});"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m);"
        "[m.check_fused_tail(replay, 'cpu') for replay in (True, False)];"
        "[m.check_gate(*case, 'cpu') for case in ((True, False), (False, True))]"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env={**os.environ, "TRITON_INTERPRET": "1", "HIP_VISIBLE_DEVICES": ""},
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
