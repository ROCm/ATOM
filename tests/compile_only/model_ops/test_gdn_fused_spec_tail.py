# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""tests/gpu/model_ops/test_gdn_fused_spec_tail.py's check under Triton's
interpreter, in a child process: the flag must precede the triton import."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKS = ROOT / "tests" / "gpu" / "model_ops" / "test_gdn_fused_spec_tail.py"


def test_the_spec_tail_under_the_interpreter():
    code = (
        # aiter's arch probe finds no device here; gdn_attn's import runs it
        "from aiter.ops.triton.utils._triton import arch_info;"
        "arch_info._CACHED_ARCH = arch_info._CACHED_ARCH or 'gfx950';"
        f"import runpy; check = runpy.run_path({str(CHECKS)!r})['check_spec_tail'];"
        "check(True, 'cpu'); check(False, 'cpu')"
    )
    env = {**os.environ, "TRITON_INTERPRET": "1", "HIP_VISIBLE_DEVICES": ""}
    # The child's stderr goes to pytest's captured output.
    subprocess.run(
        [sys.executable, "-c", code], check=True, env=env, cwd=ROOT, timeout=600
    )
