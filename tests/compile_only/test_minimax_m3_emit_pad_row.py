# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`_emit_sparse_block_table_row` (shared by every index cache) on a pad row with a
non-empty selection, on the CPU: Triton's interpreter, in a child process (the flag
must precede the triton import) that runs the probe of
tests/gpu/test_minimax_m3_emit_pad_row.py, where the gfx950 variant runs the
compiled kernel."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import gpu.test_minimax_m3_emit_pad_row as emit_pad_row


def test_a_pad_row_emits_nothing_whatever_the_selection_holds_on_the_cpu():
    code = (
        "import importlib.util;"
        f"s = importlib.util.spec_from_file_location('probe', {emit_pad_row.__file__!r});"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m);"
        "m._check(*m.run_emit(m.PAD + [r[:2] for r in m.LIVE], 'cpu'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env={**os.environ, "TRITON_INTERPRET": "1", "HIP_VISIBLE_DEVICES": ""},
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
