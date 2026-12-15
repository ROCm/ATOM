# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Exercise the Lumen MoE entry points in the AtomRL CPU suite."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_lumen_moe_cpu_entrypoints():
    # The Python 3.12 CPU job installs Megatron Core. Keep GPU import stubs
    # and the Lumen conftest out of the parent test process.
    pytest.importorskip("megatron.core", exc_type=ImportError)
    script = Path(__file__).resolve().parents[1] / "lumen" / "run_moe_cpu.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    env.pop("PYTEST_ADDOPTS", None)
    subprocess.run([sys.executable, str(script)], env=env, timeout=180, check=True)
