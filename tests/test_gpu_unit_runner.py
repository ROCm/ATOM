# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / ".github" / "scripts" / "run_gpu_unit_tests.sh"


def test_each_gpu_worker_gets_private_jit_caches():
    runner = RUNNER.read_text(encoding="utf-8")

    assert 'worker_cache="${cache_root}/worker-${worker_index}"' in runner
    assert "//env:AITER_JIT_DIR=${worker_cache}/aiter" in runner
    assert "//env:TORCHINDUCTOR_CACHE_DIR=${worker_cache}/torchinductor" in runner
    assert "//env:TRITON_CACHE_DIR=${worker_cache}/triton" in runner
