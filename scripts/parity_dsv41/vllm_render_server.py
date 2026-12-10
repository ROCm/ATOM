# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Start vLLM's own GPU-less render server (`vllm launch render`) on CPU.

The image is a ROCm build; with no GPU the platform probe finds nothing, so
the caller sets VLLM_TARGET_DEVICE=cpu. vLLM's CPU platform then refuses to
build a VllmConfig on x86 without triton-cpu (`platforms/cpu.py`
check_and_update_config). A render server never runs a kernel, so only that
one check sees triton as present, for the duration of the call; everything
else (renderer, tokenizer, parsers) is the image's unmodified code.

Usage: python3 vllm_render_server.py <vllm launch render args...>
"""

import sys

import vllm.triton_utils
from vllm.platforms.cpu import CpuPlatform

_check = CpuPlatform.check_and_update_config.__func__


def _check_without_triton(cls, vllm_config):
    saved = vllm.triton_utils.HAS_TRITON
    vllm.triton_utils.HAS_TRITON = True
    try:
        return _check(cls, vllm_config)
    finally:
        vllm.triton_utils.HAS_TRITON = saved


CpuPlatform.check_and_update_config = classmethod(_check_without_triton)

from vllm.entrypoints.cli.main import main

if __name__ == "__main__":
    sys.argv = ["vllm", "launch", "render", *sys.argv[1:]]
    main()
