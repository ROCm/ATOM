# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The shared K copy's arch decision on a GPU: layers decide it once, from the
device. The CPU bit checks of the K copy and the native BF16 dispatch are in
tests/compile_only/test_mla_prefill_k_cat.py.
"""

import ast
from pathlib import Path

import torch

from atom.model_ops import triton_mla_prefill_k_cat as kcat

ROOT = Path(__file__).resolve().parents[2]


def test_layers_decide_the_kernel_arch_once(monkeypatch):
    """`MLAAttention.__init__` decides the arch once; `kernel_arch` is whether
    the device is gfx1250, and False without a CUDA device."""
    init = next(
        n
        for n in ast.walk(
            ast.parse(
                (ROOT / "atom/model_ops/attention_mla.py").read_text(encoding="utf-8")
            )
        )
        if isinstance(n, ast.FunctionDef)
        and n.name == "__init__"
        and "self._flydsl_fp8_mha_ok" in ast.unparse(n)
    )
    assert "self._prefill_k_cat_arch = kernel_arch()" in ast.unparse(init)
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    assert kcat.kernel_arch() == arch.startswith("gfx1250")
    # Even where the arch would qualify, no CUDA device means False.
    monkeypatch.setattr(kcat, "_kernel_arch", lambda device: True)
    monkeypatch.setattr(kcat.torch.cuda, "is_available", lambda: False)
    assert kcat.kernel_arch() is False
