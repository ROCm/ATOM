# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compile-only guard for ReplaySSM ``route='mm'`` (``_replayssm_mm3_fwd_kernel``)
on gfx942 (MI308X) at ``BH=32`` (32-record ring).

With an fp32 checkpoint, ``BH=32`` uses all 65,536 B of gfx942's 64 KiB LDS.
No GPU CI lane compiles ``_replayssm_mm3_fwd_kernel`` for gfx942, so this test
captures the wrapper's real specialization on CPU tensors and compiles it with
``GPUTarget("hip", "gfx942", 64)`` to guard the 64 KiB LDS fit and zero spills.
"""

import importlib.util
import pathlib
import re
import sys
import types

import pytest
import torch

_GFX942_LDS_BYTES = 65536


class _Launch:
    """``kernel[grid](...)`` captured instead of launched."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((args, kwargs))


def _load_replayssm():
    """Load ``replayssm`` without triggering ``fla_ops/__init__.py``'s
    eager driver/quant imports, which fail when no GPU driver is visible."""
    if "atom.model_ops.fla_ops.replayssm" in sys.modules:
        return sys.modules["atom.model_ops.fla_ops.replayssm"]
    fla_dir = (
        pathlib.Path(__file__).resolve().parents[3] / "atom" / "model_ops" / "fla_ops"
    )
    pkg_name = "_compile_only_replayssm_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(fla_dir)]
        sys.modules[pkg_name] = pkg
        for mod_name in ("op", "replayssm"):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.{mod_name}", fla_dir / f"{mod_name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg_name}.replayssm"]


def _compile_gfx942(kernel, args, kwargs):
    """Compile ``kernel`` to a gfx942 code object as ``JITFunction.run`` binds it."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("hip", "gfx942", 64)
    backend = make_backend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specialization, options = bind(*args, **kwargs)
    options, signature, constexprs, attrs = kernel._pack_args(
        backend, kwargs, bound, specialization, options
    )
    source = ASTSource(kernel, signature, constexprs, attrs)
    return triton.compile(source, target=target, options=options.__dict__)


def _amdgcn_metric(amdgcn: str, key: str) -> int:
    match = re.search(rf"^\s*\.{re.escape(key)}:\s*(\d+)\b", amdgcn, re.MULTILINE)
    assert match is not None, f"missing .{key} in compiled amdgcn"
    return int(match.group(1))


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))


@pytest.mark.parametrize(
    "ckpt_dtype", [torch.float32, torch.bfloat16], ids=["fp32-ckpt", "bf16-ckpt"]
)
def test_replayssm_mm3_bh32_fits_gfx942_lds_without_spills(monkeypatch, ckpt_dtype):
    replay = _load_replayssm()
    kernel = replay._replayssm_mm3_fwd_kernel
    launch = _Launch()
    monkeypatch.setattr(replay, "_replayssm_mm3_fwd_kernel", launch)

    n, h, hv, d, cap, window = 4, 16, 32, 128, 32, 4
    t_tot = n * window
    replay.replayssm_gated_delta_rule(
        torch.zeros(1, t_tot, h, d, dtype=torch.bfloat16),
        torch.zeros(1, t_tot, h, d, dtype=torch.bfloat16),
        torch.zeros(1, t_tot, hv, d, dtype=torch.bfloat16),
        torch.zeros(1, t_tot, hv, dtype=torch.float32),
        torch.zeros(1, t_tot, hv, dtype=torch.bfloat16),
        torch.zeros(n, hv, d, d, dtype=ckpt_dtype),
        torch.zeros(n, hv, cap, d, dtype=torch.bfloat16),
        torch.zeros(n, hv, cap, d, dtype=torch.bfloat16),
        torch.zeros(n, hv, cap, dtype=torch.float32),
        torch.zeros(n, dtype=torch.int32),
        torch.arange(n, dtype=torch.int32),
        torch.arange(0, t_tot + 1, window, dtype=torch.int32),
        max_query_len=window,
        use_qk_l2norm_in_kernel=True,
        route="mm",
        flush_arrivals=torch.zeros(n, hv, dtype=torch.int32),
        flush_wait=None,
    )
    assert len(launch.calls) == 1
    args, kwargs = launch.calls[0]
    assert kwargs["BH"] == 32

    compiled = _compile_gfx942(kernel, args, kwargs)
    assert compiled.asm["hsaco"]
    assert compiled.metadata.shared <= _GFX942_LDS_BYTES
    amdgcn = compiled.asm["amdgcn"]
    assert _amdgcn_metric(amdgcn, "vgpr_spill_count") == 0
    assert _amdgcn_metric(amdgcn, "sgpr_spill_count") == 0
    assert _amdgcn_metric(amdgcn, "private_segment_fixed_size") == 0
