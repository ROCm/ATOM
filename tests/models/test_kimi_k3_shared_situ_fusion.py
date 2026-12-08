# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_SHARED_SITU_FUSION: the shared expert's gate_up GEMM applies SiTUv2
and down_proj's per-1x128 E8M0 quant in its epilogue
(``situ_gate_up_fp8_e8m0_quant``, aiter's
``gemm_a8w8_blockscale_bpreshuffle_situ_quant``).

- byte equality with the unfused pair it replaces (the bf16 gate_up GEMM of the
  same configuration, then ``situ_and_mul_fp8_e8m0_quant``), and agreement with
  production's unfused chain (whose GEMM may split K differently);
- a shared expert (fused gate_up + down_proj) under torch.compile, both plain
  Inductor and ATOM's piecewise backend, gives the eager bytes.

gfx1250 GPU only."""

import itertools
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("ROCm GPU required", allow_module_level=True)

from atom.model_ops.kimi_k3 import situ_gate_up_supported

if not situ_gate_up_supported():
    pytest.skip(
        "needs gfx1250 and aiter's gemm_a8w8_blockscale_bpreshuffle_situ_quant",
        allow_module_level=True,
    )

from aiter import dtypes
from aiter.ops.gemm_op_a8w8 import (
    gemm_a8w8_blockscale_bpreshuffle,
    get_situ_quant_kernel,
)
from aiter.ops.shuffle import shuffle_weight

from atom.model_ops.kimi_k3 import situ_gate_up_fp8_e8m0_quant
from atom.model_ops.kimi_k3.activations import situ_and_mul_fp8_e8m0_quant
from atom.model_ops.linear import (
    gemm_a8w8_blockscale_preshuffle_impl,
    per_1x128_e8m0_quant,
)

HIDDEN, INTER = 7168, 6144  # Kimi-K3 shared expert at TP1 (2 x 3072)
BETA, LINEAR_BETA = 4.0, 25.0


class _Linear:
    """The attributes situ_gate_up_fp8_e8m0_quant reads off a gate_up Linear:
    a (16, 16)-preshuffled FP8 weight, its E8M0 128x128 scale, and the
    per-1x128 E8M0 activation quant with column-major scale bytes."""

    def __init__(self, n, k, gen):
        w = (torch.randn((n, k), device="cuda", generator=gen) * 0.05).to(dtypes.fp8)
        s = torch.randint(
            118,
            124,
            (n // 128, k // 128),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        self.weight = shuffle_weight(w, layout=(16, 16))
        self.weight_scale = s.view(dtypes.fp8_e8m0)

    def quantize_input(self, x):
        return per_1x128_e8m0_quant(x, dtypes.fp8, True)


class SharedExpert(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.gate_up = _Linear(2 * INTER, HIDDEN, gen)
        self.down = _Linear(HIDDEN, INTER, gen)

    def forward(self, x):
        act, act_scale = situ_gate_up_fp8_e8m0_quant(
            x, None, self.gate_up, BETA, LINEAR_BETA
        )
        # down_proj's GEMM as the model's Linear runs it (a functional op).
        return gemm_a8w8_blockscale_preshuffle_impl(
            act, self.down.weight, act_scale, self.down.weight_scale, dtypes.bf16
        )


def _unfused(x, lin, kernel_name=None):
    """gate_up (bf16; ``kernel_name`` or production's pick) + the activation op."""
    xq, xs = lin.quantize_input(x)
    if kernel_name is None:
        y = gemm_a8w8_blockscale_bpreshuffle(
            xq, lin.weight, xs, lin.weight_scale, dtypes.bf16
        )
    else:
        from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
            run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250,
            situ_quant_plain_kernel_name,
        )

        y = torch.empty(
            (x.shape[0], lin.weight.shape[0]), dtype=dtypes.bf16, device="cuda"
        )
        run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq,
            lin.weight,
            xs,
            lin.weight_scale,
            y,
            situ_quant_plain_kernel_name(kernel_name),
        )
    return situ_and_mul_fp8_e8m0_quant(y, BETA, LINEAR_BETA, True)


def _dequant(q, s):
    return q.float() * torch.exp2(s.view(torch.uint8).float() - 127).repeat_interleave(
        128, 1
    )


@pytest.mark.parametrize("m", [1, 8, 90, 96, 105, 112, 160])
def test_fused_matches_unfused_bytes(m):
    gen = torch.Generator(device="cuda").manual_seed(m)
    lin = _Linear(2 * INTER, HIDDEN, gen)
    x = torch.randn((m, HIDDEN), device="cuda", dtype=dtypes.bf16, generator=gen)
    q, s = situ_gate_up_fp8_e8m0_quant(x, None, lin, BETA, LINEAR_BETA)
    assert q.shape == (m, INTER) and q.dtype == dtypes.fp8
    assert s.shape == (m, INTER // 128) and s.dtype == dtypes.fp8_e8m0
    # same GEMM configuration: the same bytes
    q_ref, s_ref = _unfused(x, lin, get_situ_quant_kernel(m, 2 * INTER, HIDDEN))
    assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    # production's chain: its GEMM may split K differently, so its bf16 can
    # differ in the last bit; the dequantized activations agree to FP8 precision.
    q_p, s_p = _unfused(x, lin)
    got, want = _dequant(q, s), _dequant(q_p, s_p)
    assert float((got - want).norm() / want.norm()) < 0.02


@pytest.fixture
def atom_compile(tmp_path):
    """``fn`` compiled as ATOM compiles a model's forward: Dynamo, then ATOM's
    piecewise backend (Inductor per piece), each compile in its own cache."""
    from atom.config import CompilationConfig, CompilationLevel
    from atom.utils.backends import VllmBackend

    count = itertools.count()

    def compile_(fn):
        config = CompilationConfig(
            level=CompilationLevel.PIECEWISE,
            cache_dir=str(tmp_path / f"compile_{next(count)}"),
        )
        config.compile_sizes = []
        torch._dynamo.reset()
        backend = VllmBackend(SimpleNamespace(compilation_config=config))
        return torch.compile(fn, backend=backend, fullgraph=True)

    yield compile_
    torch._dynamo.reset()


@pytest.mark.parametrize("backend", ["inductor", "atom"])
def test_shared_expert_compiled_matches_eager(backend, atom_compile):
    mod = SharedExpert(seed=7)
    gen = torch.Generator(device="cuda").manual_seed(11)
    xs = [
        torch.randn((m, HIDDEN), device="cuda", dtype=dtypes.bf16, generator=gen)
        for m in (96, 105, 40)
    ]
    torch._dynamo.mark_dynamic(xs[0], 0)
    if backend == "inductor":
        torch._dynamo.reset()
        fn = torch.compile(mod, backend="inductor", fullgraph=True)
    else:
        fn = atom_compile(mod)
    for x in xs:  # one dynamic graph serves every row count
        eager = mod(x)
        out = fn(x)
        torch.cuda.synchronize()
        assert out.shape == (x.shape[0], HIDDEN) and out.dtype == dtypes.bf16
        assert torch.equal(out, eager)
