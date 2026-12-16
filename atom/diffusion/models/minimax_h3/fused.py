# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fused elementwise ops for the MiniMax-H3 DiT block.

Each replaces a short chain of eager bf16 ops with one kernel and reproduces the
eager BF16 storage points (each intermediate that the eager chain stores in BF16
is rounded to BF16 here too):

  modulate_gate(x, gate, other, idx) = x + gate[idx] * other
      aiter's fused_indexed_gated_residual with round_intermediate=True, which
      rounds the product before the add as the eager chain does. Eager:
      index_select (materialises [T, H]), mul, add -> 3 kernels and ~4 [T, H]
      round trips; here one read of x and other, one write.
  silu_mul(h) = silu(h[:, :F]) * h[:, F:]
      a Triton kernel: aiter's silu_and_mul rounds once, after the multiply,
      where the eager chain stores the SiLU output in BF16 first. SiLU uses
      Triton exponential arithmetic. Eager: silu, mul -> 2 kernels and one
      [T, F] round trip.

Enabled by ATOM_H3_FUSED_ELEMENTWISE=1 (CUDA/HIP bf16 tensors only), read once at
import. Triton and aiter's op are imported only then, and without either the
import fails, so a model asked to use the fused ops does not load unfused.
"""

import torch

from atom.utils import envs

_ENABLED = envs.ATOM_H3_FUSED_ELEMENTWISE


def enabled_for(t: torch.Tensor) -> bool:
    return _ENABLED and t.device.type == "cuda" and t.dtype is torch.bfloat16


if _ENABLED:
    try:
        import triton
        import triton.language as tl
        from aiter.ops.triton.fusions.fused_indexed_gated_residual import (
            fused_indexed_gated_residual,
        )
    except ImportError as exc:
        raise ImportError(
            "ATOM_H3_FUSED_ELEMENTWISE=1 needs Triton and aiter's "
            f"fused_indexed_gated_residual, and importing them failed: {exc}"
        ) from exc

    @triton.jit
    def _silu_mul_kernel(H, OUT, n_cols, stride_h, stride_out, BLOCK_N: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        g = tl.load(H + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(H + row * stride_h + n_cols + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)  # eager: bf16 silu
        tl.store(OUT + row * stride_out + cols, (s * u).to(tl.bfloat16), mask=mask)


def modulate_gate(
    x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """``x + gate[indices] * other`` in one aiter kernel; [T, H] bf16 in and out."""
    return fused_indexed_gated_residual(
        residual=x if x.stride(-1) == 1 else x.contiguous(),
        x=other if other.stride(-1) == 1 else other.contiguous(),
        gate=gate if gate.stride(-1) == 1 else gate.contiguous(),
        indices=indices.contiguous(),
        round_intermediate=True,
    )


def silu_mul(hidden: torch.Tensor) -> torch.Tensor:
    """``silu(hidden[:, :F]) * hidden[:, F:]`` in one kernel."""
    t, two_f = hidden.shape
    f = two_f // 2
    hidden = hidden if hidden.stride(-1) == 1 else hidden.contiguous()
    out = torch.empty((t, f), dtype=torch.bfloat16, device=hidden.device)
    block = 2048
    _silu_mul_kernel[(t, triton.cdiv(f, block))](
        hidden, out, f, hidden.stride(0), out.stride(0), BLOCK_N=block
    )
    return out
