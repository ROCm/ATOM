# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Fused elementwise kernels for the MiniMax-H3 DiT block (Triton).

Each replaces a short chain of eager bf16 ops with one kernel and reproduces the
eager BF16 storage points (each intermediate that the eager chain stores in BF16
is rounded to BF16 here too). SiLU still uses Triton exponential arithmetic:

  modulate_gate(x, gate, other, idx) = x + gate[idx] * other
      eager: index_select (materialises [T, H]), mul, add -> 3 kernels and
      ~4 [T, H] round trips; here one read of x and other, one write.
  silu_mul(h) = silu(h[:, :F]) * h[:, F:]
      eager: silu, mul -> 2 kernels and one [T, F] round trip.

Enabled by ATOM_H3_FUSED_ELEMENTWISE=1 (CUDA/HIP bf16 tensors only), read once at
import.
"""

import torch

from atom.utils import envs

_ENABLED = envs.ATOM_H3_FUSED_ELEMENTWISE


def enabled_for(t: torch.Tensor) -> bool:
    return _ENABLED and t.device.type == "cuda" and t.dtype is torch.bfloat16


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _modulate_gate_kernel(
        X, OTHER, GATE, IDX, OUT,
        n_cols, stride_x, stride_o, stride_g, stride_out,
        BLOCK_N: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        g_row = tl.load(IDX + row).to(tl.int64)
        row64 = row.to(tl.int64)
        x = tl.load(X + row64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(OTHER + row64 * stride_o + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        g = tl.load(GATE + g_row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        prod = (g * o).to(tl.bfloat16).to(tl.float32)  # eager stores gate*other in bf16
        tl.store(OUT + row64 * stride_out + cols, (x + prod).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _silu_mul_kernel(
        H, OUT, n_cols, stride_h, stride_out, BLOCK_N: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        g = tl.load(H + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(H + row * stride_h + n_cols + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)  # eager: bf16 silu
        tl.store(OUT + row * stride_out + cols, (s * u).to(tl.bfloat16), mask=mask)

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 - no triton: callers keep the eager path
    _HAVE_TRITON = False


def modulate_gate(
    x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """``x + gate[indices] * other`` in one kernel; [T, H] bf16 in and out."""
    t, h = x.shape
    x = x if x.stride(-1) == 1 else x.contiguous()
    other = other if other.stride(-1) == 1 else other.contiguous()
    gate = gate if gate.stride(-1) == 1 else gate.contiguous()
    out = torch.empty((t, h), dtype=torch.bfloat16, device=x.device)
    block = 2048
    _modulate_gate_kernel[(t, triton.cdiv(h, block))](
        x, other, gate, indices.contiguous(), out,
        h, x.stride(0), other.stride(0), gate.stride(0), out.stride(0),
        BLOCK_N=block,
    )  # fmt: skip
    return out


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


def available() -> bool:
    return _HAVE_TRITON
