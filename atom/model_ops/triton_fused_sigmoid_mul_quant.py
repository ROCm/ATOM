"""Fused sigmoid(gate) * attn_output with optional FP8 quantization.

Replaces three separate ops (sigmoid, elementwise mul, FP8 quant) with a
single Triton kernel. The output can be passed directly to
``LinearBase.forward(x_fp8, x_scale=scale)`` to skip the internal quant step.
"""

import aiter
import torch
import triton
import triton.language as tl
from aiter import QuantType
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul
from torch import Tensor

from atom.model_ops.blockscale_kernels.quantization import (
    fp8_cast_saturates_inf,
    fp8_e8m0_group_scale,
    fp8_inf_as_nan,
)

fp8_dtype = aiter.dtypes.fp8

DTYPE_MAX = torch.finfo(fp8_dtype).max
DTYPE_MIN = -DTYPE_MAX


@triton.heuristics(
    {
        "EVEN_N": lambda args: args["N"] % args["BLOCK_SIZE_N"] == 0,
    }
)
@triton.jit
def _fused_sigmoid_mul_fp8_group_quant_kernel(
    # Input pointers
    attn_ptr,
    gate_ptr,
    # Output pointers
    out_fp8_ptr,
    out_scale_ptr,
    # Strides
    stride_attn_m,
    stride_attn_n,
    stride_gate_m,
    stride_gate_n,
    stride_fp8_m,
    stride_fp8_n,
    stride_scale_m,
    stride_scale_n,
    # Dimensions
    N,
    # Constexprs
    BLOCK_SIZE_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Cast strides to int64 to avoid overflow for large tensors
    stride_attn_m = tl.cast(stride_attn_m, tl.int64)
    stride_attn_n = tl.cast(stride_attn_n, tl.int64)
    stride_gate_m = tl.cast(stride_gate_m, tl.int64)
    stride_gate_n = tl.cast(stride_gate_n, tl.int64)
    stride_fp8_m = tl.cast(stride_fp8_m, tl.int64)
    stride_fp8_n = tl.cast(stride_fp8_n, tl.int64)
    stride_scale_m = tl.cast(stride_scale_m, tl.int64)
    stride_scale_n = tl.cast(stride_scale_n, tl.int64)

    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE

    col_offs = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Load attn_output and gate
    attn_offs = pid_m * stride_attn_m + col_offs * stride_attn_n
    gate_offs = pid_m * stride_gate_m + col_offs * stride_gate_n

    if EVEN_N:
        attn = tl.load(attn_ptr + attn_offs).to(tl.float32)
        gate = tl.load(gate_ptr + gate_offs).to(tl.float32)
    else:
        mask = col_offs < N
        attn = tl.load(attn_ptr + attn_offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)

    # sigmoid(gate) * attn_output
    x = tl.sigmoid(gate) * attn

    # FP8 per-group quantization (group_size = QUANT_BLOCK_SIZE = 128)
    x = x.reshape(1, NUM_QUANT_BLOCKS, QUANT_BLOCK_SIZE)
    m = tl.maximum(tl.max(tl.abs(x), axis=-1), 1e-10)
    scale_out = m.to(tl.float32) / FP8_MAX
    scale_recip = 1.0 / scale_out.reshape(1, NUM_QUANT_BLOCKS, 1)
    x = tl.clamp(x * scale_recip, FP8_MIN, FP8_MAX)
    x_fp8 = tl.ravel(x)
    x_scale = tl.ravel(scale_out)

    # Store FP8 output
    fp8_offs = pid_m * stride_fp8_m + col_offs * stride_fp8_n
    if EVEN_N:
        tl.store(out_fp8_ptr + fp8_offs, x_fp8.to(out_fp8_ptr.dtype.element_ty))
    else:
        tl.store(
            out_fp8_ptr + fp8_offs,
            x_fp8.to(out_fp8_ptr.dtype.element_ty),
            mask=mask,
        )

    # Store scale (transpose_scale layout: scale is [num_scale_cols, M] contiguous)
    scale_col_offs = pid_n * NUM_QUANT_BLOCKS + tl.arange(0, NUM_QUANT_BLOCKS)
    scale_offs = pid_m * stride_scale_m + scale_col_offs * stride_scale_n
    num_scale_cols = (N + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE
    if EVEN_N:
        tl.store(out_scale_ptr + scale_offs, x_scale.to(out_scale_ptr.dtype.element_ty))
    else:
        scale_mask = scale_col_offs < num_scale_cols
        tl.store(
            out_scale_ptr + scale_offs,
            x_scale.to(out_scale_ptr.dtype.element_ty),
            mask=scale_mask,
        )


@triton.jit
def _sigmoid_exp2(x):
    # The sigmoid of aiter's fused_sigmoid_mul (exp2 form), which sigmoid_mul
    # runs; the E8M0 out-gate test pins the bytes against it.
    return 1.0 / (1.0 + tl.exp2(-(x * 1.44269504089)))


@triton.jit
def _fused_sigmoid_mul_fp8_group_quant_tiled_kernel(
    attn_ptr,
    gate_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    M,
    stride_attn_m,
    stride_gate_m,
    stride_fp8_m,
    stride_scale_m,
    stride_scale_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
    E8M0_SCALE: tl.constexpr = False,
    INF_AS_NAN: tl.constexpr = False,
):
    """Prefill-shaped twin of _fused_sigmoid_mul_fp8_group_quant_kernel.

    One program per BLOCK_M x BLOCK_N tile instead of per (row, 128-column
    group), so a 16k-row prefill launches thousands of programs rather than
    hundreds of thousands. With FP32 scales, the same arithmetic in the same
    order, so the FP8 values and scales match the per-group kernel bit for bit.
    Rows are contiguous (column stride 1); BLOCK_N divides N.

    E8M0_SCALE: E8M0 scales, bit-identical to
    ``per_1x128_e8m0_quant(sigmoid_mul(...))`` instead.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_N // QUANT_BLOCK_SIZE

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = (rows < M)[:, None]
    rows = rows.to(tl.int64)[:, None]

    attn = tl.load(
        attn_ptr + rows * stride_attn_m + cols[None, :], mask=row_mask, other=0.0
    ).to(tl.float32)
    gate = tl.load(
        gate_ptr + rows * stride_gate_m + cols[None, :], mask=row_mask, other=0.0
    ).to(tl.float32)
    if E8M0_SCALE:
        x = (attn * _sigmoid_exp2(gate)).to(attn_ptr.dtype.element_ty)
        x = x.to(tl.float32).reshape(BLOCK_M, NUM_QUANT_BLOCKS, QUANT_BLOCK_SIZE)
        scale_out, multiplier = fp8_e8m0_group_scale(tl.max(tl.abs(x), axis=-1))
        # |x| * multiplier <= FP8_MAX for finite x; an Inf must become NaN, as in
        # aiter: the cast does that unless INF_AS_NAN says it saturates instead
        x = x * multiplier.reshape(BLOCK_M, NUM_QUANT_BLOCKS, 1)
        x = x.reshape(BLOCK_M, BLOCK_N)
        if INF_AS_NAN:
            x = fp8_inf_as_nan(x)
    else:
        x = tl.sigmoid(gate) * attn
        x = x.reshape(BLOCK_M, NUM_QUANT_BLOCKS, QUANT_BLOCK_SIZE)
        m = tl.maximum(tl.max(tl.abs(x), axis=-1), 1e-10)
        scale_out = m.to(tl.float32) / FP8_MAX
        scale_recip = 1.0 / scale_out.reshape(BLOCK_M, NUM_QUANT_BLOCKS, 1)
        x = tl.clamp(x * scale_recip, FP8_MIN, FP8_MAX).reshape(BLOCK_M, BLOCK_N)

    tl.store(
        out_fp8_ptr + rows * stride_fp8_m + cols[None, :],
        x.to(out_fp8_ptr.dtype.element_ty),
        mask=row_mask,
    )
    scale_cols = pid_n * NUM_QUANT_BLOCKS + tl.arange(0, NUM_QUANT_BLOCKS)
    tl.store(
        out_scale_ptr + rows * stride_scale_m + scale_cols[None, :] * stride_scale_n,
        scale_out.to(out_scale_ptr.dtype.element_ty),
        mask=row_mask,
    )


@triton.jit
def _fused_sigmoid_mul_fp8_per_token_quant_kernel(
    # Input pointers
    attn_ptr,
    gate_ptr,
    # Output pointers
    out_fp8_ptr,
    out_scale_ptr,
    # Strides
    stride_attn_m,
    stride_attn_n,
    stride_gate_m,
    stride_gate_n,
    stride_fp8_m,
    stride_fp8_n,
    # Dimensions
    N,
    # Constexprs
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
):
    # One program owns one token row: the whole row is loaded in a single BLOCK
    # (BLOCK = next_pow2(N)), so the amax reduces to a single per-token scale
    # without a cross-block reduction. This is the ptpc / a8w8 per-token scheme
    # (one scale per row), as opposed to the per-1x128 block scheme above.
    pid_m = tl.program_id(0)
    stride_attn_m = tl.cast(stride_attn_m, tl.int64)
    stride_gate_m = tl.cast(stride_gate_m, tl.int64)
    stride_fp8_m = tl.cast(stride_fp8_m, tl.int64)

    cols = tl.arange(0, BLOCK)
    mask = cols < N
    attn = tl.load(
        attn_ptr + pid_m * stride_attn_m + cols * stride_attn_n, mask=mask, other=0.0
    ).to(tl.float32)
    gate = tl.load(
        gate_ptr + pid_m * stride_gate_m + cols * stride_gate_n, mask=mask, other=0.0
    ).to(tl.float32)

    x = tl.sigmoid(gate) * attn
    amax = tl.max(tl.abs(x))
    scale_out = tl.maximum(amax, 1e-10) / FP8_MAX
    x_fp8 = tl.clamp(x / scale_out, FP8_MIN, FP8_MAX)

    tl.store(
        out_fp8_ptr + pid_m * stride_fp8_m + cols * stride_fp8_n,
        x_fp8.to(out_fp8_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(out_scale_ptr + pid_m, scale_out)


def _fused_sigmoid_mul_fp8_per_token_quant(
    attn_output: Tensor, gate: Tensor
) -> tuple[Tensor, Tensor]:
    """Per-token variant: one FP8 scale per row (amax over the full N).

    Returns ``(x_fp8 [M, N], x_scale [M, 1] float32)`` ready for an a8w8
    per-token GEMM's ``x_scale=`` path (Kimi-K3 o_proj under ptpc_fp8).
    """
    M, N = attn_output.shape
    out_fp8 = torch.empty((M, N), dtype=fp8_dtype, device=attn_output.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=attn_output.device)
    if M == 0:
        return out_fp8, out_scale
    BLOCK = triton.next_power_of_2(N)
    _fused_sigmoid_mul_fp8_per_token_quant_kernel[(M,)](
        attn_output,
        gate,
        out_fp8,
        out_scale,
        attn_output.stride(0),
        attn_output.stride(1),
        gate.stride(0),
        gate.stride(1),
        out_fp8.stride(0),
        out_fp8.stride(1),
        N=N,
        BLOCK=BLOCK,
        FP8_MAX=DTYPE_MAX,
        FP8_MIN=DTYPE_MIN,
    )
    return out_fp8, out_scale


def _group_quant_outputs(
    attn_output: Tensor,
    group_size: int,
    transpose_scale: bool,
    scale_dtype: torch.dtype = torch.float32,
):
    """FP8 output and per-group scale buffers in the layout o_proj expects:
    with transpose_scale the scale memory is column-major, viewed back as
    (M, N // group_size) after the kernel. E8M0 scales are allocated as uint8."""
    M, N = attn_output.shape
    out_fp8 = torch.empty((M, N), dtype=fp8_dtype, device=attn_output.device)
    num_scale_cols = N // group_size
    if transpose_scale:
        out_scale = torch.empty(
            (num_scale_cols, M), dtype=scale_dtype, device=attn_output.device
        )
        return out_fp8, out_scale, out_scale.stride(1), out_scale.stride(0)
    out_scale = torch.empty(
        (M, num_scale_cols), dtype=scale_dtype, device=attn_output.device
    )
    return out_fp8, out_scale, out_scale.stride(0), out_scale.stride(1)


def fused_sigmoid_mul_fp8_quant_tiled(
    attn_output: Tensor,
    gate: Tensor,
    group_size: int = 128,
    transpose_scale: bool | None = None,
    block_m: int = 16,
    block_n: int = 512,
    num_warps: int = 4,
    e8m0_scale: bool = False,
) -> tuple[Tensor, Tensor]:
    """fused_sigmoid_mul_fp8_quant for many rows: same outputs, tiled grid
    (``e8m0_scale``: E8M0 scales instead of FP32)."""
    if transpose_scale is None:
        from atom.utils import envs

        transpose_scale = envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
    M, N = attn_output.shape
    assert N % block_n == 0 and block_n % group_size == 0, (N, block_n, group_size)
    assert attn_output.stride(1) == 1 and gate.stride(1) == 1
    out_fp8, out_scale, stride_scale_m, stride_scale_n = _group_quant_outputs(
        attn_output,
        group_size,
        transpose_scale,
        torch.uint8 if e8m0_scale else torch.float32,
    )
    grid = (triton.cdiv(M, block_m), N // block_n)
    _fused_sigmoid_mul_fp8_group_quant_tiled_kernel[grid](
        attn_output,
        gate,
        out_fp8,
        out_scale,
        M,
        attn_output.stride(0),
        gate.stride(0),
        out_fp8.stride(0),
        stride_scale_m,
        stride_scale_n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        QUANT_BLOCK_SIZE=group_size,
        FP8_MAX=DTYPE_MAX,
        FP8_MIN=DTYPE_MIN,
        E8M0_SCALE=e8m0_scale,
        INF_AS_NAN=e8m0_scale and fp8_cast_saturates_inf(),
        num_warps=num_warps,
    )
    if transpose_scale:
        out_scale = out_scale.view(M, N // group_size)
    if e8m0_scale:
        out_scale = out_scale.view(aiter.dtypes.fp8_e8m0)
    return out_fp8, out_scale


def fused_sigmoid_mul_fp8_quant(
    attn_output: Tensor,
    gate: Tensor,
    group_size: int = 128,
    transpose_scale: bool | None = None,
    per_token: bool = False,
) -> tuple[Tensor, Tensor]:
    """Fused sigmoid(gate) * attn_output + FP8 quantization.

    Args:
        attn_output: [M, N] bf16/fp16 — attention output tensor.
        gate: [M, N] bf16/fp16 — gating tensor (pre-sigmoid).
        group_size: Quantization group size (default 128, matching per_1x128).
        transpose_scale: If True, produce column-major x_scale (for preshuffle GEMM).
                         If False, produce row-major x_scale (for non-preshuffle GEMM).
                         If None (default), follows ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE env var.
        per_token: If True, produce a single per-token (per-row) scale [M, 1]
                   (a8w8 ptpc scheme) instead of per-``group_size`` block scales.
                   ``group_size``/``transpose_scale`` are ignored in this mode.

    Returns:
        (x_fp8, x_scale):
            x_fp8: [M, N] FP8 — quantized sigmoid(gate) * attn_output.
            x_scale: per-token mode -> [M, 1]; per-group mode -> [M, N // group_size].
    """
    if per_token:
        return _fused_sigmoid_mul_fp8_per_token_quant(attn_output, gate)
    if transpose_scale is None:
        from atom.utils import envs

        transpose_scale = envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE

    M, N = attn_output.shape
    assert (
        N % group_size == 0
    ), f"N ({N}) must be divisible by group_size ({group_size})"

    BLOCK_SIZE_N = group_size

    out_fp8 = torch.empty((M, N), dtype=fp8_dtype, device=attn_output.device)
    num_scale_cols = N // group_size

    if transpose_scale:
        # column-major: allocate as (num_scale_cols, M) contiguous,
        # then view as (M, num_scale_cols) after kernel
        out_scale = torch.empty(
            (num_scale_cols, M), dtype=torch.float32, device=attn_output.device
        )
        stride_scale_m = out_scale.stride(1)
        stride_scale_n = out_scale.stride(0)
    else:
        # row-major: allocate as (M, num_scale_cols) contiguous
        out_scale = torch.empty(
            (M, num_scale_cols), dtype=torch.float32, device=attn_output.device
        )
        stride_scale_m = out_scale.stride(0)
        stride_scale_n = out_scale.stride(1)

    grid = (M, N // BLOCK_SIZE_N)
    _fused_sigmoid_mul_fp8_group_quant_kernel[grid](
        attn_output,
        gate,
        out_fp8,
        out_scale,
        attn_output.stride(0),
        attn_output.stride(1),
        gate.stride(0),
        gate.stride(1),
        out_fp8.stride(0),
        out_fp8.stride(1),
        stride_scale_m,
        stride_scale_n,
        N=N,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        QUANT_BLOCK_SIZE=group_size,
        FP8_MAX=DTYPE_MAX,
        FP8_MIN=DTYPE_MIN,
    )

    if transpose_scale:
        # View transposed buffer back to (M, num_scale_cols) shape
        out_scale = out_scale.view(M, num_scale_cols)

    return out_fp8, out_scale


def _tile(M: int, N: int) -> dict:
    """The tiled kernel's tile for M rows of N columns."""
    block_n, num_warps = (256, 4) if M < 4096 else (1024, 8)
    while N % block_n:
        block_n //= 2
    return {"block_m": 8, "block_n": block_n, "num_warps": num_warps}


def _sigmoid_mul_fp8_group_quant_fake(
    attn_output: Tensor, gate: Tensor
) -> tuple[Tensor, Tensor]:
    M, N = attn_output.shape
    return (
        torch.empty((M, N), dtype=fp8_dtype, device=attn_output.device),
        torch.empty((M, N // 128), dtype=torch.float32, device=attn_output.device),
    )


# A custom op so the row-count choice happens at run time: inside the compiled
# graph a branch on M would be fixed by whatever M was traced.
@torch_compile_guard(gen_fake=_sigmoid_mul_fp8_group_quant_fake, mutates_args=[])
def sigmoid_mul_fp8_group_quant(
    attn_output: Tensor, gate: Tensor
) -> tuple[Tensor, Tensor]:
    """sigmoid(gate) * attn_output as FP8 with per-1x128 scales, laid out as
    o_proj's own per_group_quant_hip would produce them.

    Runs the tiled kernel with a tile picked from the row count -- 8 x 256 on
    4 warps below 4096 rows, 8 x 1024 on 8 warps from there -- and is bit-identical to
    fused_sigmoid_mul_fp8_quant, whose one program per (row, 128-column group)
    grid falls behind as rows grow. GPU time, Qwen3.5 TP4 on MI355X, per-group
    vs tiled: 24 rows 3.06 / 3.17 us, 384 rows 6.34 / 3.66 us, 16384 rows
    147 / 30.6 us.
    """
    M, N = attn_output.shape
    if attn_output.stride(1) != 1 or gate.stride(1) != 1 or N % 128:
        return fused_sigmoid_mul_fp8_quant(attn_output, gate)
    return fused_sigmoid_mul_fp8_quant_tiled(attn_output, gate, **_tile(M, N))


def _sigmoid_mul_fp8_e8m0_group_quant_fake(
    attn_output: Tensor, gate: Tensor, transpose_scale: bool | None
) -> tuple[Tensor, Tensor]:
    M, N = attn_output.shape
    return (
        torch.empty((M, N), dtype=fp8_dtype, device=attn_output.device),
        torch.empty(
            (M, N // 128), dtype=aiter.dtypes.fp8_e8m0, device=attn_output.device
        ),
    )


# Functional, like per_1x128_e8m0_quant: Inductor cannot functionalize an E8M0
# mutation.
@torch_compile_guard(gen_fake=_sigmoid_mul_fp8_e8m0_group_quant_fake, mutates_args=[])
def sigmoid_mul_fp8_e8m0_group_quant(
    attn_output: Tensor, gate: Tensor, transpose_scale: bool | None
) -> tuple[Tensor, Tensor]:
    """``per_1x128_e8m0_quant(sigmoid_mul(attn_output, gate))`` in one kernel.
    Rows must be contiguous and N a multiple of 128."""
    M, N = attn_output.shape
    assert attn_output.stride(1) == 1 and gate.stride(1) == 1 and N % 128 == 0, (
        attn_output.stride(),
        gate.stride(),
        N,
    )
    return fused_sigmoid_mul_fp8_quant_tiled(
        attn_output,
        gate,
        transpose_scale=transpose_scale,
        e8m0_scale=True,
        **_tile(M, N),
    )


def _sigmoid_mul_fake(attn_output: Tensor, gate: Tensor) -> Tensor:
    return torch.empty_like(attn_output)


# A custom op so AITER's wrapper runs its shape checks and mask choice at call
# time: traced, they fix the token count to the one seen while compiling.
@torch_compile_guard(gen_fake=_sigmoid_mul_fake, mutates_args=[])
def sigmoid_mul(attn_output: Tensor, gate: Tensor) -> Tensor:
    """Out-of-place sigmoid(gate) * attn_output, computed in FP32 and rounded
    once by AITER's fused gate where its layout and dtype allow."""
    if (
        attn_output.is_cuda
        and gate.device == attn_output.device
        and attn_output.dtype == gate.dtype
        and attn_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and attn_output.shape == gate.shape
        and (
            (attn_output.is_contiguous() and gate.is_contiguous())
            or all(
                t.ndim == 2 and t.stride(1) == 1 and t.stride(0) >= t.shape[1]
                for t in (attn_output, gate)
            )
        )
    ):
        # AITER defaults to in-place output. Keep the out-of-place contract,
        # including when attn_output and gate share storage.
        out = torch.empty_like(attn_output)
        return fused_sigmoid_mul(attn_output, gate, out=out)
    return attn_output * torch.sigmoid(gate)


def fused_sigmoid_mul_maybe_quant(
    attn_output: Tensor,
    gate: Tensor,
    quant: bool = False,
    quant_type_value: int = QuantType.per_Token.value,
    transpose_scale: bool | None = None,
    e8m0_scale: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """sigmoid(gate) * attn_output, optionally fused with FP8 quant.

    Unifies the quant and non-quant paths behind one call site so the caller
    always does ``o_proj(x, x_scale=scale)``:

    - ``quant=False``: return ``(sigmoid(gate) * attn_output, None)``. Supported
      GPU layouts use AITER's fused gate, computing in FP32 and rounding once
      to the input dtype; eager low-precision sigmoid rounds before the mul.
      The inputs are not mutated. With a ``None`` scale, ``o_proj`` uses its
      configured input policy: an original BF16 projection consumes BF16
      directly, while a quantized projection applies its own activation quant.
    - ``quant=True``: fuse sigmoid(gate) * attn_output + FP8 quant into one
      Triton kernel and return ``(x_fp8, x_scale)`` for o_proj's ``x_scale=``
      path. ``quant_type_value`` selects the scheme:
      ``QuantType.per_Token.value`` -> a8w8 per-token scale ``[M, 1]`` (Kimi-K3
      o_proj under ptpc_fp8); ``QuantType.per_1x128.value`` -> per-1x128 block
      scales (``transpose_scale`` controls their layout, as in
      :func:`fused_sigmoid_mul_fp8_quant`); ``e8m0_scale`` makes them E8M0.

    Takes the ``int`` ``QuantType.value``, not a ``QuantType``: Dynamo graph-breaks
    comparing the pybind11 type inside a traced ``forward``.
    """
    if not quant:
        return sigmoid_mul(attn_output, gate), None
    if quant_type_value == QuantType.per_Token.value:
        return fused_sigmoid_mul_fp8_quant(attn_output, gate, per_token=True)
    if quant_type_value == QuantType.per_1x128.value and e8m0_scale:
        return sigmoid_mul_fp8_e8m0_group_quant(attn_output, gate, transpose_scale)
    if quant_type_value == QuantType.per_1x128.value:
        return fused_sigmoid_mul_fp8_quant(
            attn_output,
            gate,
            group_size=128,
            transpose_scale=transpose_scale,
            per_token=False,
        )
    raise ValueError(
        f"fused_sigmoid_mul_maybe_quant: unsupported quant_type_value "
        f"{quant_type_value}; expected QuantType.per_Token.value "
        "or QuantType.per_1x128.value"
    )
