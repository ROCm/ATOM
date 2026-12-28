# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Quantize all of a grouped GEMM's splits at once under FP8 current scaling.

TE's ``GroupedLinear`` quantizes each expert's input (forward) and output
gradient (backward) through ``tex.split_quantize``. Only delayed-scaling
quantizers get a fused multi-tensor kernel there; under current (tensorwise)
scaling every split runs ``zero_amax``, ``amax``, ``amax_final_reduce``,
``compute_scale_from_amax`` and a cast on its own: five launches per local
expert per GEMM input. A profile of training steps on MI355X shows 26-46 us for
each launch, whatever the split's size; a call timed alone costs less.
Qwen3-30B-A3B at EP8 (16 local experts) spends 12.9 s of a step's reference
forward and 31.9 s of its update in them, more than its FP8 GEMMs save; at
EP4 (32 local experts) about twice that.

This does the same for every split in two launches: a segmented amax, and a
segmented cast that derives each split's scale and also writes the transpose
when the quantizer asks for one. The scale follows TE's ``compute_scale_from_amax``
(``recipe_common.cuh``) and ``scale_inv`` its correctly rounded reciprocal,
so the bytes match TE's split by split
(``tests/unit/engine/test_te_grouped_fp8_quant.py``). A call it does not
cover -- other quantizers, mixed settings, ``use_existing_amax``, amax
reduction, CPU offloading, the FNUZ formats of MI300X (not compared with TE's
bytes) -- goes to TE's own ``split_quantize``.

Opt-in with ``ATOMRL_TE_GROUPED_FP8_QUANT=1``.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENV = "ATOMRL_TE_GROUPED_FP8_QUANT"
_PATCHED_FLAG = "_atomrl_grouped_fp8_quant"

_TILE_ROWS = 32
_INT32_MAX = 2**31 - 1

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - TE on ROCm ships Triton
    triton = None


if triton is not None:

    @triton.jit
    def _segment_amax_kernel(
        x_ptr,
        offsets_ptr,
        partial_ptr,
        K,
        TILES,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Every (split, tile) program writes its tile's max, zero past the
        # split's end, so the cast kernel can reduce them without atomics.
        seg = tl.program_id(0)
        tile = tl.program_id(1)
        start = tl.load(offsets_ptr + seg)
        end = tl.load(offsets_ptr + seg + 1)
        row0 = start + tile * BLOCK_M
        acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
        if row0 < end:
            rows = row0 + tl.arange(0, BLOCK_M)
            row_ok = rows < end
            for k0 in range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = row_ok[:, None] & (cols[None, :] < K)
                x = tl.load(
                    x_ptr + rows[:, None].to(tl.int64) * K + cols[None, :],
                    mask=mask,
                    other=0.0,
                )
                acc = tl.maximum(acc, tl.abs(x.to(tl.float32)))
        tl.store(partial_ptr + seg * TILES + tile, tl.max(tl.max(acc, axis=1), axis=0))

    @triton.jit
    def _segment_cast_kernel(
        x_ptr,
        offsets_ptr,
        partial_ptr,
        amax_ptrs,
        scale_ptrs,
        scale_inv_ptr,
        out_ptr,
        out_t_ptr,
        K,
        TILES,
        max_fp8,
        epsilon,
        FP8: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        FORCE_POW_2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        seg = tl.program_id(0)
        tile = tl.program_id(1)
        start = tl.load(offsets_ptr + seg)
        end = tl.load(offsets_ptr + seg + 1)
        t = tl.arange(0, BLOCK_T)
        part = tl.load(partial_ptr + seg * TILES + t, mask=t < TILES, other=0.0)
        amax = tl.max(part, axis=0)
        # TE's compute_scale_from_amax (recipe_common.cuh), value_for_inf = FLT_MAX.
        a = tl.where(amax < epsilon, epsilon, amax)
        scale = tl.math.div_rn(a * 0.0 + max_fp8, a)
        scale = tl.where(scale == float("inf"), 3.4028234663852886e38, scale)
        if FORCE_POW_2:
            bits = scale.to(tl.int32, bitcast=True) & -8388608  # 0xFF800000
            scale = bits.to(tl.float32, bitcast=True)
        # 1.0 for a zero, infinite or NaN amax: a, a maximum of absolute values, is
        # inside this range otherwise.
        scale = tl.where((a > 0.0) & (a < float("inf")), scale, 1.0)
        if tile == 0:
            # The cast kernel's reciprocal, and the state TE leaves in the quantizer.
            tl.store(scale_inv_ptr + seg, tl.math.div_rn(scale * 0.0 + 1.0, scale))
            tl.store(tl.load(amax_ptrs + seg).to(tl.pointer_type(tl.float32)), amax)
            tl.store(tl.load(scale_ptrs + seg).to(tl.pointer_type(tl.float32)), scale)
        row0 = start + tile * BLOCK_M
        if row0 < end:
            rows = row0 + tl.arange(0, BLOCK_M)
            row_ok = rows < end
            rows64 = rows[:, None].to(tl.int64)
            m = (end - start).to(tl.int64)
            for k0 in range(0, K, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = row_ok[:, None] & (cols[None, :] < K)
                x = tl.load(x_ptr + rows64 * K + cols[None, :], mask=mask, other=0.0)
                q = (x.to(tl.float32) * scale).to(FP8).to(tl.uint8, bitcast=True)
                tl.store(out_ptr + rows64 * K + cols[None, :], q, mask=mask)
                if TRANSPOSE:
                    # Split ``seg``'s transpose is a [K, m] block starting at K * start.
                    dst = (
                        out_t_ptr
                        + start.to(tl.int64) * K
                        + cols[None, :].to(tl.int64) * m
                        + (rows64 - start)
                    )
                    tl.store(dst, q, mask=mask)


def _triton_fp8(torch_dtype: torch.dtype):
    return {
        torch.float8_e4m3fn: tl.float8e4nv,
        torch.float8_e5m2: tl.float8e5,
    }[torch_dtype]


class _Fused:
    """What one ``split_quantize`` call needs, or None when it is TE's to do."""

    _RING = 64

    def __init__(self, te):
        self.te = te
        self._slots: list[list] = []
        self._next = 0
        self._pointers: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._said = False

    def _upload(self, values: list[int], dev) -> torch.Tensor:
        """``values`` as an int32 device tensor, through reused pinned buffers.

        A pageable host-to-device copy waits for the stream and a fresh pinned
        one costs an allocation per call; a slot is reused only once the copy
        that last read it has run.
        """
        slot = self._next
        self._next = (slot + 1) % self._RING
        if slot == len(self._slots):
            self._slots.append([None, torch.cuda.Event()])
        host, done = self._slots[slot]
        if host is not None:
            done.synchronize()
        if host is None or host.numel() < len(values):
            host = torch.empty(
                max(256, len(values)), dtype=torch.int32, pin_memory=True
            )
            self._slots[slot][0] = host
        host.numpy()[: len(values)] = values
        out = host[: len(values)].to(dev, non_blocking=True)
        done.record()
        return out

    def _state_pointers(self, quantizers, dev) -> tuple[torch.Tensor, torch.Tensor]:
        """Device arrays of the quantizers' amax and scale addresses, cached.

        Keyed by the addresses themselves, so a hit always names the buffers of
        the quantizers at hand.
        """
        key = tuple(q.amax.data_ptr() for q in quantizers) + tuple(
            q.scale.data_ptr() for q in quantizers
        )
        hit = self._pointers.get(key)
        if hit is None:
            ptrs = torch.tensor(key, dtype=torch.int64, device=dev)
            hit = (ptrs[: len(quantizers)], ptrs[len(quantizers) :])
            if len(self._pointers) > 4096:
                self._pointers.clear()
            self._pointers[key] = hit
        return hit

    def left_to_te(self, why: str) -> None:
        """Say once that the switch is on and a call does not take the fused path."""
        if not self._said:
            self._said = True
            logger.warning(
                "%s=1, but TransformerEngine quantizes this call itself: %s. Later calls "
                "it handles are not reported.",
                ENV,
                why,
            )

    def plan(self, tensor, split_sections, quantizers, kwargs):
        """The first quantizer when the fused path covers the call, or None."""
        te = self.te
        if kwargs.get("disable_bulk_allocation"):
            return self.left_to_te("CPU offloading")
        unknown = sorted(set(kwargs) - {"disable_bulk_allocation"})
        if unknown:
            return self.left_to_te(f"options not known here: {', '.join(unknown)}")
        if not split_sections or len(quantizers) != len(split_sections):
            return self.left_to_te("no split, or not one quantizer a split")
        if tensor.dim() != 2 or not tensor.is_cuda:
            return self.left_to_te("not a 2-D tensor on the GPU")
        if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return self.left_to_te(f"input {tensor.dtype}")
        q0 = quantizers[0]
        if type(q0) is not te.CurrentScaling:
            return self.left_to_te(f"{type(q0).__name__} is not FP8 current scaling")
        for q in quantizers:
            if (
                type(q) is not te.CurrentScaling
                or q.use_existing_amax
                or q.dtype != q0.dtype
                or q.force_pow_2_scales != q0.force_pow_2_scales
                or q.amax_epsilon != q0.amax_epsilon
                or q.with_amax_reduction
                or q.amax.dtype != torch.float32
                or q.scale.dtype != torch.float32
                or q.rowwise_usage != q0.rowwise_usage
                or q.columnwise_usage != q0.columnwise_usage
                or q.internal != q0.internal
            ):
                return self.left_to_te(
                    "a quantizer unlike the others, with a given or reduced amax, or with "
                    "state that is not fp32"
                )
        if not q0.rowwise_usage or te.non_tn_supported:
            return self.left_to_te("no rowwise data, or a GEMM that needs no transpose")
        fp8 = te.to_torch_fp8(q0.dtype)
        if fp8 not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return self.left_to_te(f"{fp8}, whose bytes were not compared with its own")
        # The kernels index with these and check only a split's end, so a size that
        # is not a row count must not reach them; TE raises its own error for it.
        if any(type(s) is not int or s < 0 for s in split_sections):
            return self.left_to_te("split sizes that are not non-negative integers")
        if sum(split_sections) != tensor.shape[0]:
            return self.left_to_te("splits that do not cover the rows")
        # Row numbers are int32, and every split is walked for as many tiles as the
        # longest one has: the highest is below start + longest + one tile.
        if tensor.shape[0] + max(split_sections) + _TILE_ROWS > _INT32_MAX:
            return self.left_to_te("more rows than int32 offsets hold")
        return q0

    def __call__(self, tensor, split_sections, quantizers, q0):
        te = self.te
        x = tensor.contiguous()
        M, K = x.shape
        n = len(split_sections)
        dev = x.device
        bounds = [0]
        for s in split_sections:
            bounds.append(bounds[-1] + s)
        offsets = self._upload(bounds, dev)
        longest = max(split_sections)
        block_m, block_k = _TILE_ROWS, 128
        tiles = max(1, triton.cdiv(longest, block_m))
        grid = (n, tiles)
        fp8 = te.to_torch_fp8(q0.dtype)
        partial = torch.empty(n * tiles, dtype=torch.float32, device=dev)
        scale_inv = torch.empty(n, dtype=torch.float32, device=dev)
        transpose = bool(q0.columnwise_usage)
        data = torch.empty((M, K), dtype=torch.uint8, device=dev)
        data_t = torch.empty(M * K if transpose else 1, dtype=torch.uint8, device=dev)
        amax_ptrs, scale_ptrs = self._state_pointers(quantizers, dev)
        _segment_amax_kernel[grid](
            x, offsets, partial, K, tiles, BLOCK_M=block_m, BLOCK_K=block_k
        )
        _segment_cast_kernel[grid](
            x,
            offsets,
            partial,
            amax_ptrs,
            scale_ptrs,
            scale_inv,
            data,
            data_t,
            K,
            tiles,
            float(torch.finfo(fp8).max),
            float(q0.amax_epsilon),
            FP8=_triton_fp8(fp8),
            TRANSPOSE=transpose,
            FORCE_POW_2=bool(q0.force_pow_2_scales),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_T=max(16, triton.next_power_of_2(tiles)),
        )
        out = []
        for i, q in enumerate(quantizers):
            lo, hi = bounds[i], bounds[i + 1]
            d = data[lo:hi]
            dt = data_t[lo * K : hi * K].view(K, hi - lo) if transpose else None
            si = scale_inv[i : i + 1]
            if q.internal:
                out.append(
                    te.Storage(
                        data=d,
                        fp8_scale_inv=si,
                        fp8_dtype=q.dtype,
                        fake_dtype=x.dtype,
                        data_transpose=dt,
                        quantizer=q,
                    )
                )
            else:
                out.append(
                    te.Tensor(
                        shape=[hi - lo, K],
                        dtype=x.dtype,
                        data=d,
                        fp8_scale_inv=si,
                        fp8_dtype=q.dtype,
                        data_transpose=dt,
                        quantizer=q,
                        device=dev,
                    )
                )
        return out


class _TE:
    def __init__(self):
        from transformer_engine.pytorch.constants import TE_DType_To_Torch
        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8CurrentScalingQuantizer,
            Float8Tensor,
        )
        from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
            Float8TensorStorage,
        )
        from transformer_engine.pytorch.utils import is_non_tn_fp8_gemm_supported

        self.CurrentScaling = Float8CurrentScalingQuantizer
        self.Tensor = Float8Tensor
        self.Storage = Float8TensorStorage
        self._dtypes = TE_DType_To_Torch
        self.non_tn_supported = bool(is_non_tn_fp8_gemm_supported())

    def to_torch_fp8(self, te_dtype) -> torch.dtype:
        return self._dtypes[te_dtype]


class _TexProxy:
    """``transformer_engine_torch`` as GroupedLinear sees it, but for split_quantize."""

    def __init__(self, real, fused: _Fused):
        self._real = real
        self._fused = fused
        setattr(self, _PATCHED_FLAG, True)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def split_quantize(self, tensor, split_sections, quantizer_list, *args, **kwargs):
        if args:
            q0 = self._fused.left_to_te("positional options")
        else:
            q0 = self._fused.plan(tensor, split_sections, quantizer_list, kwargs)
        if q0 is None:
            return self._real.split_quantize(
                tensor, split_sections, quantizer_list, *args, **kwargs
            )
        return self._fused(tensor, split_sections, quantizer_list, q0)


def install() -> bool:
    """Route GroupedLinear's split_quantize through the fused path.

    Returns True when the patch is in place. No-op unless ``ATOMRL_TE_GROUPED_FP8_QUANT=1``.
    """
    if os.environ.get(ENV, "0") != "1":
        return False
    if triton is None:
        logger.warning("%s=1, but Triton is not installed", ENV)
        return False
    try:
        from transformer_engine.pytorch.module import grouped_linear

        te = _TE()
    except (ImportError, AttributeError) as e:
        logger.warning("%s=1 but TE has no usable grouped quantize path: %s", ENV, e)
        return False
    if getattr(grouped_linear.tex, _PATCHED_FLAG, False):
        return True
    grouped_linear.tex = _TexProxy(grouped_linear.tex, _Fused(te))
    logger.info(
        "GroupedLinear FP8 current-scaling quantize: fused across splits where the "
        "kernels cover the call (%s=1)",
        ENV,
    )
    return True
