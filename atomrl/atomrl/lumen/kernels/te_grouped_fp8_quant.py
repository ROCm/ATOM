# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Quantize all of a grouped GEMM's splits at once under FP8 current scaling.

TE's ``GroupedLinear`` quantizes each expert's input (forward) and output
gradient (backward) through ``tex.split_quantize``. Only delayed-scaling
quantizers get a fused multi-tensor kernel there; under current (tensorwise)
scaling every split with rows runs ``zero_amax``, ``amax``,
``amax_final_reduce``, ``compute_scale_from_amax`` and a cast on its own: five
launches per GEMM input for each local expert that got tokens. A profile of
training steps on MI355X shows 26-46 us for each launch, whatever the split's
size; a call timed alone costs less. Qwen3-30B-A3B at EP8 (16 local experts)
spends 12.9 s of a step's reference forward and 31.9 s of its update in them,
more than its FP8 GEMMs save; at EP4 (32 local experts) about twice that.

This does the same for every split in three launches: an amax over tiles of
rows, the scales of the splits from it, and a cast over the same tiles that also
writes the transpose when the quantizer asks for one. The number of tiles
follows the rows, so one long split does not slow the others down. TE launches
nothing for an empty split, so with every row on one expert its own path is the
faster one: 2.89 against 3.20 ms for a ``GroupedLinear`` of 32 experts, 65,536
rows, forward and backward.

The scale follows TE's ``compute_scale_from_amax`` (``recipe_common.cuh``) and
``scale_inv`` its correctly rounded reciprocal, so the bytes match TE's split by
split (``tests/unit/engine/test_te_grouped_fp8_quant.py``). A call it does not
cover -- other quantizers, mixed settings, ``use_existing_amax``, amax
reduction, CPU offloading, fp16 input and the FNUZ formats of MI300X (neither
compared with TE's bytes) -- goes to TE's own ``split_quantize``.

It wraps TE here, and does not change TE, so that it runs on the TE the release
image already holds, built at the commit in ``release/versions.env``. After a
change of that commit, run the byte comparison above on a GPU: the scale
formula and the byte layout are copies of TE's.

New kernels go to ROCm/aiter as a rule (``atomrl/lumen/CLAUDE.md``). These three
stay here because they are the inside of a TE function and no op of their own: they
take TE's quantizers, write the storage of TE's quantized tensors and repeat the
scale rule of one TE commit, so they have to change with the TE that AtomRL pins,
and nothing but TE's grouped layers calls them.

Opt-in with ``ATOMRL_TE_GROUPED_FP8_QUANT=1``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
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

    # A tile is up to BLOCK_M rows of one split. The tiles of all splits are numbered
    # in one sequence, so the work follows the rows and not the longest split.

    @triton.jit
    def _tile_amax_kernel(
        x_ptr,
        offsets_ptr,
        first_tile_ptr,
        split_of_ptr,
        partial_ptr,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile = tl.program_id(0)
        seg = tl.load(split_of_ptr + tile)
        end = tl.load(offsets_ptr + seg + 1)
        row0 = tl.load(offsets_ptr + seg) + BLOCK_M * (
            tile - tl.load(first_tile_ptr + seg)
        )
        rows = row0 + tl.arange(0, BLOCK_M)
        row_ok = rows < end
        acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + rows[:, None].to(tl.int64) * K + cols[None, :],
                mask=row_ok[:, None] & (cols[None, :] < K),
                other=0.0,
            )
            acc = tl.maximum(acc, tl.abs(x.to(tl.float32)))
        tl.store(partial_ptr + tile, tl.max(tl.max(acc, axis=1), axis=0))

    @triton.jit
    def _split_scale_kernel(
        first_tile_ptr,
        partial_ptr,
        amax_ptrs,
        scale_ptrs,
        scales_ptr,
        scale_inv_ptr,
        max_fp8,
        epsilon,
        FORCE_POW_2: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        seg = tl.program_id(0)
        last = tl.load(first_tile_ptr + seg + 1)
        acc = tl.zeros([BLOCK_T], dtype=tl.float32)
        for t0 in range(tl.load(first_tile_ptr + seg), last, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)
            acc = tl.maximum(acc, tl.load(partial_ptr + t, mask=t < last, other=0.0))
        amax = tl.max(acc, axis=0)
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
        # The cast kernel's scale and its reciprocal, and the state TE leaves in the
        # quantizer.
        tl.store(scales_ptr + seg, scale)
        tl.store(scale_inv_ptr + seg, tl.math.div_rn(scale * 0.0 + 1.0, scale))
        tl.store(tl.load(amax_ptrs + seg).to(tl.pointer_type(tl.float32)), amax)
        tl.store(tl.load(scale_ptrs + seg).to(tl.pointer_type(tl.float32)), scale)

    @triton.jit
    def _tile_cast_kernel(
        x_ptr,
        offsets_ptr,
        first_tile_ptr,
        split_of_ptr,
        scales_ptr,
        out_ptr,
        out_t_ptr,
        K,
        FP8: tl.constexpr,
        FP8_INF: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile = tl.program_id(0)
        seg = tl.load(split_of_ptr + tile)
        scale = tl.load(scales_ptr + seg)
        start = tl.load(offsets_ptr + seg)
        end = tl.load(offsets_ptr + seg + 1)
        rows = (
            start
            + BLOCK_M * (tile - tl.load(first_tile_ptr + seg))
            + tl.arange(0, BLOCK_M)
        )
        row_ok = rows < end
        rows64 = rows[:, None].to(tl.int64)
        m = (end - start).to(tl.int64)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            mask = row_ok[:, None] & (cols[None, :] < K)
            x = tl.load(x_ptr + rows64 * K + cols[None, :], mask=mask, other=0.0)
            v = x.to(tl.float32) * scale
            q = v.to(FP8).to(tl.uint8, bitcast=True)
            # Triton's cast saturates an infinity, which TE keeps: it must stay visible
            # to whatever looks for non-finite gradients.
            special = tl.where(v < 0.0, FP8_INF + 128, FP8_INF).to(tl.uint8)
            q = tl.where(tl.abs(v) == float("inf"), special, q)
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


# The byte TE writes for +inf: E5M2's infinity, and E4M3's NaN, as E4M3 has no infinity.
_FP8_INF = {torch.float8_e4m3fn: 0x7F, torch.float8_e5m2: 0x7C}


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

    def _upload(self, values: np.ndarray, dev) -> torch.Tensor:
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
                max(4096, len(values)), dtype=torch.int32, pin_memory=True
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
        if tensor.dtype not in (torch.bfloat16, torch.float32):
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
        # Row numbers are int32, up to the end of the last tile.
        if tensor.shape[0] + _TILE_ROWS > _INT32_MAX:
            return self.left_to_te("more rows than int32 offsets hold")
        return q0

    def __call__(self, tensor, split_sections, quantizers, q0):
        te = self.te
        x = tensor.contiguous()
        M, K = x.shape
        n = len(split_sections)
        dev = x.device
        rows = np.asarray(split_sections, dtype=np.int64)
        tiles = -(-rows // _TILE_ROWS)
        bounds = np.concatenate(([0], np.cumsum(rows)))
        first_tile = np.concatenate(([0], np.cumsum(tiles)))
        total = int(first_tile[-1])
        table = self._upload(
            np.concatenate((bounds, first_tile, np.repeat(np.arange(n), tiles))), dev
        )
        offsets, first, split_of = table[: n + 1], table[n + 1 :], table[2 * n + 2 :]
        fp8 = te.to_torch_fp8(q0.dtype)
        partial = torch.empty(max(1, total), dtype=torch.float32, device=dev)
        scales = torch.empty(n, dtype=torch.float32, device=dev)
        scale_inv = torch.empty(n, dtype=torch.float32, device=dev)
        transpose = bool(q0.columnwise_usage)
        data = torch.empty((M, K), dtype=torch.uint8, device=dev)
        data_t = torch.empty(M * K if transpose else 1, dtype=torch.uint8, device=dev)
        amax_ptrs, scale_ptrs = self._state_pointers(quantizers, dev)
        blocks = {"BLOCK_M": _TILE_ROWS, "BLOCK_K": 128}
        if total:
            _tile_amax_kernel[(total,)](
                x, offsets, first, split_of, partial, K, **blocks
            )
        _split_scale_kernel[(n,)](
            first,
            partial,
            amax_ptrs,
            scale_ptrs,
            scales,
            scale_inv,
            float(torch.finfo(fp8).max),
            float(q0.amax_epsilon),
            FORCE_POW_2=bool(q0.force_pow_2_scales),
            BLOCK_T=64,
        )
        if total:
            _tile_cast_kernel[(total,)](
                x,
                offsets,
                first,
                split_of,
                scales,
                data,
                data_t,
                K,
                FP8=_triton_fp8(fp8),
                FP8_INF=_FP8_INF[fp8],
                TRANSPOSE=transpose,
                **blocks,
            )
        bounds = bounds.tolist()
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
        tex = grouped_linear.tex
        if not hasattr(tex, "split_quantize"):
            raise AttributeError("GroupedLinear's tex has no split_quantize")
    except (ImportError, AttributeError) as e:
        logger.warning("%s=1 but TE has no usable grouped quantize path: %s", ENV, e)
        return False
    if getattr(tex, _PATCHED_FLAG, False):
        return True
    grouped_linear.tex = _TexProxy(tex, _Fused(te))
    logger.info(
        "GroupedLinear FP8 current-scaling quantize: fused across splits where the "
        "kernels cover the call (%s=1)",
        ENV,
    )
    return True
