# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""gfx950 benchmark for fused DFlash2 KV materialization versus ATOM/AIter ops.

Usage, on gfx950::

    python tools/dflash2/dflash2_kv_write.py --warmup 50 --iterations 200
    python tools/dflash2/dflash2_kv_write.py --list   # the cells, without timing

It prints one JSON line per cell. The checked-in result is
`dflash2_kv_write_gfx950.md` with its raw `dflash2_kv_write_gfx950.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import product
from types import SimpleNamespace

REFERENCE_PRIMITIVES = (
    "atom.model_ops.layernorm.rmsnorm2d_fwd_",
    "aiter.rope_cached_positions_2c_fwd_impl",
    "aiter.rope_cached_positions_fwd_impl",
    "aiter.reshape_and_cache_flash",
)


@dataclass(frozen=True)
class Case:
    layout: str
    dtype: str
    dim: int
    rows: int
    layers: int
    mode: str


@dataclass
class BuiltCase:
    fused: Callable[[], None]
    reference: Callable[[], None]
    validate: Callable[[], None]


def cases():
    for dtype, rows, layers, mode in product(
        ("bf16", "fp8"), (8, 300), (1, 5), ("eager", "graph")
    ):
        for dim in (64, 128):
            yield Case("mha", dtype, dim, rows, layers, mode)
        yield Case("mla", dtype, 512 + 64, rows, layers, mode)


def _timer(fn, mode, warmup, iterations):
    import torch

    if mode == "graph":
        graph = torch.cuda.CUDAGraph()
        fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            fn()
        fn = graph.replay
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    begin.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000.0 / iterations


def _reference_ops():
    import aiter

    from atom.model_ops.layernorm import rmsnorm2d_fwd_

    return SimpleNamespace(
        rmsnorm=rmsnorm2d_fwd_,
        rope_2c=aiter.rope_cached_positions_2c_fwd_impl,
        rope_1c=aiter.rope_cached_positions_fwd_impl,
        reshape_and_cache=aiter.reshape_and_cache_flash,
    )


def _mha_rope(ops, values, cos, sin, positions):
    """NEOX RoPE for two KV heads through AIter's explicit-output 2c API."""
    import torch

    rows, heads, dim = values.shape
    if heads != 2:
        raise ValueError(f"MHA benchmark expects two KV heads, got {heads}")
    input_x = values[:, 0].contiguous().view(1, rows, 1, dim)
    input_y = values[:, 1].contiguous().view(1, rows, 1, dim)
    output_x, output_y = (
        input_x.new_empty(input_x.shape),
        input_y.new_empty(input_y.shape),
    )
    ops.rope_2c(
        output_x,
        output_y,
        input_x,
        input_y,
        cos,
        sin,
        positions,
        0,
        reuse_freqs_front_part=True,
        nope_first=False,
    )
    return torch.cat((output_x, output_y), dim=2).view_as(values)


def _mla_rope(ops, values, cos, sin, positions):
    """Interleaved RoPE for MLA's one PE head with an explicit output."""
    rows, heads, dim = values.shape
    input_ = values.contiguous().view(1, rows, heads, dim)
    output = input_.new_empty(input_.shape)
    ops.rope_1c(
        output,
        input_,
        cos,
        sin,
        positions,
        1,
        reuse_freqs_front_part=True,
        nope_first=False,
    )
    return output.view_as(values)


def _assert_cache_close(actual, expected, dtype_name):
    """Abort before timing when the reusable path disagrees with the fusion.

    BF16 allows the same tolerance as the kernel correctness test (occasional
    fp32 rsqrt/FMA rounding). FP8 permits one coarse E4M3 quantization step.
    """
    import torch

    rtol, atol = (1.6e-2, 1.6e-2) if dtype_name == "bf16" else (0.13, 0.25)
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=rtol, atol=atol, equal_nan=True
    )


def _measure(built, mode, warmup, iterations, *, timer=None):
    timer = _timer if timer is None else timer
    built.validate()
    return (
        timer(built.fused, mode, warmup, iterations),
        timer(built.reference, mode, warmup, iterations),
    )


def run(case, warmup, iterations):
    import torch
    from aiter import dtypes

    from atom.model_ops.dflash2_kv_write import (
        dflash2_mla_rows,
        dflash2_norm_rope_cache,
    )

    if not torch.cuda.is_available():
        raise SystemExit("ROCm GPU required")
    props = torch.cuda.get_device_properties(0)
    if "gfx950" not in getattr(props, "gcnArchName", ""):
        raise SystemExit(
            f"gfx950 required, got {getattr(props, 'gcnArchName', props.name)}"
        )

    torch.manual_seed(case.rows * 100 + case.layers)
    cache_dtype = torch.bfloat16 if case.dtype == "bf16" else dtypes.fp8
    page, blocks, max_pos = 16, (case.rows + 15) // 16 + 1, 4096
    positions = torch.arange(case.rows, device="cuda", dtype=torch.int64)
    slots = torch.arange(case.rows, device="cuda", dtype=torch.int64)
    scale = torch.ones(1, device="cuda")
    ops = _reference_ops()

    if case.layout == "mha":
        d, nkv = case.dim, 2
        source = torch.randn(
            case.rows, case.layers, 2, nkv * d, device="cuda", dtype=torch.bfloat16
        )
        weights = torch.randn(case.layers, d, device="cuda", dtype=torch.bfloat16)
        inv = 1 / (5e6 ** (torch.arange(0, d, 2, device="cuda").float() / d))
        freq = torch.arange(max_pos, device="cuda")[:, None] * inv
        cos, sin = freq.cos().to(torch.bfloat16), freq.sin().to(torch.bfloat16)
        fused_pool = torch.zeros(
            case.layers, 2, blocks, page, nkv, d, device="cuda", dtype=cache_dtype
        )
        reference_pool = torch.zeros_like(fused_pool)
        cos_4d, sin_4d = cos[:, None, None, :], sin[:, None, None, :]

        def fused():
            dflash2_norm_rope_cache(
                None,
                source[:, 0, 0],
                source[:, 0, 1],
                source.stride(1),
                case.layers,
                positions,
                slots,
                None,
                weights[0],
                weights.stride(0),
                1e-6,
                cos,
                sin,
                fused_pool[0, 0],
                fused_pool[0, 1],
                fused_pool.stride(0),
                scale,
                scale,
            )

        def reference():
            for layer in range(case.layers):
                k = ops.rmsnorm(
                    source[:, layer, 0].view(case.rows, nkv, d),
                    weights[layer],
                    1e-6,
                    d,
                )
                k = _mha_rope(
                    ops,
                    k,
                    cos_4d,
                    sin_4d,
                    positions.view(1, case.rows),
                )
                v = source[:, layer, 1].view(case.rows, nkv, d)
                if cache_dtype.itemsize == 1:
                    maximum = torch.finfo(cache_dtype).max
                    k, v = k.clamp(-maximum, maximum), v.clamp(-maximum, maximum)
                ops.reshape_and_cache(
                    k,
                    v,
                    reference_pool[layer, 0],
                    reference_pool[layer, 1],
                    slots,
                    "fp8" if cache_dtype.itemsize == 1 else "auto",
                    scale,
                    scale,
                )

    else:
        lora, pe = 512, 64
        source = torch.randn(
            case.rows, case.layers, lora + pe, device="cuda", dtype=torch.bfloat16
        )
        weights = torch.randn(case.layers, lora, device="cuda", dtype=torch.bfloat16)
        inv = 1 / (5e4 ** (torch.arange(0, pe, 2, device="cuda").float() / pe))
        freq = torch.arange(max_pos, device="cuda")[:, None] * inv
        cos, sin = freq.cos(), freq.sin()
        fused_pool = torch.zeros(
            case.layers, 2, blocks, page, 1, lora + pe, device="cuda", dtype=cache_dtype
        )
        reference_pool = torch.zeros_like(fused_pool)
        cos_4d, sin_4d = cos[:, None, None, :], sin[:, None, None, :]

        def fused():
            dflash2_mla_rows(
                None,
                None,
                source[:, 0],
                source.stride(1),
                case.layers,
                positions,
                slots,
                weights[0],
                weights.stride(0),
                1e-6,
                cos,
                sin,
                fused_pool[0, 0],
                fused_pool[0, 1],
                fused_pool.stride(0),
                scale,
                scale,
            )

        def reference():
            for layer in range(case.layers):
                row = source[:, layer]
                latent = ops.rmsnorm(row[:, :lora], weights[layer], 1e-6, lora)
                rope = _mla_rope(
                    ops,
                    row[:, None, lora:],
                    cos_4d,
                    sin_4d,
                    positions.view(1, case.rows),
                )
                kv = torch.cat((latent[:, None], rope), -1)
                if cache_dtype.itemsize == 1:
                    maximum = torch.finfo(cache_dtype).max
                    kv = kv.clamp(-maximum, maximum)
                ops.reshape_and_cache(
                    kv,
                    kv,
                    reference_pool[layer, 0],
                    reference_pool[layer, 1],
                    slots,
                    "fp8" if cache_dtype.itemsize == 1 else "auto",
                    scale,
                    scale,
                )

    def validate():
        fused_pool.zero_()
        reference_pool.zero_()
        fused()
        reference()
        torch.cuda.synchronize()
        _assert_cache_close(fused_pool[:, 0], reference_pool[:, 0], case.dtype)
        _assert_cache_close(fused_pool[:, 1], reference_pool[:, 1], case.dtype)
        if case.layout == "mha" and not torch.equal(
            fused_pool[:, 1].view(torch.uint8),
            reference_pool[:, 1].view(torch.uint8),
        ):
            raise AssertionError("MHA value-cache bytes differ from reusable path")

    built = BuiltCase(fused=fused, reference=reference, validate=validate)
    fused_us, reference_us = _measure(built, case.mode, warmup, iterations)
    return {**asdict(case), "fused_us": fused_us, "reference_us": reference_us}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    for case in cases():
        print(
            json.dumps(
                asdict(case) if args.list else run(case, args.warmup, args.iterations)
            )
        )


if __name__ == "__main__":
    main()
