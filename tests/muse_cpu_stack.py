# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Muse gfx950 FP8 attention modules, imported on a host without the GPU stack,
and independent references for what their kernels compute."""

import importlib
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from aiter_stub import atom_under_stubs

MODULES = (
    "muse_fixed_fp8",
    "muse_gluon",
    "muse_triton",
    "muse_balanced_attn",
    "muse_qkvg",
    "muse_k1_store",
    "muse_attn_reduce_tune",
    "muse_attn_split_tune",
)

_MODULE_STEMS = {
    "muse_fixed_fp8": "fixed_fp8",
    "muse_gluon": "gluon",
    "muse_triton": "triton",
    "muse_balanced_attn": "balanced_attn",
    "muse_qkvg": "qkvg",
    "muse_k1_store": "k1_store",
    "muse_attn_reduce_tune": "attn_reduce_tune",
    "muse_attn_split_tune": "attn_split_tune",
}


@contextmanager
def muse_stack():
    """``{name: module}`` of the eight modules against the AITER / Triton stand-ins.

    Always the stand-ins, whatever the host has: a kernel under the stand-in
    ``triton.jit`` stays a plain Python function, which `triton_cpu_emulator`
    can run.  (The stand-in serves ``e4m3_dtype`` as a mock; the kernels size
    ``torch.finfo`` from it at import time.)"""
    with atom_under_stubs() as load:
        types = importlib.import_module("aiter.ops.triton.utils.types")
        types.e4m3_dtype = torch.float8_e4m3fn
        yield {
            name: load(f"atom.models.muse_spark.{_MODULE_STEMS[name]}")
            for name in MODULES
        }


class Layout:
    """A ``gl.*Layout`` that remembers its constructor arguments (the real ones are
    built by the Gluon compiler, which this host does not have)."""

    def __init__(self, **fields):
        self.fields = fields

    def __eq__(self, other):
        return type(self) is type(other) and self.fields == other.fields

    __hash__ = None

    def __repr__(self):
        return f"{type(self).__name__}({self.fields})"


@contextmanager
def gluon_layout_helpers():
    """`atom.models.muse_spark.gluon` with its Python-side configuration code callable:
    ``constexpr_function``, ``aggregate`` and ``gl.constexpr`` return what they are
    given and the layouts are `Layout`s.  Its kernels stay stand-ins -- no Gluon
    here."""
    with atom_under_stubs() as load:
        types = importlib.import_module("aiter.ops.triton.utils.types")
        types.e4m3_dtype = torch.float8_e4m3fn
        importlib.import_module(
            "aiter.ops.triton.utils.common_utils"
        ).strip_annotate = lambda cls: cls
        importlib.import_module("triton.language.core")._aggregate = lambda cls: cls
        gluon = importlib.import_module("triton.experimental.gluon")
        gl = importlib.import_module("triton.experimental.gluon.language")
        gluon.constexpr_function = lambda function: function
        gl.constexpr = lambda value: value
        for name in (
            "BlockedLayout",
            "DistributedLinearLayout",
            "PaddedSharedLayout",
            "SwizzledSharedLayout",
        ):
            setattr(gl, name, type(name, (Layout,), {}))
        gl.DotOperandLayout = lambda *args: ("DotOperandLayout", *args)
        module = load("atom.models.muse_spark.gluon")
        # after the import: the module's own import of ``gl.amd.cdna4`` rebinds ``gl.amd``
        gl.amd = SimpleNamespace(AMDMFMALayout=type("AMDMFMALayout", (Layout,), {}))
        yield module


@contextmanager
def triton_config_helpers():
    """`atom.models.muse_spark.triton` with its Python-side configuration classes callable
    (``aggregate`` and ``constexpr_function`` return what they are given)."""
    with atom_under_stubs() as load:
        types = importlib.import_module("aiter.ops.triton.utils.types")
        types.e4m3_dtype = torch.float8_e4m3fn
        importlib.import_module(
            "aiter.ops.triton.utils.common_utils"
        ).strip_annotate = lambda cls: cls
        importlib.import_module("triton.language.core")._aggregate = lambda cls: cls
        importlib.import_module("triton").constexpr_function = lambda function: function
        yield load("atom.models.muse_spark.triton")


# ---- E4M3FN (finite-only, bias 7) reference -------------------------------------

E4M3_NAN = 0x7F
E4M3_MAX = 448.0


def e4m3_magnitudes() -> torch.Tensor:
    """The 127 non-negative finite E4M3FN values by code 0x00..0x7E, float64.

    code = exponent (4 bits) | mantissa (3 bits); exponent 0 is subnormal
    (mantissa / 8 * 2^-6), else (1 + mantissa / 8) * 2^(exponent - 7); code 0x7F
    is NaN."""
    values = []
    for code in range(0x7F):
        exponent, mantissa = code >> 3, code & 7
        if exponent == 0:
            values.append(mantissa / 8 * 2.0**-6)
        else:
            values.append((1 + mantissa / 8) * 2.0 ** (exponent - 7))
    return torch.tensor(values, dtype=torch.float64)


def e4m3_decode(codes: torch.Tensor) -> torch.Tensor:
    """float64 value of E4M3FN byte codes (NaN for 0x7F / 0xFF)."""
    codes = codes.to(torch.int64)
    table = torch.cat([e4m3_magnitudes(), torch.tensor([float("nan")])])
    out = table[codes & 0x7F]
    return torch.where(codes & 0x80 != 0, -out, out)


def e4m3_round(values: torch.Tensor) -> torch.Tensor:
    """E4M3FN byte codes of float values: nearest finite code, ties to the even code,
    |x| above the 464 midpoint (the rounding limit of 448) and NaN to the NaN code,
    the sign of zero kept.  Found by searching the table of values, not by bit tricks.
    """
    x = values.to(torch.float64)
    magnitudes = e4m3_magnitudes()
    codes = torch.arange(magnitudes.numel())
    never = 10**6
    out = torch.empty(x.numel(), dtype=torch.int64)
    flat = x.reshape(-1)
    for start in range(0, flat.numel(), 4096):
        chunk = flat[start : start + 4096]
        distance = (chunk.abs().reshape(-1, 1) - magnitudes.reshape(1, -1)).abs()
        at_min = distance == distance.min(dim=1, keepdim=True).values
        # among the codes at the minimum distance (a tie has two) take the even one
        even = torch.where(at_min & (codes % 2 == 0), codes, never).min(dim=1).values
        first = torch.where(at_min, codes, never).min(dim=1).values
        code = torch.where(even < never, even, first)
        code = torch.where(chunk.abs() > 464.0, E4M3_NAN, code)
        code = torch.where(torch.isnan(chunk), E4M3_NAN, code)
        out[start : start + chunk.numel()] = code | (torch.signbit(chunk).long() << 7)
    return out.to(torch.uint8).reshape(x.shape)


# ---- the paged FP8 cache layout --------------------------------------------------


KV_LANES = 16  # E4M3 bytes per 128-bit lane group of the shuffled cache


def empty_kv_caches(blocks, kv_heads, dim, page, fill=0x55):
    """Sentinel-filled shuffled FP8 K / V caches and their shapes."""
    k_shape = (blocks, kv_heads, dim // KV_LANES, page, KV_LANES)
    v_shape = (blocks, kv_heads, page // KV_LANES, dim, KV_LANES)
    k_cache = torch.full(k_shape, fill, dtype=torch.uint8).view(torch.float8_e4m3fn)
    v_cache = torch.full(v_shape, fill, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return k_cache, v_cache, k_shape, v_shape


def expected_kv_cache(k, v, slots, k_cache_shape, v_cache_shape, fill=0x55):
    """Where a token's K / V bytes land in the shuffled cache, written out element by
    element.  ``k`` / ``v`` are uint8 byte codes ``[tokens, heads, dim]``.

    K cache ``[blocks, heads, dim // lanes, page, lanes]``: byte ``d`` of a head's key
    for the token at ``slot = block * page + row`` sits at
    ``[block, head, d // lanes, row, d % lanes]``.  V cache
    ``[blocks, heads, page // lanes, dim, lanes]``: at ``[block, head, row // lanes, d,
    row % lanes]``.  A negative slot writes nothing."""
    expected_k = torch.full(k_cache_shape, fill, dtype=torch.uint8)
    expected_v = torch.full(v_cache_shape, fill, dtype=torch.uint8)
    page, lanes = k_cache_shape[-2:]
    tokens, heads, dim = k.shape
    for token in range(tokens):
        slot = int(slots[token])
        if slot < 0:
            continue
        block, row = divmod(slot, page)
        for head in range(heads):
            for d in range(dim):
                expected_k[block, head, d // lanes, row, d % lanes] = k[token, head, d]
                expected_v[block, head, row // lanes, d, row % lanes] = v[
                    token, head, d
                ]
    return expected_k, expected_v
