# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark's FlyDSL kernels build for gfx950 without a GPU launch.

The compile-only suite owns the aiter / triton / FlyDSL stack and sees no
device; each test builds a served kernel through the module's own builder and
compiles it with ``flyc.compile(..., compile_only=True)``.  The boundary
kernels (plain and E4M3-encode variants), the packed prologue-store, the L3
pack/unpack kernels, the merged router kernel and the FP32 strided MoE-prep
variants all take their real launch arguments here, so an argument type,
annotation or build constant that regresses fails at compile time.
"""

import pytest

# Boundary variants built by the model's forward and the encode window.
BOUNDARY_VARIANTS = [
    pytest.param(
        {
            "encode": False,
            "pre_w": False,
            "norm2": True,
            "aux": False,
            "aux_f32": False,
            "threads": 512,
        },
        id="boundary-512",
    ),
    pytest.param(
        {
            "encode": False,
            "pre_w": True,
            "norm2": True,
            "aux": False,
            "aux_f32": False,
            "threads": 1024,
        },
        id="boundary-pre_w-1024",
    ),
    pytest.param(
        {
            "encode": False,
            "pre_w": False,
            "norm2": True,
            "aux": True,
            "aux_f32": False,
            "threads": 512,
        },
        id="boundary-aux_bf16-512",
    ),
    pytest.param(
        {
            "encode": False,
            "pre_w": True,
            "norm2": True,
            "aux": True,
            "aux_f32": True,
            "threads": 512,
        },
        id="boundary-aux_f32-512",
    ),
    pytest.param(
        {
            "encode": True,
            "pre_w": False,
            "norm2": True,
            "aux": False,
            "aux_f32": False,
            "threads": 512,
        },
        id="encode-512",
    ),
    pytest.param(
        {
            "encode": True,
            "pre_w": True,
            "norm2": True,
            "aux": True,
            "aux_f32": False,
            "threads": 512,
        },
        id="encode-pre_w-aux_bf16-512",
    ),
    pytest.param(
        {
            "encode": True,
            "pre_w": False,
            "norm2": True,
            "aux": True,
            "aux_f32": True,
            "threads": 1024,
        },
        id="encode-aux_f32-1024",
    ),
]


@pytest.fixture(autouse=True)
def _gfx950_compile_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    monkeypatch.setenv("CU_NUM", "256")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))


@pytest.fixture(scope="module")
def fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    return flyc, fx


def _compile(flyc, launch, args):
    compiled = flyc.compile(launch, *args, compile_only=True)
    assert compiled is not None
    assert compiled.binaries()
    return compiled


def _boundary_args(fx, rows=64):
    # x, s, wpre, alpha, beta, w2, sout, out2, aux, codes, scales; rows; eps1/2
    return [0] * 11 + [rows, 1e-5, 0.0, fx.Stream(None)]


def _store_args(fx, rope=True):
    pos_row_bytes = 8 if rope else 0
    cos_total = 64 if rope else 0
    return [
        0,  # qkv_addr
        0,  # pos_addr
        0,
        0,
        0,
        0,
        0,
        0,  # cos_addr, sin_addr, slots, q8, k_cache, v_cache
        1,  # rows
        5120,  # qkv_row_bytes
        5120,  # qkv_total
        8,
        8,  # slots_row_bytes, slots_total
        pos_row_bytes,
        pos_row_bytes,  # pos_row_bytes, pos_total
        cos_total,
        cos_total,  # cos_total, sin_total
        2048,  # q8_total
        16384,  # cache_k0 (Int64)
        4096,  # cache_k1
        16384,  # cache_v0 (Int64)
        4096,  # cache_v1
        1e-6,  # eps
        0.18,  # qscale
        fx.Stream(None),
    ]


@pytest.mark.parametrize("variant", BOUNDARY_VARIANTS)
def test_k1_boundary_flydsl_variant_compiles(fly, variant):
    flyc, fx = fly
    from atom.models.muse_spark import k1_flydsl

    launch = k1_flydsl.build_boundary(
        8192,
        variant["pre_w"],
        variant["norm2"],
        variant["aux"],
        variant["aux_f32"],
        variant["threads"],
        encode=variant["encode"],
    )
    _compile(flyc, launch, _boundary_args(fx))


@pytest.mark.parametrize("rope", [True, False], ids=["rope", "no_rope"])
def test_k1_store_build_store_compiles(fly, rope):
    flyc, fx = fly
    from atom.models.muse_spark import k1_store

    launch = k1_store.build_store(rope)
    _compile(flyc, launch, _store_args(fx, rope))


@pytest.mark.parametrize("pack", [True, False], ids=["pack", "unpack"])
def test_l3_experts_pack_kernel_compiles(fly, pack):
    flyc, fx = fly
    from atom.models.muse_spark import l3_experts

    launch = l3_experts._build_pack_kernel(pack)
    args = [0] * 5 + [16, fx.Stream(None)]
    _compile(flyc, launch, args)


@pytest.mark.parametrize(
    "ks,wpb,merged",
    [(8, 4, False), (8, 1, False), (1, 4, True)],
    ids=["split-k8-w4", "split-k8-w1", "merged-w4"],
)
def test_g1_route_module_compiles(fly, ks, wpb, merged):
    flyc, fx = fly
    from atom.models.muse_spark import g1_route_kernel

    launch = g1_route_kernel.build_g1_route_module(ks, wpb, merged)
    args = [0, 0, 0, 0, 16, fx.Stream(None)]
    _compile(flyc, launch, args)


@pytest.mark.parametrize(
    "max_rows,bm,rows",
    [(256, 64, 129), (512, 64, 257)],
    ids=["rows-129-to-256", "rows-257-to-512"],
)
def test_moe_prep_fp32_strided_variant_compiles(fly, max_rows, bm, rows):
    flyc, fx = fly
    from atom.models.muse_spark import moe_prep

    launch = moe_prep.build_prep(4096, max_rows, bm, 0, 1, True)
    # h, w, ids, a1q, a1s, sid, sw, seid, nv, y; rows; lo; eps; p, bias, rw
    args = [0] * 10 + [rows, 0, 1e-6] + [0, 0, 0] + [fx.Stream(None)]
    _compile(flyc, launch, args)
