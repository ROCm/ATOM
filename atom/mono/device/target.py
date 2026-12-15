# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The instruction set of the target a kernel is traced for. A primitive with
more than one implementation (``ops.permlane_swap``, ``ops.mfma_bf16`` /
``ops.mfma_f16``, ``ops.mma_bf16`` / ``ops.mma_f16``, ``ops.lds_dma``,
``ops.ordered_barrier``,
``pointers.waitcnt_vm``, ``halves.udot2``) picks its own by it while it traces: a
gfx950 build traces the instructions it always has, a build for a target
without them (gfx942) that target's forms of the same result. Its wave
(`wave_size`) is every cross-lane primitive's default wave.

A kernel whose LDS is sized by the target (a fewer-copies histogram where
the CU holds less) reads the budget here, `cta_lds_bytes`.

``arch`` is FlyDSL's compile target: ``FLYDSL_GPU_ARCH`` where set, else the
GPU's.
"""

from flydsl.runtime.device import get_rocm_arch

#: A compute unit's LDS bytes, by target: a CTA's LDS budget
#: (`cta_lds_bytes`). How many CTAs a CU holds is HIP's answer on the device
#: (`runtime.code_objects.compiled_ctas_per_cu`), not derived from it.
LDS_PER_CU = {
    "gfx942": 64 * 1024,
    "gfx950": 160 * 1024,
    "gfx1201": 64 * 1024,
    "gfx1250": 320 * 1024,
}
#: The targets every primitive here has an implementation for: the 64-lane
#: CDNA waves with MFMA that the mono kernels' lane layouts are written for.
WAVE64_ARCHS = ("gfx942", "gfx950")
#: The targets with each cross-row lane swap, by its offset:
#: v_permlane16_swap (16) and v_permlane32_swap (32).
PERMLANE_SWAP_ARCHS = {
    16: frozenset({"gfx950", "gfx1250"}),
    32: frozenset({"gfx950"}),
}
#: The targets with v_mfma_f32_16x16x32_bf16.
MFMA_16X16X32_BF16_ARCHS = frozenset({"gfx950"})
#: The targets with v_mfma_f32_16x16x32_f16.
MFMA_16X16X32_F16_ARCHS = frozenset({"gfx950"})
#: The wave32 targets with v_wmma_f32_16x16x32_bf16 (the rest of gfx12 has
#: the 16x16x16 one alone).
WMMA_16X16X32_BF16_ARCHS = frozenset({"gfx1250"})
#: The wave32 targets with v_wmma_f32_16x16x32_f16 (likewise).
WMMA_16X16X32_F16_ARCHS = frozenset({"gfx1250"})
#: The targets with v_dot2_u32_u16.
DOT2_U32_U16_ARCHS = frozenset({"gfx942", "gfx950"})
#: The targets whose waits count loads, stores and LDS apart
#: (``s_wait_loadcnt`` / ``s_wait_storecnt`` / ``s_wait_dscnt``) and whose
#: barrier is a signal and a wait: gfx12.
SPLIT_COUNTER_ARCHS = frozenset({"gfx1201", "gfx1250"})
#: The VGPRs a lane can hold, by target (CDNA's arch and acc together).
VGPRS_PER_LANE = {"gfx942": 512, "gfx950": 512, "gfx1201": 256, "gfx1250": 1024}
#: The bytes a lane one LDS DMA (``buffer_load_* ... lds``) moves, by target.
LDS_DMA_BYTES = {
    "gfx942": (1, 2, 4),
    "gfx950": (1, 2, 4, 12, 16),
}


def arch() -> str:
    """The gfx target being compiled for."""
    return get_rocm_arch()


def wave_size() -> int:
    """The target's wave: 64 lanes on gfx9 (CDNA), 32 on gfx10 and up
    (RDNA, gfx1250)."""
    return 64 if arch().startswith("gfx9") else 32


def has_permlane_swap(off: int) -> bool:
    """Whether the target has the lane swap of offset ``off`` (16 or 32)."""
    return arch() in PERMLANE_SWAP_ARCHS[off]


def has_mfma_16x16x32_bf16() -> bool:
    return arch() in MFMA_16X16X32_BF16_ARCHS


def has_mfma_16x16x32_f16() -> bool:
    return arch() in MFMA_16X16X32_F16_ARCHS


def has_wmma_16x16x32_bf16() -> bool:
    return arch() in WMMA_16X16X32_BF16_ARCHS


def has_wmma_16x16x32_f16() -> bool:
    return arch() in WMMA_16X16X32_F16_ARCHS


def vgprs_per_lane() -> int:
    return VGPRS_PER_LANE[arch()]


def has_dot2_u32_u16() -> bool:
    return arch() in DOT2_U32_U16_ARCHS


def has_split_counters() -> bool:
    """Whether the target's waits and barrier are gfx12's
    (`SPLIT_COUNTER_ARCHS`)."""
    return arch() in SPLIT_COUNTER_ARCHS


def has_lds_dma(size: int) -> bool:
    """Whether the target has an LDS DMA of ``size`` bytes a lane."""
    return size in LDS_DMA_BYTES.get(arch(), ())


def cta_lds_bytes() -> int:
    """The LDS one CTA can hold on the target: its CU's whole."""
    return LDS_PER_CU[arch()]
