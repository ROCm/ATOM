# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The instruction set of the target a kernel is traced for. A primitive with
more than one implementation picks its own by it while it traces: a gfx950
build traces the instructions it always has, a build for a target without
them (gfx942) that target's forms of the same result. Its wave
(`wave_size`) is every cross-lane primitive's default wave.

A kernel whose LDS is sized by the target (a fewer-copies histogram where
the CU holds less) reads the budget here, `cta_lds_bytes`; a buffer access
its cache-policy word, `cache_policy` (the gfx940 family and gfx12 encode
one scope in different bits; a target of neither is refused).

``arch`` is FlyDSL's compile target: ``FLYDSL_GPU_ARCH`` where set, else the
GPU's.
"""

import enum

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
#: Last-level cache capacity available to a reused weight shard.
MALL_BYTES = {"gfx950": 256 * 1024 * 1024}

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
#: The targets with v_dot2_u32_u16 and v_dot2_i32_i16 (LLVM's Dot2Insts).
DOT2_ARCHS = frozenset({"gfx942", "gfx950"})
#: The targets with v_bitop3_b32: any bitwise function of three words, one
#: instruction.
BITOP3_ARCHS = frozenset({"gfx950", "gfx1250"})
#: The gfx940 family: gfx9 targets whose cache policy is LLVM's
#: SC0 / NT / SC1 CPol (gfx90a and older have GLC / SLC instead).
GFX940_FAMILY_ARCHS = frozenset({"gfx940", "gfx941", "gfx942", "gfx950"})
#: The gfx12 targets.
GFX12_ARCHS = frozenset({"gfx1200", "gfx1201", "gfx1250"})
#: The targets whose waits count loads, stores, LDS and async LDS copies
#: apart (``s_wait_loadcnt`` / ``s_wait_storecnt`` / ``s_wait_dscnt`` /
#: ``s_wait_asynccnt``) and whose barrier is a signal and a wait: gfx12.
SPLIT_COUNTER_ARCHS = GFX12_ARCHS
#: The VGPRs a lane can hold, by target (CDNA's arch and acc together).
VGPRS_PER_LANE = {"gfx942": 512, "gfx950": 512, "gfx1201": 256, "gfx1250": 1024}
#: The bytes a lane one LDS DMA (``buffer_load_* ... lds``) moves, by target.
LDS_DMA_BYTES = {
    "gfx942": (1, 2, 4),
    "gfx950": (1, 2, 4, 12, 16),
}
#: The bytes a lane one global LDS DMA moves, by target: gfx9's
#: ``global_load_lds_*``, gfx1250's ``global_load_async_to_lds_b*``.
GLOBAL_LDS_DMA_BYTES = {
    "gfx942": (1, 2, 4),
    "gfx950": (1, 2, 4, 12, 16),
    "gfx1250": (1, 4, 8, 16),
}


class CachePolicy(enum.Enum):
    """What a buffer access asks of the caches (`cache_policy`)."""

    #: The target's default: no scope or hint.
    DEFAULT = enum.auto()
    #: Device scope: past the per-XCD caches, seen by every CTA of the GPU.
    DEVICE = enum.auto()
    #: System scope: seen by the TP group's peers over XGMI.
    SYSTEM = enum.auto()
    #: Nontemporal: streamed past the caches it would only evict from.
    NONTEMPORAL = enum.auto()


#: LLVM's AMDGPU CPol bits of the gfx940 family: SC1 alone is device scope
#: (past the per-XCD caches), SC0 | SC1 system scope (peers over XGMI), NT
#: nontemporal. ``ops.CM_*`` are these words.
GFX940_SC0 = 1
GFX940_NT = 2
GFX940_SC1 = 16
#: gfx12's CPol fields: TH [2:0] (its nontemporal hint) and SCOPE [4:3].
GFX12_TH_NT = 1
GFX12_SCOPE_DEV = 16
GFX12_SCOPE_SYS = 24

#: A buffer access's cache-policy word (its ``aux`` / ``cache_modifier``), by
#: the family that encodes it.
CACHE_POLICY_FAMILIES = (
    (
        GFX940_FAMILY_ARCHS,
        {
            CachePolicy.DEFAULT: 0,
            CachePolicy.DEVICE: GFX940_SC1,
            CachePolicy.SYSTEM: GFX940_SC0 | GFX940_SC1,
            CachePolicy.NONTEMPORAL: GFX940_NT,
        },
    ),
    (
        GFX12_ARCHS,
        {
            CachePolicy.DEFAULT: 0,
            CachePolicy.DEVICE: GFX12_SCOPE_DEV,
            CachePolicy.SYSTEM: GFX12_SCOPE_SYS,
            CachePolicy.NONTEMPORAL: GFX12_TH_NT,
        },
    ),
)


def arch() -> str:
    """The gfx target being compiled for."""
    return get_rocm_arch()


def wave_size() -> int:
    """The target's wave: 64 lanes on gfx9 (CDNA), 32 on gfx10 and up
    (RDNA, gfx1250)."""
    return 64 if arch().startswith("gfx9") else 32


def has_vop3_literal() -> bool:
    """Whether the target's VOP3 encoding takes a 32-bit literal operand
    (gfx10 and up); gfx9's takes inline constants alone, any other constant
    a register."""
    return not arch().startswith("gfx9")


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


def has_dot2() -> bool:
    return arch() in DOT2_ARCHS


def has_bitop3() -> bool:
    return arch() in BITOP3_ARCHS


def has_split_counters() -> bool:
    """Whether the target's waits and barrier are gfx12's
    (`SPLIT_COUNTER_ARCHS`)."""
    return arch() in SPLIT_COUNTER_ARCHS


def has_lds_dma(size: int) -> bool:
    """Whether the target has an LDS DMA of ``size`` bytes a lane."""
    return size in LDS_DMA_BYTES.get(arch(), ())


def has_global_lds_dma(size: int) -> bool:
    """Whether the target has a global LDS DMA of ``size`` bytes a lane
    (`GLOBAL_LDS_DMA_BYTES`)."""
    return size in GLOBAL_LDS_DMA_BYTES.get(arch(), ())


def cta_lds_bytes() -> int:
    """The LDS one CTA can hold on the target: its CU's whole."""
    return LDS_PER_CU[arch()]


def cache_policy_words(gfx: str) -> dict[CachePolicy, int]:
    """Every policy's word on target ``gfx`` (`CACHE_POLICY_FAMILIES`); a
    target of no family is an error, never another family's bits."""
    for archs, words in CACHE_POLICY_FAMILIES:
        if gfx in archs:
            return words
    raise ValueError(f"no cache-policy encoding for {gfx}")


def cache_policy(policy: CachePolicy) -> int:
    """The target's cache-policy word of ``policy``: asked where an access is
    traced, never at import (the target is the compile's)."""
    return cache_policy_words(arch())[policy]
