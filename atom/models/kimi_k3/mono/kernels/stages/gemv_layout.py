# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Pure-Python contracts for Kimi mono's architecture-specific BF16 GEMV.

The device implementations are deliberately separate modules.  This file
describes their distributed fragments and K-chunk ownership without importing
FlyDSL, so every coordinate can be exhaustively checked on a CPU-only host.

The gfx1250 mapping is taken from AITER's device code, not inferred from vector
sizes:

* ``pa_decode/op_lds.py:Gfx1250Memory.operand`` loads both row-major operands
  from ``lane16 * stride + half * 16 + j * 32`` and
  ``pipeline.py`` passes those values as both ``a`` and ``b`` to
  ``Gfx1250Gemm.mma``.
* ``gemm_a16w16_kernel_gfx1250.py`` constructs row-major ``A_SIDE`` and
  ``B_SIDE`` through the same ``_lane_bases`` and ``_frag`` functions:
  ``lane16`` selects the row, ``lane_kgrp * 8`` selects the first K pack, and
  the two fragment halves are 16 K elements apart.
* ``fmha_fwd_prefill_a16w16_m32x8.py`` documents K-as-A and Q-as-B as matching
  v16 fragments and the v8 result mapping used below.  Its V-as-A fragment is
  transpose-loaded and intentionally outside this row-major GEMV contract.
"""

from __future__ import annotations

from dataclasses import dataclass

from atom.models.kimi_k3.mono.kernels.token_tiling import (
    Gfx1250TokenTiling,
)
from atom.mono.plan.architecture import GFX950, GFX1250, Architecture

ROWS = 16
K_PER_MMA = 32
K_PER_CHUNK = 128
PACK_ELEMENTS = 8
LDS_PAD = 8
# ``gemv_tdm_gfx1250``: 512-column K slabs whose LDS rows are padded once, two
# token slabs and TDM_DEPTH + 1 slabs of every weight task resident.
TDM_SLAB = 512
TDM_ROW_STRIDE = TDM_SLAB + LDS_PAD
TDM_DEPTH = 3
# An FP8 weight slab is half a BF16 one, so more of them fit in flight.
TDM_FP8_DEPTH = 5
# Paired slabs (``gemv_tdm.project(paired=True)``): two slabs a step, four
# ahead, so a weight wave still keeps three copies in flight and the weight
# stages stay TDM_FP8_DEPTH + 1.
TDM_FP8_PAIR_DEPTH = 4
# FP8's E8M0 scale words: one for each thread of the 256-thread CTA.
TDM_FP8_SCALE_WORDS = 256
# Every CTA of a TDM GEMV reads the same token slabs: launched in clusters of
# this many CTAs, their identical slab loads merge (multicast) in GL1.
TDM_CLUSTER = 4


def tdm_task_words(fp8: bool = False, slab: int = TDM_SLAB) -> int:
    """i32 LDS words of one weight task's ``slab``-column slab: padded BF16
    rows, or the FP8 preshuffled slab as one unpadded block."""

    return ROWS * slab // 4 if fp8 else ROWS * (slab + LDS_PAD) // 2


def tdm_lds_words(
    rows: int,
    tasks: int,
    fp8: bool = False,
    depth: int = TDM_DEPTH,
    group: int = 1,
    token_steps: int = 2,
    slab: int = TDM_SLAB,
) -> tuple[int, int]:
    """``(token, weight)`` i32 LDS words of the TDM GEMV for one CTA, walking
    K ``group`` slabs of ``slab`` columns a step, the tokens of
    ``token_steps`` steps resident."""

    return (
        token_steps * group * rows * (slab + LDS_PAD) // 2,
        (depth + group) * tasks * tdm_task_words(fp8, slab)
        + (TDM_FP8_SCALE_WORDS if fp8 else 0),
    )


def tdm_late_weight_ahead(depth: int, group: int) -> int:
    """``gemv_tdm_gfx1250.project(late)``: the copies of a weight wave (every
    other slab of a task, each issued past the barrier of the step ``depth``
    slabs before its own) still in flight when it waits for its slab of a
    step, but near the end of K, where fewer follow."""

    return (depth - 2) // 2 if group == 2 else (depth - 1) // 2


def tdm_late_token_ahead(token_steps: int) -> int:
    """Its token wave's later steps in flight when it waits for a step's
    tokens (``token_steps`` resident, each issued ``token_steps - 1`` steps
    ahead, past a barrier), but near the end of K."""

    return token_steps - 2


def tdm_lds_bytes(
    rows: int,
    tasks: int,
    fp8: bool = False,
    depth: int = TDM_DEPTH,
    group: int = 1,
    token_steps: int = 2,
) -> int:
    return 4 * sum(tdm_lds_words(rows, tasks, fp8, depth, group, token_steps))


# Cluster split-K (``gemv_tdm_gfx1250.project_split``): a TDM cluster owns one
# or two groups of four consecutive 16-row tasks and splits K, CTA r streaming
# a contiguous quarter of it in 256-column slabs, its tokens all resident. CTA
# r then sums one task a group over the cluster.
TDM_SPLIT_SLAB = 256
TDM_SPLIT_ROW_STRIDE = TDM_SPLIT_SLAB + LDS_PAD
TDM_SPLIT_GROUP = 4
TDM_SPLIT_MAX_TASKS = 2 * TDM_SPLIT_GROUP
# One task's tile of f32 sums: 32 lanes of v8 accumulators.
TDM_SPLIT_TILE_WORDS = 32 * 8
_SPLIT_STAGE_WORDS = 8 * TDM_SPLIT_TILE_WORDS
# Weight formats: BF16, ATOM's per_1x128 FP8 (AITER preshuffle, [rows / 128,
# k / 128] E8M0), and MXFP4 ([rows, k / 2] E2M1 pairs, [rows, k / 32] E8M0).
SPLIT_FORMATS = ("bf16", "fp8", "fp4")
# An FP4 row's 128-byte slab lands 33 dwords apart in LDS (a pad dword after
# every row), so a 16-row operand read spreads over distinct banks.
TDM_SPLIT_FP4_ROW_WORDS = TDM_SPLIT_SLAB // 8
TDM_SPLIT_FP4_PITCH = TDM_SPLIT_FP4_ROW_WORDS + 1


def tdm_split_slabs(k: int) -> int:
    """256-column slabs one CTA of a split-K cluster owns."""

    if k % (TDM_CLUSTER * TDM_SPLIT_SLAB):
        raise ValueError(
            f"split-K TDM GEMV needs K divisible by {TDM_CLUSTER * TDM_SPLIT_SLAB}"
        )
    return k // (TDM_CLUSTER * TDM_SPLIT_SLAB)


def tdm_split_task_words(fmt: str) -> int:
    """i32 LDS words of one task's 256-column weight slab."""

    return {
        "bf16": ROWS * TDM_SPLIT_ROW_STRIDE // 2,
        "fp8": ROWS * TDM_SPLIT_SLAB // 4,
        "fp4": ROWS * TDM_SPLIT_FP4_PITCH,
    }[fmt]


def tdm_split_scale_words(k: int, fmt: str, groups: int) -> int:
    """FP8: each group's scale row; FP4: every task row's E8M0 bytes of the
    CTA's K quarter."""

    if fmt == "fp8":
        return 64
    if fmt == "fp4":
        return groups * TDM_SPLIT_GROUP * ROWS * tdm_split_slabs(k) * 2
    return 0


def tdm_split_loop_words(
    rows: int, k: int, fmt: str, stages: int, groups: int = 2
) -> int:
    """i32 LDS words of the split-K slab loop: resident tokens, ``stages`` of
    every cluster task's weight slabs (``tdm_split_slabs``: all of them, the
    resident mode) and the scales."""

    return (
        tdm_split_slabs(k) * rows * TDM_SPLIT_ROW_STRIDE // 2
        + stages * groups * TDM_SPLIT_GROUP * tdm_split_task_words(fmt)
        + tdm_split_scale_words(k, fmt, groups)
    )


def tdm_split_post_words(rows: int, groups: int = 2) -> int:
    """i32 LDS words of the split-K reduction past the loop (over the loop's):
    every wave's accumulators, then the CTA's own partials and its sums."""

    tiles = (rows + ROWS - 1) // ROWS
    return tiles * (
        groups * TDM_SPLIT_GROUP * _SPLIT_STAGE_WORDS + 4 * TDM_SPLIT_TILE_WORDS
    )


def tdm_split_out_word(rows: int) -> int:
    """Where in the split-K LDS its sums may land (``project_split``'s
    ``out``): past every wave's accumulators and the CTA's own partials,
    inside ``tdm_split_post_words`` of two groups."""

    tiles = (rows + ROWS - 1) // ROWS
    return (
        tiles
        * (TDM_SPLIT_MAX_TASKS * _SPLIT_STAGE_WORDS // TDM_SPLIT_TILE_WORDS + 2)
        * (TDM_SPLIT_TILE_WORDS)
    )


def tdm_split_lds_words(
    rows: int, k: int, fmt: str, stages: int, groups: int = 2
) -> int:
    return max(
        tdm_split_loop_words(rows, k, fmt, stages, groups),
        tdm_split_post_words(rows, groups),
    )


def tdm_split_stages(
    rows: int, k: int, fmt: str, budget_words: int, groups: int = 2
) -> int:
    """The most weight stages (at most 3: a wave's tensor copies in flight)
    whose loop fits ``budget_words``; 0 if not even two do."""

    for stages in (3, 2):
        if tdm_split_lds_words(rows, k, fmt, stages, groups) <= budget_words:
            return stages
    return 0


def tdm_split_resident_fits(
    rows: int, k: int, fmt: str, budget_words: int, groups: int = 2
) -> bool:
    """Whether the CTA's whole weight share fits LDS with its tokens."""

    return tdm_split_lds_words(rows, k, fmt, tdm_split_slabs(k), groups) <= budget_words


def tdm_split_scratch_bytes(ctas: int, rows: int) -> int:
    """Global f32 partials of a split-K launch of ``ctas`` CTAs."""

    tiles = (rows + ROWS - 1) // ROWS
    return ctas * TDM_SPLIT_MAX_TASKS * tiles * TDM_SPLIT_TILE_WORDS * 4


@dataclass(frozen=True)
class GemvLayout:
    """One architecture's wave-distributed 16-row GEMV fragments."""

    architecture: Architecture
    operand_packs_per_lane: int
    operand_pack_stride: int

    def __post_init__(self) -> None:
        wave = self.architecture.wave_size
        operand_elements = self.operand_elements_per_lane
        if wave * operand_elements != ROWS * K_PER_MMA:
            raise ValueError(
                f"{self.architecture.gfx}: {wave} lanes x {operand_elements} "
                f"operand elements != {ROWS}x{K_PER_MMA}"
            )
        accumulator_elements = (
            wave * self.architecture.bf16_mma.accumulator_elements_per_lane
        )
        if accumulator_elements != ROWS * ROWS:
            raise ValueError(
                f"{self.architecture.gfx}: distributed accumulator does not "
                f"cover {ROWS}x{ROWS}"
            )
        if K_PER_CHUNK % K_PER_MMA:
            raise ValueError("K chunk must contain whole matrix operations")

    @property
    def operand_elements_per_lane(self) -> int:
        return self.operand_packs_per_lane * PACK_ELEMENTS

    @property
    def accumulator_elements_per_lane(self) -> int:
        return self.architecture.bf16_mma.accumulator_elements_per_lane

    @property
    def mma_steps_per_chunk(self) -> int:
        return K_PER_CHUNK // K_PER_MMA

    def _lane(self, lane: int) -> tuple[int, int]:
        if not 0 <= lane < self.architecture.wave_size:
            raise ValueError(
                f"{self.architecture.gfx}: lane {lane} outside "
                f"[0, {self.architecture.wave_size})"
            )
        return lane % ROWS, lane // ROWS

    def _row_major_operand_coordinates(
        self, lane: int, mma_step: int
    ) -> tuple[tuple[int, int], ...]:
        if not 0 <= mma_step < self.mma_steps_per_chunk:
            raise ValueError(f"matrix step {mma_step} outside one K128 chunk")
        row, lane_group = self._lane(lane)
        base = mma_step * K_PER_MMA + lane_group * PACK_ELEMENTS
        return tuple(
            (row, base + pack * self.operand_pack_stride + element)
            for pack in range(self.operand_packs_per_lane)
            for element in range(PACK_ELEMENTS)
        )

    def a_operand_coordinates(
        self, lane: int, mma_step: int
    ) -> tuple[tuple[int, int], ...]:
        """Row-major WMMA A ``(row, k)`` elements held by ``lane``."""

        return self._row_major_operand_coordinates(lane, mma_step)

    def b_operand_coordinates(
        self, lane: int, mma_step: int
    ) -> tuple[tuple[int, int], ...]:
        """Row-major WMMA B ``(row, k)`` elements held by ``lane``."""

        return self._row_major_operand_coordinates(lane, mma_step)

    def accumulator_coordinates(self, lane: int) -> tuple[tuple[int, int], ...]:
        """``(output row, token column)`` held by one accumulator lane."""

        token, lane_group = self._lane(lane)
        row0 = lane_group * self.accumulator_elements_per_lane
        return tuple(
            (row0 + element, token)
            for element in range(self.accumulator_elements_per_lane)
        )

    def accumulator_offset(self, wave: int, lane: int) -> int:
        """First f32 of a lane's accumulator in wave-major scratch."""

        self._lane(lane)
        if wave < 0:
            raise ValueError(f"wave must be nonnegative, got {wave}")
        return (
            wave * self.architecture.wave_size + lane
        ) * self.accumulator_elements_per_lane

    def accumulator_location(self, row: int, token: int) -> tuple[int, int]:
        """``(lane, element)`` that owns output ``[row, token]``."""

        if not 0 <= row < ROWS or not 0 <= token < ROWS:
            raise ValueError(f"output coordinate {(row, token)} outside {ROWS}x{ROWS}")
        lane_group, element = divmod(row, self.accumulator_elements_per_lane)
        return token + ROWS * lane_group, element

    def token_tiling(self, rows: int) -> Gfx1250TokenTiling:
        """Return the reusable M16 row schedule for gfx1250 GEMVs."""

        if self.architecture is not GFX1250:
            raise ValueError("token tiling is a gfx1250 WMMA contract")
        return Gfx1250TokenTiling(rows)

    def chunk_ids(self, k: int, wave: int, waves: int) -> tuple[int, ...]:
        """K128 chunks owned by ``wave`` when a block has ``waves`` waves."""

        if k <= 0 or k % K_PER_CHUNK:
            raise ValueError(f"K must be a positive multiple of {K_PER_CHUNK}, got {k}")
        if waves <= 0 or not 0 <= wave < waves:
            raise ValueError(f"wave {wave} outside a {waves}-wave block")
        return tuple(range(wave, k // K_PER_CHUNK, waves))

    def chunks_per_wave(self, k: int, waves: int) -> tuple[int, int]:
        """``(maximum chunks owned by a wave, total chunks)``."""

        if k <= 0 or k % K_PER_CHUNK:
            raise ValueError(f"K must be a positive multiple of {K_PER_CHUNK}, got {k}")
        if waves <= 0:
            raise ValueError(f"waves must be positive, got {waves}")
        chunks = k // K_PER_CHUNK
        return (chunks + waves - 1) // waves, chunks

    def slab_plan(
        self, k: int, rows: int, waves: int, lds_budget_bytes: int
    ) -> tuple[tuple[int, int], ...]:
        """Plan K slabs that fit an explicit activation-LDS budget.

        Splits occur only between complete wave groups, preserving each wave's
        accumulation order.  The budget is the caller's allocation for the
        padded BF16 activation rows, not an inferred device-wide capacity.
        """

        if k <= 0 or k % K_PER_CHUNK:
            raise ValueError(f"K must be a positive multiple of {K_PER_CHUNK}, got {k}")
        if rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        if waves <= 0:
            raise ValueError(f"waves must be positive, got {waves}")
        if lds_budget_bytes <= 0:
            raise ValueError(
                f"LDS slab budget must be positive, got {lds_budget_bytes}"
            )

        def bytes_for(columns: int) -> int:
            return rows * (columns + LDS_PAD) * 2

        if bytes_for(k) <= lds_budget_bytes:
            return ((0, k),)

        group_columns = waves * K_PER_CHUNK
        if k % group_columns:
            raise ValueError(
                f"K={k} cannot be split on {waves}-wave groups of "
                f"{group_columns} columns"
            )
        if bytes_for(group_columns) > lds_budget_bytes:
            raise ValueError(
                f"one {group_columns}-column wave group needs "
                f"{bytes_for(group_columns)} LDS bytes, budget is "
                f"{lds_budget_bytes}"
            )

        groups = k // group_columns
        groups_per_slab = (lds_budget_bytes // (2 * rows) - LDS_PAD) // group_columns
        groups_per_slab = max(1, groups_per_slab)
        slabs = []
        start_group = 0
        while start_group < groups:
            take = min(groups_per_slab, groups - start_group)
            slabs.append((start_group * group_columns, take * group_columns))
            start_group += take
        return tuple(slabs)

    def slab_width(self, k: int, rows: int, waves: int, lds_budget_bytes: int) -> int:
        """Widest K slab produced by :meth:`slab_plan`."""

        return max(
            width for _, width in self.slab_plan(k, rows, waves, lds_budget_bytes)
        )


GFX950_GEMV = GemvLayout(
    architecture=GFX950,
    operand_packs_per_lane=1,
    operand_pack_stride=0,
)


GFX1250_GEMV = GemvLayout(
    architecture=GFX1250,
    # gfx1250 WMMA's v16 BF16 operand is two 8-element packs.  Lane half
    # ``lane // 16`` selects K[0:8] or K[8:16], and the second pack advances
    # by 16 to K[16:24] or K[24:32].
    operand_packs_per_lane=2,
    operand_pack_stride=16,
)


def layout_for(architecture: Architecture) -> GemvLayout:
    """Return the exact GEMV layout for ``architecture``."""

    if architecture is GFX950:
        return GFX950_GEMV
    if architecture is GFX1250:
        return GFX1250_GEMV
    raise ValueError(f"no Kimi GEMV layout for {architecture.gfx}")
