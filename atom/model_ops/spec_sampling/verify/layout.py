# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The layout every launch of the ratio verify (`ratio_verify`) shares: how
a row is cut into tiles, how a wave's lanes hold a row's tiles (a tile a
lane, in groups of a wave's lanes: `tile_groups`, `group_tiles`,
`tile_reduce_lanes`, `group_pick`; every one of them takes the target's wave size, 64 on
gfx9 and 32 on gfx12), a CTA's threads and waves (`cta_waves`), and the
units a mass is counted in (`mass_frac_bits`); the element format of its
logits (`LogitFormat`,
`logit_format`); the grid of the launch that counts a filtered verify's
pending floors (`chain_grid`) and a pending slot's record (`PendingRecord`,
`pending_record_words`); and the fixed device scratch its work regions
are carved from (`Region`, `scratch_buffer`, `carve_scratch_regions`).
Importable without FlyDSL.

The element format of a verify's logits: every kernel that reads a logit is
built for one, a build constant in its key and its symbol; the device side
of a format (its loads, its value, its order key) is `logits`'. A logit's
order key is an integer that orders the logits as their values do,
consecutive keys consecutive values of the format, so equal keys are equal
logits and a key is a bin of one p: bf16 and fp16 logits key in 16 bits
(``0x8000`` plus or minus the magnitude bits), fp32 logits in 32 (the
magnitude bits, negated where the sign bit is set). Either way -0 keys as
+0, so the two tie as they compare, and a NaN keys past +-inf.

Who counts a filtered verify's pending floors: a pending slot's floor lies
below the window of keys the tile statistics counted, and its keys are
counted again (`floor_bin_counts`) by the chain launch's
helper CTAs (`renorm.pending_floor_helper_ctas`), beside its request CTAs
(`chain_grid`).

The verify's regions come from one byte buffer allocated at the largest
batch, before the KV cache is sized, and carved once there
(`ratio_verify.ratio_verify_scratch`): a smaller batch uses each region's
leading rows, so no step allocates or carves. A consumer names its regions
in a NamedTuple of `Region`s (fields may nest) and gets the same NamedTuple
of views back, each starting on a `SCRATCH_ALIGN` boundary in field order.
"""

import enum
from math import prod
from typing import NamedTuple, TypeVar

import torch

#: Ids a tile.
TILE = 4096
#: Logit keys a tile's window counts, from its max key down
#: (`logits.logit_key`).
WINDOW = 512
#: Threads of a CTA.
THREADS = 256
#: Consecutive ids each thread holds of a tile a CTA reads whole.
IDS_PER_THREAD = TILE // THREADS
#: No id: above every id, the identity of a minimum over ids.
NO_ID = 2**31 - 1
#: Fraction bits of a fixed-point mass
#: (`floor_bin_counts.mass_unit`) for a row of up to 2**22 ids
#: (`mass_frac_bits`).
MASS_FRAC_BITS = 40
#: Bits a row's whole fixed-point mass stays below: an int64, and a sign
#: bit of headroom for the sums that add a key's mass past it.
ROW_MASS_BITS = 62


def cta_waves(wave_size: int) -> int:
    """Waves of a CTA of ``wave_size``-lane waves."""
    return THREADS // wave_size


def tile_groups(num_tiles: int, wave_size: int) -> int:
    """Groups a row of ``num_tiles`` tiles is held in, a tile a lane of a
    ``wave_size``-lane wave: the renorm and the chain hold a row's tile c in
    lane ``c % wave_size`` of its group ``c // wave_size``."""
    return -(-num_tiles // wave_size)


def group_tiles(num_tiles: int, group: int, wave_size: int) -> int:
    """Tiles group ``group`` of a row of ``num_tiles`` holds."""
    return min(wave_size, num_tiles - group * wave_size)


def q_entries_per_thread_for(num_q_candidates: int) -> int:
    """Entries of a stored q row (`sparse_q_store`) each thread of a CTA
    holds, consecutive from ``tid`` times this count: the row's
    ``num_q_candidates`` over the threads, rounded up."""
    return -(-num_q_candidates // THREADS)


def q_ragged(num_q_candidates: int) -> bool:
    """Whether the threads' shares (`q_entries_per_thread_for`) run past a
    row's end: its reads past ``num_q_candidates`` then go a word a load
    through the row's own resource (`sparse_q_store.q_words`), and its
    writes are bounded too."""
    return num_q_candidates % THREADS != 0


class PendingRecord(enum.IntEnum):
    """A pending slot's record, a word each of its head
    (`pending_record_words`): what the renorm's slot CTA holds of the slot
    when it queues it, none of it waiting on the floor, written there
    (`renorm._queue_pending_slot`) and read by the slot's finish
    (`renorm.finish_pending_slot`) beside its floor counts and its stored
    q's ids and probabilities; a fine count reads its Z. Past the head, each
    thread's share of the stored q's logits (`q_entries_per_thread_for`)."""

    #: The slot's softmax sum Z (fp32).
    Z = 0
    #: Its request's exp2 scale (`sampling_request.exp2_scale`, fp32).
    SCALE = 1
    #: Its request's top-k and top-p (`sampling_request.request_filter`).
    TOP_K = 2
    TOP_P = 3
    #: Its request's drafts: the slot is a draft slot below them.
    DRAFTS = 4
    #: A draft slot's draft id and its logit (fp32); a slot without a draft
    #: holds input entry 0's id and logit 0, which its finish does not read.
    DRAFT = 5
    DRAFT_LOGIT = 6
    #: Its stored q's row (-1: none) and entries
    #: (`renorm.q_candidates.gather_q_candidate_logits`).
    Q_ROW = 7
    Q_COUNT = 8


#: Words of a pending slot's record before its q's logits: its fields,
#: rounded up to a 64-byte line.
PENDING_RECORD_HEAD = 16
assert len(PendingRecord) <= PENDING_RECORD_HEAD, len(PendingRecord)


def pending_record_words(num_q_candidates: int) -> int:
    """Int32 words of a pending slot's record (`PendingRecord`) over a
    stored q of ``num_q_candidates``: its head, then every thread's share of
    the q's logits, ``4 * (16 + 256 * q_entries_per_thread_for(num_q_candidates))``
    bytes a slot."""
    return PENDING_RECORD_HEAD + THREADS * q_entries_per_thread_for(num_q_candidates)


def tile_reduce_lanes(num_tiles: int, wave_size: int) -> int:
    """Lanes each group of a row's per-tile sums is reduce-scattered over, a
    tile a lane: the power of two `lane_reduce_scatter` halves down from, at
    or past ``num_tiles`` for a row of one group, a wave's ``wave_size`` in
    every group of a wider row (its last group's too: one lane a tile in
    every group, so every group's sums are stored and read at one
    address)."""
    return 1 << (min(num_tiles, wave_size) - 1).bit_length()


def group_span(num_tiles: int, wave_size: int) -> int:
    """Tiles a row's groups span, each its `tile_reduce_lanes`:
    `tile_reduce_lanes` itself for a row of one group."""
    return tile_groups(num_tiles, wave_size) * tile_reduce_lanes(num_tiles, wave_size)


def group_tile(lane, group: int, wave_size: int):
    """The tile ``lane`` holds in group ``group``: the lane itself in the
    first group."""
    return lane if group == 0 else lane + group * wave_size


def wave_tile_words(num_tiles: int, wave_size: int) -> int:
    """Words of a CTA's per-wave sums of each tile of a row (`at_group`):
    group g's from word ``g * THREADS``, a wave the row's
    `tile_reduce_lanes` words of each."""
    return cta_waves(wave_size) * group_span(num_tiles, wave_size)


def fold_groups(op, values):
    """``values`` (a group each) folded by ``op`` in group order: the one
    value of a row of one group."""
    out = values[0]
    for v in values[1:]:
        out = op(out, v)
    return out


def group_pick(read, values, at, wave_size: int):
    """``read(group value, lane)`` of the wave-uniform position ``at`` of a
    value held a lane a position, in groups of ``wave_size`` lanes
    (``values``, a group each): each group's lane read (typed as the value),
    then ``at``'s group's taken; the one group's read for a row of one
    group."""
    if len(values) == 1:
        return read(values[0], at)
    lane = at % wave_size
    held = read(values[0], lane)
    for g in range(1, len(values)):
        held = (at >= wave_size * g).select(read(values[g], lane), held)
    return held


def at_group(ptr, group: int):
    """Group ``group``'s first word of a `wave_tile_words` region at ``ptr``:
    every wave a tile a lane of each group before it, `THREADS` words a
    group."""
    return ptr if group == 0 else ptr + group * THREADS


def mass_frac_bits(vocab_size: int) -> int:
    """Fraction bits of a row's fixed-point mass: `MASS_FRAC_BITS`, fewer
    past 2**22 ids, so the row's whole mass (``vocab_size`` ids of p at most
    1) stays below 2**`ROW_MASS_BITS`."""
    return min(MASS_FRAC_BITS, ROW_MASS_BITS - (vocab_size - 1).bit_length())


class LogitFormat(NamedTuple):
    """One element format of the logits."""

    #: Its code in a kernel symbol.
    name: str
    #: Bytes a logit.
    bytes: int
    #: Bits of a logit's order key (module doc).
    key_bits: int
    #: Magnitude bits of +inf: a NaN's lie above them.
    inf_bits: int

    @property
    def ids_per_word(self) -> int:
        """Logits a 32-bit word holds, the lower id low."""
        return 4 // self.bytes

    @property
    def key_offset(self) -> int:
        """The key of +-0: a key less it is the signed magnitude."""
        return 0x8000 if self.key_bits == 16 else 0

    @property
    def no_floor(self) -> int:
        """A key at or below every logit's (Int32): the floor that keeps
        them all."""
        return 0 if self.key_bits == 16 else -(1 << 31)


BF16 = LogitFormat("bf16", 2, 16, 0x7F80)
F16 = LogitFormat("f16", 2, 16, 0x7C00)
F32 = LogitFormat("f32", 4, 32, 0x7F800000)

_FORMATS = {torch.bfloat16: BF16, torch.float16: F16, torch.float32: F32}


def logit_format(dtype: torch.dtype) -> LogitFormat:
    """The format of logits of ``dtype``: bf16, fp16 or fp32, the floating
    dtypes an LM head emits."""
    assert dtype in _FORMATS, f"verify logits are bf16, fp16 or fp32, not {dtype}"
    return _FORMATS[dtype]


def chain_grid(
    batch_size: int,
    num_slots: int,
    num_tiles: int,
    ctas_per_cu: int,
    num_compute_units: int,
) -> tuple[int, int]:
    """``(request_ctas, helpers)`` of a filtered chain launch of
    ``batch_size`` requests, ``num_slots`` slots of ``num_tiles`` tiles, on
    ``num_compute_units`` CUs of its build's ``ctas_per_cu`` CTAs each
    (`code_objects.launcher_ctas_per_cu`): a request CTA a request up to the
    places left beside the helpers' reserve -- a helper a CU, at most half
    the places (a build holding one CTA a CU) -- each request CTA past them
    taking the requests ``request_ctas`` apart; the helpers the places left,
    no more than a phase's units at their smallest (a tile each,
    `renorm.pending_floor_helper_ctas.tiles_per_unit`).

    Invariant: ``request_ctas + helpers <= places``, ``request_ctas >= 1``
    and ``helpers >= 1``: every CTA holds a place at once, so no wait (a
    request CTA's on its slots' finishers, a helper's on the coarse units,
    held by helpers already taking) is on a CTA that cannot run. It needs
    two places: with one, a request CTA would wait on a helper that has
    none, so fewer is refused."""
    places = num_compute_units * ctas_per_cu
    assert places >= 2, (ctas_per_cu, num_compute_units)
    reserve = min(num_compute_units, places // 2)
    request_ctas = min(batch_size, places - reserve)
    return request_ctas, min(places - request_ctas, num_slots * num_tiles)


#: Byte alignment of every view's start.
SCRATCH_ALIGN = 256

Spec = TypeVar("Spec", bound=tuple)


class Region(NamedTuple):
    """One view's shape and dtype."""

    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * self.dtype.itemsize


def _regions(spec) -> list[Region]:
    """The spec's regions in field order; a field may itself be a spec."""
    out = []
    for field in spec:
        out.extend([field] if isinstance(field, Region) else _regions(field))
    return out


def _align_up(n: int) -> int:
    return -(-n // SCRATCH_ALIGN) * SCRATCH_ALIGN


def _offsets(regions: list[Region]) -> tuple[list[int], int]:
    """Each region's byte offset, back to back on `SCRATCH_ALIGN`
    boundaries, and the bytes they span (aligned up too)."""
    offsets = []
    end = 0
    for region in regions:
        offsets.append(_align_up(end))
        end = offsets[-1] + region.nbytes
    return offsets, _align_up(end)


def scratch_bytes(spec) -> int:
    """Bytes a buffer needs to hold this spec's views."""
    return _offsets(_regions(spec))[1]


def scratch_buffer(spec, device) -> torch.Tensor:
    """A byte buffer with room to `carve_scratch_regions` this spec, or any
    spec of smaller regions."""
    return torch.empty(scratch_bytes(spec), dtype=torch.uint8, device=device)


def carve_scratch_regions(buf: torch.Tensor, spec: Spec) -> Spec:
    """``spec`` with each `Region` replaced by its view of ``buf``, laid out
    in field order; a buffer too small for it is refused."""
    regions = _regions(spec)
    offsets, total = _offsets(regions)
    if buf.numel() < total:
        raise ValueError(
            f"a buffer of {buf.numel()} B cannot hold {len(regions)} regions "
            f"needing {total} B"
        )
    views = iter(
        buf[offset : offset + region.nbytes].view(region.dtype).view(region.shape)
        for offset, region in zip(offsets, regions)
    )

    def build(node):
        return type(node)(
            *(next(views) if isinstance(f, Region) else build(f) for f in node)
        )

    return build(spec)
