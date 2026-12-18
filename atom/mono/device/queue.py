# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A launch's work queues: an i32 count a queue, zeroed at the step's start,
that CTAs take the next task from by an atomic add -- a CTA its earlier work
delayed takes fewer, where a fixed placement gave every CTA the same count.

A launch's words sit at its tag's offset (``tag_offset``), computed on the
host and handed to the kernel: never ``tag * 4`` inside it. A Kimi-K3 64-row
K2 with 8 AttnRes blocks took its queue word from a register holding a peer
base's high word that way -- the LLVM IR right, the ISA not (2026-10-30) --
and claimed garbage.

A launch's units can also be claimed, an Int64 word a unit: a CTA about to
run a unit swaps the launch's tag into the unit's word (`claim_unit`), and
the CTA whose swap read another value holds the unit. A unit is held where
its word is the tag (`load_unit_claims`, `first_unheld`, `is_unheld`): a CTA
that would wait on a unit claims and runs one no CTA holds instead, so a
wait is only ever on a unit some running CTA holds, whatever the GPU keeps
resident. Each launch picks its own tag (`claim_unit`).
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from atom.mono.device.ops import ballot, i64_words, ld_dev, traced, wave_of
from atom.mono.device.pointers import g_ptr


def tag_offset(layer: int) -> int:
    """The byte offset of the launch ``layer``'s queue word (its tag's,
    ``Mailbox``: ``layer`` + 1) in a queue's array, a word a tag. A kernel's
    queues each an array of their own: one launch's words packed together
    share a cache line its CTAs' atomics contend for."""
    return (layer + 1) * 4


def word(addr):
    """The i32 queue word at device address ``addr`` (an Int64)."""
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), addr)


def take(queue):
    """The next count of ``queue`` (``word``), one thread's: its old value."""
    return fx.llvm.atomic_add(queue, fx.Int32(1), syncscope="agent")


@traced
def take_shared(queue, slot, tid):
    """``take`` for the whole CTA: thread 0 takes, every thread reads it from
    LDS ``slot`` past a barrier. A barrier first: every thread has read the
    slot's previous take (two takes in a row would let thread 0 overwrite it
    under a slow reader)."""
    gpu.barrier()
    if tid == 0:
        fx.ptr_store(fx.Int32(take(queue)), slot)
    gpu.barrier()
    return fx.ptr_load(slot)


def claim_unit(claims, unit, launch_tag):
    """Claim unit ``unit`` for the launch of tag ``launch_tag`` (module doc):
    one thread swaps the tag into the unit's Int64 word of the claims at
    device address ``claims``. -> the word's previous value, an Int64; the
    unit is this CTA's where that value is not ``launch_tag``. A returning
    atomic counts as a vector load, waited for by the first wait on any load
    issued after it, so the caller issues it after the loads it waits on
    first. The tag is either

    - the launch's own, counted per launch (on the host, or on the device as
      the launch's other hand-offs' tag), no word ever zeroed: a word
      holding an earlier launch's tag is unclaimed; or
    - a constant, the words zeroed again by the last CTA to finish, past
      every CTA's swap and read of them (a CTA whose unit was claimed from
      under it among them)."""
    return Int64(
        fx.llvm.atomic_xchg(
            g_ptr(claims + Int64(unit) * 8), Int64(launch_tag), syncscope="agent"
        )
    )


def load_unit_claims(claims, first_unit, num_units, max_units: int, tid):
    """The claim words of units ``first_unit`` .. ``first_unit + num_units -
    1`` (`claim_unit`, at device address ``claims``), a unit a lane, in as
    many groups of a wave's lanes as ``max_units`` units take (``num_units``
    at most ``max_units``): a ``(word, unit, is_in_range)`` a group, the word
    a pair of i32 loaded at device scope where called, ``is_in_range``
    whether the lane's unit lies in the range."""
    wave_size = wave_of(None)
    lane = tid % wave_size
    unit_claims = []
    for group in range_constexpr((max_units + wave_size - 1) // wave_size):
        unit_offset = group * wave_size + lane
        unit = first_unit + fx.min(unit_offset, num_units - 1)
        unit_claims.append((ld_dev(claims, unit * 2, 2), unit, unit_offset < num_units))
    return unit_claims


def is_unheld(claim, tag_low, tag_high):
    """Whether no CTA holds the unit of claim word ``claim`` (a pair of i32,
    `load_unit_claims`) for the launch of tag words ``tag_low`` /
    ``tag_high`` (`i64_words`): the word is not the tag."""
    claim = fx.Vector(claim)
    return (Int32(claim[0]) != tag_low) | (Int32(claim[1]) != tag_high)


def first_unheld(unit_claims, launch_tag, tickets=None):
    """The first of the units of ``unit_claims`` (`load_unit_claims`) no CTA
    holds (`is_unheld`), -1 for none; with ``tickets`` (``(num_own_units,
    taken_count)``: the units past the CTAs' own a ticket each, a ticket
    taken only to run its unit at once) also none whose ticket is taken
    among the first ``taken_count``. One ballot a group, alike in every
    lane of the wave."""
    tag_low, tag_high = i64_words(Int64(launch_tag))
    wave_size = wave_of(None)
    first = Int32(-1)
    for group in reversed(range(len(unit_claims))):
        claim, unit, is_in_range = unit_claims[group]
        if const_expr(tickets is None):
            unheld = ballot(is_in_range & is_unheld(claim, tag_low, tag_high))
        else:
            num_own_units, taken_count = tickets
            is_untaken = (unit < num_own_units) | (unit - num_own_units >= taken_count)
            unheld = ballot(
                is_in_range & is_untaken & is_unheld(claim, tag_low, tag_high)
            )
        lowest = Int32(fx.cttz(unheld))
        first = (unheld != 0).select(group * wave_size + lowest, first)
    return first
