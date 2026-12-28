# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Arrival-count words on the device (`atom.mono.plan.arrival_count`): a
producer's add, a reader's wait for a batch of words to hold the producers
each needs, their counts, and the word quads a clearer zeroes once every
reader is past.

Every word starts a launch at zero: its clearer (the last producer, past a
point every reader of it has passed) zeroes it before the launch ends."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo

from atom.mono.device.sync import _spin
from atom.mono.device.target import CachePolicy, cache_policy
from atom.mono.plan.arrival_count import ARRIVAL_UNIT, COUNT_BITS


def arrive_add(ptr, count):
    """``count`` and one arrival into the word at device address ``ptr``
    (``queue.word``), a device-scope atomic add, its old value unread."""
    fx.llvm.atomic_add(ptr, count + ARRIVAL_UNIT, syncscope="agent")


def short_of(words, needs):
    """Whether any of ``words`` has fewer arrivals than its entry of
    ``needs``."""
    bad = (words[0] >> COUNT_BITS) < needs[0]
    for e in range(1, len(needs)):
        bad = bad | ((words[e] >> COUNT_BITS) < needs[e])
    return bad


def wait_arrived(load_all, needs):
    """The words ``load_all()`` reads, re-read until each holds its entry of
    ``needs`` arrivals (`short_of`)."""
    return _spin(load_all, lambda words: short_of(words, needs))


def count_of(word):
    """A word's summed count, its arrivals dropped."""
    return word & (ARRIVAL_UNIT - 1)


def zero_quad(resource, word_offset):
    """Four words from word ``word_offset`` of the buffer resource
    ``resource`` back to zero, a device-scope store."""
    zero = fx.Vector.filled(4, 0, fx.Int32)
    bo.buffer_store(
        zero, resource, word_offset, cache_modifier=cache_policy(CachePolicy.DEVICE)
    )
