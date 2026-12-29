# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A pending slot's record (`layout.PendingRecord`, `pending_record_words`):
the slot CTA writes its head fields and every thread's share of the stored
q's logits, the finish reads them back from the same words. No GPU."""

import pytest

from atom.model_ops.spec_sampling.verify.layout import (
    PENDING_RECORD_HEAD,
    THREADS,
    PendingRecord,
    pending_record_words,
    q_entries_per_thread_for,
)


def test_each_head_field_has_its_own_word_inside_the_head():
    words = [int(field) for field in PendingRecord]
    assert len(set(words)) == len(words)
    assert all(0 <= w < PENDING_RECORD_HEAD for w in words)


def test_the_logits_start_on_a_64_byte_line():
    assert (PENDING_RECORD_HEAD * 4) % 64 == 0


@pytest.mark.parametrize("num_q_candidates", [1, 255, 256, 257, 1000, 1024, 4096])
def test_every_threads_share_of_the_stored_q_lies_inside_the_record(
    num_q_candidates,
):
    words = pending_record_words(num_q_candidates)
    q_entries_per_thread = q_entries_per_thread_for(num_q_candidates)
    last_thread_end = PENDING_RECORD_HEAD + THREADS * q_entries_per_thread
    assert last_thread_end <= words
    # every stored entry has a word: the shares cover every q candidate
    assert THREADS * q_entries_per_thread >= num_q_candidates


def test_a_record_of_1024_q_candidates_is_4160_bytes():
    assert pending_record_words(1024) * 4 == 4160
