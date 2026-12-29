# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""A sync that fails part way through the expert relayout leaves nothing to
be shuffled twice and drops nothing still row-major.

`_finalize_expert_weight_sync` reaches `atom.model_ops.utils`, which imports
aiter, which resolves the chip architecture through rocminfo. How an expert
weight reaches the fused buffers: test_weight_sync_expert_routing.py.
"""

import pytest
import torch
from weight_sync_expert_routing_helpers import EXPERTS, moe_model, updater_of


def _pending_two_buffers(updater, experts, *, second_is_half_written):
    """Buffer A complete, buffer B missing a shard so finalize raises on it."""
    pending = updater._expert_relayout_pending
    pending[(experts, "w13_weight")] = {e: {"w1", "w3"} for e in range(EXPERTS)}
    pending[(experts, "w2_weight")] = {
        e: (set() if second_is_half_written else {"w2"}) for e in range(EXPERTS)
    }
    return pending


def test_a_shuffled_buffer_is_not_carried_into_the_next_sync(monkeypatch):
    """`pending.clear()` sat after the loop, so the raise skipped it and left
    the entry for the buffer the loop had already shuffled. The next
    successful sync shuffled it a second time -- a third layout, silent, with
    `updated=N` logged as success."""
    import atom.model_ops.utils as utils_mod

    model, experts = moe_model()
    updater = updater_of(model)
    shuffled = []
    monkeypatch.setattr(
        utils_mod,
        "shuffle_expert_slices",
        lambda buffer, ids, **k: shuffled.append(tuple(ids)),
        raising=True,
    )
    pending = _pending_two_buffers(updater, experts, second_is_half_written=True)

    with pytest.raises(RuntimeError, match="half new and"):
        updater._finalize_expert_weight_sync()

    assert shuffled == [(0, 1)], "buffer A was shuffled before the raise"
    assert (experts, "w13_weight") not in pending, "A would be shuffled twice"

    # A later sync completes B and must not touch A again.
    pending[(experts, "w2_weight")] = {e: {"w2"} for e in range(EXPERTS)}
    updater._finalize_expert_weight_sync()

    assert shuffled == [(0, 1), (0, 1)], "exactly one shuffle per buffer"
    assert not pending


def test_a_half_delivered_expert_does_not_poison_every_later_sync(monkeypatch):
    """Keeping the entry was worse than useless.

    Nothing later completes one -- a sync sends every shard of an expert or the
    write is refused outright -- so the entry would fail this function again on
    every sync for the life of the process, and take every other buffer's
    relayout down with it each time. The bytes are recoverable without it: the
    next update that sends the whole expert overwrites both halves row-major.
    """
    import atom.model_ops.utils as utils_mod

    model, experts = moe_model()
    updater = updater_of(model)
    shuffled = []
    monkeypatch.setattr(
        utils_mod,
        "shuffle_expert_slices",
        lambda buffer, ids, **k: shuffled.append(tuple(ids)),
        raising=True,
    )
    pending = updater._expert_relayout_pending
    pending[(experts, "w13_weight")] = {0: {"w1", "w3"}, 1: {"w1"}}

    with pytest.raises(RuntimeError, match=r"w13_weight\[1\] arrived without"):
        updater._finalize_expert_weight_sync()

    # Per expert, not per buffer: expert 1 cannot be relaid out, and that is no
    # reason for expert 0 to keep reading row-major bytes through the
    # permutation.
    assert shuffled == [(0,)]
    assert not pending, "the half-delivered entry is dropped, not carried"

    # A later sync over another buffer is not taken down with it.
    pending[(experts, "w2_weight")] = {e: {"w2"} for e in range(EXPERTS)}
    updater._finalize_expert_weight_sync()

    assert shuffled == [(0,), (0, 1)]
    assert not pending


def test_a_whole_expert_resent_later_gets_its_layout_back(monkeypatch):
    """What repairs the half-delivered slice: an update carrying every shard
    writes row-major over both halves, and that entry relays out normally."""
    import atom.model_ops.utils as utils_mod

    model, experts = moe_model()
    updater = updater_of(model)
    shuffled = []
    monkeypatch.setattr(
        utils_mod,
        "shuffle_expert_slices",
        lambda buffer, ids, **k: shuffled.append(tuple(ids)),
        raising=True,
    )
    updater._expert_relayout_pending[(experts, "w13_weight")] = {1: {"w1"}}

    with pytest.raises(RuntimeError, match="half new and"):
        updater._finalize_expert_weight_sync()
    assert shuffled == []

    updater._apply_named_expert_buffer(
        "mlp.experts.w13_weight",
        "w13_weight",
        experts,
        experts.w13_weight,
        torch.full_like(experts.w13_weight, 7.0),
    )
    updater._finalize_expert_weight_sync()

    assert shuffled == [(0, 1)]
    assert not updater._expert_relayout_pending


def test_a_buffer_the_loop_never_reached_survives(monkeypatch):
    """The other direction: an entry the loop did not get to still describes a
    row-major buffer, so dropping it would leave the kernel reading row-major
    bytes through the permutation with nothing left to say so."""
    import atom.model_ops.utils as utils_mod

    model, experts = moe_model()
    updater = updater_of(model)
    monkeypatch.setattr(
        utils_mod,
        "shuffle_expert_slices",
        lambda buffer, ids, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        raising=True,
    )
    pending = _pending_two_buffers(updater, experts, second_is_half_written=False)

    with pytest.raises(RuntimeError, match="boom"):
        updater._finalize_expert_weight_sync()

    assert list(pending) == [(experts, "w13_weight"), (experts, "w2_weight")]


def test_a_clean_sync_still_empties_the_pending_set(monkeypatch):
    import atom.model_ops.utils as utils_mod

    model, experts = moe_model()
    updater = updater_of(model)
    monkeypatch.setattr(
        utils_mod, "shuffle_expert_slices", lambda *a, **k: None, raising=True
    )
    pending = _pending_two_buffers(updater, experts, second_is_half_written=False)

    updater._finalize_expert_weight_sync()

    assert not pending
