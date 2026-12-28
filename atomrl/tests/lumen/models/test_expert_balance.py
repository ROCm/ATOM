# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Packing rules for the runtime expert placement."""

from atomrl.lumen.models.qwen3_30b_a3b.fsdp.expert_balance import pack_slots


def _rank_loads(loads, slot, experts_per_rank):
    num_ranks = len(loads) // experts_per_rank
    totals = [0] * num_ranks
    for expert, dest in enumerate(slot):
        totals[dest // experts_per_rank] += loads[expert]
    return totals


def test_pack_slots_accepts_an_empty_expert_list():
    assert pack_slots([], 2) == []


def test_pack_slots_is_a_balanced_permutation():
    loads = [10, 10, 10, 10, 0, 0, 0, 0]
    slot = pack_slots(loads, experts_per_rank=2)
    assert sorted(slot) == list(range(8))
    for rank in range(4):
        assert sum(dest // 2 == rank for dest in slot) == 2
    packed = _rank_loads(loads, slot, 2)
    identity = _rank_loads(loads, list(range(8)), 2)
    assert max(packed) == 10
    assert max(identity) == 20


def test_pack_slots_breaks_load_ties_by_expert_id():
    # Equal positive loads alternate ranks. A zero load does not, because
    # seating it leaves every rank tied, so the lowest rank fills first.
    assert pack_slots([5, 5, 5, 5], experts_per_rank=2) == [0, 2, 1, 3]
    assert pack_slots([0, 0, 0, 0], experts_per_rank=2) == [0, 1, 2, 3]


def test_runtime_slots_invert_the_offline_placement():
    from atomrl.lumen.models.moe_expert_placement import balanced_placement

    loads = [60, 50, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1]
    slots = pack_slots(loads, 4)
    order = balanced_placement(loads, 4)
    assert slots != order
    assert [slots[e] for e in order] == list(range(len(loads)))
