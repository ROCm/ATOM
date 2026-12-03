# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import numpy as np
import pytest
from atomrl.data.multipack import plan_epoch, plan_training


def test_unequal_packs_have_rank_local_offsets():
    lengths = np.array([4, 2, 1])
    plan = plan_epoch(lengths, max_len=4, replicas=2, seed=3, epoch=0)

    assert len(set(plan.rows.tolist())) == len(plan.rows)
    assert any(len(plan.step_rows(step)) % 2 for step in range(len(plan)))
    for step in range(len(plan)):
        rows = plan.step_rows(step)
        assert plan.rank_offsets[step, -1] == len(rows)
        for rank in range(2):
            low, high = plan.rank_bounds(step, rank)
            assert low < high
            assert lengths[rows[low:high]].sum() <= 4
    np.testing.assert_array_equal(plan_epoch(lengths, 4, 2, 3, 0).rows, plan.rows)


def test_training_uses_the_shortest_epoch():
    lengths = np.array([1, 1, 1, 1, 1, 2, 2, 3])
    plans, steps = plan_training(lengths, max_len=4, replicas=2, seed=1, epochs=3)
    assert len(plans) == 3
    assert steps == min(map(len, plans))
    assert steps > 0


@pytest.mark.parametrize("lengths", [[1], [1, 0], [1, 5]])
def test_training_rejects_an_unusable_dataset(lengths):
    with pytest.raises(ValueError):
        plan_training(lengths, max_len=4, replicas=2, seed=1, epochs=1)
