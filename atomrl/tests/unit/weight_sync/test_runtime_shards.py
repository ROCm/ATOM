# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
from atomrl.weight_sync.runtime import gather_shards


def test_unsharded_ranks_need_no_process_group():
    assert gather_shards({}, rank=1, world=3) == {0: {}, 1: {}, 2: {}}


def test_sharded_rank_without_process_group_is_refused():
    with pytest.raises(RuntimeError, match="no process group"):
        gather_shards({"w": ([0, 1], 0, 8)}, rank=0, world=2)
