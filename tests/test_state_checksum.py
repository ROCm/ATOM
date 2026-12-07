# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for atom.utils.debug_helper.state_checksum."""

import torch
from torch import nn

from atom.utils.debug_helper import state_checksum as sc


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 4, bias=False)
        self.register_buffer("scale", torch.ones(4))


class _Drafter:
    """A drafter that is not a module, holding one (as DSpark's does)."""

    def __init__(self, shared):
        self.head = nn.Linear(4, 2, bias=False)
        self.target = shared
        self.work = torch.zeros(3)


def _model(seed=0):
    torch.manual_seed(seed)
    return _Model()


def test_checksum_is_deterministic_and_sees_one_element():
    t = torch.randn(1000)
    assert sc.tensor_checksum(t) == sc.tensor_checksum(t.clone())
    u = t.clone()
    u[517] += 1.0
    assert sc.tensor_checksum(u) != sc.tensor_checksum(t)


def test_weighted_sum_sees_a_permutation():
    t = torch.arange(64, dtype=torch.int32)
    s1, s2 = sc.tensor_checksum(t)
    p1, p2 = sc.tensor_checksum(t.flip(0).contiguous())
    assert s1 == p1 and s2 != p2


def test_odd_byte_counts_and_small_dtypes():
    t = torch.arange(7, dtype=torch.uint8)
    assert sc.tensor_checksum(t) == sc.tensor_checksum(t.clone())
    assert sc.tensor_checksum(torch.zeros(0)) == (0, 0)


def test_runner_tensors_kinds_dedupe_and_drafter_modules():
    model = _model()
    drafter = _Drafter(model)
    names = {n: k for n, k, _ in sc.runner_tensors(model, drafter)}
    assert names["model.proj.weight"] == "param"
    assert names["model.scale"] == "buffer"
    assert "drafter.head.weight" in names
    # The drafter's reference to the target is not counted twice, and its
    # plain tensors (work buffers) are not state.
    assert not any(n.startswith("drafter.target") for n in names)
    assert not any("work" in n for n in names)


def test_written_digest_matches_for_equal_state_and_not_otherwise(tmp_path):
    a = sc.write_state_checksum(_model(0), None, "rank_0", "a", str(tmp_path))
    b = sc.write_state_checksum(_model(0), None, "rank_0", "b", str(tmp_path))
    c = sc.write_state_checksum(_model(1), None, "rank_0", "c", str(tmp_path))
    assert a["param_digest"] == b["param_digest"] != c["param_digest"]
    with open(a["path"], encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0].startswith("name\tkind\t") and len(lines) == 1 + a["tensors"]


def test_buffers_do_not_change_the_param_digest(tmp_path):
    m1, m2 = _model(0), _model(0)
    m2.scale.mul_(2)
    a = sc.write_state_checksum(m1, None, "rank_0", "a", str(tmp_path))
    b = sc.write_state_checksum(m2, None, "rank_0", "b", str(tmp_path))
    assert a["param_digest"] == b["param_digest"]


def test_dp_engines_sharing_a_tp_rank_write_distinct_files(tmp_path):
    # Under DP every engine has a TP rank 0; the runner's rank_name
    # (dp<n>_tp<m>) keeps their files apart.
    a = sc.write_state_checksum(_model(0), None, "dp0_tp0", "t", str(tmp_path))
    b = sc.write_state_checksum(_model(1), None, "dp1_tp0", "t", str(tmp_path))
    assert a["path"] != b["path"]
    assert a["rank_name"] == "dp0_tp0" and b["rank_name"] == "dp1_tp0"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "checksum_t_dp0_tp0.tsv",
        "checksum_t_dp1_tp0.tsv",
    ]


def test_non_contiguous_is_listed_not_summed(tmp_path):
    class _T(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("t", torch.randn(4, 4).t())

    out = sc.write_state_checksum(_T(), None, "rank_3", "nc", str(tmp_path))
    with open(out["path"], encoding="utf-8") as f:
        row = f.read().splitlines()[1].split("\t")
    assert row[0] == "model.t" and row[5] == "-" and out["tensors"] == 0
