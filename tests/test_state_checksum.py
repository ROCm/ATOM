# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for atom.utils.debug_helper.state_checksum."""

import json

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


def test_nonfinite_counted_for_floats_only():
    t = torch.zeros(10)
    t[2], t[7] = float("nan"), float("inf")
    assert sc.nonfinite_count(t) == 2
    assert sc.nonfinite_count(torch.zeros(4, dtype=torch.uint8)) is None


def test_block_sums_locate_changed_bytes(monkeypatch):
    monkeypatch.setattr(sc, "BLOCK_BYTES", 16)
    t = torch.arange(30, dtype=torch.int32)  # 120 bytes: 7 blocks + 8
    ref = sc.block_sums(t)
    assert ref.numel() == 8
    u = t.clone()
    u[5] = -1  # block 1
    u[9:13] = 0  # blocks 2, 3
    u[29] = 7  # short last block
    assert sc.changed_ranges(ref, sc.block_sums(u), 120) == [[16, 64], [112, 120]]


def test_watch_reports_only_what_changed_since_the_last_point(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "BLOCK_BYTES", 16)
    model = _model(0)
    watch = sc.StateWatch(model, None, "rank_0", str(tmp_path))
    assert watch.snapshot("post_load")["changed"] == 0
    quiet = watch.snapshot("capture_bs1_q1", write=False)
    assert quiet["changed"] == 0 and quiet["path"] is None
    with torch.no_grad():
        model.proj.weight[3, 4:8] = float("nan")  # bytes 112..128
    hit = watch.snapshot("capture_bs2_q1", write=False)
    assert hit["changed"] == 1 and hit["path"]
    with open(tmp_path / "changes_capture_bs2_q1_rank_0.json") as f:
        (entry,) = json.load(f)
    assert entry["name"] == "model.proj.weight" and entry["nonfinite"] == 4
    assert [r[:2] for r in entry["ranges"]] == [[112, 128]]
    dump = torch.load(tmp_path / "dump_capture_bs2_q1_rank_0.pt")
    offset, raw = dump["model.proj.weight"][0]
    assert offset == 112 and torch.isnan(raw.view(torch.float32)).all()
    # Unchanged since the point before: nothing new reported.
    assert watch.snapshot("post_capture")["changed"] == 0


def test_nonfinite_blocks_finds_indices_and_blocks(monkeypatch):
    monkeypatch.setattr(sc, "BLOCK_BYTES", 16)
    t = torch.zeros(40)  # 160 bytes, 4 floats per block
    t[5], t[6], t[33] = float("nan"), float("inf"), float("-inf")
    first, blocks = sc.nonfinite_blocks(t)
    assert first == [5, 6, 33] and blocks == [1, 8]


def test_written_checksum_locates_and_dumps_nonfinite(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "BLOCK_BYTES", 16)
    model = _model(0)
    with torch.no_grad():
        model.proj.weight[2, 1] = float("nan")  # element 17: bytes 68..72
    out = sc.write_state_checksum(model, None, "rank_4", "load_weights", str(tmp_path))
    assert out["nonfinite_tensors"] == 1
    with open(tmp_path / "nonfinite_load_weights_rank_4.json") as f:
        (entry,) = json.load(f)
    assert entry["name"] == "model.proj.weight" and entry["nonfinite"] == 1
    assert entry["first_indices"] == [17] and entry["first_positions"] == [[2, 1]]
    assert [s[:2] for s in entry["spans"]] == [[64, 80]]
    dump = torch.load(tmp_path / "dump_nonfinite_load_weights_rank_4.pt")
    offset, raw = dump["model.proj.weight"][0]
    assert offset == 64 and torch.isnan(raw.view(torch.float32)[1])


def test_clean_weights_write_no_nonfinite_report(tmp_path):
    out = sc.write_state_checksum(_model(0), None, "rank_0", "t", str(tmp_path))
    assert out["nonfinite_tensors"] == 0
    assert not list(tmp_path.glob("nonfinite_*"))


def test_watch_reports_nonfinite_already_at_the_reference_once(tmp_path):
    model = _model(0)
    with torch.no_grad():
        model.proj.weight[0, 0] = float("inf")
    watch = sc.StateWatch(model, None, "rank_0", str(tmp_path))
    first = watch.snapshot("post_load")
    assert (first["nonfinite_tensors"], first["nonfinite_located"]) == (1, 1)
    assert (tmp_path / "nonfinite_post_load_rank_0.json").exists()
    later = watch.snapshot("post_warmup")
    assert (later["nonfinite_tensors"], later["nonfinite_located"]) == (1, 0)
    assert not (tmp_path / "nonfinite_post_warmup_rank_0.json").exists()


def test_a_runners_points_locate_a_bad_weight_once_within_one_budget(
    tmp_path, monkeypatch
):
    """The loading points and the watch of one runner share a NonfiniteLog."""
    monkeypatch.setattr(sc, "BLOCK_BYTES", 16)
    monkeypatch.setattr(sc, "DUMP_BUDGET", 24)
    model = _model(0)
    with torch.no_grad():
        model.proj.weight[2, 1] = float("nan")  # block 4
    log = sc.NonfiniteLog()
    out = str(tmp_path)
    a = sc.write_state_checksum(model, None, "rank_0", "load_weights", out, log)
    assert (a["nonfinite_tensors"], a["nonfinite_located"]) == (1, 1)
    assert log.dump_left == 8
    b = sc.write_state_checksum(model, None, "rank_0", "post_load_hooks", out, log)
    assert (b["nonfinite_tensors"], b["nonfinite_located"]) == (1, 0)
    watch = sc.StateWatch(model, None, "rank_0", out, log)
    c = watch.snapshot("post_load")
    assert (c["nonfinite_tensors"], c["nonfinite_located"]) == (1, 0)
    assert [p.name for p in tmp_path.glob("nonfinite_*")] == [
        "nonfinite_load_weights_rank_0.json"
    ]
    # A tensor that goes bad later is located then. Its changed bytes are
    # dumped first and take what the budget has left: none for its blocks.
    with torch.no_grad():
        model.scale[1] = float("nan")
    d = watch.snapshot("post_warmup")
    assert (d["nonfinite_tensors"], d["nonfinite_located"]) == (2, 1)
    assert (tmp_path / "nonfinite_post_warmup_rank_0.json").exists()
    dump = torch.load(tmp_path / "dump_post_warmup_rank_0.pt")
    assert [raw.numel() for _, raw in dump["model.scale"]] == [8]
    assert log.dump_left == 0
    assert not (tmp_path / "dump_nonfinite_post_warmup_rank_0.pt").exists()
