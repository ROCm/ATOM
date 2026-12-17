# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The builder and verify refuse plans that silently leave synced parameters stale."""

import pytest
import torch
from atomrl.mori_pull.derive.join import correspond
from atomrl.mori_pull.derive.source_map import (
    CheckpointIndex,
    CheckpointTensor,
    capture,
)
from atomrl.mori_pull.planning.builder import (
    _add_casts,
    _not_synced,
    _require_full_coverage,
)
from atomrl.mori_pull.planning.verify import verify_plan
from mori.pull.plan.plan import plan_rounds

INDEX = CheckpointIndex([CheckpointTensor("W", (4, 6), "BF16", 100, 24)])
QUIET = lambda s: None


def _map(load, limit=1 << 20):
    maps, _ = capture(
        INDEX, lambda k: {"loader": load(INDEX.id_state(k))}, limit=limit, log=QUIET
    )
    return maps["loader"]


def _columns(hf):
    w = hf["W"]
    return {"w@0": w[:, :3].contiguous(), "w@1": w[:, 3:].contiguous()}


def _whole(hf):
    return {"w": hf["W"].clone()}


def test_full_coverage_passes():
    copies = correspond(_map(_columns), _map(_whole))
    _require_full_coverage(copies.report, [0])


def test_missing_source_elements_raise():
    left = _map(lambda hf: {"w@0": _columns(hf)["w@0"]})
    copies = correspond(left, _map(_whole))
    assert copies.report["missing_elements"] == {"w": 12}
    with pytest.raises(RuntimeError, match="no source for some elements"):
        _require_full_coverage(copies.report, [0])


def test_raw_rollout_map_raises():
    shuffle = torch.randperm(24, generator=torch.Generator().manual_seed(0))
    raw = _map(lambda hf: {"w": hf["W"].reshape(-1)[shuffle].clone()}, limit=2)
    assert raw.params["w"].raw is not None
    copies = correspond(_map(_columns), raw)
    assert len(copies) == 0
    with pytest.raises(RuntimeError, match="not unit-step runs"):
        _require_full_coverage(copies.report, [0])


@pytest.mark.parametrize("excused", [False, True])
def test_verify_flags_params_with_no_reads(excused):
    copies = correspond(_map(_columns), _map(_whole))
    plan = plan_rounds(copies, 2, 1, 1024, 1024, holders={"w@0": [0], "w@1": [1]})
    plan.meta["views"] = {}
    plan.meta["not_synced"] = ["x"] if excused else []
    torch.manual_seed(0)
    real = torch.randn(4, 6).to(torch.bfloat16)
    src = {0: {"w@0": real[:, :3].contiguous()}, 1: {"w@1": real[:, 3:].contiguous()}}
    ref = {"w": real, "x": torch.zeros(3, dtype=torch.bfloat16)}
    res = verify_plan(plan, src, None, ref, world=1)
    assert res["equal"] == 1 and not res["mismatch"] and not res["coverage_short"]
    assert res["not_planned"] == ["x"]
    assert res["unplanned"] == ([] if excused else ["x"])


# Ids 0..511: byte 0 runs through 0..255, so a clamp at 127 changes it.
WIDE = CheckpointIndex([CheckpointTensor("W", (16, 32), "BF16", 0, 512)])


def _wide_map(convert):
    maps, _ = capture(
        WIDE, lambda k: {"loader": {"w": convert(WIDE.id_state(k)["W"])}}, log=QUIET
    )
    return maps["loader"]


def test_lossy_loader_that_still_reads_as_ids_is_refused():
    trainer = _wide_map(lambda w: w.clone())

    int8 = _wide_map(lambda w: w.clamp(max=127).to(torch.int8))
    assert int8.params["w"].valid  # every byte still looks like an id
    report = correspond(trainer, int8).report
    assert report["unsupported_dtype"] == ["w"]
    with pytest.raises(RuntimeError, match="dtype the plan cannot copy"):
        _require_full_coverage(report, [0])

    # Same dtype: ids 128..255 all read back as 127, a run that repeats one element.
    clamped = _wide_map(lambda w: w.clamp(max=127))
    assert clamped.params["w"].valid
    with pytest.raises(RuntimeError, match="not unit-step runs"):
        _require_full_coverage(correspond(trainer, clamped).report, [0])


def _fp32_columns(hf):
    return {n: t.float() for n, t in _columns(hf).items()}


def test_float32_trainer_into_bfloat16_rollout_is_a_cast():
    rollout = _map(_whole)
    copies = correspond(_map(_fp32_columns), rollout)
    report = copies.report
    assert report["casts"] == {"w": "float32"} and not report["dtype_mismatch"]
    assert set(copies.elem.tolist()) == {4}
    _require_full_coverage(report, [0])

    plan = plan_rounds(copies, 2, 1, 1024, 1024, holders={"w@0": [0], "w@1": [1]})
    plan.meta["views"], plan.meta["not_synced"] = {}, []
    _add_casts(plan.meta["views"], report["casts"], rollout.params)
    assert plan.meta["views"]["w"] == {
        "sizes": [24],
        "strides": [1],
        "offset": 0,
        "cast_from": "float32",
        "cast_to": "bfloat16",
    }
    torch.manual_seed(0)
    real = torch.randn(4, 6)
    src = {0: {"w@0": real[:, :3].contiguous()}, 1: {"w@1": real[:, 3:].contiguous()}}
    # vLLM's loader rounds the float32 tensor into its bfloat16 parameter with copy_.
    ref = {"w": torch.empty(4, 6, dtype=torch.bfloat16).copy_(real)}
    res = verify_plan(plan, src, None, ref, world=1)
    assert res["equal"] == 1 and not res["mismatch"] and not res["coverage_short"]


def test_cast_keeps_the_rollout_params_own_view():
    views = {"w": {"sizes": [6, 4], "strides": [1, 6], "offset": 0}}
    _add_casts(views, {"w": "float32"}, _map(_whole).params)
    assert views["w"] == {
        "sizes": [6, 4],
        "strides": [1, 6],
        "offset": 0,
        "cast_from": "float32",
        "cast_to": "bfloat16",
    }


def test_sources_of_two_dtypes_are_refused():
    mixed = _map(lambda hf: {**_columns(hf), "w@0": _fp32_columns(hf)["w@0"]})
    report = correspond(mixed, _map(_whole)).report
    assert report["dtype_mismatch"] == ["w"] and not report["casts"]
    with pytest.raises(RuntimeError, match="dtype differs from its trainer source"):
        _require_full_coverage(report, [0])


def _params(**valid):
    from types import SimpleNamespace

    return {n: SimpleNamespace(valid=v) for n, v in valid.items()}


def test_computed_and_changed_parameters_are_left_to_the_engine():
    classes = {"a": "identity", "b": "computed", "c": "changed"}
    params = _params(a=True, b=False, c=True)
    assert _not_synced(classes, ["a"], {}, params, [0]) == ["b", "c"]


def test_a_copied_parameter_without_a_usable_map_fails_the_build():
    classes = {"a": "identity", "b": "view"}
    with pytest.raises(RuntimeError, match="would never be synced"):
        _not_synced(classes, [], {}, _params(a=False, b=True), [0])
    with pytest.raises(RuntimeError, match="would never be synced"):
        _not_synced(classes, ["a"], {}, _params(a=True), [0])  # b missing from map


def test_a_view_filled_from_its_source_is_not_lost():
    classes = {"a": "identity", "v": "view"}
    assert _not_synced(classes, ["a"], {"v": {}}, _params(a=True), [0]) == []
