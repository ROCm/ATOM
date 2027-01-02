# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Cross-rank checks for the EP load reader, including graph launch traces."""

import csv
import gzip
import json
import re
import sys

import numpy as np
import pytest

from atom.model_ops import ep_load_format as fmt
from tools import analyze_ep_load as analyzer


def _layer(index=6, *, scope="replicated", stage="full", mapping=None, placed=False):
    if mapping is None:
        mapping = [0, 1, 2, 3]
    return {
        "layer_id": index,
        "top_k": 2,
        "row_scope": scope,
        "stage": stage,
        "placed": placed,
        "num_routed": 4,
        "num_physical": len(mapping),
        "physical_per_rank": len(mapping) // 2,
        "num_shared": 0,
        "shared_mode": "NONE",
        "physical_to_logical": mapping,
    }


def _step(step_id=12, counts=((2, 1, 1, 0),), tokens=2, prefill=0, decode=2, **extra):
    return {
        "kind": fmt.STEP,
        "step_id": step_id,
        "tokens": tokens,
        "dp_tokens": [tokens],
        "prefill": prefill,
        "decode": decode,
        "tail_tokens": tokens,
        "last_tokens": tokens,
        "counts": counts,
        **extra,
    }


def _dump(directory, rank, rows, *, dp=False, layers=None, closing=fmt.END, **kwargs):
    if layers is None:
        layers = [_layer()]
    header = {
        "format_version": fmt.FORMAT_VERSION,
        "ep_rank": rank,
        "ep_size": 2,
        "dp_size": 2 if dp else 1,
        "dp_rank": rank if dp else 0,
        "tp_size": 1 if dp else 2,
        "tp_rank": 0 if dp else rank,
        "num_layers": len(layers),
        "num_physical": max(layer["num_physical"] for layer in layers),
        "layers": layers,
        **kwargs,
    }
    data = np.zeros(len(rows) + int(closing is not None), fmt.record_dtype(header))
    forward_id = version = 0
    for record, fields in zip(data, rows):
        version += fields["kind"] == fmt.MAP
        record["forward_id"] = forward_id
        record["map_version"] = version
        for key, value in fields.items():
            record[key] = value
        forward_id += fields["kind"] == fmt.STEP
    if closing is not None:
        data[-1]["kind"] = closing
        data[-1]["forward_id"] = forward_id
    path = directory / (f"dp{rank}_tp0" if dp else f"rank_{rank}") / "ep_load_1.bin"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(json.dumps(header).encode() + b"\n" + data.tobytes())
    return path


def _both(directory, rows=None, **kwargs):
    return [_dump(directory, rank, rows or [_step()], **kwargs) for rank in range(2)]


def test_unequal_load_and_mixed_batch(tmp_path):
    _both(tmp_path, [_step(prefill=1, decode=1), _step(13, [[0, 0, 2, 2]])])
    rows = list(analyzer.analyze(tmp_path))
    assert len(rows) == 4
    assert [row["routes"] for row in rows] == [3, 1, 0, 4]
    assert [row["hottest_expert"] for row in rows] == [0, 2, None, 2]
    assert rows[0]["max_over_mean"] == 1.5 and rows[-1]["max_over_mean"] == 2
    assert rows[0]["phase"] == "mixed" and rows[2]["phase"] == "decode"
    assert rows[0]["active_experts"] == 2 and rows[1]["active_experts"] == 1
    assert rows[0]["peak_routes"] == 2 and rows[1]["peak_routes"] == 1


def test_cli_partial_placement_reports_omissions_outside_csv(
    tmp_path, monkeypatch, capsys
):
    _both(
        tmp_path,
        [_step(prefill=1, decode=0)],
        layers=[_layer(3, placed=True)],
        unplaced_layer_ids=[2, 7],
    )
    monkeypatch.setattr(sys, "argv", ["analyze_ep_load.py", str(tmp_path)])
    analyzer.main()
    output = capsys.readouterr()
    assert output.err.splitlines() == [
        f"layer {index}: not recorded (EPLB does not place this layer)"
        for index in (2, 7)
    ]
    rows = list(csv.DictReader(output.out.splitlines()))
    assert [(r["layer_id"], r["rank"], r["routes"]) for r in rows] == [
        ("3", "0", "3"),
        ("3", "1", "1"),
    ]
    assert all(
        (r["prefill"], r["decode"], r["phase"]) == ("1", "0", "prefill") for r in rows
    )


@pytest.mark.parametrize("ids", [[6], [2, 2], [-1], [True], [7, 3]])
def test_invalid_unplaced_ids(tmp_path, ids):
    _both(tmp_path, layers=[_layer(placed=True)], unplaced_layer_ids=ids)
    with pytest.raises(ValueError, match="Invalid unplaced"):
        next(analyzer.analyze(tmp_path))


def test_ranks_must_agree_on_unplaced_layers(tmp_path):
    for rank in range(2):
        _dump(
            tmp_path,
            rank,
            [_step()],
            layers=[_layer(placed=True)],
            unplaced_layer_ids=[rank],
        )
    with pytest.raises(ValueError, match="Inconsistent unplaced"):
        next(analyzer.analyze(tmp_path))


def test_all_idle_dp_step_is_distinct_from_decode(tmp_path):
    idle = _step(4, [[0, 0, 0, 0]], tokens=0, decode=0, dp_tokens=[0, 0])
    _both(tmp_path, [idle], dp=True, layers=[_layer(scope="local")])
    rows = list(analyzer.analyze(tmp_path))
    assert len(rows) == 2 and all(row["phase"] == "idle" for row in rows)
    assert all(row["routes"] == 0 and row["max_over_mean"] is None for row in rows)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"shared_mode": "unknown"}, "Invalid layout"),
        ({"num_shared": 1}, "Invalid layout"),
        ({"num_routed": 1}, "Invalid layout"),
        ({"physical_to_logical": [0.0, 1, 2, 3]}, "Invalid physical"),
        ({"physical_to_logical": [0, 0, 2, 3]}, "Invalid physical"),
        ({"physical_per_rank": 3}, "Invalid layout"),
        ({"top_k": 5}, "Invalid layout"),
    ],
)
def test_invalid_metadata_is_rejected_even_if_all_ranks_agree(
    tmp_path, overrides, reason
):
    _both(tmp_path, layers=[{**_layer(), **overrides}])
    with pytest.raises(ValueError, match=reason):
        next(analyzer.analyze(tmp_path))


def test_local_shared_slot_belongs_after_the_routed_slots_on_each_rank(tmp_path):
    layer = _layer(scope="local", mapping=[0, 1, 4, 2, 4, 3])
    layer.update(shared_mode="LOCAL_REPLICA", num_shared=1)
    step = _step(counts=[[1, 1, 2, 1, 1, 0]], dp_tokens=[2, 2])
    _both(tmp_path, [step], dp=True, layers=[layer])
    with pytest.raises(ValueError, match="pinned shared slots"):
        next(analyzer.analyze(tmp_path))


def test_align_offsets_sum_senders_and_deduplicate_gather(tmp_path, capsys):
    layers = [_layer(0, scope="local"), _layer(2)]
    gathered = [1, 2, 2, 1]
    _dump(
        tmp_path,
        0,
        [
            _step(10, [[1, 2, 0, 1], gathered], dp_tokens=[2, 1]),
            _step(11, [[0, 1, 1, 2], gathered], dp_tokens=[2, 1]),
            _step(
                12, [[0, 0, 0, 0], [1, 1, 0, 0]], tokens=0, decode=0, dp_tokens=[0, 1]
            ),
        ],
        dp=True,
        layers=layers,
    )
    _dump(
        tmp_path,
        1,
        [
            _step(
                11,
                [[1, 0, 1, 0], gathered],
                tokens=1,
                prefill=1,
                decode=0,
                dp_tokens=[2, 1],
            ),
            _step(
                12, [[2, 0, 0, 0], [1, 1, 0, 0]], tokens=1, decode=1, dp_tokens=[0, 1]
            ),
        ],
        dp=True,
        layers=layers,
    )
    rows = list(analyzer.analyze(tmp_path))
    assert "common steps 11..12" in capsys.readouterr().err
    assert [row["routes"] for row in rows] == [2, 4, 3, 3, 2, 0, 2, 0]
    assert [row["step_id"] for row in rows] == [11] * 4 + [12] * 4
    assert [row["forward_id"] for row in rows[:2]] == [1, 0]
    assert rows[0]["phase"] == "mixed" and rows[0]["tokens"] == 3
    assert rows[4]["scheduled_tokens"] == 0 and rows[4]["routes"] == 2


def test_compare_live_maps_at_the_step_even_when_versions_differ(tmp_path):
    new = [3, 1, 2, 0]
    update = {"kind": fmt.MAP, "layer_id": 6, "counts": [new]}
    _dump(tmp_path, 0, [_step(11), update, _step(12)], layers=[_layer(placed=True)])
    _dump(tmp_path, 1, [_step(12)], layers=[_layer(placed=True, mapping=new)])
    rows = list(analyzer.analyze(tmp_path))
    assert [row["hottest_expert"] for row in rows] == [3, 2]
    assert [row["map_version"] for row in rows] == [1, 0]
    with pytest.raises(ValueError, match="--timing.*EPLB"):
        list(analyzer.analyze(tmp_path, timing=True))


def test_replica_and_shared_routes_follow_each_commit(tmp_path):
    layer = _layer(scope="local", placed=True, mapping=[0, 1, 2, 3, 4, 0])
    layer.update(num_shared=1, shared_mode="EPLB_ROUTED")
    update = {"kind": fmt.MAP, "layer_id": 6, "counts": [[4, 1, 2, 0, 3, 0]]}
    for rank in range(2):
        _dump(
            tmp_path,
            rank,
            [
                _step(10, [[0, 1, 0, 0, 1, 1]], tokens=1, decode=1, dp_tokens=[1, 1]),
                update,
                _step(11, [[1, 0, 0, 1, 0, 1]], tokens=1, decode=1, dp_tokens=[1, 1]),
            ],
            layers=[layer],
            dp=True,
        )
    rows = list(analyzer.analyze(tmp_path))
    assert [row["routes"] for row in rows] == [2, 2, 0, 4]
    assert [row["shared_routes"] for row in rows] == [0, 2, 2, 0]
    assert [row["hottest_expert"] for row in rows] == [1, 0, None, 0]


def test_actual_tail_final_query_and_non_final_chunk(tmp_path):
    layers = [_layer(4), _layer(5, stage="tail"), _layer(6, stage="last")]
    zero = [0] * 4
    full = [4, 4, 0, 0]
    _both(
        tmp_path,
        [
            _step(
                12,
                [full, zero, zero],
                4,
                1,
                0,
                tail_tokens=0,
                last_tokens=0,
                decoder_skipped=1,
            ),
            _step(
                13,
                [full, [0, 0, 2, 2], [1, 1, 0, 0]],
                4,
                1,
                0,
                tail_tokens=2,
                last_tokens=1,
            ),
        ],
        layers=layers,
    )
    rows = list(analyzer.analyze(tmp_path))
    assert [r["layer_tokens"] for r in rows[::2]] == [4, 0, 0, 4, 2, 1]
    assert [r["skipped"] for r in rows[::2]] == [False, True, True, False, False, False]
    assert [r["routes"] for r in rows[-4:]] == [0, 4, 2, 0]


@pytest.mark.parametrize("stage", ["tail", "last"])
def test_zero_replay_rows_need_an_explicit_skip(tmp_path, stage):
    step = _step(
        counts=[[0, 0, 0, 0]], prefill=1, decode=0, tail_tokens=0, last_tokens=0
    )
    _both(tmp_path, [step], layers=[_layer(stage=stage)])
    with pytest.raises(ValueError, match="Unexpected zero rows"):
        next(analyzer.analyze(tmp_path))


def test_decode_rows_cannot_skip_the_decoder(tmp_path):
    step = _step(counts=[[0, 0, 0, 0]], decoder_skipped=1, tail_tokens=0, last_tokens=0)
    _both(tmp_path, [step], layers=[_layer(stage="last")])
    with pytest.raises(ValueError, match="Unexpected decoder skip"):
        next(analyzer.analyze(tmp_path))


@pytest.mark.parametrize("stage", ["full", "tail", "last"])
@pytest.mark.parametrize("total", [0, 1, 6])
def test_unexpected_totals_are_fatal_on_every_layer(tmp_path, stage, total):
    _both(tmp_path, [_step(counts=[[total, 0, 0, 0]])], layers=[_layer(stage=stage)])
    with pytest.raises(ValueError, match="Route total.*layer 6"):
        list(analyzer.analyze(tmp_path))


def test_dp_sender_error_does_not_cancel_across_ranks(tmp_path):
    for rank, value in enumerate([3, 5]):
        _dump(
            tmp_path,
            rank,
            [_step(counts=[[value, 0, 0, 0]], dp_tokens=[2, 2])],
            dp=True,
            layers=[_layer(scope="local")],
        )
    with pytest.raises(ValueError, match="Route total"):
        list(analyzer.analyze(tmp_path))


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("counts", [[0, 0, 2, 2]], "Replicated routes differ"),
        ("prefill", 1, "Rank mismatch"),
        ("dp_tokens", [3], "Rank mismatch"),
        ("tokens", 1, "Rank mismatch"),
        ("forward_id", 1, "forward order"),
        ("map_version", 1, "mapping version"),
        ("step_id", 15, "No common steps"),
        ("counts", [[-1, 3, 2, 0]], "Negative count"),
    ],
)
def test_bad_rank_record(tmp_path, field, value, message):
    _dump(tmp_path, 0, [_step()])
    _dump(tmp_path, 1, [{**_step(), field: value}])
    with pytest.raises(ValueError, match=message):
        list(analyzer.analyze(tmp_path))


def test_end_counts_forwards_only(tmp_path):
    layer = _layer(placed=True)
    update = {"kind": fmt.MAP, "layer_id": 6, "counts": [[3, 1, 2, 0]]}
    paths = _both(tmp_path, [_step(), update], layers=[layer])
    # Corrupt just the closing count: the MAP is not a second forward.
    with paths[1].open("r+b") as stream:
        dtype = fmt.record_dtype(json.loads(stream.readline()))
        stream.seek(-dtype.itemsize + dtype.fields["forward_id"][1], 2)
        stream.write((2).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="end record has the wrong forward count"):
        next(analyzer.analyze(tmp_path))


def test_nonzero_padding_outside_narrower_layer(tmp_path):
    layers = [_layer(2), _layer(3, mapping=list(range(6)))]
    layers[1]["num_routed"] = 6
    _both(
        tmp_path,
        [_step(counts=[[2, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 1]])],
        layers=layers,
    )
    with pytest.raises(ValueError, match="Nonzero padding at step 12, layer 2"):
        next(analyzer.analyze(tmp_path))


def test_wrong_shared_totals_do_not_cancel_across_senders(tmp_path):
    layer = _layer(scope="local", mapping=[0, 1, 4, 2, 3, 4])
    layer.update(shared_mode="LOCAL_REPLICA", num_shared=1)
    for rank, shared in enumerate((1, 3)):
        step = _step(counts=[[1, 1, shared, 1, 1, 0]], dp_tokens=[2, 2])
        _dump(tmp_path, rank, [step], dp=True, layers=[layer])
    with pytest.raises(
        ValueError, match="Shared route total mismatch at step 12, layer 6"
    ):
        next(analyzer.analyze(tmp_path))


def test_disagreeing_maps_are_rejected(tmp_path):
    _dump(tmp_path, 0, [_step()])
    _dump(tmp_path, 1, [_step()], layers=[_layer(mapping=[2, 3, 0, 1])])
    with pytest.raises(ValueError, match="Placement mismatch"):
        list(analyzer.analyze(tmp_path))


@pytest.mark.parametrize("ids", [[8, 8], [8, 10]])
def test_steps_must_be_contiguous(tmp_path, ids):
    _both(tmp_path, [_step(i) for i in ids])
    with pytest.raises(ValueError, match="repeated or missing step"):
        list(analyzer.analyze(tmp_path))


def test_stops_all_reported_before_first_row(tmp_path):
    _dump(tmp_path, 0, [_step()], closing=fmt.STOP)
    _dump(tmp_path, 1, [_step(), _step(13)], closing=fmt.STOP)
    with pytest.raises(
        ValueError, match="rank 0 stopped at forward 1; rank 1 stopped at forward 2"
    ):
        next(analyzer.analyze(tmp_path))


def test_crash_and_short_record_are_distinct(tmp_path):
    _dump(tmp_path, 0, [_step()])
    path = _dump(tmp_path, 1, [_step()], closing=None)
    with pytest.raises(ValueError, match="rank 1 has no closing record"):
        next(analyzer.analyze(tmp_path))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated record"):
        next(analyzer.analyze(tmp_path))


def test_directory_errors(tmp_path):
    with pytest.raises(ValueError, match="server log"):
        next(analyzer.analyze(tmp_path))
    path = _dump(tmp_path, 0, [_step()])
    with pytest.raises(ValueError, match="one dump per EP rank"):
        next(analyzer.analyze(tmp_path))
    path.with_name("ep_load_2.bin").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="one profile window"):
        next(analyzer.analyze(tmp_path))


def _trace(directory, *, label=None, kernels=None, duplicate=False, compressed=False):
    label = label or fmt.forward_label(2, 0, 2, 12)
    if kernels is None:
        kernels = [fmt.COUNTER_KERNEL, "moe_gemm_1", "other", "moe_gemm_2"]

    def event(cat, name, ts, duration, correlation):
        return {
            "cat": cat,
            "name": name,
            "ts": ts,
            "dur": duration,
            "ph": "X",
            "tid": 7,
            "args": {"correlation": correlation},
        }

    # One replay launch. The kernel timestamps are outside the CPU span.
    events = [event("user_annotation", label, 0, 4, None)]
    if duplicate:
        events.append(events[0])
    events.append(event("cuda_runtime", "hipGraphLaunch", 1, 1, 17))
    events.extend(
        event("kernel", name, 20 + 5 * i, i + 0.25, 17)
        for i, name in enumerate(kernels)
    )
    events.append(event("kernel", "moe_gemm_unrelated", 70, 80, 999))
    text = json.dumps({"traceEvents": events}).encode()
    path = directory / ("trace.json.gz" if compressed else "trace.json")
    path.write_bytes(gzip.compress(text) if compressed else text)


@pytest.mark.parametrize("compressed", [False, True])
def test_kernel_join_without_all_traces(tmp_path, compressed, capsys):
    paths = _both(tmp_path, [_step(), _step(13)])
    _trace(paths[0].parent, compressed=compressed)
    rows = list(analyzer.analyze(tmp_path, timing=True))
    warnings = capsys.readouterr().err
    assert "rank 0 trace covers 1/2 dump steps; first missing step 13" in warnings
    assert "rank 1 trace covers 0/2 dump steps; first missing step 12" in warnings
    assert [row["kernel_count"] for row in rows] == [2, None, None, None]
    assert rows[0]["kernel_us"] == 4.5
    assert (
        next(analyzer.analyze(tmp_path, True, re.compile("other")))["kernel_us"] == 2.25
    )


def test_mi355x_gemms_exclude_quantization_and_sorting(tmp_path):
    paths = _both(tmp_path)
    _trace(
        paths[0].parent,
        kernels=[
            fmt.COUNTER_KERNEL,
            "mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33.kd",
            "_ZN5aiter30fused_mx_quant_moe_sort_kernel.kd",
            "mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x256_vscale_fix3.kd",
        ],
    )
    first = next(analyzer.analyze(tmp_path, timing=True))
    assert first["kernel_count"] == 2 and first["kernel_us"] == 4.5


def test_skipped_decoder_does_not_consume_markers(tmp_path):
    paths = _both(
        tmp_path,
        [
            _step(
                counts=[[2, 1, 1, 0], [0] * 4],
                prefill=1,
                decode=0,
                tail_tokens=0,
                last_tokens=0,
                decoder_skipped=1,
            )
        ],
        layers=[_layer(3), _layer(4, stage="tail")],
    )
    _trace(paths[0].parent, label=fmt.forward_label(2, 1, 0, 12))
    rows = list(analyzer.analyze(tmp_path, True))
    assert rows[0]["kernel_us"] == 4.5 and rows[2]["kernel_us"] is None


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"label": fmt.forward_label(3, 0, 2, 12)}, "trace batch mismatch"),
        ({"label": fmt.forward_label(2, 0, 2, 14)}, "missing from the dump"),
        ({"duplicate": True}, "duplicate forward"),
        ({"kernels": ["moe_gemm"]}, "layer markers"),
        ({"kernels": [fmt.COUNTER_KERNEL] * 2}, "layer markers"),
        ({"label": "ATOM::forward"}, "no ATOM::ep_load labels"),
    ],
)
def test_bad_trace(tmp_path, kwargs, message):
    paths = _both(tmp_path)
    _trace(paths[0].parent, **kwargs)
    with pytest.raises(ValueError, match=message):
        list(analyzer.analyze(tmp_path, True))


def test_trace_selection(tmp_path):
    paths = _both(tmp_path)
    with pytest.raises(ValueError, match="No trace"):
        list(analyzer.analyze(tmp_path, True))
    _trace(paths[0].parent)
    _trace(paths[0].parent, compressed=True)
    with pytest.raises(ValueError, match="one trace"):
        list(analyzer.analyze(tmp_path, True))
