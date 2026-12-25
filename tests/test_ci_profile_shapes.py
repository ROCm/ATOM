# SPDX-License-Identifier: MIT
"""CPU-only fixtures for the optional ATOM accuracy profiler."""

import csv
import gzip
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/extract_atom_shapes.py"
spec = importlib.util.spec_from_file_location("extract_atom_shapes", SCRIPT)
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


def write_trace(path, events):
    path.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(path, "wt") as out:
        json.dump({"traceEvents": events}, out)


def event(category, name, **args):
    return {
        "cat": category,
        "name": name,
        "ph": "X",
        "args": args,
        "pid": 2,
        "tid": 3,
        "ts": 10,
        "dur": 1,
    }


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_link_launches_within_one_trace(tmp_path):
    inputs = {"External id": 3, "Input Dims": [[2, 64], [128, 64]]}
    events = [
        event("cpu_op", "aten::mm", **inputs),
        event("hip_runtime", "hipLaunchKernel", correlation=9, **{"External id": 3}),
        event("kernel", "direct", **{"External id": 3}),
        event("kernel", "via_runtime", correlation=9),
        event("kernel", "unrelated", correlation=99),
        event("kernel", "conflicting", correlation=9, **{"External id": 6}),
    ]
    raw = tmp_path / "raw"
    out = tmp_path / "tables"
    write_trace(raw / "rank_0" / "run.json.gz", events)
    extract.run(raw, out, "demo", require_profile=True)
    rows = {r["kernel"]: r for r in read_csv(out / "kernel_inputs.csv")}
    assert rows["direct"]["match"] == "external_id"
    assert rows["via_runtime"]["op_input_dims"] == "[[2,64],[128,64]]"
    assert rows["unrelated"]["cpu_op"] == ""
    assert rows["conflicting"]["match"] == "conflict"
    assert rows["conflicting"]["cpu_op"] == ""
    coverage = read_csv(out / "trace_coverage.csv")[0]
    assert coverage["gpu_kernel_events"] == "4"
    assert coverage["kernels_linked_to_input_dims"] == "2"


@pytest.mark.parametrize("missing", ["kernel", "dims", "runtime"])
def test_incomplete_profiles_keep_tables(tmp_path, missing):
    raw = tmp_path / "raw"
    out = tmp_path / "tables"
    dims = [[]] if missing == "dims" else [[5, 12]]
    events = [event("cpu_op", "aten::linear", **{"Input Dims": dims})]
    if missing != "kernel":
        events.append(event("kernel", "matmul"))
    file = (
        "capture_traces/bs_5_q_1_rank0.json.gz"
        if missing == "runtime"
        else "run.json.gz"
    )
    write_trace(raw / "rank_0" / file, events)
    with pytest.raises(SystemExit, match="Run traces found"):
        extract.run(raw, out, "demo", require_profile=True)
    assert read_csv(out / "trace_coverage.csv")
    assert read_csv(out / "operators.csv")
