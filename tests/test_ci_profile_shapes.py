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


def test_b1_probe_uses_one_fixed_request(monkeypatch):
    probe_spec = importlib.util.spec_from_file_location(
        "probe", SCRIPT.with_name("probe_shapes.py")
    )
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)
    calls = []

    def call(path, body=None):
        calls.append(path)
        if path == "/v1/models":
            return {"data": [{"id": "V4.1"}]}
        if path == "/v1/completions":
            assert len(body["prompt"]) == 8192 and all(
                type(x) is int for x in body["prompt"]
            )
            assert body["max_tokens"] == 1024 and body["ignore_eos"]
            return {
                "usage": {"prompt_tokens": 8192, "completion_tokens": 1024},
                "choices": [{}],
            }

    monkeypatch.setenv("ATOM_8K1K_PROBE", "true")
    monkeypatch.setenv("V41_B1_SPLIT", "true")
    monkeypatch.setattr(probe, "call", call)
    probe.probe()
    assert calls == ["/v1/models", "/start_profile", "/v1/completions", "/stop_profile"]


def test_split_trace_across_files_and_ranks(tmp_path):
    raw, tables = tmp_path / "raw", tmp_path / "tables"
    kv = {"External id": 1, "Input Dims": [[6, 16, 512]]}
    common = [
        event("cpu_op", "aiter::mla", **kv),
        event("kernel", "mla", **{"External id": 1}),
    ]
    prefill = [event("user_annotation", "prefill[bs=1 tok=8192/8192]"), *common]
    decode = [
        event("user_annotation", "eager_decode[bs=1 tok=6 ctx=8198]"),
        event("user_annotation", "propose_dspark[bs=1/1 T=5]"),
        event("user_annotation", "sparse_attn_v41_paged_2src"),
        *common,
    ]
    for i in range(4):
        write_trace(raw / f"rank_{i}/a.json.gz", prefill)
        write_trace(raw / f"rank_{i}/b.json.gz", decode)
    extract.run(raw, tables, "DSpark", require_profile=True, verify_v41_b1=True)
    rows = read_csv(tables / "v41_b1_check.csv")
    assert len(rows) == 4 and all(
        row["files"] == "2" and row["linked_dims"] == "2" for row in rows
    )
    write_trace(raw / "rank_3/b.json.gz", [*decode, event("kernel", "atom::v41_layer")])
    with pytest.raises(SystemExit, match="rank_3"):
        extract.run(raw, tables, "DSpark", require_profile=True, verify_v41_b1=True)
    assert read_csv(tables / "v41_b1_check.csv")[-1]["mono"] == "1"


@pytest.mark.parametrize(
    "cat,name,key",
    [
        ("kernel", "fused_norm_rope_attn_rope_cast_h16_kernel", "fused_attention"),
        ("user_annotation", "decode[bs=2 tok=12 d=2 spec=5]", "wrong_bs"),
        ("user_annotation", "decode[bs=1 tok=1 d=1]", "wrong_width"),
        ("user_annotation", "eager_decode[bs=1 tok=1 ctx=8193]", "wrong_width"),
        ("user_annotation", "propose_dspark[bs=1/1 T=3]", "wrong_width"),
        ("cuda_runtime", "hipGraphLaunch", "graph_replay"),
    ],
)
def test_split_rejects_other_execution_paths(cat, name, key):
    stats = extract.Counter()
    extract.check_v41_events([event(cat, name)], stats)
    assert stats[key] == 1
