# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import json
import re

import pytest

from tools.analyze_ep_load import analyze


def _dump(directory):
    for rank in range(4):
        meta = {
            "rank": rank,
            "ep_size": 4,
            "layers": [
                {
                    "layer_id": 6,
                    "top_k": 8,
                    "expert_ids": list(range(rank * 64, (rank + 1) * 64)),
                }
            ],
        }
        (directory / f"rank_{rank}").mkdir()
        with (directory / f"rank_{rank}" / "ep_load_1.jsonl").open("w") as f:
            print(json.dumps(meta), file=f)
            for fid in range(2):
                active = (0, 1, 3, 4)[rank]
                record = {
                    "forward_id": fid,
                    "prefill": 1 - fid,
                    "decode": fid,
                    "tokens": 2 - fid,
                    "counts": [[2 - fid] * active + [0] * (64 - active)],
                }
                print(json.dumps(record), file=f)


def test_load_and_partial_trace(tmp_path):
    _dump(tmp_path)
    rows = list(analyze(tmp_path))
    assert len(rows) == 8
    assert rows[0]["hottest_expert"] is None
    assert rows[3]["max_over_mean"] == 2
    assert rows[3]["hottest_expert"] == 192
    assert rows[3]["active_experts"] == 4
    assert rows[3]["routes"] == 8
    assert rows[7]["phase"] == "decode"
    assert rows[7]["routes"] == 4

    # Only the second forward was traced. Its kernels execute *after* the
    # CPU span and share one graph launch correlation.
    events = []
    for cat, ts, name in [
        (
            "user_annotation",
            0,
            "ATOM::forward tokens=1 prefill=0 decode=1 ep_load_id=1",
        ),
        ("cuda_runtime", 1, "hipGraphLaunch"),
        ("kernel", 7, "_ep_load_count"),
        ("kernel", 10, "moe_gemm_1"),
        ("kernel", 13, "moe_gemm_2"),
    ]:
        events.append(
            {
                "ph": "X",
                "cat": cat,
                "tid": 0,
                "ts": ts,
                "dur": 2,
                "name": name,
                "args": {"correlation": 42},
            }
        )
    path = tmp_path / "rank_0" / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    joined = list(analyze(tmp_path, True, re.compile("moe_gemm")))
    assert joined[4]["kernel_us"] == 4
    assert joined[4]["kernel_count"] == 2
    assert all(r["kernel_us"] is None for i, r in enumerate(joined) if i != 4)
    path.write_text(path.read_text().replace("tokens=1", "tokens=2"))
    with pytest.raises(ValueError, match="Trace batch mismatch"):
        list(analyze(tmp_path, True))
    events.pop(2)
    path.write_text(json.dumps({"traceEvents": events}))
    with pytest.raises(ValueError, match="incomplete layer markers"):
        list(analyze(tmp_path, True, re.compile("moe_gemm")))


def test_reject_inconsistent_dumps(tmp_path):
    _dump(tmp_path)
    path = tmp_path / "rank_3" / "ep_load_1.jsonl"
    lines = path.read_text().splitlines()
    bad = json.loads(lines[1])
    bad["counts"][0][0] += 1
    lines[1] = json.dumps(bad)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Route total"):
        list(analyze(tmp_path))
    path.unlink()
    with pytest.raises(ValueError, match="one dump per EP rank"):
        list(analyze(tmp_path))
