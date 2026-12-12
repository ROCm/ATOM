# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for `tools/split_trace_by_regime.py`.

The tool answers "did sharing the GPU with prefill make decode slower", so the
things worth pinning are the ones that would silently give a wrong answer:

- kernels are attributed through the GPU annotation window, not the CPU span.
  A record_function range closes when the LAUNCHES are done; the kernels run
  after it. Timestamp-containment on the CPU span undercounts, and the
  undercount is worst on the busiest steps.
- the GPU projection carries the same `name` as the CPU annotation, so a step
  list that does not exclude it counts every step twice.
- `dummy_decode[` must never be mistaken for `decode[` -- rapidserve emits a
  lot of DP-sync dummies.
- grouping is by GRAPH batch size, since that is what was replayed.
"""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(scope="module")
def tool():
    """Load the standalone script by path.

    `tools/` is not a package, and the script puts its own directory on
    `sys.path` so it can import `parse_trace`. That insert is restored here:
    leaving `tools/` on the path for the rest of the session would let every
    later `import <name>` find a sibling script first, which is the kind of
    cross-test pollution that is miserable to track down.
    """
    import sys

    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(
            "split_trace_by_regime", TOOLS / "split_trace_by_regime.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


def _step(events, *, ext_id, label, cpu_ts, gpu_ts, gpu_dur, kernels):
    """One decode step shaped like kineto output.

    The CPU annotation ends well before the GPU annotation starts: that is the
    launch-vs-execute gap the tool has to bridge, and it is what makes the
    naive CPU-span filter return zero here.
    """
    events.append(
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": label,
            "ts": cpu_ts,
            "dur": 50,
            "args": {"External id": ext_id},
        }
    )
    events.append(
        {
            "ph": "X",
            "cat": "gpu_user_annotation",
            "name": label,  # SAME name as the CPU side, on purpose
            "ts": gpu_ts,
            "dur": gpu_dur,
            "args": {"External id": ext_id},
        }
    )
    for name, k_ts, k_dur, stream in kernels:
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": name,
                "ts": k_ts,
                "dur": k_dur,
                "args": {"stream": stream},
            }
        )


def write_trace(path, steps):
    events = []
    for s in steps:
        _step(events, **s)
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return str(path)


@pytest.fixture
def trace(tmp_path):
    """Two solo steps and two overlapped, same graph bs, near-identical sk.

    Overlap kernels are deliberately slower (mla 400->520) so a correct tool
    reports a gap and a broken one reports none.
    """
    steps = []
    for i, ov in enumerate([0, 0, 1, 1]):
        base = 10_000 + i * 5_000
        gpu = base + 500  # kernels run AFTER the CPU annotation closes
        mla = 400 if ov == 0 else 520
        steps.append(
            dict(
                ext_id=100 + i,
                label=(
                    f"decode[bs=117/128 tok=819 d=117 spec=6 "
                    f"sk={4_000_000 + i * 1000} ov={ov}]"
                ),
                cpu_ts=base,
                gpu_ts=gpu,
                gpu_dur=1_000,
                kernels=[
                    ("aiter::mla_decode_fwd", gpu + 10, mla, 7),
                    ("aiter::fused_moe", gpu + 450, 300, 7),
                ],
            )
        )
    return write_trace(tmp_path / "run.pt.trace.json.gz", steps)


class TestMissingGpuProjection:
    """A step with no GPU annotation must be excluded, not timed at ~0.

    Found on a real whole-run trace: 271 of 2016 steps had no projection,
    concentrated in the solo rows. Falling back to the CPU span -- which
    closes once the launches are done -- gave them ~0 us and ~0 kernels,
    pulling the solo means down and inflating the overlap ratio they were
    being compared against. Silently, and in the direction that flatters the
    conclusion.
    """

    def _trace(self, tmp_path, n_ok, n_missing):
        events = []
        for i in range(n_ok + n_missing):
            base = 10_000 + i * 5_000
            gpu = base + 500
            label = f"decode[bs=8/8 tok=56 d=8 sk=1000 ov=0]"
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": label,
                    "ts": base,
                    "dur": 50,
                    "args": {"External id": i},
                }
            )
            if i < n_ok:  # the rest get no gpu_user_annotation at all
                events.append(
                    {
                        "ph": "X",
                        "cat": "gpu_user_annotation",
                        "name": label,
                        "ts": gpu,
                        "dur": 1000,
                        "args": {"External id": i},
                    }
                )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": "k",
                    "ts": gpu + 10,
                    "dur": 400,
                    "args": {"stream": 7},
                }
            )
        path = tmp_path / "t.pt.trace.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump({"traceEvents": events}, f)
        return str(path)

    def test_unprojected_steps_are_excluded_not_averaged_in(self, tool, tmp_path):
        groups, _, skipped = tool.collect([self._trace(tmp_path, n_ok=3, n_missing=5)])
        assert len(groups[("0", 8)]) == 3, "only the projected steps are rows"
        assert skipped[("0", 8)] == 5
        # Every surviving row is a real measurement, not a zero.
        assert all(r["sum_us"] == 400 for r in groups[("0", 8)])

    def test_exclusions_are_reported(self, tool, tmp_path, capsys):
        tool.main([self._trace(tmp_path, n_ok=2, n_missing=4)])
        out = capsys.readouterr().out
        assert "4 step(s) excluded" in out

    def test_nothing_reported_when_all_steps_project(self, tool, tmp_path, capsys):
        tool.main([self._trace(tmp_path, n_ok=3, n_missing=0)])
        assert "excluded" not in capsys.readouterr().out


class TestGrouping:
    def test_splits_solo_from_overlap(self, tool, trace):
        groups, _, _ = tool.collect([trace])
        assert sorted(groups) == [("0", 128), ("1", 128)]
        assert len(groups[("0", 128)]) == 2
        assert len(groups[("1", 128)]) == 2

    def test_gpu_projection_is_not_counted_as_a_second_step(self, tool, trace):
        """The GPU annotation shares the CPU one's name; only one is a step."""
        groups, _, _ = tool.collect([trace])
        assert sum(len(v) for v in groups.values()) == 4  # not 8

    def test_groups_by_graph_bs_not_scheduled_bs(self, tool, tmp_path):
        # Two steps, different scheduled bs, SAME replayed graph -> one group.
        steps = [
            dict(
                ext_id=1,
                label="decode[bs=117/128 tok=819 d=117 ov=0]",
                cpu_ts=1000,
                gpu_ts=1500,
                gpu_dur=500,
                kernels=[("k", 1510, 100, 7)],
            ),
            dict(
                ext_id=2,
                label="decode[bs=124/128 tok=868 d=124 ov=0]",
                cpu_ts=3000,
                gpu_ts=3500,
                gpu_dur=500,
                kernels=[("k", 3510, 100, 7)],
            ),
        ]
        groups, _, _ = tool.collect([write_trace(tmp_path / "t.json.gz", steps)])
        assert list(groups) == [("0", 128)]
        assert len(groups[("0", 128)]) == 2

    def test_dummy_steps_are_excluded(self, tool, tmp_path):
        steps = [
            dict(
                ext_id=1,
                label="dummy_decode[bs=1/8 tok=7 d=1]",
                cpu_ts=1000,
                gpu_ts=1500,
                gpu_dur=100,
                kernels=[("k", 1510, 50, 7)],
            ),
            dict(
                ext_id=2,
                label="decode[bs=8/8 tok=56 d=8 ov=1]",
                cpu_ts=3000,
                gpu_ts=3500,
                gpu_dur=100,
                kernels=[("k", 3510, 50, 7)],
            ),
        ]
        groups, _, _ = tool.collect([write_trace(tmp_path / "t.json.gz", steps)])
        assert list(groups) == [("1", 8)]


class TestKernelAttribution:
    def test_kernels_after_the_cpu_span_are_still_attributed(self, tool, trace):
        """The regression that matters.

        Every kernel in the fixture starts after its CPU annotation has closed.
        Attributing by CPU-span containment yields 0 us for every step; the GPU
        annotation window yields the real total.
        """
        groups, _, _ = tool.collect([trace])
        for rows in groups.values():
            for row in rows:
                assert row["kernels"] == 2
                assert row["sum_us"] > 0

    def test_overlapped_steps_are_measurably_slower(self, tool, trace):
        groups, _, _ = tool.collect([trace])
        solo = tool.mean([r["sum_us"] for r in groups[("0", 128)]])
        overlap = tool.mean([r["sum_us"] for r in groups[("1", 128)]])
        assert overlap - solo == pytest.approx(120)  # 520 - 400

    def test_per_kernel_totals_name_the_slower_kernel(self, tool, trace):
        _, kernel_us, _ = tool.collect([trace])
        solo = kernel_us[("0", 128)]["aiter::mla_decode_fwd"]
        overlap = kernel_us[("1", 128)]["aiter::mla_decode_fwd"]
        assert overlap > solo
        # fused_moe was identical in both regimes; it must not look guilty.
        assert (
            kernel_us[("0", 128)]["aiter::fused_moe"]
            == kernel_us[("1", 128)]["aiter::fused_moe"]
        )


class TestFieldParsing:
    """The label's field names are suffixes of each other."""

    def test_sk_is_not_read_out_of_sqsk(self, tool, tmp_path):
        """Regression: a bare `sk=(\\d+)` matches inside `sqsk=`.

        ATOM_ENABLE_DETAILED_ANNOTATION emits `sqsq= sqsk= sk=` in that order,
        so the wrong pattern returns the attention product -- four orders of
        magnitude above the KV sum -- in the column used to decide whether two
        regimes are comparable. It is wrong silently: the number is plausible.
        """
        steps = [
            dict(
                ext_id=1,
                label=(
                    "decode[bs=117/128 tok=819 d=117 "
                    "sqsq=4683 sqsk=28000000000 sk=4000000 ov=0]"
                ),
                cpu_ts=1000,
                gpu_ts=1500,
                gpu_dur=500,
                kernels=[("k", 1510, 100, 7)],
            )
        ]
        groups, _, _ = tool.collect([write_trace(tmp_path / "t.json.gz", steps)])
        assert groups[("0", 128)][0]["sk"] == 4_000_000

    def test_graph_bs_survives_neighbouring_fields(self, tool):
        assert tool.graph_bs("decode[bs=117/128 tok=819 sqsk=1 sk=2 ov=1]") == 128
        assert tool.graph_bs("decode[bs=128 tok=896 d=128 ov=0]") == 128
        assert tool.graph_bs("decode[]") == -1


class TestBusyTime:
    def test_concurrent_kernels_counted_once_in_busy_twice_in_sum(self, tool):
        # Two 100us kernels fully overlapping on different streams.
        kernels = [
            {"ts": 0, "dur": 100},
            {"ts": 0, "dur": 100},
        ]
        assert tool.busy_time(kernels) == 100
        assert sum(k["dur"] for k in kernels) == 200

    def test_disjoint_kernels_sum(self, tool):
        assert tool.busy_time([{"ts": 0, "dur": 50}, {"ts": 200, "dur": 50}]) == 100

    def test_partial_overlap_merges(self, tool):
        assert tool.busy_time([{"ts": 0, "dur": 100}, {"ts": 50, "dur": 100}]) == 150

    def test_empty(self, tool):
        assert tool.busy_time([]) == 0


class TestReporting:
    def test_runs_end_to_end(self, tool, trace, capsys):
        assert tool.main([trace, "--top", "2"]) == 0
        out = capsys.readouterr().out
        assert "solo" in out and "overlap" in out
        assert "aiter::mla_decode_fwd" in out

    def test_missing_sk_is_called_out(self, tool, tmp_path, capsys):
        steps = [
            dict(
                ext_id=1,
                label="decode[bs=8/8 tok=8 d=8 ov=0]",  # no sk=
                cpu_ts=1000,
                gpu_ts=1500,
                gpu_dur=100,
                kernels=[("k", 1510, 50, 7)],
            )
        ]
        tool.main([write_trace(tmp_path / "t.json.gz", steps)])
        assert "ATOM_ENABLE_DETAILED_ANNOTATION" in capsys.readouterr().out

    def test_unstamped_steps_are_called_out(self, tool, tmp_path, capsys):
        steps = [
            dict(
                ext_id=1,
                label="decode[bs=8/8 tok=8 d=8]",  # no ov=
                cpu_ts=1000,
                gpu_ts=1500,
                gpu_dur=100,
                kernels=[("k", 1510, 50, 7)],
            )
        ]
        tool.main([write_trace(tmp_path / "t.json.gz", steps)])
        assert "no ov= field" in capsys.readouterr().out

    def test_empty_trace_reports_rather_than_crashing(self, tool, tmp_path, capsys):
        path = tmp_path / "empty.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump({"traceEvents": []}, f)
        assert tool.main([str(path)]) == 1
        assert "No real decode" in capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
