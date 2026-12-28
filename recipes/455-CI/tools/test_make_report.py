"""End-to-end tests of make_report.py: one report per session."""

import csv
import json
import ntpath
import posixpath
import re

import pytest
from ci455_data import (
    ACCURACY_COLUMNS,
    FOLLOWUP_COLUMNS,
    PENDING_COLUMNS,
    PERF_COLUMNS,
)
from make_report import _rel, main


@pytest.fixture
def ci(tmp_path):
    """A 455-CI data dir laid out as in the repo (recipes/455-CI); a session's
    result lands next to it, in ../result (recipes/result)."""
    d = tmp_path / "455-CI"
    d.mkdir()
    return d


def result(ci, tag):
    return ci.parent / "result" / f"{tag}-result.md"


CJK = "[\u4e00-\u9fff]"


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="")
        w.writeheader()
        w.writerows(rows)


def perf(
    date,
    conc,
    tput,
    status="ok",
    error="",
    scenario="endpoint",
    model="kimi-k3",
    image_date=None,
    tpot="",
):
    return {
        "image_date": image_date or date,
        "test_date": date,
        "scenario": scenario,
        "model": model,
        "gpus": "8",
        "parallel": "tp8dcp8",
        "concurrency": str(conc),
        "status": status,
        "tok_s_per_gpu": tput,
        "interactivity": "50" if tput and scenario == "endpoint" else "",
        "tpot_mean_ms": tpot,
        "error": error,
    }


def acc(date, score, scenario="endpoint", model="kimi-k3", image_date=None):
    return {
        "image_date": image_date or date,
        "test_date": date,
        "scenario": scenario,
        "model": model,
        "status": "ok",
        "gsm8k": score,
        "gsm8k_strict": score,
    }


def image_json(run, digest):
    run.mkdir(parents=True, exist_ok=True)
    (run / "image.json").write_text(
        json.dumps(
            {
                "image": "rocm/fw-bringup-mlperf:gfx1250-atom-ci455-20261114",
                "digest": digest,
                "base_image": "rocm/fw-bringup-mlperf:gfx1250-atom-20261113",
                "atom": {"commit": "a" * 40, "date": "2026-11-14", "title": "t"},
                "aiter": {"commit": "b" * 40, "date": "2026-11-14", "title": "u"},
                "dependency_changes": ["flydsl 0.4.1 -> 0.5.0"],
            }
        )
    )


def test_a_saturday_report_is_one_file_with_the_summary_then_the_details(
    ci,
):
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [
            perf("2026-11-07", 4, "100"),
            perf("2026-11-07", 64, "1000"),
            perf("2026-11-14", 4, "104"),
            perf(
                "2026-11-14",
                64,
                "",
                status="fail",
                error="RuntimeError: HIP error: out of memory",
            ),
        ],
    )
    write_csv(
        ci / "accuracy.csv",
        ACCURACY_COLUMNS,
        [acc("2026-11-07", "0.95"), acc("2026-11-14", "0.95")],
    )
    run = ci / "runs" / "20261114"
    image_json(run, "sha256:abc")
    (run / "kimi-k3").mkdir()
    (run / "kimi-k3" / "error.log").write_text(
        "Traceback (most recent call last):\nRuntimeError: HIP error: out of memory\n"
    )

    main(["--date", "2026-11-14", "--data-dir", str(ci)])

    assert [p.name for p in (ci.parent / "result").iterdir()] == ["20261114-result.md"]
    report = result(ci, "20261114").read_text()
    summary, details = report.split("\n## Details\n")
    assert summary.startswith("# 2026-11-14 MI455 Workload Weekly Status Report\n")
    assert "## Summary" not in summary and "## Lowlights" in summary and "❌" in summary
    assert "| Kimi-K3 (2.8T) | MLPerf Endpoint | 1,000 | N/A | N/A |" in summary
    assert "base" not in summary.split("## Lowlights")[0].lower()
    assert "| Test date | 2026-11-14 |" in details and "sha256:abc" in details
    assert "Base image" not in details and "Dependency" not in details
    assert (
        "Traceback" in details
        and "../455-CI/runs/20261114/charts/perf-endpoint.png" in details
    )
    assert "| Kimi-K3 (2.8T) | tp8dcp8 | 4 |" in details
    assert not re.search(r"\s@[\w-]", summary) and "please" not in summary
    assert not re.search(CJK, report)


def test_a_wednesday_report_covers_its_own_session_on_its_own_image(ci):
    g = {"scenario": "8k1k", "model": "glm-5.2"}
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [
            perf(
                "2026-11-14", 64, "1000"
            ),  # Saturday's endpoint session: not in this report
            perf("2026-11-11", 64, "12000", tpot="30", **g),
            perf("2026-11-18", 64, "12300", tpot="30", **g),
        ],
    )
    image_json(ci / "runs" / "20261118", "sha256:wednesday")

    main(["--date", "2026-11-18", "--data-dir", str(ci)])

    assert [p.name for p in (ci.parent / "result").iterdir()] == ["20261118-result.md"]
    report = result(ci, "20261118").read_text()
    assert report.startswith("# 2026-11-18 MI455 Workload Weekly Status Report\n")
    assert "| GLM-5.2 | 8K/1K | 12,000 | 12,300 | +2.5% |" in report
    assert "MLPerf Endpoint" not in report
    assert (
        "| Model | Scenario | 2026-11-11 (tok/s/GPU) | 2026-11-18 (tok/s/GPU) | Delta | % of target | Unmerged optimization PRs | GSM8K delta |"
        in report
    )
    assert "sha256:wednesday" in report and "| Test date | 2026-11-18 |" in report
    assert "../455-CI/runs/20261118/charts/perf-8k1k.png" in report


def test_a_mock_report_says_example_at_the_top(ci):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 4, "100")])
    main(["--date", "2026-11-14", "--data-dir", str(ci), "--mock"])
    head = result(ci, "20261114").read_text().splitlines()[:4]
    assert any("EXAMPLE" in line for line in head)


def test_the_console_ends_with_the_report_path(ci, capsys):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "1000")])
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    last = capsys.readouterr().out.rstrip().splitlines()[-1]
    assert last == f"Report: {result(ci, '20261114')}"


def test_a_model_left_untested_by_a_machine_failure_is_not_news(ci):
    # Kimi-K3 failed on 11-07; on 11-14 its node went down before it ran, so it
    # has no rows (455-CI-guide.md §3.6): no failure, no recovery, only dashes.
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [
            perf("2026-10-31", 64, "1000"),
            perf("2026-11-07", 64, "", status="fail", error="RuntimeError: x"),
            perf("2026-11-14", 64, "1500", model="deepseek-r1"),
        ],
    )
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    report = result(ci, "20261114").read_text()
    assert "Kimi-K3" not in report.split("## Results")[0]
    assert "| Kimi-K3 (2.8T) | MLPerf Endpoint | 1,000 | — | — | — |" in report


def test_follow_ups_reach_the_lowlights_and_a_problem_without_one_is_flagged(
    ci, capsys
):
    r1 = {"model": "deepseek-r1"}
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [
            perf("2026-11-07", 64, "1000"),
            perf("2026-11-14", 64, "", status="fail", error="RuntimeError: x"),
            perf("2026-11-07", 64, "1000", **r1),
            perf("2026-11-14", 64, "800", **r1),
        ],
    )
    write_csv(
        ci / "followups.csv",
        FOLLOWUP_COLUMNS,
        [
            {
                "test_date": "2026-11-14",
                "model": "kimi-k3",
                "action": "repro",
                "link": "runs/20261114/kimi-k3/repro.md",
            }
        ],
    )
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    report = result(ci, "20261114").read_text()
    assert (
        "No fix yet; [reproducer](../455-CI/runs/20261114/kimi-k3/repro.md)" in report
    )
    assert "@owner_tbd" not in report
    out = capsys.readouterr().out
    assert "| Model | What happened | Cause | Fix |" in out  # the draft is the table
    assert "| 🔴 DeepSeek R1 | throughput down 20.0% | — | — |" in out
    assert "no follow-up" in out
    assert out.rstrip().splitlines()[-1].startswith("Report: ")


QWEN38_PRS = (
    "https://github.com/ROCm/ATOM/pull/3225 https://github.com/ROCm/aiter/pull/7847"
)


def qwen38_failure(ci):
    q = {"scenario": "8k1k", "model": "qwen-3.8-flash"}
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [
            perf("2026-11-11", 64, "26000", tpot="16", **q),
            perf("2026-11-18", 64, "", status="fail", error="RuntimeError: x", **q),
        ],
    )
    write_csv(
        ci / "pending_fixes.csv",
        PENDING_COLUMNS,
        [
            {
                "model": "qwen-3.8-flash",
                "prs": QWEN38_PRS,
                "note": "gfx1250 fixes",
                "since": "2026-11-13",
            }
        ],
    )


def test_a_failure_with_a_known_unmerged_fix_gets_a_ready_follow_up_row(ci, capsys):
    qwen38_failure(ci)
    main(["--date", "2026-11-18", "--data-dir", str(ci)])
    out = capsys.readouterr().out
    assert "ROCm/ATOM#3225 + ROCm/aiter#7847" in out
    assert f"2026-11-18,qwen-3.8-flash,open_pr,{QWEN38_PRS},," in out


def test_the_known_fix_is_not_suggested_once_a_follow_up_is_recorded(ci, capsys):
    qwen38_failure(ci)
    write_csv(
        ci / "followups.csv",
        FOLLOWUP_COLUMNS,
        [
            {
                "test_date": "2026-11-18",
                "model": "qwen-3.8-flash",
                "action": "open_pr",
                "link": QWEN38_PRS,
            }
        ],
    )
    main(["--date", "2026-11-18", "--data-dir", str(ci)])
    out = capsys.readouterr().out
    assert "pending_fixes.csv" not in out and "no follow-up" not in out
    report = result(ci, "20261118").read_text()
    assert (
        "+ [ROCm/aiter#7847](https://github.com/ROCm/aiter/pull/7847) (open)" in report
    )


def test_the_findings_of_the_session_sit_between_the_summary_and_the_details(ci):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "1000")])
    run = ci / "runs" / "20261114"
    run.mkdir(parents=True)
    (run / "findings.md").write_text("- The K3 server took 41 min to start (JIT).\n")
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    text = result(ci, "20261114").read_text()
    summary, rest = text.split("\n## Findings\n")
    findings, _details = rest.split("\n## Details\n")
    assert "## Results" in summary
    assert "- The K3 server took 41 min to start (JIT)." in findings


def test_a_session_without_findings_says_so(ci):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "1000")])
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    assert "\n## Findings\n\nNone recorded.\n" in result(ci, "20261114").read_text()


def test_out_writes_the_result_elsewhere_with_links_from_there(ci):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "1000")])
    out = ci.parent / "elsewhere" / "example.md"
    main(["--date", "2026-11-14", "--data-dir", str(ci), "--out", str(out)])
    assert "../455-CI/runs/20261114/charts/perf-endpoint.png" in out.read_text()
    assert not (ci.parent / "result").exists()


def test_a_failure_lists_its_recorded_commands_servers_first_then_gsm8k_then_bench(ci):
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [perf("2026-11-14", 64, "", status="fail", error="RuntimeError: x")],
    )
    k3 = ci / "runs" / "20261114" / "kimi-k3"
    k3.mkdir(parents=True)
    for name in (
        "bench_cmd.sh",
        "server_cmd_node1.sh",
        "gsm8k_cmd.sh",
        "server_cmd_node0.sh",
        "notes.sh",
    ):
        (k3 / name).write_text(f"echo {name}\n")
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    failures = result(ci, "20261114").read_text().split("\n### Failures\n")[1]
    shown = re.findall(r"^`([\w.]+\.sh)`:$", failures, re.MULTILINE)
    assert shown == [
        "server_cmd_node0.sh",
        "server_cmd_node1.sh",
        "gsm8k_cmd.sh",
        "bench_cmd.sh",
    ]


def test_a_known_good_gsm8k_from_the_baseline_file_flags_a_low_first_result(ci, capsys):
    q = {"scenario": "8k1k", "model": "minimax-m3"}
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "12389", **q)])
    write_csv(ci / "accuracy.csv", ACCURACY_COLUMNS, [acc("2026-11-14", "0.8726", **q)])
    (ci / "accuracy_baseline.csv").write_text(
        "model,baseline,source\nminimax-m3,0.9469,recipes/MiniMax-M3.md (main)\n"
    )
    main(["--date", "2026-11-14", "--data-dir", str(ci)])
    text = result(ci, "20261114").read_text()
    assert (
        "| 🔴 MiniMax-M3 | GSM8K 87.3%, 7.4 points below the known-good 94.7% |" in text
    )
    assert "MiniMax-M3 (428B) is a problem in the lowlights" in capsys.readouterr().out


def test_the_target_file_puts_each_point_against_its_target(ci):
    write_csv(
        ci / "perf.csv",
        PERF_COLUMNS,
        [perf("2026-11-21", 4, "14.29"), perf("2026-11-21", 64, "39.90")],
    )
    write_csv(ci / "accuracy.csv", ACCURACY_COLUMNS, [acc("2026-11-21", "0.963")])
    (ci / "perf_target.csv").write_text(
        "model,scenario,concurrency,tok_s_per_gpu,source\n"
        "kimi-k3,endpoint,64,250,given 2026-11-23\n"
    )
    main(["--date", "2026-11-21", "--data-dir", str(ci)])
    text = result(ci, "20261121").read_text()
    assert (
        "| Kimi-K3 (2.8T) | MLPerf Endpoint | — | 39.9 | first | 16.0% of 250 |" in text
    )
    assert "| Kimi-K3 (2.8T) | tp8dcp8 | 4 | 14.3 | first | — |" in text
    assert "| Kimi-K3 (2.8T) | tp8dcp8 | 64 | 39.9 | first | 16.0% of 250 |" in text


def test_the_results_list_a_models_unmerged_optimizations_and_only_the_gsm8k_change(
    ci,
):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-21", 64, "39.90")])
    write_csv(
        ci / "accuracy.csv",
        ACCURACY_COLUMNS,
        [acc("2026-11-18", "0.963"), acc("2026-11-21", "0.963")],
    )
    (ci / "pending_optimizations.csv").write_text(
        "model,link,label,note\n"
        "kimi-k3,https://github.com/ROCm/ATOM/pull/2942,,prefill as token graphs\n"
        "kimi-k3,https://github.com/demonsan/aiter/tree/qkv-proj-fusion/x,"
        "aiter-qkv-proj-fusion,a branch without a PR\n"
    )
    main(["--date", "2026-11-21", "--data-dir", str(ci)])
    text = result(ci, "20261121").read_text()
    assert (
        "| Kimi-K3 (2.8T) | MLPerf Endpoint | — | 39.9 | first | — | "
        "[ATOM-2942](https://github.com/ROCm/ATOM/pull/2942), "
        "[aiter-qkv-proj-fusion](https://github.com/demonsan/aiter/tree/qkv-proj-fusion/x)"
        " | 0.0 pts |" in text
    )


def test_a_wednesday_gsm8k_session_reports_accuracy_only(ci):
    write_csv(ci / "perf.csv", PERF_COLUMNS, [perf("2026-11-14", 64, "1000")])
    write_csv(
        ci / "accuracy.csv",
        ACCURACY_COLUMNS,
        [acc("2026-11-14", "0.95"), acc("2026-11-18", "0.88")],
    )
    main(["--date", "2026-11-18", "--data-dir", str(ci)])
    text = result(ci, "20261118").read_text()
    assert "| Model | 2026-11-14 (GSM8K) | 2026-11-18 (GSM8K) | Delta |" in text
    assert "| Kimi-K3 (2.8T) | 95.0% | 88.0% | 🔴 −7.0 pts |" in text
    assert "### Performance" not in text and "tok/s/GPU" not in text


def test_link_targets_are_slash_separated_whatever_the_host():
    win = _rel(
        ntpath.join("C:" + ntpath.sep, "ci", "455-CI", "runs", "20261114", "charts"),
        ntpath.join("C:" + ntpath.sep, "ci", "result"),
        osp=ntpath,
    )
    posix = _rel("/ci/455-CI/runs/20261114/charts", "/ci/result", osp=posixpath)
    assert win == posix == "../455-CI/runs/20261114/charts"
