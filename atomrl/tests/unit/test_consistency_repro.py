# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""examples/DAPO/tools/summarize_consistency.py and repro_consistency.sh (CPU only)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

DAPO = Path(__file__).parents[2] / "examples" / "DAPO"
SCRIPT = DAPO / "tools" / "summarize_consistency.py"
REPRO = DAPO / "repro_consistency.sh"


def _load():
    spec = importlib.util.spec_from_file_location("summarize_consistency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sc = _load()


def _step(step: int, abs_diff: float, gen: float = 10.0, **extra: float) -> str:
    nonzero = 1 if abs_diff else 0
    fields = {
        "mismatch/abs_diff": abs_diff,
        "mismatch/k3_kl": 1e-3 * nonzero,
        "mismatch/chi2_token": 1e-3 * nonzero,
        "mismatch/chi2_seq": nonzero,
        "mismatch/frac_abs_gt_0.1": 0.05 * nonzero,
        "response_length/mean": 800.0,
        "timing_s/gen": gen,
        "timing_s/old_log_prob": 0.3,
        "timing_s/update_actor": 0.7,
        "timing_s/step": 13.0,
        **extra,
    }
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"2026-12-08 01:00:00 [INFO] atomrl.trainer.callbacks: step={step} {body}\n"


def _log(tmp_path: Path, name: str, abs_diffs: list[float], gen: float = 10.0) -> Path:
    path = tmp_path / name
    path.write_text(
        "unrelated line\n"
        + "".join(_step(i, a, gen) for i, a in enumerate(abs_diffs, 1))
    )
    return path


def test_all_zero_steps_pass(tmp_path) -> None:
    arm = sc.summarize(sc.parse_log(_log(tmp_path, "c.log", [0, 0, 0])), seqs=8, gpus=8)
    ok, why = sc.passed(arm, expect_steps=3)
    assert ok, why
    assert arm["nonzero_steps"] == 0
    assert arm["tok_gpu_s"] == pytest.approx(8 * 800 / 10 / 8)


def test_one_nonzero_step_fails(tmp_path) -> None:
    arm = sc.summarize(sc.parse_log(_log(tmp_path, "c.log", [0, 1e-9, 0])), None, 8)
    ok, why = sc.passed(arm)
    assert not ok
    assert "1 of 3" in why


def test_a_zero_abs_diff_with_a_nonzero_other_metric_fails(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text(_step(1, 0.0, **{"mismatch/chi2_token": 2e-6}))
    ok, _ = sc.passed(sc.summarize(sc.parse_log(path), None, 8))
    assert not ok


def test_nan_is_not_zero(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text(_step(1, 0.0, **{"mismatch/k3_kl": float("nan")}))
    ok, _ = sc.passed(sc.summarize(sc.parse_log(path), None, 8))
    assert not ok


def test_missing_metric_is_not_zero(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text("x atomrl.trainer.callbacks: step=1 timing_s/gen=1.0\n")
    ok, why = sc.passed(sc.summarize(sc.parse_log(path), None, 8))
    assert not ok
    assert "absent is not zero" in why


def test_fewer_steps_than_expected_fails(tmp_path) -> None:
    arm = sc.summarize(sc.parse_log(_log(tmp_path, "c.log", [0, 0])), None, 8)
    assert sc.passed(arm, expect_steps=2)[0]
    assert not sc.passed(arm, expect_steps=3)[0]


def test_empty_log_fails(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text("no step lines\n")
    assert not sc.passed(sc.summarize(sc.parse_log(path), None, 8))[0]


def test_a_step_logged_twice_keeps_the_last_line(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text(_step(1, 0.5) + _step(1, 0.0))
    assert sc.parse_log(path)[1]["mismatch/abs_diff"] == 0.0


def test_ansi_colors_do_not_break_parsing(tmp_path) -> None:
    path = tmp_path / "c.log"
    path.write_text(
        _step(1, 0.0).replace("timing_s/gen=10.0", "timing_s/gen=10.0\x1b[0m")
    )
    assert sc.parse_log(path)[1]["timing_s/gen"] == 10.0


def test_warmup_is_left_out_of_timing_only(tmp_path) -> None:
    # step 1 is slow (graph capture); a non-zero first step must still fail the verdict
    path = tmp_path / "c.log"
    path.write_text(
        _step(1, 1e-9, gen=233.0) + _step(2, 0.0, gen=10.0) + _step(3, 0.0, gen=10.0)
    )
    arm = sc.summarize(sc.parse_log(path), seqs=8, gpus=8, warmup=1)
    assert arm["gen"] == pytest.approx(10.0)
    assert arm["timed_steps"] == 2
    assert arm["nonzero_steps"] == 1
    assert not sc.passed(arm)[0]


def test_cli_exit_status(tmp_path) -> None:
    good = _log(tmp_path, "good.log", [0, 0])
    base = _log(tmp_path, "base.log", [0.01, 0.02], gen=12.0)
    bad = _log(tmp_path, "bad.log", [0, 0.01])
    assert sc.main(["--cons", str(good), "--base", str(base), "--seqs", "8"]) == 0
    assert sc.main(["--cons", str(bad)]) == 1
    assert sc.main(["--cons", str(tmp_path / "missing.log")]) == 2


def _repro(*args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(REPRO), *args],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )


def test_repro_script_rejects_bad_options() -> None:
    assert _repro("--model", "70b").returncode == 2
    assert _repro("--shape", "p9g9").returncode == 2
    assert _repro("--steps", "0").returncode == 2
    assert _repro("--bogus").returncode == 2
    assert _repro("--help").returncode == 0


def test_repro_script_runs_both_arms_and_judges_them(tmp_path) -> None:
    """A stub launcher stands in for examples/run.sh: no GPUs, no docker."""
    good = _log(tmp_path, "good.log", [0, 0, 0])
    base = _log(tmp_path, "base.log", [0.01, 0.01, 0.01], gen=12.0)
    bad = _log(tmp_path, "bad.log", [0, 0.01, 0])
    stub = tmp_path / "stub.sh"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do case "$a" in\n'
        "  ATOMRL_CONSISTENT=0) f=$STUB_BASE; arm=base ;;\n"
        "  ATOMRL_CONSISTENT=1) f=$STUB_CONS; arm=cons ;;\n"
        "esac; done\n"
        'echo "   log: $f"\n'
        'echo "$@" > "$STUB_ARGS.$arm"\n'
    )
    env = {
        "RUN_SH": str(stub),
        "STUB_BASE": str(base),
        "STUB_ARGS": str(tmp_path / "a"),
    }

    ok = _repro(
        "--steps", "3", "--out-dir", str(tmp_path / "o1"), STUB_CONS=str(good), **env
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "PASS: consistent arm" in ok.stdout
    assert "rollout throughput" in ok.stdout

    fail = _repro(
        "--steps", "3", "--out-dir", str(tmp_path / "o2"), STUB_CONS=str(bad), **env
    )
    assert fail.returncode == 1, fail.stdout + fail.stderr
    assert "FAIL: consistent arm" in fail.stdout

    # Both arms get the same seed and steps, and differ only in ATOMRL_CONSISTENT.
    base_args = (tmp_path / "a.base").read_text().split()
    cons_args = (tmp_path / "a.cons").read_text().split()
    assert "seed=1234" in base_args and "seed=1234" in cons_args
    assert (
        base_args.count("--steps") == 1
        and base_args[base_args.index("--steps") + 1] == "3"
    )
    assert [a for a in base_args if a != "ATOMRL_CONSISTENT=0"] == [
        a for a in cons_args if a != "ATOMRL_CONSISTENT=1"
    ]


def test_repro_script_reports_a_failed_arm(tmp_path) -> None:
    stub = tmp_path / "stub.sh"
    stub.write_text("#!/usr/bin/env bash\necho launcher failed\nexit 1\n")
    result = _repro("--out-dir", str(tmp_path / "o"), RUN_SH=str(stub))
    assert result.returncode == 3
