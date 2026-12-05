# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""check_prompts.py's eval guard, on a skill written here: every form of a case that the
replay would hand its agents is refused, wherever it ships; what does not ship (tests,
evals/) may name a case; responses are not cases; a case with no PR number is refused,
never a crash."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_prompts

pytest.importorskip("yaml")

CASES = """\
misses:
  - pr: 4321
    head: 0abcdef12345
    at: atom/x/core.py:77
    bug: drops an argument main's caller passes at tests/test_core.py:12
    class: K3
    confirmed: fixed in the PR by 9876543fedcb; 1234567890ab is the base tip
clean:
  - pr: 4400
    head: fedcba987654
    confirmed: merged as 5555aaaa66
responses:
  - pr: 999
    response: fixed
"""


def skill(tmp_path, extra=None, cases=CASES):
    root = tmp_path / "repo"
    s = root / ".claude" / "skills" / "review-pr"
    (s / "evals").mkdir(parents=True)
    (s / "prompts").mkdir()
    (s / "evals" / "cases.yaml").write_text(cases, encoding="utf-8")
    (s / "rules.md").write_text("K3: read every caller.\nSee ATOM#999.\n", "utf-8")
    (s / "prompts" / "worker.md").write_text("finder\n", encoding="utf-8")
    (s / "_panel_test.py").write_text("# case 4321 at 0abcdef1\n", encoding="utf-8")
    (s / "evals" / "README.md").write_text("ATOM#4321 core.py:77\n", encoding="utf-8")
    (root / "REVIEW.md").write_text("# review\n", encoding="utf-8")
    for rel, text in (extra or {}).items():
        (root / rel).write_text(text, encoding="utf-8")
    return s, root / "REVIEW.md"


def refused(tmp_path, capsys, **kw):
    s, review = skill(tmp_path, **kw)
    rc = check_prompts.check_evals_held_out(s, review)
    return rc, capsys.readouterr().out


def test_a_clean_skill_passes_and_what_does_not_ship_may_name_a_case(tmp_path, capsys):
    rc, out = refused(tmp_path, capsys)
    assert rc == 0, out


RULES = ".claude/skills/review-pr/rules.md"


@pytest.mark.parametrize(
    "leak",
    [
        "Real example: ATOM#4321.",
        "see PR 4321",
        "PR#4321 broke it",
        "https://github.com/ROCm/ATOM/pull/4321",
        "https://github.com/ROCm/ATOM/issues/4321",
        "the head 0abcdef",
        "0abcdef12345678901234567890abcdef1234567",
        "fixed by 9876543",
        "the base tip 1234567890",
        "merged as 5555aaaa",
        "look at atom/x/core.py:77",
        "core.py:77 is where",
        "the caller at test_core.py:12",
        "clean PR #4400",
    ],
)
def test_every_form_of_a_case_in_what_ships_is_refused(tmp_path, capsys, leak):
    rc, out = refused(tmp_path, capsys, extra={RULES: f"K3.\n{leak}\n"})
    assert rc == 1 and "eval cases are named" in out, out


@pytest.mark.parametrize(
    "where",
    [
        ".claude/skills/review-pr/prompts/worker.md",
        ".claude/skills/review-pr/fetch.sh",
        ".claude/skills/review-pr/_panel.py",
        "REVIEW.md",
    ],
)
def test_every_file_the_replay_copies_is_scanned(tmp_path, capsys, where):
    rc, _ = refused(tmp_path, capsys, extra={where: "fixed in ATOM#4321\n"})
    assert rc == 1


@pytest.mark.parametrize("text", ["PR 43210", "#43210", "abcdef0 is fine", "x.py:77"])
def test_what_only_looks_like_a_case_is_not_refused(tmp_path, capsys, text):
    rc, out = refused(tmp_path, capsys, extra={RULES: text + "\n"})
    assert rc == 0, out


def test_a_case_without_a_pr_number_is_refused_not_a_crash(tmp_path, capsys):
    cases = CASES.replace("  - pr: 4400\n", "  - title: no number\n")
    rc, out = refused(tmp_path, capsys, cases=cases)
    assert rc == 1 and "clean[1] has no PR number" in out
