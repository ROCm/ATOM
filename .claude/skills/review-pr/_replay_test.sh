#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Run fetch.sh's REAL replay-repo block (bytes extracted by its markers) on a checkout that
# has a later main, a later branch, tags (one on the replayed base, which a fetch would
# follow), a FETCH_HEAD, eval cases, tests and archived reports, and assert the repository
# the agents get holds only what the replayed head and the base tip of that time reach,
# the skill as it ships, and nothing that names the checkout it came from.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
g() { git -C "$1" -c user.name=t -c user.email=t@t "${@:2}"; }
P="$T/proj"; mkdir -p "$P/.claude/skills"
g "$P" init -q -b main
echo base > "$P/a.py"; echo "# review" > "$P/REVIEW.md"; g "$P" add -A; g "$P" commit -q -m base
BASE=$(g "$P" rev-parse HEAD)
g "$P" checkout -q -b pr; echo head >> "$P/a.py"; g "$P" commit -q -am head; HEAD=$(g "$P" rev-parse HEAD)
g "$P" checkout -q main; echo later >> "$P/a.py"; g "$P" commit -q -am "the later fix"
LATER=$(g "$P" rev-parse HEAD)
g "$P" checkout -q -b fix-branch; echo answer > "$P/b.py"; g "$P" add -A; g "$P" commit -q -m answer
ANSWER=$(g "$P" rev-parse HEAD)
g "$P" checkout -q main; g "$P" tag v9 "$LATER"; g "$P" tag v1 "$BASE"
printf '%s\t\tbranch main\n' "$LATER" > "$P/.git/FETCH_HEAD"
mkdir -p "$P/.claude/skills/review-pr/evals"
cp "$S/SKILL.md" "$S/_asof.py" "$S/_scope.py" "$S/_panel.py" "$S/_identity.py" "$S/_panel_test.py" \
  "$P/.claude/skills/review-pr/"
echo key > "$P/.claude/skills/review-pr/evals/cases.yaml"
mkdir -p "$P/.claude/skills/review-pr/reports/PR-1"; echo verdict > "$P/.claude/skills/review-pr/reports/PR-1/card.md"
WORK="$T/review-pr-abc123"; mkdir -p "$WORK"
{ echo 'set -euo pipefail'
  printf 'PROJECT_ROOT=%s\nSKILLS_ROOT=%s\nWORK=%s\nATOM_REVIEW_HEAD=%s\nAS_OF_BASE=%s\n' \
    "$P" "$P/.claude/skills" "$WORK" "$HEAD" "$BASE"
  sed -n '/# >>> replay-repo/,/# <<< replay-repo/p' "$S/fetch.sh"
  echo 'echo "ROOT=$PROJECT_ROOT"'
} > "$T/block.sh"
out=$(bash "$T/block.sh" 2>&1)
R="$WORK/repo"
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; fi
}
check "every later git command works in the replay's repository" "$out" "ROOT=$R"
check "the replayed head is there" "$(g "$R" cat-file -t "$HEAD" 2>&1)" "commit"
check "the base tip of that time is there" "$(g "$R" cat-file -t "$BASE" 2>&1)" "commit"
check "today's main is not" "$(g "$R" cat-file -t "$LATER" >/dev/null 2>&1; echo $?)" "128"
check "a later branch is not" "$(g "$R" cat-file -t "$ANSWER" >/dev/null 2>&1; echo $?)" "128"
check "no remote" "$(g "$R" remote | wc -l)" "0"
check "no tag" "$(g "$R" tag | wc -l)" "0"
check "no FETCH_HEAD" "$([ -e "$R/.git/FETCH_HEAD" ] && echo yes || echo no)" "no"
check "only the two refs" "$(g "$R" for-each-ref --format='%(refname)' | tr '\n' ' ')" \
  "refs/heads/replay-base refs/heads/replay-head "
check "every object reachable from them, and nothing else" \
  "$(g "$R" cat-file --batch-all-objects --batch-check | wc -l | tr -d ' ')" \
  "$(g "$P" rev-list --objects "$HEAD" "$BASE" | wc -l | tr -d ' ')"
check "the temporary refs are gone from the checkout" \
  "$(g "$P" for-each-ref refs/review-pr-replay | wc -l)" "0"
check "the skill is copied in" "$([ -f "$R/.claude/skills/review-pr/SKILL.md" ] && echo yes)" "yes"
check "its eval cases are not" "$([ -e "$R/.claude/skills/review-pr/evals" ] && echo yes || echo no)" "no"
check "nor its tests, which may name a case" \
  "$([ -e "$R/.claude/skills/review-pr/_panel_test.py" ] && echo yes || echo no)" "no"
check "nor its archived reports" "$([ -e "$R/.claude/skills/review-pr/reports" ] && echo yes || echo no)" "no"
check "nothing in its .git names the checkout (no reflog, no remote, no FETCH_HEAD)" \
  "$(grep -rlF "$P" "$R/.git" | wc -l | tr -d ' ')" "0"
check "REVIEW.md is copied in" "$(cat "$R/REVIEW.md")" "# review"
# GitHub's file list is the PR's current head's: a replay neither asks for it nor has one,
# while a live review does.
files_of() {  # <ATOM_REVIEW_HEAD or ''> -> whether gh was asked and pr_files.jsonl written
  local w; w=$(mktemp -d "$T/fl.XXXX")
  { echo 'set -euo pipefail'
    printf 'WORK=%s\nREPO=o/r\nPR=1\nATOM_REVIEW_HEAD=%s\n' "$w" "$1"
    printf 'gh() { echo asked >> %s/gh; echo "{}"; }\n' "$w"
    sed -n '/# >>> file-list/,/# <<< file-list/p' "$S/fetch.sh"
  } | bash
  echo "gh:$([ -e "$w/gh" ] && echo asked || echo no) list:$([ -e "$w/pr_files.jsonl" ] && echo yes || echo no)"
}
check "a replay asks GitHub for no file list" "$(files_of "$HEAD")" "gh:no list:no"
check "a live review does" "$(files_of '')" "gh:asked list:yes"
rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || echo "FAILED"
