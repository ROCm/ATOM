# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# fetch.sh's parts that _replay_test.sh drives, as functions: fetch.sh sources this
# file and calls them; the test sources it and calls the same functions. Each reads
# and sets fetch.sh's globals (WORK, PROJECT_ROOT, SKILLS_ROOT, ...).

# The replay's repository, $WORK/repo, holding only what ATOM_REVIEW_HEAD and
# AS_OF_BASE reach, with the skill as it ships and REVIEW.md copied in; from here on
# PROJECT_ROOT names it.
replay_repo() {
  REAL_ROOT="$PROJECT_ROOT"
  R="$WORK/repo"
  TMP_REF="refs/review-pr-replay/${WORK##*/}"
  git -C "$REAL_ROOT" update-ref "$TMP_REF/head" "$ATOM_REVIEW_HEAD"
  git -C "$REAL_ROOT" update-ref "$TMP_REF/base" "$AS_OF_BASE"
  # No reflog: a fetch's entry names the repository it came from, the real checkout.
  git init -q "$R"
  git -C "$R" config core.logAllRefUpdates false
  if ! git -C "$R" fetch -q --no-tags --no-write-fetch-head "$REAL_ROOT" \
       "$TMP_REF/head:refs/heads/replay-head" "$TMP_REF/base:refs/heads/replay-base"; then
    git -C "$REAL_ROOT" update-ref -d "$TMP_REF/head"; git -C "$REAL_ROOT" update-ref -d "$TMP_REF/base"
    echo "cannot build the replay's repository in $R" >&2; exit 1
  fi
  git -C "$REAL_ROOT" update-ref -d "$TMP_REF/head"
  git -C "$REAL_ROOT" update-ref -d "$TMP_REF/base"
  git -C "$R" checkout -q --detach replay-base
  rm -rf "$R/.claude/skills/review-pr"
  python3 "$SKILLS_ROOT/review-pr/_asof.py" ship "$SKILLS_ROOT/review-pr" \
    "$R/.claude/skills/review-pr"
  cp "$REAL_ROOT/REVIEW.md" "$R/REVIEW.md"
  PROJECT_ROOT="$R"
}

# GitHub's file list for the PR into pr_files.jsonl, whole or not at all; none at a
# historical head, where GitHub's list is the current head's.
pr_file_list() {
  if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then
    :  # a replay compares git with pr.diff alone: GitHub's list is the current head's
  elif gh api --paginate "repos/$REPO/pulls/$PR/files" \
       --jq '.[] | {filename,status,additions,deletions}' > "$WORK/pr_files.part"; then
    mv "$WORK/pr_files.part" "$WORK/pr_files.jsonl"
  else
    rm -f "$WORK/pr_files.part"
    echo "note: GitHub's file list was not fetched whole; the Scope line will say so" >&2
  fi
}
