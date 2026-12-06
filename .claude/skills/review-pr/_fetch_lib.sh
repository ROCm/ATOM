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

# Whether the PR's head still merges into the merge target: git's own three-way merge of
# the two commits (`merge-tree --write-tree`), whose exit code is the answer -- 0 clean,
# 1 conflicted, anything else no answer. No working tree is read and no diff is applied,
# so a binary file, a rename or the checkout this runs in cannot change it, and a live
# review and a replay ask the same question. The fact goes to applies.json (run_one.sh
# and the reviewer read it there), with the merged tree git wrote when the merge is
# clean (`merged_tree`, the first field of its -z output: triage.py symbols resolves
# the PR's imports in it); its words, printed, are applies.txt.
applies_check() {  # reads WORK PROJECT_ROOT BASE_SHA HEAD_SHA MERGE_SHA
  local rc=0 merged=0
  if [ -n "${MERGE_SHA:-}" ] \
     && git -C "$PROJECT_ROOT" merge-base --is-ancestor "$MERGE_SHA" "$BASE_SHA" 2>/dev/null; then
    merged=1
  fi
  # git also exits 1 when it cannot read a commit, so both are shown to be commits first;
  # one that is not is no answer (2).
  : > "$WORK/merge_tree.out"
  if git -C "$PROJECT_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>"$WORK/merge_tree.err" \
     && git -C "$PROJECT_ROOT" cat-file -e "${HEAD_SHA}^{commit}" 2>"$WORK/merge_tree.err"; then
    git -C "$PROJECT_ROOT" merge-tree --write-tree --name-only --no-messages -z \
      "$BASE_SHA" "$HEAD_SHA" > "$WORK/merge_tree.out" 2>"$WORK/merge_tree.err" || rc=$?
  else
    rc=2
  fi
  python3 -c '
import json, subprocess, sys
base, head, rc, merge, merged, out, root = sys.argv[1:8]
tree = None
if rc == "0":
    first = open(out, "rb").read().split(b"\0")[0].decode()
    kind = subprocess.run(["git", "-C", root, "cat-file", "-t", "--end-of-options", first],
                          capture_output=True, text=True, check=False).stdout.strip()
    tree = first if kind == "tree" else None
facts = {"base": base, "head": head, "applies": {"0": True, "1": False}.get(rc),
         "git_rc": int(rc), "merge_commit": merge or None, "merged_into_base": merged == "1",
         "merged_tree": tree}
print(json.dumps(facts))' "$BASE_SHA" "$HEAD_SHA" "$rc" "${MERGE_SHA:-}" "$merged" \
    "$WORK/merge_tree.out" "$PROJECT_ROOT" > "$WORK/applies.json"
  case "$rc" in
    0) echo "APPLIES: the PR's head $HEAD_SHA merges cleanly into merge target $BASE_SHA (git merge-tree)" ;;
    1) echo "STALE: the PR's head $HEAD_SHA conflicts with merge target $BASE_SHA (git merge-tree) -- the PR needs a rebase,"
       echo "  and any CI result on it describes a tree that has moved. git merge-tree --name-only (the merged tree, then each conflicted path):"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
    *) echo "UNKNOWN: git could not merge $HEAD_SHA into $BASE_SHA (exit $rc); whether the PR needs a rebase is not known:"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
  esac
  if [ "$merged" = 1 ]; then
    echo "  This PR is already merged, via $MERGE_SHA, and $BASE_SHA is downstream of that merge"
    echo "  commit: merge-target/ is checked out AFTER this PR's own merge, not at its base -- do"
    echo "  not use it to judge what this PR changed. The pre-PR state is the merge commit's"
    echo "  first parent: git -C $PROJECT_ROOT show ${MERGE_SHA}^:<path>"
  fi
  rm -f "$WORK/merge_tree.out" "$WORK/merge_tree.err"
}

# The PR's files as they are at its head, under $WORK/head, for the agents to read: each
# the blob git holds (_scope.py head-images), written whole, so a tree is never rebuilt
# path by path from a list that also holds what the head deleted, nothing the PR's
# .gitattributes or the runner's config says converts it, and a symbolic link is a file
# holding its target. A path with no blob at head fails the fetch; no list from git
# leaves $WORK/head empty, and says so.
head_images() {  # reads WORK SKILLS_ROOT
  mkdir -p "$WORK/head"
  local rc=0
  python3 "$SKILLS_ROOT/review-pr/_scope.py" head-images "$WORK" "$WORK/head" || rc=$?
  case "$rc" in
    0) ;;
    1) echo "note: git could not name the PR's files; no head images for the agents" >&2 ;;
    *) echo "head images could not be written (exit $rc)" >&2; return 1 ;;
  esac
}

# triage.py's artifacts, from git's facts alone -- scope.json, applies.json and the blobs
# of the PR's commits: rules.txt and rules.json (the families and rules derived for the
# PR's files), rules_expanded.txt (those rules' bodies from rules.md) and symbols.txt
# (the PR's new imports, resolved in the merged tree). pr.diff is no input of any of
# them (triage_test.py: unreadable, or garbage, every artifact is the same).
triage_artifacts() {  # reads WORK SKILLS_ROOT PR_TITLE; after applies_check
  local t="$SKILLS_ROOT/review-pr/triage.py"
  "$t" rules "$PR_TITLE" "$WORK/rules.json" "$WORK/scope.json" | tee "$WORK/rules.txt"
  if ! "$t" expand "$WORK/rules.json" "$SKILLS_ROOT/review-pr/rules.md" > "$WORK/rules_expanded.txt"; then
    echo "rule bodies could not be expanded; rules.md has drifted from the deriver" >&2
    return 1
  fi
  "$t" symbols "$WORK/scope.json" "$WORK/applies.json" | tee "$WORK/symbols.txt"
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
