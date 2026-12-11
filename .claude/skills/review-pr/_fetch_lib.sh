# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# fetch.sh's parts, as functions: fetch.sh sources this file and calls them. Each reads
# and sets fetch.sh's globals (WORK, PROJECT_ROOT, SKILLS_ROOT, ...).

# The value at <key>... in the JSON file <file>, "" when it is null or absent.
json_at() {  # <file> <key>...
  python3 -c '
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = (v or {}).get(k)
print(v or "")' "$@"
}

# The issue GitHub links as closed by the PR (closingIssuesReferences): number, title, body.
linked_issue() {  # reads REPO PR
  gh api graphql -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        closingIssuesReferences(first: 1) { nodes { number title body } } } } }' \
    --jq '.data.repository.pullRequest.closingIssuesReferences.nodes[0] | select(.) | {number, title, body}'
}

# The run's attribute source into ATTR_SOURCE, as _scope.py decides it for every git call
# whose answer .gitattributes can change (_scope.attr_source: the merge base of
# pr_meta.json's base and head); empty when git cannot name it.
attr_source() {  # reads WORK PROJECT_ROOT SKILLS_ROOT; sets ATTR_SOURCE
  ATTR_SOURCE=$(python3 "$SKILLS_ROOT/review-pr/_scope.py" attr-source "$WORK" "$PROJECT_ROOT") \
    || ATTR_SOURCE=""
}

# git in the project with the attributes of ATTR_SOURCE, never the checkout's: every
# attribute-sensitive git call here goes through it.
git_attr() {  # reads PROJECT_ROOT ATTR_SOURCE
  git -C "$PROJECT_ROOT" --attr-source="${ATTR_SOURCE:?no attribute source: run attr_source}" "$@"
}

# pr.diff: git's diff from the merge base of
# pr_meta.json's base and head to that head, every binary change in it, at the merge
# base's attributes (_scope.pr_diff). git has no line cap; an empty diff fails, and so
# does one git cannot make, with git's reason.
merge_base_diff() {  # reads WORK PROJECT_ROOT SKILLS_ROOT; writes $WORK/pr.diff
  python3 "$SKILLS_ROOT/review-pr/_scope.py" pr-diff "$WORK" "$PROJECT_ROOT" > "$WORK/pr.diff" \
    || { echo "git could not make the PR's diff (the line above says why)" >&2; return 1; }
  [ -s "$WORK/pr.diff" ] || { echo "no diff between the merge base and the head" >&2; return 1; }
}

# Whether <sha> is a commit here, fetched by its sha from the PR's repository if not.
has_commit() {  # reads PROJECT_ROOT REPO_URL; <sha>
  [ -n "$1" ] || return 1
  git -C "$PROJECT_ROOT" cat-file -e "${1}^{commit}" 2>/dev/null \
    || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$1" 2>/dev/null
}

# Whether GitHub associates commit <sha> with this PR (its commits/{sha}/pulls); fails,
# never answers no, when GitHub cannot be asked.
of_this_pr() {  # reads REPO PR; <sha>
  local prs
  prs=$(gh api "repos/$REPO/commits/$1/pulls" --jq '.[].number') || return 2
  grep -qx "$PR" <<<"$prs"
}

# An open PR's base branch tip. PR metadata's base OID can remain the historical merge
# base after main advances, so it is not sufficient for stale merge-simulation
# detection. A base branch whose tip lookup fails (deleted or renamed): the recorded base
# OID, historical, so staleness cannot be judged from it -- said, and it beats no run.
# Prints the commit, a space, and which one it is, as merge_target does.
base_tip() {  # reads WORK REPO PR
  local ref path tip
  ref=$(json_at "$WORK/pr_meta.json" baseRefName)
  path=$(python3 -c \
    'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$ref")
  tip=$(gh api "repos/$REPO/branches/$path" --jq .commit.sha 2>/dev/null) || tip=
  if [ -n "$tip" ]; then
    echo "$tip the base branch's tip"; return 0
  fi
  tip=$(json_at "$WORK/pr_meta.json" baseRefOid)
  grep -qE '^[0-9a-f]{7,40}$' <<<"$tip" || {
    echo "no base commit for PR #$PR: branch '$ref' has no tip and the metadata" >&2
    echo "  carries no baseRefOid" >&2; return 1; }
  echo "NOTE: '$ref' has no tip (deleted/renamed); using recorded base $tip" >&2
  echo "$tip the base GitHub recorded for this PR, its branch having no tip (historical: staleness cannot be judged)"
}

# The merge target: the base as the PR left it, so nothing after the PR leaks into the
# review. An open PR merges into its base branch's tip (base_tip). A merged one merged into
# the base just below its own commits: a merge commit's first parent; for a squash or
# rebase merge (one parent), the first commit down the base line GitHub does not
# associate with this PR (the squash commit is one such, a rebase one per PR commit:
# no comparison of patches, which a change on main near a PR hunk alters). A closed one
# is the base GitHub last recorded for it (baseRefOid), never updated after the close.
# The merge commit is asked of GitHub here and held nowhere: it came after the PR, and
# no file of the run names it (pr_meta.json asks for neither it nor mergedAt).
# Prints the commit, a space, and which one it is; fails when it cannot be known.
merge_target() {  # reads WORK PROJECT_ROOT REPO_URL REPO PR
  local state merge at rc
  state=$(json_at "$WORK/pr_meta.json" state)
  case "$state" in
    MERGED)
      merge=$(gh pr view "$PR" --repo "$REPO" --json mergeCommit --jq '.mergeCommit.oid // empty') \
        || return 1
      has_commit "$merge" || return 1
      at=$(git -C "$PROJECT_ROOT" rev-parse --verify -q "${merge}^1") || return 1
      if ! git -C "$PROJECT_ROOT" rev-parse --verify -q "${merge}^2" >/dev/null; then
        while :; do
          rc=0; of_this_pr "$at" || rc=$?
          [ "$rc" -eq 0 ] || { [ "$rc" -eq 1 ] && break; return 1; }
          at=$(git -C "$PROJECT_ROOT" rev-parse --verify -q "${at}^1") || return 1
        done
      fi
      echo "$at the base as this PR merged, below its merge commit" ;;
    CLOSED)
      at=$(json_at "$WORK/pr_meta.json" baseRefOid)
      has_commit "$at" || return 1
      echo "$at the base GitHub recorded for this PR when it was closed" ;;
    *)
      base_tip ;;
  esac
}

# Whether the PR's head still merges into the merge target: git's own three-way merge of
# the two commits (`merge-tree --write-tree`), whose exit code is the answer -- 0 clean,
# 1 conflicted, anything else no answer. No working tree is read and no diff is applied,
# and the merge drivers come from the merge base's .gitattributes (git_attr), never the
# checkout's (a PR's own `merge=union` there would make a conflicting head merge cleanly):
# a binary file, a rename or the checkout this runs in cannot change it. No attribute source is no answer. The fact goes to
# applies.json (the reviewer reads it there), with the merged tree git wrote
# when the merge is
# clean (`merged_tree`, the first field of its -z output: triage.py symbols resolves
# the PR's imports in it); its words, printed, are applies.txt.
applies_check() {  # reads WORK PROJECT_ROOT BASE_SHA HEAD_SHA ATTR_SOURCE
  local rc=0
  # git also exits 1 when it cannot read a commit, so both are shown to be commits first;
  # one that is not is no answer (2).
  : > "$WORK/merge_tree.out"
  if [ -z "${ATTR_SOURCE:-}" ]; then
    echo "no attribute source (the PR's merge base) is known" > "$WORK/merge_tree.err"; rc=2
  elif git -C "$PROJECT_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>"$WORK/merge_tree.err" \
     && git -C "$PROJECT_ROOT" cat-file -e "${HEAD_SHA}^{commit}" 2>"$WORK/merge_tree.err"; then
    git_attr merge-tree --write-tree --name-only --no-messages -z \
      "$BASE_SHA" "$HEAD_SHA" > "$WORK/merge_tree.out" 2>"$WORK/merge_tree.err" || rc=$?
  else
    rc=2
  fi
  python3 -c '
import json, subprocess, sys
base, head, rc, out, root = sys.argv[1:6]
tree = None
if rc == "0":
    first = open(out, "rb").read().split(b"\0")[0].decode()
    kind = subprocess.run(["git", "-C", root, "cat-file", "-t", "--end-of-options", first],
                          capture_output=True, text=True, check=False).stdout.strip()
    tree = first if kind == "tree" else None
facts = {"base": base, "head": head, "applies": {"0": True, "1": False}.get(rc),
         "git_rc": int(rc), "merged_tree": tree}
print(json.dumps(facts))' "$BASE_SHA" "$HEAD_SHA" "$rc" \
    "$WORK/merge_tree.out" "$PROJECT_ROOT" > "$WORK/applies.json"
  case "$rc" in
    0) echo "APPLIES: the PR's head $HEAD_SHA merges cleanly into merge target $BASE_SHA (git merge-tree)" ;;
    1) echo "STALE: the PR's head $HEAD_SHA conflicts with merge target $BASE_SHA (git merge-tree) -- the PR needs a rebase,"
       echo "  and any CI result on it describes a tree that has moved. git merge-tree --name-only (the merged tree, then each conflicted path):"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
    *) echo "UNKNOWN: git could not merge $HEAD_SHA into $BASE_SHA (exit $rc); whether the PR needs a rebase is not known:"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
  esac
  rm -f "$WORK/merge_tree.out" "$WORK/merge_tree.err"
}

# The PR's files as they are at its head, under $WORK/head, for the agents to read: each
# the blob git holds (_scope.py head-images), written whole, so a tree is never rebuilt
# path by path from a list that also holds what the head deleted, nothing the PR's
# .gitattributes or the checkout's config says converts it, and a symbolic link is a file
# holding its target. A path with no blob at head fails the fetch; no list from git
# leaves $WORK/head empty, and says so.
head_images() {  # reads WORK SKILLS_ROOT
  mkdir -p "$WORK/head"
  local rc=0
  python3 "$SKILLS_ROOT/review-pr/_scope.py" head-images "$WORK" "$WORK/head" || rc=$?
  case "$rc" in
    0) ;;
    4) echo "note: git could not name the PR's files; no head images for the agents" >&2 ;;
    *) echo "head images could not be written (exit $rc)" >&2; return 1 ;;
  esac
}

# triage.py's artifacts, from git's facts alone -- scope.json, applies.json and the blobs
# of the PR's commits: rules.txt and rules.json (the families and rules derived for the
# PR's files), rules_expanded.txt (those rules' bodies from _rules_data.py) and symbols.txt
# (the PR's new imports, resolved in the merged tree). pr.diff is no input of any of
# them (triage_test.py: unreadable, or garbage, every artifact is the same).
triage_artifacts() {  # reads WORK SKILLS_ROOT; after applies_check
  local t="$SKILLS_ROOT/review-pr/triage.py"
  "$t" rules "$WORK/rules.json" "$WORK/scope.json" | tee "$WORK/rules.txt"
  if ! "$t" expand "$WORK/rules.json" > "$WORK/rules_expanded.txt"; then
    echo "rule bodies could not be expanded; _rules_data.py has drifted from the deriver" >&2
    return 1
  fi
  "$t" symbols "$WORK/scope.json" "$WORK/applies.json" | tee "$WORK/symbols.txt"
}

# The reviews from GraphQL, which says whether a review's body was edited after it was
# submitted and by whom (lastEditedAt, editor; the REST API says neither). _scope.py
# counts the rounds from the reviewer's own reviews alone (author, commit and body); the
# newest one's block holds the open findings, and an edited body holds none. The pages are
# saved as GitHub sent them, one JSON array of pages (--slurp); _scope.py maps them to
# reviews.jsonl (rows_from_graphql), and a page that is not the reviews connection, or a
# last page with a next one, stops the run. Then the inline comments, from the REST API,
# into review_comments.json (inline_comments prints them).
pr_reviews() {  # reads WORK SKILLS_ROOT REPO PR
  gh api graphql --paginate --slurp -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        reviews(first: 100, after: $endCursor) {
          pageInfo { hasNextPage endCursor }
          nodes { id author { login } commit { oid } submittedAt state body
                  lastEditedAt editor { login } url } } } } }' \
    > "$WORK/reviews_graphql.json"
  python3 "$SKILLS_ROOT/review-pr/_scope.py" reviews "$WORK"
  gh api --paginate "repos/$REPO/pulls/$PR/comments" --jq '.[]' \
    | python3 -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin if l.strip()]))' \
    > "$WORK/review_comments.json"
}

# The inline comments, appended to comments.txt, every one whole, a bot's among them,
# headed by its author's login (_scope.inline_lines).
inline_comments() {  # reads WORK SKILLS_ROOT
  python3 "$SKILLS_ROOT/review-pr/_scope.py" inline "$WORK" >> "$WORK/comments.txt"
}
