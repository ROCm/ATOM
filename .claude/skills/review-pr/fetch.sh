#!/usr/bin/env bash
# Step 1 + 1b of the review-pr skill: fetch a PR and write every artifact the later steps read.
#
# usage: fetch.sh <PR|owner/repo#N> [owner/repo]
# Everything it prints is meant to be read. It ends by printing the scratch dir; every later
# step of the skill names artifacts inside it.

set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/_fetch_lib.sh"   # replay_repo, merge_base_diff, pr_file_list, attr_source, applies_check, ...

# Per-invocation scratch dir, so two reviews running at once never share a pr.diff. The
# caller may make it and name it (REVIEW_WORK, a directory it just made: run_one.sh), so it
# knows where the run is without reading this script's output; else it is made here.
if [ -n "${REVIEW_WORK:-}" ]; then
  WORK="$REVIEW_WORK"
  [ -d "$WORK" ] || { echo "REVIEW_WORK=$WORK is not a directory" >&2; exit 1; }
else
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
fi
PROJECT_ROOT=$(git rev-parse --show-toplevel) || {
  echo "review-pr must run inside the repository that owns .claude/skills" >&2
  exit 1
}
SKILLS_ROOT="$PROJECT_ROOT/.claude/skills"

PR=$1  # PR number from skill argument
# Second argument, or a PR given as owner/repo#N, selects the repository. FlyDSL kernels
# are reviewed from their own repo, so this must not be hard-coded to aiter.
REPO="${2:-ROCm/ATOM}"
case "$1" in
  */*#*)
    REPO="${1%#*}"
    PR="${1##*#}"
    ;;
esac

# Every git fetch below names this URL, never the remote called `origin`: a clone whose
# origin is a fork resolves `origin refs/pull/N/head` against the fork's pull refs.
REPO_URL="https://github.com/$REPO"

# Full metadata
gh pr view "$PR" --repo "$REPO" \
  --json title,body,number,labels,files,author,reviews,comments,baseRefName,baseRefOid,headRefOid,state,mergedAt,mergeCommit \
  > "$WORK/pr_meta.json"

# The reviews (reviews.jsonl) and the inline comments (review_comments.json): pr_reviews.
pr_reviews

# The base branch, by name, for the API path of its tip (a replay's, below, and today's).
BASE_REF=$(json_at "$WORK/pr_meta.json" baseRefName)
BASE_REF_PATH=$(python3 -c \
  'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' \
  "$BASE_REF")

# An explicit head (ATOM_REVIEW_HEAD=<full sha>): review the PR as it was at that commit,
# e.g. an eval case's historical head, with nothing dated after it (_asof.py: reviews,
# comments, title, body, state, and the base tip of that time -- the last first-parent
# commit of the base branch's tip dated at or before the head's commit time, which must
# not contain the PR's own merge commit). pr_meta.json names that head as headRefOid and
# carries `asOf`; GitHub's current head is not kept. pr.diff is git's diff from the merge
# base. GitHub's file list is for the current head, so it is not fetched, and the Scope
# line compares git with pr.diff alone, and says so. The API's raw records -- renames,
# body edits, comment edit times, the linked issue -- are dated after the head too: they
# go to a directory outside WORK that _asof.py reads and this script removes, so no agent
# is handed them.
if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then
  printf '%s\n' "$ATOM_REVIEW_HEAD" | grep -qE '^[0-9a-f]{40}$' || {
    echo "ATOM_REVIEW_HEAD must be a full 40-hex commit sha, not '$ATOM_REVIEW_HEAD'" >&2
    exit 1; }
  RAW=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-raw-XXXXXX")
  # Gone however this script ends -- a failed step's exit included.
  trap 'rm -rf "$RAW"' EXIT
  BASE_TIP=$(gh api "repos/$REPO/branches/$BASE_REF_PATH" --jq .commit.sha) \
    || { echo "cannot read the tip of PR #$PR's base branch '$BASE_REF'" >&2; exit 1; }
  MERGED=$(json_at "$WORK/pr_meta.json" mergeCommit oid)
  for c in "$ATOM_REVIEW_HEAD" "$BASE_TIP" ${MERGED:+"$MERGED"}; do
    git -C "$PROJECT_ROOT" cat-file -e "${c}^{commit}" 2>/dev/null \
      || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$c" \
      || { echo "cannot fetch $c from $REPO_URL" >&2; exit 1; }
  done
  gh api --paginate "repos/$REPO/issues/$PR/timeline" \
    --jq '.[] | select(.event == "renamed") | {created_at, rename}' > "$RAW/renames.jsonl" \
    || { echo "cannot read PR #$PR's timeline, so not its title at that head" >&2; exit 1; }
  gh api graphql -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        body userContentEdits(first: 100) { totalCount nodes { createdAt diff } } } } }' \
    > "$RAW/body_edits.json" 2>/dev/null || rm -f "$RAW/body_edits.json"
  gh api --paginate "repos/$REPO/issues/$PR/comments" --jq '.[] | {node_id, updated_at}' \
    > "$RAW/issue_comments.jsonl" \
    || { echo "cannot read when PR #$PR's comments were last edited" >&2; exit 1; }
  linked_issue '. // {}' > "$RAW/issue_raw.json" \
    || { echo "cannot read PR #$PR's linked issue" >&2; exit 1; }
  ISSUE=$(json_at "$RAW/issue_raw.json" number)
  : > "$RAW/issue_renames.jsonl"
  if [ -n "$ISSUE" ]; then
    gh api --paginate "repos/$REPO/issues/$ISSUE/timeline" \
      --jq '.[] | select(.event == "renamed") | {created_at, rename}' \
      > "$RAW/issue_renames.jsonl" \
      || { echo "cannot read issue #$ISSUE's timeline, so not its title at that head" >&2; exit 1; }
  fi
  python3 "$SKILLS_ROOT/review-pr/_asof.py" rewrite "$WORK" "$RAW" "$ATOM_REVIEW_HEAD" \
    "$PROJECT_ROOT" "$BASE_TIP" || exit 1
  AS_OF_BASE=$(json_at "$WORK/pr_meta.json" baseRefOid)
  # From here on every git command, and every agent (run_one.sh), works in a repository
  # holding only what the head and the base tip of that time reach (and, fetched below,
  # the heads the kept reviews read): a fresh `git init`, fetched from two temporary refs,
  # with no remote, no tags and no FETCH_HEAD. The reviewer under test -- this skill as
  # it ships, without its eval cases, tests and reports (_asof.shipped), and REVIEW.md --
  # is copied in.
  replay_repo
  echo "replay: agents work in $R (the objects of $ATOM_REVIEW_HEAD, $AS_OF_BASE and the heads of the reviews kept)"
fi

# Current base branch tip. PR metadata's base OID can remain the historical merge base after
# main advances, so it is not sufficient for stale merge-simulation detection. A merged
# PR's base is often a deleted branch whose tip lookup 404s: then the recorded base OID,
# historical, so staleness cannot be judged from it -- said, and it beats no run.
if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then
  # Today's tip would hand a replay callers that landed after its head (_asof.py).
  printf '%s\n' "$AS_OF_BASE" > "$WORK/base_head.txt"
elif ! gh api "repos/$REPO/branches/$BASE_REF_PATH" --jq .commit.sha \
     > "$WORK/base_head.txt" 2>/dev/null || [ ! -s "$WORK/base_head.txt" ]; then
  json_at "$WORK/pr_meta.json" baseRefOid > "$WORK/base_head.txt" 2>/dev/null || true
  # grep, not `[ -s ]`: a missing baseRefOid prints an empty line, and "\n" is not empty.
  grep -qE '^[0-9a-f]{7,40}$' "$WORK/base_head.txt" || {
    echo "no base commit for PR #$PR: branch '$BASE_REF' has no tip and the metadata" >&2
    echo "  carries no baseRefOid; nothing downstream could be trusted" >&2; exit 1; }
  echo "NOTE: '$BASE_REF' has no tip (deleted/renamed); using recorded base" >&2
  echo "  $(cat "$WORK/base_head.txt") -- historical, so staleness cannot be judged" >&2
fi

# Linked issue: the one GitHub itself links as closed by this PR (closingIssuesReferences),
# not a pattern over the body. A replay took it as of its head above (_asof.py).
if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then
  linked_issue 'select(.) | {number, title, body}' > "$WORK/pr_issue.json" 2>/dev/null || true
  [ -s "$WORK/pr_issue.json" ] || rm -f "$WORK/pr_issue.json"
fi

# Prior reviewer comments (top-level), and below the inline ones: comments.txt, where a
# headless finder reads them (it never sees this script's output).
python3 -c "
import json,sys
d = json.load(sys.stdin)
for r in d.get('reviews',[]):
    b = (r.get('body','') or '').strip()
    if b: print(f'[REVIEW {r[\"author\"][\"login\"]}] {b[:200]}')
for c in d.get('comments',[]):
    b = (c.get('body','') or '').strip()
    if b: print(f'[COMMENT {c[\"author\"][\"login\"]}] {b[:200]}')
" < "$WORK/pr_meta.json" > "$WORK/comments.txt"

# The PR head's objects, for the index-width scan, head_images and triage.py, which read
# the head's blobs. A replay's repository already holds its head, and must not gain today's.
if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then
  git -C "$PROJECT_ROOT" fetch -q "$REPO_URL" "refs/pull/$PR/head" 2>/dev/null || \
    echo "note: could not fetch the PR head; the index-width scan will report unscanned files" >&2
fi

# Both SHAs, defined once here so every later step names the same two commits.
BASE_SHA=$(cat "$WORK/base_head.txt")
HEAD_SHA=$(json_at "$WORK/pr_meta.json" headRefOid)

# The Scope line's facts: GitHub's own file list for the PR, the base it diffs against,
# and pr.diff's sha256. _scope.py compares them with git at Step 8 and writes the card's
# Scope line itself. A missing list or commit makes that line `unverified`, never `full`;
# so does a list cut short -- a page that failed is no file list, not a shorter one.
pr_file_list
# Every commit the round needs: the PR's base and head (the metadata's, which the ref
# fetched above may have moved past), and each head a review on it read (the last one
# this skill reviewed is the old end of this round's range-diff).
python3 -c '
import json, sys
meta = json.load(open(sys.argv[1]))
rows = [json.loads(r) for r in open(sys.argv[2]) if r.strip()]
oids = [meta.get("baseRefOid"), meta.get("headRefOid")] + [r.get("commit_id") for r in rows]
print("\n".join(sorted({o for o in oids if o})))' "$WORK/pr_meta.json" "$WORK/reviews.jsonl" \
  | while IFS= read -r oid; do
      git -C "$PROJECT_ROOT" cat-file -e "${oid}^{commit}" 2>/dev/null \
        || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$oid" 2>/dev/null || true
    done
# pr.diff: git's, from the merge base to the head (merge_base_diff), for a live review and
# a replay alike; GitHub's diff stops at 20000 lines, git's has no cap.
merge_base_diff
python3 "$SKILLS_ROOT/review-pr/_scope.py" record "$WORK" "$PROJECT_ROOT"
# The head's CI runs (ci/runs.json) and each failed run's failed-step log (ci/failed-<id>.log,
# its last 200 kB), for K5: the agents hold no GitHub token, so the runner's gh fetches them.
mkdir -p "$WORK/ci"
if gh run list --repo "$REPO" --commit "$HEAD_SHA" --limit 100 \
     --json databaseId,workflowName,name,status,conclusion,url > "$WORK/ci/runs.json"; then
  python3 -c 'import json, sys; print("\n".join(str(r["databaseId"]) for r in json.load(open(sys.argv[1])) if r["conclusion"] == "failure"))' \
    "$WORK/ci/runs.json" | while IFS= read -r id; do
      gh run view "$id" --repo "$REPO" --log-failed 2>&1 | tail -c 200000 > "$WORK/ci/failed-$id.log" || true
    done
else
  echo "note: the head's CI runs could not be listed; ci/ is empty" >&2
fi

# Mechanical pre-filter for rule D9 (index x stride with no 64-bit widening), run here so
# its candidate list is in context before the rule pass: an AST pass over scope.json's
# files, each read as git holds it at the PR's head and at the merge base. A file whose
# head blob git cannot give is NOT SCANNED, never silently dropped.
if ! "$SKILLS_ROOT/review-pr/scan_index_width.py" --scope "$WORK/scope.json" \
     | tee "$WORK/index_width_scan.txt"; then
  echo "required index-width scan failed; do not report an empty candidate list" >&2
  exit 1
fi

# Whether this PR needs runtime evidence at all, and what could carry it: validation.txt and
# validation_requirement.json, from scope.json's files by _atom_triage.kind, the one classifier.
python3 "$SKILLS_ROOT/review-pr/_atom_triage.py" validation "$WORK/scope.json" \
  "$WORK/validation_requirement.json" | tee "$WORK/validation.txt"

# Inline review comments (line-level code comments — often more specific than top-level).
inline_comments

# How a finding can be confirmed on this repo, so an action clause can name a check
# instead of ending at "worth checking": ATOM's own debugging skills, with the trap each
# documents. Into how_to_confirm.txt, where a headless finder reads it.
cat > "$WORK/how_to_confirm.txt" <<'CONFIRM'
[HOW TO CONFIRM A FINDING] ATOM's own debugging skills, with the trap each documents:
  wrong numbers (NaN, bad logits)  -> .claude/skills/dump-bisect-debug
      Phase 0 establishes a reference FIRST, and Phase 1 rules out weight loading
      before any forward bisect. ATOM_FWD_DUMP_LAYERS / ATOM_FWD_DUMP_DIR dump a
      layer (atom/utils/debug_helper/dump.py).
  a fault or hang inside a kernel  -> .claude/skills/debug-agent-locate-kernel
      Retry with --enforce-eager to tell a graph-mode artefact from a real kernel bug.
  a performance claim              -> .claude/skills/capture-trace
      ATOM_PROFILER_MORE belongs on the SERVER env, not the benchmark client; the
      trace dir must be empty first because start_atom_server.sh does not clear it,
      so a stale dir yields a trace of the PREVIOUS run that looks perfectly valid.
  anything needing a live server   -> .claude/skills/run-atom-workload
      Verifying the server is ready is mandatory, not optional: driving a server that
      has not finished warmup measures the warmup.
Name the relevant one in the action clause of any finding whose impact was reasoned
about rather than observed. Do not run them here -- this review does not execute code.
CONFIRM

# The PR's head images under $WORK, git's checkout of the head tree (head_images): the
# agents read them there (an ADDED file is in no other tree), never $PROJECT_ROOT's
# working tree, which differs from machine to machine.
head_images

# The merge target, fetched fresh: the PR's imports are resolved in the tree git merges
# its head into, and the agents read base files from it. $BASE_SHA is the base branch tip
# read from the API in Step 1, not a local ref and not the PR's historical merge base --
# the two differ by exactly the window in which an import goes stale.
git -C "$PROJECT_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null \
  || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$BASE_SHA" 2>/dev/null || true

# A merged PR's base tip is routinely downstream of its own merge commit: merge-target/ is
# then after the PR, not its base (applies_check says so).
MERGE_SHA=$(json_at "$WORK/pr_meta.json" mergeCommit oid)
if [ -n "$MERGE_SHA" ]; then
  git -C "$PROJECT_ROOT" cat-file -e "${MERGE_SHA}^{commit}" 2>/dev/null \
    || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$MERGE_SHA" 2>/dev/null || true
fi

# Whether the PR still merges into the branch it targets. Its merge drivers are the merge
# base's (attr_source, git_attr).
attr_source
applies_check | tee "$WORK/applies.txt"

# Which rule families the PR's files trigger, those rules' bodies, and the imports it
# adds resolved in the merged tree (triage_artifacts).
triage_artifacts

# Day-old worktrees are finished reviews; drop them. Scoped to this box's scratch base
# (${TMPDIR:-/tmp}) so a user worktree merely named review-pr-* elsewhere is never removed.
git -C "$PROJECT_ROOT" worktree list --porcelain 2>/dev/null \
  | sed -n "s|^worktree \(${TMPDIR:-/tmp}/review-pr-.*\)\$|\1|p" \
  | while IFS= read -r w; do
      # `if`, not an `&&` chain: a newer worktree must not end the loop non-zero (errexit).
      if [ -d "$w" ] && [ -z "$(find "$w" -maxdepth 0 -mtime -1 2>/dev/null)" ]; then
        git -C "$PROJECT_ROOT" worktree remove --force "$w" >/dev/null 2>&1 || true
      fi
    done || true
# The tree that decides a finding's premise about base code, at BASE_SHA.
TARGET_WT="$WORK/merge-target"
if git -C "$PROJECT_ROOT" worktree add --detach "$TARGET_WT" "$BASE_SHA" >/dev/null 2>&1; then
  echo "MERGE TARGET: $TARGET_WT (checked out at $BASE_SHA)" | tee "$WORK/merge_target.txt"
  echo "  read base files from there, or: git -C $PROJECT_ROOT show $BASE_SHA:<path>" \
    | tee -a "$WORK/merge_target.txt"
else
  echo "MERGE TARGET: unavailable -- use git -C $PROJECT_ROOT show $BASE_SHA:<path>" \
    | tee "$WORK/merge_target.txt"
fi

echo
echo "WORK=$WORK"
# Naming a file that was not written sends the reviewer looking for it.
echo "artifacts: pr.diff pr_meta.json$([ -f "$WORK/pr_files.jsonl" ] && printf ' pr_files.jsonl') reviews.jsonl review_comments.json \
comments.txt how_to_confirm.txt scope.json prior.jsonl base_head.txt rules.txt rules.json rules_expanded.txt \
applies.txt applies.json symbols.txt merge_target.txt validation_requirement.json validation.txt index_width_scan.txt\
$([ -f "$WORK/ci/runs.json" ] && printf ' ci/runs.json')\
$([ -s "$WORK/range_diff.txt" ] && printf ' range_diff.txt')" | tee "$WORK/artifacts.txt"
