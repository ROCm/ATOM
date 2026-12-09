#!/usr/bin/env bash
# Step 0 of the review-pr skill, run once per review: fetch a PR and write every artifact
# the finders' steps read.
#
# usage: fetch.sh <PR|owner/repo#N>
# Everything it prints is meant to be read. It ends by printing the scratch dir; every later
# step of the skill names artifacts inside it.

set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/_fetch_lib.sh"   # merge_base_diff, attr_source, applies_check, ...

# Per-invocation scratch dir, so two reviews running at once never share a pr.diff. The
# caller may make it and name it (REVIEW_WORK, an empty directory it just made: SKILL.md
# Step 0), so it knows where the run is without reading this script's output; else it is
# made here. One fetch per WORK: a WORK holding anything is a run already fetched, which a
# second finder reads and never fetches into again (that would remake every finder's
# steps.json and the merge-target worktree).
if [ -n "${REVIEW_WORK:-}" ]; then
  WORK="$REVIEW_WORK"
  [ -d "$WORK" ] || { echo "REVIEW_WORK=$WORK is not a directory" >&2; exit 1; }
  # `--`: a name starting with `-` is a directory, not an option; a listing that fails
  # stops the run rather than reading as empty.
  entries=$(ls -A -- "$WORK") || exit 1
  [ -z "$entries" ] || {
    # A fetch's last act is artifacts.txt (below): a run without it was cut short.
    if [ -f "$WORK/review-pr.run" ] && [ ! -f "$WORK/artifacts.txt" ]; then
      why="a fetch that did not finish (no artifacts.txt): nothing in it can be used"
    else
      why="a run already fetched, or a directory that is not a run"
    fi
    echo "REVIEW_WORK=$WORK is not empty: $why -- make a new, empty directory for a" \
      "new run (SKILL.md Step 0)" >&2
    exit 1
  }
else
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
fi
# This directory is a run's from here on (_panel.RUN_MARK, which _panel.py's every
# subcommand requires and no seat copies), before anything else is written into it. That
# the fetch finished is artifacts.txt's to say, written last (below).
: > "$WORK/review-pr.run"
# The repository reviewed is the one this is run in; the skill's code is this script's
# own checkout (a skill linked or installed elsewhere runs its own helpers, never the
# reviewed checkout's), as render.sh and the Python helpers resolve themselves.
PROJECT_ROOT=$(git rev-parse --show-toplevel) || {
  echo "review-pr must run inside the repository it reviews" >&2
  exit 1
}
# Run from anywhere inside the repository: every path the caller gave relative to where
# it stands (REVIEW_WORK, this script's own) is made absolute first, then everything below
# runs from the top level. `CDPATH=`: a relative name is the caller's directory, never one
# CDPATH finds (whose `cd` would also print it into the result).
WORK=$(CDPATH='' cd -- "$WORK" && pwd)
SKILLS_ROOT=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

PR=$1  # PR number from skill argument
# ROCm/ATOM, or the repository a PR given as owner/repo#N names (the selftest's local
# "GitHub", _livefetch_test.sh).
REPO=ROCm/ATOM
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

# The base branch, by name, for the API path of its tip.
BASE_REF=$(json_at "$WORK/pr_meta.json" baseRefName)
BASE_REF_PATH=$(python3 -c \
  'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' \
  "$BASE_REF")

# Current base branch tip. PR metadata's base OID can remain the historical merge base after
# main advances, so it is not sufficient for stale merge-simulation detection. A merged
# PR's base is often a deleted branch whose tip lookup 404s: then the recorded base OID,
# historical, so staleness cannot be judged from it -- said, and it beats no run.
if ! gh api "repos/$REPO/branches/$BASE_REF_PATH" --jq .commit.sha \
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
# not a pattern over the body.
linked_issue > "$WORK/pr_issue.json" 2>/dev/null || true
[ -s "$WORK/pr_issue.json" ] || rm -f "$WORK/pr_issue.json"

# Every review and comment already on the PR, each whole (top-level here, the inline ones
# below): comments.txt, which the finders read (and each reader's seat holds a copy of, as
# of every fact). A finding restating one names its author (`raised_by`), so none is cut.
python3 -c "
import json,sys
d = json.load(sys.stdin)
for kind, rows in (('REVIEW', d.get('reviews') or []), ('COMMENT', d.get('comments') or [])):
    for r in rows:
        b = (r.get('body') or '').strip()
        if b:
            print(f'[{kind} {(r.get(\"author\") or {}).get(\"login\", \"\")}]')
            print('\n'.join('  ' + x for x in b.splitlines()))
" < "$WORK/pr_meta.json" > "$WORK/comments.txt"

# The PR head's objects, for head_images and triage.py, which read the head's blobs.
git -C "$PROJECT_ROOT" fetch -q "$REPO_URL" "refs/pull/$PR/head" 2>/dev/null || \
  echo "note: could not fetch the PR head" >&2

# Both SHAs, defined once here so every later step names the same two commits.
BASE_SHA=$(cat "$WORK/base_head.txt")
HEAD_SHA=$(json_at "$WORK/pr_meta.json" headRefOid)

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
# pr.diff: git's, from the merge base to the head (merge_base_diff); GitHub's diff stops at
# 20000 lines, git's has no cap.
merge_base_diff
python3 "$SKILLS_ROOT/review-pr/_scope.py" record "$WORK" "$PROJECT_ROOT"
# The head's CI runs (ci/runs.json) and each failed run's failed-step log (ci/failed-<id>.log,
# its last 200 kB), for K5, so the finders and each reader's seat (_panel.py seat) read them
# without gh.
# The failed runs are those of runs.json itself that ran and failed (failure, timed_out),
# the steps --log-failed prints. An action_required run (awaiting a maintainer's approval)
# and a startup_failure run never started: they have no jobs and GitHub no log for them.
# gh's own error, when it gives no log, is the log's text: `failed to get run log: HTTP
# 410` (Gone) is a log GitHub no longer keeps, `failed to get run log: log not found`
# (404) one it does not have, anything else a fetch that failed (SKILL.md Step 1).
# A run's conclusion is the workflow's alone: one whose every job was skipped concludes
# success. So every job at the head, from one paginated call, as GitHub gives them
# (ci/check_runs.json: the check-runs pages, each job its name, head_sha, status and
# conclusion), is what K5 reads; runs.json names each run's headSha too.
mkdir -p "$WORK/ci"
if gh run list --repo "$REPO" --commit "$HEAD_SHA" --limit 100 \
     --json databaseId,headSha,workflowName,name,status,conclusion,url > "$WORK/ci/runs.json"; then
  python3 -c '
import json, sys
for run in json.load(open(sys.argv[1])):
    if run.get("conclusion") in ("failure", "timed_out"):
        print(run["databaseId"])' "$WORK/ci/runs.json" | while IFS= read -r id; do
      gh run view "$id" --repo "$REPO" --log-failed 2>&1 | tail -c 200000 > "$WORK/ci/failed-$id.log" || true
    done
else
  rm -f "$WORK/ci/runs.json"
  echo "note: the head's CI runs could not be listed; ci/ is empty" >&2
fi
gh api --paginate --slurp "repos/$REPO/commits/$HEAD_SHA/check-runs?per_page=100" \
  > "$WORK/ci/check_runs.json" 2>/dev/null || {
  rm -f "$WORK/ci/check_runs.json"
  echo "note: the head's jobs could not be listed; no ci/check_runs.json" >&2
}

# Whether this PR needs runtime evidence at all, and what could carry it: validation.txt and
# validation_requirement.json, from scope.json's files by _atom_triage.kind, the one classifier.
python3 "$SKILLS_ROOT/review-pr/triage.py" validation "$WORK/scope.json" \
  "$WORK/validation_requirement.json" | tee "$WORK/validation.txt"

# Inline review comments (line-level code comments — often more specific than top-level).
inline_comments

# How a finding can be confirmed on this repo, so an action clause can name a check
# instead of ending at "worth checking": ATOM's own debugging skills, with the trap each
# documents. Into how_to_confirm.txt.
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
# read from the API above, not a local ref and not the PR's historical merge base --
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

# A review's merge target whose directory is gone (its WORK deleted) leaves a locked
# record git never prunes: unlock it, and git's own prune expires it. Each was added
# locked with the reason `review-pr` (below), so git's record names them, wherever their
# WORK was. A merge target still on disk is a run someone may still read -- this
# repository's other sessions' among them -- and is theirs to delete, never this fetch's.
git -C "$PROJECT_ROOT" worktree list --porcelain -z 2>/dev/null \
  | python3 -c '
import sys
# Each record is its NUL-ended lines, an empty one between records (git-worktree(1)).
for rec in sys.stdin.buffer.read().split(b"\0\0"):
    lines = rec.split(b"\0")
    if b"locked review-pr" in lines and lines[0].startswith(b"worktree "):
        sys.stdout.buffer.write(lines[0][len(b"worktree "):] + b"\0")
' \
  | while IFS= read -r -d '' w; do
      # `if`, not an `&&` chain: a worktree still there must not end the loop non-zero.
      if [ ! -d "$w" ]; then
        git -C "$PROJECT_ROOT" worktree unlock "$w" >/dev/null 2>&1 || true
      fi
    done || true
# The tree that decides a finding's premise about base code, at BASE_SHA.
TARGET_WT="$WORK/merge-target"
if git -C "$PROJECT_ROOT" worktree add --lock --reason review-pr --detach \
  "$TARGET_WT" "$BASE_SHA" >/dev/null 2>&1; then
  echo "MERGE TARGET: $TARGET_WT (checked out at $BASE_SHA)" | tee "$WORK/merge_target.txt"
  echo "  read base files from there, or: git show $BASE_SHA:<path>" \
    | tee -a "$WORK/merge_target.txt"
else
  echo "MERGE TARGET: unavailable -- use git show $BASE_SHA:<path>" \
    | tee "$WORK/merge_target.txt"
fi
# Each finder's directory, with steps.json holding every key and entry union asks for,
# empty (_panel.skeleton, which never remakes one; SKILL.md Step 0, two finders).
for finder in finder-a finder-b; do
  mkdir -p "$WORK/$finder"
  python3 "$SKILLS_ROOT/review-pr/_panel.py" skeleton "$WORK" "$WORK/$finder"
done

echo
echo "WORK=$WORK"
# The run's facts, every file this fetch wrote and nothing else (a finder's steps.json is
# the finder's to fill, no fact): naming a file that was not written sends the reviewer
# looking for it. Written last and whole -- beside it, then renamed over it -- so a run
# holding artifacts.txt is a fetch that finished (_panel.is_fetched).
echo "artifacts: pr.diff pr_meta.json reviews.jsonl review_comments.json \
comments.txt how_to_confirm.txt scope.json prior.jsonl base_head.txt rules.txt rules.json rules_expanded.txt \
applies.txt applies.json symbols.txt merge_target.txt validation_requirement.json validation.txt\
$([ -f "$WORK/ci/runs.json" ] && printf ' ci/runs.json')\
$([ -f "$WORK/ci/check_runs.json" ] && printf ' ci/check_runs.json')\
$(for f in "$WORK"/ci/failed-*.log; do [ -e "$f" ] && printf ' ci/%s' "${f##*/}"; done)\
$([ -s "$WORK/range_diff.txt" ] && printf ' range_diff.txt')\
$([ -s "$WORK/pr_issue.json" ] && printf ' pr_issue.json')" > "$WORK/.artifacts.txt.part"
mv -f -- "$WORK/.artifacts.txt.part" "$WORK/artifacts.txt"
cat -- "$WORK/artifacts.txt"
