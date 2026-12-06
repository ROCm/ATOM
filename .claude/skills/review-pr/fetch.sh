#!/usr/bin/env bash
# Step 1 + 1b of the review-pr skill, as a program rather than as 785 lines of shell
# inside a document. It was in SKILL.md, where a reviewer had to read past it to reach the
# 299 lines that are actually instructions -- and where it made the entry file grow 487 ->
# 632 -> 1372 lines while the instruction content barely moved.
#
# usage: fetch.sh <PR|owner/repo#N> [owner/repo]
# Everything it prints is meant to be read. It ends by printing the scratch dir; every later
# step of the skill names artifacts inside it.

set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/_fetch_lib.sh"   # replay_repo, pr_file_list, applies_check

# Per-invocation scratch dir. Fixed /tmp paths collide: two reviews running at once
# overwrite each other's pr.diff between the write and the read, and the second review
# silently analyses the first one's diff under its own PR number. Observed. The caller
# may make it and name it (REVIEW_WORK, a directory it just made: run_one.sh), so it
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

# Every git fetch below names this URL, never the remote called `origin`. A clone whose
# origin is a fork -- the normal state for anyone who has ever pushed a branch -- resolves
# `origin refs/pull/N/head` against the FORK's pull refs, silently fetching a different PR
# or none at all. The repo under review is $REPO and nothing else.
REPO_URL="https://github.com/$REPO"

# Full metadata
gh pr view "$PR" --repo "$REPO" \
  --json title,body,number,labels,files,author,reviews,comments,baseRefName,baseRefOid,headRefOid,state,mergedAt,mergeCommit \
  > "$WORK/pr_meta.json"

# The reviews from GraphQL, which says whether a review's body was edited after it was
# submitted and by whom (lastEditedAt, editor; the REST API says neither). _scope.py
# counts the rounds from the bot's own reviews alone (author, commit and body); the
# newest one's block holds the open findings, and an edited body holds none. The inline
# comments, from the REST API, are printed further down.
gh api graphql --paginate -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
  query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
    repository(owner: $owner, name: $name) { pullRequest(number: $number) {
      reviews(first: 100, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes { id author { login } commit { oid } submittedAt state body
                lastEditedAt editor { login } } } } } }' \
  --jq '.data.repository.pullRequest.reviews.nodes[] | {node_id: .id,
    user: .author.login, commit_id: .commit.oid, submitted_at: .submittedAt, state,
    body, last_edited_at: .lastEditedAt, editor: .editor.login}' \
  > "$WORK/reviews.jsonl"
gh api --paginate "repos/$REPO/pulls/$PR/comments" --jq '.[]' \
  | python3 -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin if l.strip()]))' \
  > "$WORK/review_comments.json"

# The base branch, by name, for the API path of its tip (a replay's, below, and today's).
BASE_REF=$(python3 -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["baseRefName"])' \
  "$WORK/pr_meta.json")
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
  RAW=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-raw-XXXXXX")
  printf '%s\n' "$ATOM_REVIEW_HEAD" | grep -qE '^[0-9a-f]{40}$' || {
    echo "ATOM_REVIEW_HEAD must be a full 40-hex commit sha, not '$ATOM_REVIEW_HEAD'" >&2
    exit 1; }
  BASE_TIP=$(gh api "repos/$REPO/branches/$BASE_REF_PATH" --jq .commit.sha) \
    || { echo "cannot read the tip of PR #$PR's base branch '$BASE_REF'" >&2; exit 1; }
  MERGED=$(python3 -c \
    'import json,sys; print((json.load(open(sys.argv[1])).get("mergeCommit") or {}).get("oid") or "")' \
    "$WORK/pr_meta.json")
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
  # The linked issue as GitHub links it, with what _asof.py needs to take it as of the head.
  gh api graphql -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        closingIssuesReferences(first: 1) { nodes { number title body createdAt
          userContentEdits(first: 100) { totalCount nodes { createdAt diff } } } } } } }' \
    --jq '.data.repository.pullRequest.closingIssuesReferences.nodes[0] // {}' \
    > "$RAW/issue_raw.json" || { echo "cannot read PR #$PR's linked issue" >&2; exit 1; }
  ISSUE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("number") or "")' \
    "$RAW/issue_raw.json")
  : > "$RAW/issue_renames.jsonl"
  if [ -n "$ISSUE" ]; then
    gh api --paginate "repos/$REPO/issues/$ISSUE/timeline" \
      --jq '.[] | select(.event == "renamed") | {created_at, rename}' \
      > "$RAW/issue_renames.jsonl" \
      || { echo "cannot read issue #$ISSUE's timeline, so not its title at that head" >&2; exit 1; }
  fi
  python3 "$SKILLS_ROOT/review-pr/_asof.py" rewrite "$WORK" "$RAW" "$ATOM_REVIEW_HEAD" \
    "$PROJECT_ROOT" "$BASE_TIP" || { rm -rf "$RAW"; exit 1; }
  rm -rf "$RAW"
  AS_OF_BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["baseRefOid"])' \
    "$WORK/pr_meta.json")
  MB=$(git -C "$PROJECT_ROOT" merge-base "$AS_OF_BASE" "$ATOM_REVIEW_HEAD")
  # --binary: a binary file's change is in the diff, as git applies it.
  git -C "$PROJECT_ROOT" diff --no-ext-diff --no-textconv --binary -M "$MB" \
    "$ATOM_REVIEW_HEAD" > "$WORK/pr.diff"
  [ -s "$WORK/pr.diff" ] || { echo "no diff between $MB and $ATOM_REVIEW_HEAD" >&2; exit 1; }
  # From here on every git command, and every agent (run_one.sh), works in a repository
  # holding only what the head and the base tip of that time reach (and, fetched below,
  # the heads the kept reviews read): a fresh `git init`, fetched from two temporary refs,
  # with no remote, no tags and no FETCH_HEAD. The checkout this runs from has today's
  # main and every later branch; none of it is in there. The reviewer under test -- this
  # skill as it ships, without its eval cases, tests and reports (_asof.shipped), and
  # REVIEW.md -- is copied in.
  replay_repo
  echo "replay: agents work in $R (the objects of $ATOM_REVIEW_HEAD, $AS_OF_BASE and the heads of the reviews kept)"
fi

# Diff. Unchecked, this wrote an empty file and the run continued: `gh` reports a diff
# over GitHub's 20000-line cap as HTTP 406 "could not find pull request diff", which names
# the wrong cause, and it says it on stderr where a batch run discards it. The review then
# derives `underivable` and hands over all 52 rules against no diff at all -- every one of
# them unanswerable, with the reason off screen. 1 of 240 open PRs scanned so far
# (aiter#4961). Fail closed and say which of the two it was.
if [ -z "${ATOM_REVIEW_HEAD:-}" ] && {
     ! gh pr diff "$PR" --repo "$REPO" > "$WORK/pr.diff" 2>"$WORK/pr_diff_err.txt" \
     || [ ! -s "$WORK/pr.diff" ]; }; then
  if grep -q "too_large\|exceeded the maximum number of lines" "$WORK/pr_diff_err.txt"; then
    echo "PR #$PR's diff is over GitHub's 20000-line API cap, so no diff was fetched." >&2
    echo "This is not a missing PR. Review it from a local checkout of the head ref, or" >&2
    echo "split it; do not report on the empty diff." >&2
  else
    echo "no diff was fetched for PR #$PR; reviewing an empty diff reports nothing" >&2
    sed 's/^/  gh: /' "$WORK/pr_diff_err.txt" >&2
  fi
  exit 1
fi

# Current base branch tip. PR metadata's base OID can remain the historical merge base after
# main advances, so it is not sufficient for stale merge-simulation detection.
# A merged PR's base is often a deleted branch and the tip lookup 404s. Unguarded, `set -e`
# killed the run on aiter#4045 with one line naming neither PR nor ref, after the diff had
# fetched fine. Falls back to the recorded base OID: historical, so staleness cannot be
# judged from it -- worth saying, and it beats no run.
if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then
  # Today's tip would hand a replay callers that landed after its head (_asof.py).
  printf '%s\n' "$AS_OF_BASE" > "$WORK/base_head.txt"
elif ! gh api "repos/$REPO/branches/$BASE_REF_PATH" --jq .commit.sha \
     > "$WORK/base_head.txt" 2>/dev/null || [ ! -s "$WORK/base_head.txt" ]; then
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("baseRefOid") or "")' \
    "$WORK/pr_meta.json" > "$WORK/base_head.txt" 2>/dev/null || true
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
  gh api graphql -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        closingIssuesReferences(first: 1) { nodes { number title body } } } } }' \
    --jq '.data.repository.pullRequest.closingIssuesReferences.nodes[0] // empty' \
    > "$WORK/pr_issue.json" 2>/dev/null || true
  [ -s "$WORK/pr_issue.json" ] || rm -f "$WORK/pr_issue.json"
fi

# Prior reviewer comments (top-level), and below the inline ones: comments.txt, where a
# headless finder reads them (it never sees this script's output).
cat "$WORK/pr_meta.json" | python3 -c "
import json,sys
d = json.load(sys.stdin)
for r in d.get('reviews',[]):
    b = (r.get('body','') or '').strip()
    if b: print(f'[REVIEW {r[\"author\"][\"login\"]}] {b[:200]}')
for c in d.get('comments',[]):
    b = (c.get('body','') or '').strip()
    if b: print(f'[COMMENT {c[\"author\"][\"login\"]}] {b[:200]}')
" > "$WORK/comments.txt"

# Mechanical pre-filter for rule D9 (index x stride with no 64-bit widening).
# It runs HERE, inside the fetch step, and not where D9 is described in Step 5. A scan that
# Step 5 asks for mid-checklist does not happen: in a 14-PR controlled run the revised D9 text
# caught 0 of 3 known overflow defects and no run invoked the scanner at all. Put the candidate
# list in context before the rule pass instead of relying on the reviewer to remember it.
#
# The scanner lives under review-pr/: it feeds Step 1 review evidence directly. SCALE is
# validate-atom-pr/'s own artifact; its absence is a note, never a finding against the PR
# and never a reason the whole review fails before rules.txt is even derived.
SCAN="$SKILLS_ROOT/review-pr/scan_index_width.py"
SCALE="$SKILLS_ROOT/validate-atom-pr/production_scale.md"
# The scan is an AST pass, so it needs each changed file's post image. The diff names the
# post-image blob of every hunk, and fetching the PR head puts those blobs in the local object
# store, where `git cat-file` reaches them without a second worktree. Without this the scan
# still runs, but reports the files as NOT SCANNED rather than silently reporting no findings.
# (Needed regardless of the scan: head_images further down writes $WORK/head, and triage.py
# reads the head's blobs, from the same objects.)
# A replay's repository already holds its head, and must not gain today's.
if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then
  git -C "$PROJECT_ROOT" fetch -q "$REPO_URL" "refs/pull/$PR/head" 2>/dev/null || \
    echo "note: could not fetch the PR head; the index-width scan will report unscanned files" >&2
fi

# Both SHAs, from the API rather than from local refs, and defined ONCE here so every later
# step names the same two commits. Step 1b referenced $BASE_SHA/$HEAD_SHA without either ever
# being assigned: under `set -u` that aborts the whole block, and nothing after it ran.
BASE_SHA=$(cat "$WORK/base_head.txt")
HEAD_SHA=$(python3 -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["headRefOid"])' \
  "$WORK/pr_meta.json")

# The Scope line's facts: GitHub's own file list for the PR, the base it diffs against,
# and pr.diff's sha256. _scope.py compares them with git at Step 8 and writes the card's
# Scope line itself. A missing list or commit makes that line `unverified`, never `full`;
# so does a list cut short -- a page that failed is no file list, not a shorter one.
pr_file_list
# Every commit the round needs: the PR's base, and each head a review on it read (the
# last one this skill reviewed is the old end of this round's range-diff).
python3 -c '
import json, sys
meta = json.load(open(sys.argv[1]))
rows = [json.loads(r) for r in open(sys.argv[2]) if r.strip()]
oids = [meta.get("baseRefOid")] + [r.get("commit_id") for r in rows]
print("\n".join(sorted({o for o in oids if o})))' "$WORK/pr_meta.json" "$WORK/reviews.jsonl" \
  | while IFS= read -r oid; do
      git -C "$PROJECT_ROOT" cat-file -e "${oid}^{commit}" 2>/dev/null \
        || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$oid" 2>/dev/null || true
    done
python3 "$SKILLS_ROOT/review-pr/_scope.py" record "$WORK" "$PROJECT_ROOT"
HAVE_RANGE_DIFF=""
if [ -s "$WORK/range_diff.txt" ]; then HAVE_RANGE_DIFF=1; fi

if [ ! -x "$SCAN" ]; then
  # The scanner is genuinely missing -- the degradation path, kept for that case only.
  echo "NOT RUN -- index-width scan: scanner is missing or not executable: $SCAN" \
    | tee "$WORK/index_width_scan.txt" >&2
else
  if ! "$SCAN" --diff "$WORK/pr.diff" | tee "$WORK/index_width_scan.txt"; then
    echo "required index-width scan failed; do not report an empty candidate list" >&2
    exit 1
  fi
  # The candidates above cannot be judged without deployment scale, and the scale facts are
  # useless 400 lines away from them -- print both together when they exist; without them
  # the reviewer names the triggering scale from PR/commit context.
  if [ -r "$SCALE" ]; then
    cp "$SCALE" "$WORK/production_scale.md"
  else
    echo "note: no production-scale evidence (validate-atom-pr/production_scale.md) -- name the triggering scale from PR/commit context instead" >&2
  fi
fi

# Whether this PR needs runtime evidence at all, and what could carry it: validation.txt and
# validation_requirement.json, from scope.json's files by _atom_triage.kind, the one classifier.
python3 "$SKILLS_ROOT/review-pr/_atom_triage.py" validation "$WORK/scope.json" \
  "$WORK/validation_requirement.json" | tee "$WORK/validation.txt"

# Inline review comments (line-level code comments — often more specific than top-level).
#
# REVIEW_OMIT_INLINE_COMMENTS=1 suppresses them. It exists for ONE purpose: measuring what
# the reviewer finds on its own. Feeding it the human review is correct in production --
# a reviewer who does not know what was already said duplicates it -- but it makes a
# human-vs-bot comparison meaningless, and one was run on ATOM#2727 before anyone noticed:
# the card reproduced a human comment's probe parameters verbatim (dp=2, stall_ticks=3,
# target_fill=0.9) and read as independent discovery. Default off; never set it for a
# review whose output anyone will act on.
if [ "${REVIEW_OMIT_INLINE_COMMENTS:-0}" = 1 ]; then
  { echo "[INLINE COMMENTS WITHHELD] REVIEW_OMIT_INLINE_COMMENTS=1 -- the human review on this"
    echo "  PR was deliberately kept out of this context. This review is a blind-discovery"
    echo "  measurement, not a production review: it may repeat points already made."
  } >> "$WORK/comments.txt"
else
python3 -c "
import json,sys
comments = json.load(open(sys.argv[1]))
for c in comments:
    author = c.get('user',{}).get('login','')
    body = (c.get('body','') or '').strip()
    path = c.get('path','')
    line = c.get('line') or c.get('original_line','')
    if body and 'copilot' not in author.lower() and 'bot' not in author.lower():
        print(f'[INLINE {author}] {path}:{line}')
        print(f'  {body[:250]}')
" "$WORK/review_comments.json" >> "$WORK/comments.txt" 2>/dev/null
fi

# How a finding can be confirmed on this repo, so an action clause can name a check
# instead of ending at "worth checking". Every finding this reviewer produces is read
# out of the diff and the runs others made -- nothing is built or run here -- which makes
# "how would I check this?" the reviewer's first question and one the card cannot
# currently answer. ATOM ships four skills that answer it; this names them
# with the traps each one documents, because those traps are what makes the difference
# between a check that measures and a check that silently reports nothing. Into
# how_to_confirm.txt, where a headless finder reads it.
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

# A merged PR's base tip is routinely downstream of its own merge commit (ATOM#2705:
# merged via e3a00a9281, base tip ebd5f84f3a after it): merge-target/ is then after the
# PR, not its base.
MERGE_SHA=$(python3 -c \
  'import json,sys; m=json.load(open(sys.argv[1])).get("mergeCommit") or {}; \
   print(m.get("oid") or "")' "$WORK/pr_meta.json")
if [ -n "$MERGE_SHA" ]; then
  git -C "$PROJECT_ROOT" cat-file -e "${MERGE_SHA}^{commit}" 2>/dev/null \
    || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$MERGE_SHA" 2>/dev/null || true
fi

# Whether the PR still merges into the branch it targets. Free, and nothing else asks:
# aiter#2478 is five months old, both hunks conflict, and the review found that only by
# thinking to run this.
applies_check | tee "$WORK/applies.txt"

# Which rule families the PR's files trigger, those rules' bodies, and the imports it
# adds resolved in the merged tree (triage_artifacts). Step 3 used to be a prose
# checklist the model ticked itself; measured over 597 open aiter PRs that meant reading
# all 44 rules every time. Derived structurally it is 12 at the median, and the bodies
# shipped are those rules' alone.
PR_TITLE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('title') or '')" \
           "$WORK/pr_meta.json")
triage_artifacts

# Day-old worktrees are finished reviews; drop them, or this accumulates 182M each. Scoped
# to this box's scratch base (${TMPDIR:-/tmp}) so a user worktree merely named review-pr-*
# elsewhere is never force-removed.
git -C "$PROJECT_ROOT" worktree list --porcelain 2>/dev/null \
  | sed -n "s|^worktree \(${TMPDIR:-/tmp}/review-pr-.*\)\$|\1|p" \
  | while IFS= read -r w; do
      # `if`, not an `&&` chain: the chain's status is the loop's, so a worktree NEWER
      # than a day made the while return 1 and `set -euo pipefail` kill the script, before
      # the checkout this loop exists to afford. Any box that ran a review that day hit it.
      if [ -d "$w" ] && [ -z "$(find "$w" -maxdepth 0 -mtime -1 2>/dev/null)" ]; then
        git -C "$PROJECT_ROOT" worktree remove --force "$w" >/dev/null 2>&1 || true
      fi
    done || true
# Of 47 findings an adversary killed in a 50-PR wave, ~3/4 were premises about code the
# review never read on the tree that decides them. This is that tree, at BASE_SHA.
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
$([ -f "$WORK/production_scale.md" ] && printf ' production_scale.md')\
${HAVE_RANGE_DIFF:+ range_diff.txt}" | tee "$WORK/artifacts.txt"
