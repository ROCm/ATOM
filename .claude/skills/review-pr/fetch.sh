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

# Per-invocation scratch dir. Fixed /tmp paths collide: two reviews running at once
# overwrite each other's pr.diff between the write and the read, and the second review
# silently analyses the first one's diff under its own PR number. Observed.
WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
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

# The reviews and inline comments as the REST API gives them. _scope.py counts the rounds
# from the bot's own reviews alone (author, commit_id and body); the newest one's block
# holds the open findings. The inline comments are printed further down.
gh api --paginate "repos/$REPO/pulls/$PR/reviews" \
  --jq '.[] | {node_id, user: .user.login, commit_id, submitted_at, state, body}' \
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
  git -C "$PROJECT_ROOT" diff --no-ext-diff --no-textconv -M "$MB" "$ATOM_REVIEW_HEAD" \
    > "$WORK/pr.diff"
  [ -s "$WORK/pr.diff" ] || { echo "no diff between $MB and $ATOM_REVIEW_HEAD" >&2; exit 1; }
  # From here on every git command, and every agent (run_one.sh), works in a repository
  # holding only what the head and the base tip of that time reach (and, fetched below,
  # the heads the kept reviews read): a fresh `git init`, fetched from two temporary refs,
  # with no remote, no tags and no FETCH_HEAD. The checkout this runs from has today's
  # main and every later branch; none of it is in there. The reviewer under test -- this
  # skill as it ships, without its eval cases, tests and reports (_asof.shipped), and
  # REVIEW.md -- is copied in.
  # >>> replay-repo (_replay_test.sh extracts and runs this block)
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
  # <<< replay-repo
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

# Prior reviewer comments (top-level)
cat "$WORK/pr_meta.json" | python3 -c "
import json,sys
d = json.load(sys.stdin)
for r in d.get('reviews',[]):
    b = (r.get('body','') or '').strip()
    if b: print(f'[REVIEW {r[\"author\"][\"login\"]}] {b[:200]}')
for c in d.get('comments',[]):
    b = (c.get('body','') or '').strip()
    if b: print(f'[COMMENT {c[\"author\"][\"login\"]}] {b[:200]}')
"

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
# (Needed regardless of the scan: the cross-file evidence collector further down materialises
# $WORK/head from the same objects.)
# A replay's repository already holds its head, and must not gain today's.
if [ -z "${ATOM_REVIEW_HEAD:-}" ]; then
  git -C "$PROJECT_ROOT" fetch -q "$REPO_URL" "refs/pull/$PR/head" 2>/dev/null || \
    echo "note: could not fetch the PR head; the index-width scan will report unscanned files" >&2
fi

# Both SHAs, from the API rather than from local refs, and defined ONCE here so every later
# step names the same two commits. Step 1b referenced $BASE_SHA/$HEAD_SHA without either ever
# being assigned: under `set -u` that aborts the whole block, so the cross-file evidence
# collector never ran for anybody, and neither did anything after it.
BASE_SHA=$(cat "$WORK/base_head.txt")
HEAD_SHA=$(python3 -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["headRefOid"])' \
  "$WORK/pr_meta.json")

# The Scope line's facts: GitHub's own file list for the PR, the base it diffs against,
# and pr.diff's sha256. _scope.py compares them with git at Step 8 and writes the card's
# Scope line itself. A missing list or commit makes that line `unverified`, never `full`;
# so does a list cut short -- a page that failed is no file list, not a shorter one.
# >>> file-list (_replay_test.sh extracts and runs this block)
if [ -n "${ATOM_REVIEW_HEAD:-}" ]; then
  :  # a replay compares git with pr.diff alone: GitHub's list is the current head's
elif gh api --paginate "repos/$REPO/pulls/$PR/files" \
     --jq '.[] | {filename,status,additions,deletions}' > "$WORK/pr_files.part"; then
  mv "$WORK/pr_files.part" "$WORK/pr_files.jsonl"
else
  rm -f "$WORK/pr_files.part"
  echo "note: GitHub's file list was not fetched whole; the Scope line will say so" >&2
fi
# <<< file-list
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
    cat "$SCALE"
  else
    echo "note: no production-scale evidence (validate-atom-pr/production_scale.md) -- name the triggering scale from PR/commit context instead" >&2
  fi
fi

# Triage: decide whether this PR needs runtime evidence at all, and if so, what could carry it.
# This runs HERE, executable, for the same reason the D9 scan does: a judgement the checklist
# asks for mid-review is a judgement that does not get made. Leaving it to the reviewer also
# gave the verdict line only two states, so a README fix reported the same
# "NOT RUN" as an unvalidated kernel rewrite -- which teaches a reader to skip the line.
python3 - "$WORK/pr_meta.json" "$WORK/pr.diff" "$WORK/validation_requirement.json" \
  "$PROJECT_ROOT" <<'PY'
import json
import pathlib
import sys

meta_path, diff_path, out_path, project_root = (pathlib.Path(a) for a in sys.argv[1:5])
meta = json.loads(meta_path.read_text())
paths = [f["path"] for f in meta.get("files", [])]

# Checked in this order: a .md under atom/ is documentation, and tests/ is neither
# runtime nor documentation.
TEST_PREFIXES = ("tests/",)
# bin/ was dropped from this list: it is a plausible home for a future runtime script, and
# classifying it "static" (no validation needed) would be silent the day that happens. .cursor/
# stays -- it is genuinely static wherever it lives, unlike a directory name that could hold
# anything.
STATIC_PREFIXES = (".github/", ".claude/", ".cursor/", "docs/")
STATIC_SUFFIXES = (".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".gitignore")
# atom/ is named explicitly, even though the fallback below would already catch it, so this
# constant states ATOM's own runtime surface rather than another project's directory names.
# The suffix list stays broad (not just .py): it is what keeps a future C++/HIP kernel under
# atom/ runtime even if nobody updates this list, the same way RUNTIME_PREFIXES does today.
RUNTIME_PREFIXES = ("atom/",)
RUNTIME_SUFFIXES = (".cu", ".cuh", ".hip", ".cpp", ".cc", ".c", ".h", ".hpp", ".s", ".asm")


def classify(path):
    if path.startswith(TEST_PREFIXES):
        return "test"
    if path.startswith(STATIC_PREFIXES) or path.endswith(STATIC_SUFFIXES):
        return "static"
    if path.startswith(RUNTIME_PREFIXES) or path.endswith(RUNTIME_SUFFIXES):
        return "runtime"
    # Unclassified counts as runtime, deliberately. The error to avoid is clearing a kernel
    # change because nobody put its directory on a list; demanding evidence that turns out
    # to be unnecessary only costs a run. This also makes tuned-shape config tables and
    # codegen/build manifests runtime by default, which is correct wherever they live: both
    # reroute what actually executes, even though neither is itself executed as source.
    return "runtime"


runtime_paths = sorted(p for p in paths if classify(p) == "runtime")
required = bool(runtime_paths)

# Added files come from the diff, not from the file list: `gh pr view --json files` reports
# additions/deletions per path but not status, and "deletions == 0" also matches a file that
# was only appended to.
added = set()
current = None
for line in diff_path.read_text(errors="replace").splitlines():
    if line.startswith("diff --git ") and " b/" in line:
        current = line.split(" b/", 1)[1]
    elif line.startswith("new file mode") and current:
        added.add(current)


def is_candidate_target(path):
    name = pathlib.PurePosixPath(path).name
    # ATOM's test tree is flat under tests/ (tests/test_*.py, tests/plugin/test_*.py, ...),
    # not aiter's op_tests/ -- carrying over aiter's prefix verbatim meant `candidates` was
    # always empty on this tree, regardless of what the PR added, and every runtime-changing
    # PR fell through to "ships no test target" even when it added one (ATOM#2705: this
    # PR adds tests/plugin/test_minimax_m3_mono_refusal.py and validation_requirement.json
    # still claimed no test target existed). tests/benchmarks/ holds perf harnesses, excluded
    # for the same reason aiter excludes op_benchmarks/: not a correctness target.
    return (
        path.startswith("tests/")
        and "/benchmarks/" not in f"/{path}"
        and name.startswith("test_")
        and name.endswith(".py")
    )


candidates = sorted(p for p in paths if is_candidate_target(p))
added_candidates = [p for p in candidates if p in added]
target = None
basis = None
blocker = None
if not required:
    blocker = "no runtime surface changed"
elif len(candidates) == 1:
    target, basis = candidates[0], "the one test target this PR touches"
elif len(added_candidates) == 1:
    target, basis = added_candidates[0], "the one test target this PR adds"
elif candidates:
    blocker = (
        f"{len(candidates)} candidate targets and no unique added one; "
        "name the target explicitly rather than letting the tool pick"
    )
else:
    # A PR that changes runtime code without shipping a test is the case worth rescuing,
    # not giving up on: existing tests may already cover the changed module. ATOM's own
    # scripts/affected_tests.py (from #2871) computes exactly that -- the tests that import
    # a changed `atom/` module at any depth, with hub modules like envs.py left unexpanded
    # so one import does not drag in the suite. Using it here means the validator can run
    # on real coverage instead of reporting "no target" and examining nothing.
    reached = []
    try:
        sys.path.insert(
            0, str(project_root / ".claude" / "skills" / "review-pr" / "scripts")
        )
        import affected_tests as _at

        reached, _hubs = _at.affected_tests(project_root, sorted(paths), 30)
    except Exception as _e:  # a helper that cannot run must not take triage down with it
        reached = []
        print(f"note: affected_tests unavailable ({_e}); target selection falls back", file=sys.stderr)
    reached = [r for r in reached if is_candidate_target(r)]
    if len(reached) == 1:
        target, basis = reached[0], (
            "no test in this PR, but one existing test imports the changed module "
            "(scripts/affected_tests.py)"
        )
    elif reached:
        blocker = (
            f"the PR ships no test, and {len(reached)} existing tests reach the changed "
            "module; name the target explicitly rather than letting the tool pick"
        )
    else:
        blocker = (
            "the PR changes runtime code, ships no test target, and no existing test "
            "imports the changed module"
        )

# ---- Perf triage. A kernel change can be correct and still be a regression --
# correctness_repo_tests passing says nothing about latency. So the same runtime surface that
# makes correctness evidence REQUIRED makes perf evidence REQUIRED too, and this decides it
# here for the reason everything else in this step is executable: in a controlled run the
# reviewer with a perf-shaped PR in front of it shipped a card with no numbers at all and a
# finding that stopped at "reviewer should ask" (aiter#4538).
#
# The measurement is never this review's: it reads the numbers CI or the PR posts. What is
# computed HERE is the one run the card asks for when none exists -- the command, base and
# head back to back on one GPU. Keep the detection below in step with perf_detect() in
# validate-atom-pr/validate_pr.sh, which runs that command when someone asks it to.
#
# `perf_claimed` only separates two reports ("the PR's own claim is unverified" vs "no claim
# was made, but a kernel moved"). It does NOT gate the requirement: a refactor that claims
# nothing is exactly where an unnoticed regression lands.
PERF_WORDS = (
    "perf", "optimiz", "optimis", "faster", "speedup", "speed-up", "latency",
    "throughput", "tflops", "fuse", "regression", "us/", "µs",
)
_blurb = f"{meta.get('title', '')}\n{meta.get('body', '') or ''}".lower()
perf_claimed = any(w in _blurb for w in PERF_WORDS)

# A perf harness cannot be inferred from the diff alone, so look for aiter's three timing
# conventions in the target's own text: `--scenario bench` (argparse sweep), the
# @benchmark/run_perftest pair the aiter-op-test skill mandates, and the older bare `perftest`
# decorator. A new target's body is in the diff as `+` lines; an
# existing one is read from the checkout, whose revision may differ but whose entry points do
# not. Anything else means the PR ships no runnable perf harness -- which is itself the
# finding, not a reason to stay silent.
def perf_command(path):
    text = ""
    local = project_root / path
    if local.is_file():
        text = local.read_text(errors="replace")
    if not text:
        want = f" b/{path}"
        keep = False
        for line in diff_path.read_text(errors="replace").splitlines():
            if line.startswith("diff --git "):
                keep = line.endswith(want)
            elif keep and line.startswith("+") and not line.startswith("+++"):
                text += line[1:] + "\n"
    if not text:
        return None, "the target's contents could not be read"
    if "--scenario" in text and "bench" in text:
        return f"python3 {path} --scenario bench", "target exposes --scenario bench"
    # `perftest`, not `run_perftest`. aiter carries three timing conventions and the bare
    # `perftest` decorator is one of them; `perftest` also subsumes `run_perftest` as a
    # substring, so the shorter test is strictly wider. Measured on the 123 targets in
    # op_tests/: matching `run_perftest` detects 85 and reports 38 as having no harness;
    # matching `perftest` detects 97 and reports 26. 11 of the 12 recovered targets have
    # live `perftest` usage -- test_moe.py, test_pa_v1.py, test_batch_prefill.py,
    # test_rope.py, test_layernorm2d.py among them. Reporting those as "no benchmark entry
    # point" reads as "there was nothing to measure" when the truth was that the detector
    # was too narrow, which is the exact silence this rule exists to break.
    #
    # The 12th (test_aiter_sigmoid.py) matches only a commented-out import, because this is
    # a substring test and not a parse. That direction is the safe one: an over-eager match
    # runs the target, finds no timing table, and the perf stage reports `skip` -- the same
    # outcome as not matching, one wasted run later. The opposite error stays silent.
    # Keep this in step with perf_detect() in validate-atom-pr/validate_pr.sh.
    if "perftest" in text or "@benchmark" in text:
        return f"python3 {path}", "target uses the perftest/@benchmark harness"
    return None, (
        "target exposes no benchmark entry point "
        "(no --scenario bench, no perftest/@benchmark harness)"
    )


perf_cmd = perf_reason = None
if target:
    perf_cmd, perf_reason = perf_command(target)
elif required:
    perf_reason = f"no perf target for the same reason there is no test target: {blocker}"
else:
    perf_reason = "no runtime surface changed"

# A target is never inferred from the *kernel* being changed, only from a test the PR itself
# touches. The validator cannot judge whether a target exercises the diff, so an invented
# target can return PASS on evidence about unrelated code -- worse than no report, because
# it reads as clearance.
out_path.write_text(
    json.dumps(
        {
            "required": required,
            "families": sorted({classify(p) for p in paths}),
            "runtime_paths": runtime_paths[:20],
            "runtime_path_count": len(runtime_paths),
            "target": target,
            "target_basis": basis,
            "candidates": candidates,
            "blocking_reason": blocker,
            "perf_required": required,
            "perf_claimed": perf_claimed,
            "perf_command": perf_cmd,
            "perf_basis": perf_reason,
        },
        indent=2,
    )
    + "\n"
)
verdict = "REQUIRED" if required else "NOT REQUIRED"
print(f"validation triage: {verdict} ({', '.join(sorted({classify(p) for p in paths}))})")
if runtime_paths:
    print(f"  runtime surface: {len(runtime_paths)} path(s), e.g. {', '.join(runtime_paths[:3])}")
print(f"  target: {target} — {basis}" if target else f"  no auto target: {blocker}")
print(f"perf triage: {verdict}" + (" (PR claims perf)" if perf_claimed else " (no perf claim)"))
if perf_cmd:
    print(f"  harness: {perf_reason}")
    print("  this review runs nothing. With no posted numbers for both sides, ask the author")
    print(f"  for ONE same-node A/B of `{perf_cmd}`, base and head back to back on one GPU --")
    print("  head alone only reproduces the PR's own comparison and cannot show a regression.")
else:
    print(f"  no perf run possible: {perf_reason}")
PY

# What validation this PR needs, as the card's Validation line reads it. This review runs
# none: no build, no test, no benchmark. A run the reviewer READS -- a CI job at this head,
# the numbers the PR posts -- is the evidence, and a required run nobody made is a gap in
# it, which the card names.
python3 - "$WORK/validation_requirement.json" <<'PY'
import json
import pathlib
import sys

req = json.loads(pathlib.Path(sys.argv[1]).read_text())
if not req["required"]:
    print(
        "validation not applicable: no runtime surface changed "
        f"({', '.join(req['families'])}); a static-only review is complete here, "
        "not deficient"
    )
else:
    reason = req["blocking_reason"] or "this review runs nothing"
    print(
        f"validation REQUIRED: {reason}. Read the CI runs at this head (K5) and the PR's "
        "own numbers; name what ran, or report the gap. A missing test target is a "
        "finding about the PR only if the changed path is EXECUTED at run time: this "
        "triage counts anything under atom/ as runtime surface (RUNTIME_PREFIXES above), "
        "and a tuned-config table, a tuner input CSV or a codegen manifest is read and "
        "looked up, never executed. Establish which."
    )
PY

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
  echo "[INLINE COMMENTS WITHHELD] REVIEW_OMIT_INLINE_COMMENTS=1 -- the human review on this"
  echo "  PR was deliberately kept out of this context. This review is a blind-discovery"
  echo "  measurement, not a production review: it may repeat points already made."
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
" "$WORK/review_comments.json" 2>/dev/null
fi

# How a finding can be confirmed on this repo, so an action clause can name a check
# instead of ending at "worth checking". Every finding this reviewer produces is read
# out of the diff and the runs others made -- nothing is built or run here -- which makes
# "how would I check this?" the reviewer's first question and one the card cannot
# currently answer. ATOM ships four skills that answer it; this names them
# with the traps each one documents, because those traps are what makes the difference
# between a check that measures and a check that silently reports nothing.
cat <<'CONFIRM'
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

# Which rule families this diff actually triggers. Step 3 used to be a prose
# checklist the model ticked itself; measured over 597 open aiter PRs that meant
# reading all 44 rules every time. Derived structurally it is 12 at the median.
PR_TITLE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('title') or '')" \
           "$WORK/pr_meta.json")
"$SKILLS_ROOT/review-pr/triage.py" rules "$WORK/pr.diff" "$PR_TITLE" "$WORK/rules.json" \
  | tee "$WORK/rules.txt"

# The full text of exactly those rules, and nothing else. The rule bodies are 383 lines in
# rules.md and the median PR needs 103 of them; shipping all of them in the skill and telling
# the reviewer to ignore 73% is not the same as not shipping them.
"$SKILLS_ROOT/review-pr/triage.py" expand "$WORK/rules.txt" \
  "$SKILLS_ROOT/review-pr/rules.md" > "$WORK/rules_expanded.txt" || {
  echo "rule bodies could not be expanded; rules.md has drifted from the deriver" >&2
  exit 1
}

# For the families that turn on cross-file context, fetch that context NOW rather
# than reminding the reviewer to go and read it. A deleted guard is judged by how
# the symbol is handled on head, not by the hunk that removed it.
# Materialise the PR's head images under $WORK; $PROJECT_ROOT would read the reviewer's
# working tree, so one PR gave different evidence on two machines. UNCONDITIONAL: it used to
# sit inside the invariant-removed/api-signature test, yet every forensic reading a FILE
# needs head -- an ADDED file is in no other tree. flydslbounds returned empty on #5207 (six
# buffer calls, one max_size=True) only because that PR derives neither family.
mkdir -p "$WORK/head"
HEAD_FILES=""
while IFS= read -r f; do
  [ -n "$f" ] || continue
  dst="$WORK/head/$f"
  mkdir -p "$(dirname "$dst")"
  if git -C "$PROJECT_ROOT" cat-file -e "$HEAD_SHA:$f" 2>/dev/null \
     && git -C "$PROJECT_ROOT" show "$HEAD_SHA:$f" > "$dst" 2>/dev/null; then
    HEAD_FILES="$HEAD_FILES $dst"
  else
    echo "note: $f unavailable at head $HEAD_SHA; not in the evidence set" >&2
  fi
done < <(git -C "$PROJECT_ROOT" diff --name-only "$BASE_SHA...$HEAD_SHA" 2>/dev/null \
         || grep '^+++ b/' "$WORK/pr.diff" | sed 's|^+++ b/||')
if grep -q "invariant-removed\|api-signature" "$WORK/rules.txt"; then
  if [ -n "$HEAD_FILES" ]; then
    "$SKILLS_ROOT/review-pr/triage.py" evidence "$WORK/pr.diff" $HEAD_FILES \
      | tee "$WORK/evidence.txt"
  else
    echo "SKIPPED: no head images available; cross-file evidence not collected" \
      | tee "$WORK/evidence.txt"
  fi
  HAVE_EVIDENCE=1
fi

# When a diff is almost entirely comments, the few lines that are not are the whole
# review. Rare -- 2 of 600 open PRs -- but aiter#4062 is 7963 changed lines across 252
# files with no code change at all, and reading it any other way costs hours or gets
# skipped.
"$SKILLS_ROOT/review-pr/triage.py" commentonly "$WORK/pr.diff" \
  | tee "$WORK/comment_only.txt"

# Numeric performance claims in the description, and which of them say what they are
# measured against. Scoped to the description: kernel comments are full of `4x DS_READ`
# and `num_tokens x 384 x 7168`, so reading claims out of code was 61% noise.
"$SKILLS_ROOT/review-pr/triage.py" perfclaims "$WORK/pr_meta.json" \
  | tee "$WORK/perf_claims.txt"

# Whether a CI job will ever run the tests this PR adds -- on aiter's tree, where this was
# written: op_tests shard-scanned at maxdepth 1 and op_tests/triton_tests recursively, so
# op_tests/flydsl_tests/ is scanned by nothing and op_tests/multigpu_tests/ needs the
# `multigpu` label. ATOM has neither split_tests.sh nor op_tests/, so citest reports itself
# NOT APPLICABLE here rather than reuse aiter's coverage rule on a tree it was never written
# for; P1 owns deriving ATOM's own coverage rule.
"$SKILLS_ROOT/review-pr/triage.py" citest "$WORK/pr.diff" "$PROJECT_ROOT" \
  | tee "$WORK/ci_coverage.txt"

# New files that are largely a copy of one already in the tree. Step 6 asks for the twin
# and left finding it to the reader; 3% of open PRs add one at >=60% overlap. The pair is
# evidence, not a finding -- an arch-specific variant is the normal shape, and the defect
# is the asymmetry between them.
"$SKILLS_ROOT/review-pr/triage.py" twins "$WORK/pr.diff" "$PROJECT_ROOT" \
  | tee "$WORK/twins.txt"

# What the tests this PR adds actually contain: how many assertion primitives, which
# tolerances, which shapes. Not a verdict -- "this test asserts nothing" is undecidable
# from a diff, because the check is often in a shared helper. P2 and Step 6's check 5 are
# the judgement; this puts their evidence on screen instead of asking for a second look.
"$SKILLS_ROOT/review-pr/triage.py" testquality "$WORK/pr.diff" | tee "$WORK/test_quality.txt"

# New kernel files against the tests this PR adds -- on aiter's tree, where KERNEL_DIRS was
# written (aiter/ops/triton/, csrc/kernels/, ...). None of those directories exist under ATOM,
# so kerneltest reports itself NOT APPLICABLE here rather than print a dead-green all-clear;
# P1 owns porting KERNEL_DIRS to ATOM's own kernel source tree.
"$SKILLS_ROOT/review-pr/triage.py" kerneltest "$WORK/pr.diff" "$PROJECT_ROOT" \
  | tee "$WORK/kernel_tests.txt"

# A variant of a changed function, in the same file, still carrying a line this PR changed.
# A1's example is exactly this shape and it had no forensic answer: twins compares whole
# files. 18.3% of 600 open PRs. Scoped to variant pairs by shared name stem -- any two
# functions in one file put it at 23.3%, mostly helpers that merely sit together, and a
# list of variant suffixes instead of a stem drops it to 10.8% by losing _2d against _3d.
"$SKILLS_ROOT/review-pr/triage.py" siblings "$WORK/pr.diff" "$PROJECT_ROOT" \
  | tee "$WORK/siblings.txt"

# FlyDSL buffer/descriptor bounds not tied to the tensor's real extent. D11. Dropped from
# this script at the initial port (no ATOM path matched aiter's "flydsl" substring test),
# restored now that triage.py's flydsl_bounds() recognises ATOM's own FlyDSL surface too
# (atom/mono/, atom/models/{deepseek_v41,minimax_m3}/mono/) and ATOM's `rsrc()` wrapper
# alongside aiter's create_buffer_resource/make_buffer_tensor/ptr_buffer_resource. D11's
# citation (PR#2683, e1e8cb034) is a real merged ATOM fix of this exact mechanism.
"$SKILLS_ROOT/review-pr/triage.py" flydslbounds "$WORK/pr.diff" "$WORK/head" \
  | tee "$WORK/flydsl_bounds.txt"

# What became of each guard the diff deletes. D4 is red and fires on 69 of 600 open PRs;
# 14.5% of those add every deleted guard straight back and are not an event at all. The
# pair is printed rather than filtered on, because the guard that returns in changed form
# is where the finding is: a null check swapped for a size check, a TORCH_CHECK bound
# halved, an equality widened to a set membership.
"$SKILLS_ROOT/review-pr/triage.py" guards "$WORK/pr.diff" \
  | tee "$WORK/guards.txt"

# If this PR is already merged, $BASE_SHA (the base branch's CURRENT tip) is routinely
# downstream of the PR's own merge commit -- main kept moving after the merge landed, same
# as any other commit. Unguarded, that makes `apply --check` fail for a reason that has
# nothing to do with staleness and everything to do with asking the wrong question: a
# merged PR's diff is BY DEFINITION already in $BASE_SHA's history, so "no longer applies"
# reads as "needs a rebase" when the true state is "already shipped; there is nothing to
# rebase". Confirmed on ATOM#2705: merged via e3a00a9281, base tip ebd5f84f3a is downstream
# of that merge commit, and `apply --check` fails -- not from drift, from double-applying.
MERGE_SHA=$(python3 -c \
  'import json,sys; m=json.load(open(sys.argv[1])).get("mergeCommit") or {}; \
   print(m.get("oid") or "")' "$WORK/pr_meta.json")
DOWNSTREAM_OF_PR=""
if [ -n "$MERGE_SHA" ]; then
  git -C "$PROJECT_ROOT" cat-file -e "${MERGE_SHA}^{commit}" 2>/dev/null \
    || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$MERGE_SHA" 2>/dev/null || true
  if git -C "$PROJECT_ROOT" merge-base --is-ancestor "$MERGE_SHA" "$BASE_SHA" 2>/dev/null; then
    DOWNSTREAM_OF_PR=1
  fi
fi

# Whether the diff still applies to the branch it targets. Free, and nothing else asks:
# aiter#2478 is five months old, both hunks conflict, and the review found that only by
# thinking to run this. symbols.txt reporting resolved imports reads as "no drift".
if git -C "$PROJECT_ROOT" -c core.fileMode=false apply --check "$WORK/pr.diff" 2>"$WORK/.err"; then
  echo "APPLIES: the diff still applies to $BASE_SHA" | tee "$WORK/applies.txt"
elif [ -n "$DOWNSTREAM_OF_PR" ]; then
  { echo "STALE: no longer applies to merge target $BASE_SHA -- but this PR was ALREADY"
    echo "  MERGED via $MERGE_SHA, and $BASE_SHA is downstream of that merge commit. This"
    echo "  is not drift needing a rebase -- it is double-application: the diff's own"
    echo "  changes are already part of $BASE_SHA's history, so re-applying them conflicts"
    echo "  by construction. merge-target/ below is checked out at $BASE_SHA, which is"
    echo "  AFTER this PR's own merge, not the PR's actual base -- do not use it to judge"
    echo "  what this PR changed."
    echo "  Recovery: read the pre-PR state directly from the merge commit's first parent:"
    echo "    git -C $PROJECT_ROOT show ${MERGE_SHA}^:<path>"
    sed 's/^/  /' "$WORK/.err"; } | tee "$WORK/applies.txt"
else
  { echo "STALE: no longer applies to merge target $BASE_SHA -- the PR needs a rebase,"
    echo "  and any CI result on it describes a tree that has moved"
    sed 's/^/  /' "$WORK/.err"; } | tee "$WORK/applies.txt"
fi
rm -f "$WORK/.err"

# Every first-party import the diff ADDS, resolved against the branch this PR merges
# INTO -- fetched fresh, not the PR base and not whatever is on disk. A stale root
# makes this check silently pass; that is the whole failure mode it exists to catch.
# $BASE_SHA is the base branch tip read from the API in Step 1, not a local ref and not the
# PR's historical merge base -- the two differ by exactly the window in which this class of
# breakage happens.
git -C "$PROJECT_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null \
  || git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$BASE_SHA" 2>/dev/null || true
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
TARGET_WT="$WORK/merge-target"
if git -C "$PROJECT_ROOT" worktree add --detach "$TARGET_WT" "$BASE_SHA" >/dev/null 2>&1; then
  "$SKILLS_ROOT/review-pr/triage.py" symbols "$WORK/pr.diff" "$TARGET_WT" \
    | tee "$WORK/symbols.txt"
  # KEPT. Removing it left the reviewer grepping whatever branch the local worktree is on:
  # of 47 findings an adversary killed in a 50-PR wave, ~3/4 were premises about code the
  # review never read on the tree that decides them. This is that tree, at BASE_SHA.
  echo "MERGE TARGET: $TARGET_WT (checked out at $BASE_SHA)" | tee "$WORK/merge_target.txt"
  echo "  read base files from there, or: git -C $PROJECT_ROOT show $BASE_SHA:<path>" \
    | tee -a "$WORK/merge_target.txt"
else
  echo "SKIPPED: could not check out base $BASE_SHA; symbol sweep not run" \
    | tee "$WORK/symbols.txt"
  echo "MERGE TARGET: unavailable -- use git -C $PROJECT_ROOT show $BASE_SHA:<path>" \
    | tee "$WORK/merge_target.txt"
fi

echo
echo "WORK=$WORK"
# Naming a file that was not written sends the reviewer looking for it. evidence.txt is
# produced only when a guard or a signature actually changed, so it is listed as such.
echo "artifacts: pr.diff pr_meta.json$([ -f "$WORK/pr_files.jsonl" ] && printf ' pr_files.jsonl') reviews.jsonl review_comments.json \
scope.json prior.jsonl base_head.txt rules.txt rules.json rules_expanded.txt \
test_quality.txt twins.txt ci_coverage.txt perf_claims.txt comment_only.txt \
guards.txt siblings.txt flydsl_bounds.txt kernel_tests.txt applies.txt symbols.txt \
merge_target.txt validation_requirement.json\
${HAVE_EVIDENCE:+ evidence.txt}${HAVE_RANGE_DIFF:+ range_diff.txt}"
