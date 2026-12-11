#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# A live review's fetch.sh, run for real in a git repository of its own, against a
# "GitHub" that is a local repository (git's url.<base>.insteadOf) and a gh stub:
#   - pr.diff is git's diff from the merge base to the head (merge_base_diff), so a PR
#     over GitHub's 20000-line diff cap is fetched whole and the run goes on; gh is
#     never asked for a diff;
#   - the head is the metadata's, fetched by its sha when the PR's ref has moved off it;
#   - a failed or timed-out run of runs.json gets its failed-step log, and a `gh run
#     view` that fails leaves gh's own error text in that run's log, never an empty
#     file; a cancelled or green run gets none, nor does a run that never started
#     (action_required, awaiting a maintainer's approval, or startup_failure): it has no
#     jobs, so gh has no log for it;
#   - it runs from a subdirectory of the repository, with a relative REVIEW_WORK.
# Exit 0 when every case holds.
set -uo pipefail
S="$(cd "$1" && pwd)"; T=$(mktemp -d)
g() { git -C "$1" -c user.name=t -c user.email=t@t "${@:2}"; }
O="$T/origin"; mkdir -p "$O"; g "$O" init -q -b main
echo base > "$O/a.txt"; g "$O" add -A; g "$O" commit -q -m base; FORK=$(g "$O" rev-parse HEAD)
g "$O" checkout -q -b pr
LINES=20500
seq 1 "$LINES" > "$O/big.txt"; g "$O" add -A; g "$O" commit -q -m big; HEAD=$(g "$O" rev-parse HEAD)
# The PR was force-pushed after its metadata was read: its ref names a commit that does
# not hold the metadata's head, which is fetched by its sha (as GitHub serves one).
g "$O" checkout -q -b pushed "$FORK"; echo later > "$O/c.txt"; g "$O" add -A; g "$O" commit -q -m later
g "$O" update-ref refs/pull/1/head "$(g "$O" rev-parse HEAD)"; g "$O" checkout -q main
# The base branch moved on past the fork: its tip (the metadata's baseRefOid) is not the
# merge base, and a diff from the tip would carry main's own change, reversed.
echo moved > "$O/a.txt"; g "$O" commit -q -am moved; BASE=$(g "$O" rev-parse HEAD)
# Main went on after the PR: the commit a merged PR merged as, then a later one.
echo merged > "$O/m.txt"; g "$O" add -A; g "$O" commit -q -m merged; MERGED=$(g "$O" rev-parse HEAD)
echo later > "$O/l.txt"; g "$O" add -A; g "$O" commit -q -m later; LATER=$(g "$O" rev-parse HEAD)
g "$O" branch -q -D pr pushed; g "$O" config uploadpack.allowAnySHA1InWant true
P="$T/repo"; git clone -q --no-local "$O" "$P"; mkdir -p "$P/.claude/skills"
ln -s "$S" "$P/.claude/skills/review-pr"
mkdir -p "$T/bin" "$T/tmp"
# fetch.sh fetches from https://github.com/x/y: here, the origin repository.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$O.insteadOf" GIT_CONFIG_VALUE_0="https://github.com/x/y"

# gh: the PR's metadata, an empty page of reviews and of inline comments, the base
# branch's tip, six CI runs (11 failed, its log; 12 failed, its log not served; 13
# green; 14 timed out, its log; 15 failed, its log expired, gh 2.87's text for GitHub's
# 410; 16 cancelled; 17 awaiting approval; 18 failed to start); no linked issue, and any other call -- a diff, a second run list among them --
# is refused and recorded.
cat > "$T/bin/gh" <<GH
#!/usr/bin/env bash
case "\$1 \$2" in
  "pr view")
    # STATE: a PR merged or closed (open by default); MERGE_OID, its merge commit,
    # asked for alone (merge_target), never with the metadata.
    case "\$*" in
      *"--json mergeCommit --jq"*) echo "\${MERGE_OID:-}" ;;
      *mergeCommit*|*mergedAt*) echo "\$*" >> "$T/refused"; exit 1 ;;
      *) python3 -c 'import json, os
print(json.dumps({"title": "big", "body": "", "number": 1, "labels": [], "files": [],
  "author": {"login": "someone"}, "reviews": [], "comments": [], "baseRefName": "main",
  "baseRefOid": "$BASE", "headRefOid": "$HEAD", "state": os.environ.get("STATE", "OPEN")}),
  end="")' ;;
    esac ;;
  "api graphql")
    # CUT: GitHub refuses the reviews, cutting a fetch short after it marked its run.
    [ -z "\${CUT:-}" ] || exit 1
    case "\$3" in
      --paginate) echo '[{"data":{"repository":{"pullRequest":{"reviews":{"pageInfo":{"hasNextPage":false,"endCursor":null},"nodes":[]}}}}}]' ;;
      *) exit 1 ;;
    esac ;;
  "api --paginate")
    case "\$3 \$4" in
      */comments*) : ;;
      # Every job at the head, in one call: a gpu job skipped (its workflow concluded
      # success) and a unit job that failed.
      "--slurp repos/x/y/commits/$HEAD/check-runs?per_page=100")
        # NOJOBS: GitHub refuses the head's jobs.
        [ -z "\${NOJOBS:-}" ] || exit 1
        echo '[{"total_count":2,"check_runs":[{"name":"gpu tests","head_sha":"$HEAD","status":"completed","conclusion":"skipped"},{"name":"unit tests","head_sha":"$HEAD","status":"completed","conclusion":"failure"}]}]' ;;
      *) echo "\$*" >> "$T/refused"; exit 1 ;;
    esac ;;
  "run list")
    case "\$*" in
      *--status*|*--jq*) echo "\$*" >> "$T/refused"; exit 1 ;;
      *) echo '[{"databaseId":11,"conclusion":"failure"},{"databaseId":12,"conclusion":"failure"},{"databaseId":13,"conclusion":"success"},{"databaseId":14,"conclusion":"timed_out"},{"databaseId":15,"conclusion":"failure"},{"databaseId":16,"conclusion":"cancelled"},{"databaseId":17,"conclusion":"action_required"},{"databaseId":18,"conclusion":"startup_failure"}]' ;;
    esac ;;
  "run view")
    case "\$3" in
      11) echo "build  step  boom" ;;
      12) echo "HTTP 502: Bad Gateway" >&2; exit 1 ;;
      14) echo "test  step  timed out" ;;
      15) echo "failed to get run log: HTTP 410: Server Error (https://api.github.com/repos/x/y/actions/runs/15/logs)" >&2; exit 1 ;;
      *) echo "\$*" >> "$T/refused"; exit 1 ;;
    esac ;;
  # TIP: the base branch's tip, when it has gone on past the base.
  # NOBRANCH: the base branch is gone (deleted or renamed), so it has no tip.
  "api repos/x/y/branches/main") [ -z "\${NOBRANCH:-}" ] || exit 1; echo "\${TIP:-$BASE}" ;;
  # The PRs GitHub associates with a commit: PR 1 for each sha in PR_COMMITS; NOPULLS,
  # GitHub refuses.
  "api repos/x/y/commits/"*"/pulls")
    [ -z "\${NOPULLS:-}" ] || exit 1
    sha=\${2#repos/x/y/commits/}; sha=\${sha%/pulls}
    case " \${PR_COMMITS:-} " in *" \$sha "*) echo 1 ;; esac ;;
  *) echo "\$*" >> "$T/refused"; echo "gh stub: \$*" >&2; exit 1 ;;
esac
GH
chmod +x "$T/bin/gh"

fails=0
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; else echo "  ✅ $1"; fi
}

# Run from a subdirectory of the repository, the scratch dir named relative to it:
# fetch.sh moves to the top level itself.
W="$T/work"; mkdir -p "$W" "$P/sub"
rc=0; (cd "$P/sub" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK=../../work bash "$S/fetch.sh" 'x/y#1') \
  > "$T/out" 2>&1 || rc=$?
check "a PR over GitHub's 20000-line diff cap is fetched, and the fetch goes on" "$rc" "0"
[ "$rc" -eq 0 ] || sed 's/^/    /' "$T/out"
check "its pr.diff is git's, every line of it" "$(grep -c '^+[0-9]' "$W/pr.diff" 2>/dev/null)" "$LINES"
check "the same bytes as git's diff from the merge base to the head" \
  "$(cmp -s "$W/pr.diff" <(git -C "$P" diff --no-ext-diff --no-textconv --diff-algorithm=myers -M --binary "$FORK" "$HEAD") && echo same || echo differs)" "same"
check "gh was asked for no diff, nor anything else it does not answer" \
  "$(cat "$T/refused" 2>/dev/null)" ""
check "the run's facts were recorded from it" "$([ -s "$W/scope.json" ] && echo yes || echo no)" "yes"
check "a failed run's failed-step log is fetched" "$(cat "$W/ci/failed-11.log" 2>/dev/null)" "build  step  boom"
check "a log gh could not fetch holds gh's error, not nothing" \
  "$(cat "$W/ci/failed-12.log" 2>/dev/null)" "HTTP 502: Bad Gateway"
check "a green run has no log" "$([ -e "$W/ci/failed-13.log" ] && echo yes || echo no)" "no"
check "every job at the head is fetched in one call: a skipped one reads as skipped" \
  "$(grep -c '"conclusion":"skipped"' "$W/ci/check_runs.json" 2>/dev/null)" "1"
check "the jobs are facts a seat copies" "$(grep -c ' ci/check_runs.json' "$W/artifacts.txt")" "1"
check "a timed-out run's failed-step log is fetched" "$(cat "$W/ci/failed-14.log" 2>/dev/null)" "test  step  timed out"
check "an expired log holds gh's 410 error" "$(cat "$W/ci/failed-15.log" 2>/dev/null)" \
  "failed to get run log: HTTP 410: Server Error (https://api.github.com/repos/x/y/actions/runs/15/logs)"
check "a cancelled run has no log" "$([ -e "$W/ci/failed-16.log" ] && echo yes || echo no)" "no"
check "a run awaiting approval has no log" "$([ -e "$W/ci/failed-17.log" ] && echo yes || echo no)" "no"
check "a run that failed to start has no log" "$([ -e "$W/ci/failed-18.log" ] && echo yes || echo no)" "no"
check "run from a subdirectory, the merge target is in the scratch dir" \
  "$([ -f "$W/merge-target/a.txt" ] && echo yes || echo no)" "yes"
check "the merge target is a worktree locked as review-pr's, which is how a later fetch finds it" \
  "$(git -C "$P" worktree list --porcelain | grep -c '^locked review-pr$')" "1"
# A second fetch into a run already fetched (a second finder re-running Step 0) is refused
# before it writes anything: every finder's steps.json and the merge target are as they were.
echo filled > "$W/finder-a/steps.json"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W" bash "$S/fetch.sh" 'x/y#1') \
  > "$T/out2" 2>&1 || rc=$?
check "a second fetch into a fetched run is refused" "$rc" "1"
check "and leaves a finder's steps.json as it was" "$(cat "$W/finder-a/steps.json")" "filled"
# A day-old review's merge target is a run someone may still read (another session's, in
# a shared repository): the next fetch leaves it.
touch -d '2 days ago' "$W/merge-target"
# Its REVIEW_WORK is a bare relative name, and CDPATH names a directory holding one alike:
# the run is the caller's directory, never the one CDPATH would find.
# A review's merge target whose directory is already gone: the next fetch unlocks its
# record (git's own prune then expires it) instead of leaving it locked for ever.
g "$P" worktree add -q --lock --reason review-pr --detach "$T/gone" "$FORK"
rm -rf "$T/gone"
W2="$P/w2rel"; mkdir -p "$W2" "$T/decoy/w2rel"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" CDPATH="$T/decoy" REVIEW_WORK=w2rel \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out3" 2>&1 || rc=$?
check "a later fetch runs" "$rc" "0"
check "into the caller's relative REVIEW_WORK, with CDPATH set" \
  "$([ -s "$W2/pr.diff" ] && [ -z "$(ls -A "$T/decoy/w2rel")" ] && echo yes || echo no)" "yes"
check "and leaves the day-old review's merge target, still locked" \
  "$([ -e "$W/merge-target/a.txt" ] && echo kept || echo removed)" "kept"
check "beside its own" "$(git -C "$P" worktree list --porcelain | grep -c '^locked review-pr$')" "2"
check "and unlocks the one whose directory is gone" \
  "$(git -C "$P" worktree list --porcelain | grep -A3 "^worktree $T/gone\$" | grep -c '^locked')" "0"
check "the run is marked as fetch.sh's" "$([ -f "$W2/review-pr.run" ] && echo yes || echo no)" "yes"
check "and its fetch finished: artifacts.txt is there, no finder's file on it" \
  "$([ -f "$W2/artifacts.txt" ] && ! grep -q steps.json "$W2/artifacts.txt" && echo yes || echo no)" "yes"
check "every file the fetch wrote is listed, the GraphQL pages of the reviews among them" \
  "$(grep -c ' reviews_graphql.json' "$W2/artifacts.txt")" "1"
check "and both finders' directories hold the skeleton" \
  "$([ -s "$W2/finder-a/steps.json" ] && [ -s "$W2/finder-b/steps.json" ] && echo yes || echo no)" "yes"
# _panel.FETCHED, what artifacts requires, is what fetch.sh writes into every run.
missing=$(python3 -c '
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import _panel
print(" ".join(n for n in _panel.FETCHED if not (pathlib.Path(sys.argv[2]) / n).is_file()))' "$S" "$W2")
check "every fact the panel requires of a fetch is one fetch.sh wrote" "$missing" ""
# A fetch whose head's jobs GitHub refuses has not finished: no run a finder could cite.
W4="$T/nojobs"; mkdir -p "$W4"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W4" NOJOBS=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out8" 2>&1 || rc=$?
check "a fetch whose CI jobs could not be listed fails, and is not marked finished" \
  "$([ "$rc" -ne 0 ] && [ ! -e "$W4/artifacts.txt" ] && grep -q 'jobs could not be listed' "$T/out8" && echo yes || echo no)" "yes"
git -C "$P" worktree remove --force --force "$W4/merge-target" > /dev/null 2>&1
# A fetch cut short (here: GitHub refuses the reviews, after the run was marked and its
# metadata written) leaves a run no later step takes, and fetch.sh says so on a retry.
W3="$T/cut"; mkdir -p "$W3"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W3" CUT=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out4" 2>&1 || rc=$?
check "a fetch cut short fails" "$([ "$rc" -ne 0 ] && echo yes || echo no)" "yes"
check "and leaves a marked run with no artifacts.txt" \
  "$([ -f "$W3/review-pr.run" ] && [ -s "$W3/pr_meta.json" ] && [ ! -e "$W3/artifacts.txt" ] && echo yes || echo no)" "yes"
mkdir -p "$W3/finder-a"; echo '{}' > "$W3/finder-a/steps.json"
rc=0; python3 "$S/_panel.py" check "$W3" finder-a > "$T/out5" 2>&1 || rc=$?
check "which check refuses as a fetch that did not finish" \
  "$rc $(grep -c 'fetch did not finish' "$T/out5")" "1 1"
rc=0; bash "$S/render.sh" finder "$W3" finder-a > "$T/out6" 2>&1 || rc=$?
check "and render.sh too, printing no prompt" \
  "$([ "$rc" -ne 0 ] && grep -q 'fetch did not finish' "$T/out6" && ! grep -q 'You are finder' "$T/out6" && echo yes || echo no)" "yes"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W3" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out7" 2>&1 || rc=$?
check "a retry into it is refused, naming the fetch that did not finish" \
  "$rc $(grep -c 'a fetch that did not finish' "$T/out7")" "1 1"
# A merged or closed PR's merge target is the base as the PR left it: the merged one's,
# below its merge commit; the closed one's, the base GitHub recorded for it -- never
# the tip, which holds what came after the PR.
for state in MERGED CLOSED; do
  Ws="$T/$state"; mkdir -p "$Ws"
  rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$Ws" STATE=$state \
    MERGE_OID="$([ $state = MERGED ] && echo "$MERGED")" PR_COMMITS="$MERGED" \
    TIP="$LATER" \
    bash "$S/fetch.sh" 'x/y#1') > "$T/out-$state" 2>&1 || rc=$?
  check "a $state PR is fetched" "$rc" "0"
  [ "$rc" -eq 0 ] || sed 's/^/    /' "$T/out-$state"
  check "its merge target is the base it left, not the tip past it" \
    "$(cat "$Ws/base_head.txt" 2>/dev/null)" "$BASE"
  check "and the merge target holds nothing that came after it" \
    "$([ -e "$Ws/merge-target/m.txt" ] || [ -e "$Ws/merge-target/l.txt" ] && echo leaks || echo clean)" "clean"
  check "merge_target.txt says which base it is" \
    "$(grep -c "$([ $state = MERGED ] && echo 'below its merge commit' || echo 'when it was closed')" "$Ws/merge_target.txt")" "1"
  check "no file of the run names the commit the PR merged as, or any after it" \
    "$(grep -rlE --exclude-dir=merge-target --exclude-dir=head "$MERGED|$LATER" "$Ws" | wc -l)" "0"
  git -C "$P" worktree remove --force --force "$Ws/merge-target" > /dev/null 2>&1
done
# A merged PR whose merge commit GitHub does not give: no merge target, the fetch stops,
# and it has written no commit past the PR anywhere -- the base tip is never asked for.
Wf="$T/MERGED-unknown"; mkdir -p "$Wf"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$Wf" STATE=MERGED \
  MERGE_OID= TIP="$LATER" bash "$S/fetch.sh" 'x/y#1') > "$T/out-unknown" 2>&1 || rc=$?
check "a merged PR with no merge commit to read stops the fetch" \
  "$rc $(grep -c 'no merge target' "$T/out-unknown")" "1 1"
check "and leaves no file naming a commit after the PR" \
  "$(grep -rlE "$MERGED|$LATER" "$Wf" | wc -l)" "0"
git -C "$P" worktree remove --force --force "$W/merge-target" > /dev/null 2>&1
git -C "$P" worktree remove --force --force "$W2/merge-target" > /dev/null 2>&1

# A merged PR of two commits, merged each way GitHub merges: its merge target is the
# base just below its own commits -- a merge commit's first parent; past the squash
# commit; past each rebased commit -- never a commit holding part of the PR.
R="$T/merges"; mkdir -p "$R"; g "$R" init -q -b main
echo b > "$R/b.txt"; g "$R" add -A; g "$R" commit -q -m base; B=$(g "$R" rev-parse HEAD)
g "$R" checkout -q -b pr
echo 1 > "$R/p1.txt"; g "$R" add -A; g "$R" commit -q -m p1
echo 2 > "$R/p2.txt"; g "$R" add -A; g "$R" commit -q -m p2; PH=$(g "$R" rev-parse HEAD)
g "$R" checkout -q main
g "$R" checkout -q -b merged main; g "$R" merge -q --no-ff -m merge pr; M_MERGE=$(g "$R" rev-parse HEAD)
g "$R" checkout -q -b squashed main; g "$R" merge -q --squash pr; g "$R" commit -q -m squash
M_SQUASH=$(g "$R" rev-parse HEAD)
g "$R" checkout -q -b rebased main; g "$R" cherry-pick "$PH~1" "$PH" > /dev/null
M_REBASE=$(g "$R" rev-parse HEAD)
# Main changed a line beside a PR hunk before the rebase, so no rebased commit's patch
# is its original's: GitHub's association of each commit with the PR decides, not the
# patch.
g "$R" checkout -q -b drifted main; echo b2 > "$R/b.txt"; g "$R" commit -q -am drift
B2=$(g "$R" rev-parse HEAD); g "$R" cherry-pick "$PH~1" "$PH" > /dev/null
M_DRIFT=$(g "$R" rev-parse HEAD)
target_of() {  # <merge commit> <the commits GitHub associates with the PR> [env...]
  echo '{"state": "MERGED"}' > "$R/pr_meta.json"
  env PATH="$T/bin:$PATH" WORK="$R" PROJECT_ROOT="$R" REPO_URL=none REPO=x/y PR=1 \
    MERGE_OID="$1" PR_COMMITS="$2" "${@:3}" bash -c 'source "$1/_fetch_lib.sh"; merge_target' \
    _ "$S" 2>/dev/null | cut -d' ' -f1
}
check "a PR merged by a merge commit: the target is its first parent" \
  "$(target_of "$M_MERGE" "")" "$B"
check "a PR merged by a squash: the target is below the squash commit" \
  "$(target_of "$M_SQUASH" "$M_SQUASH")" "$B"
check "a PR merged by a rebase: the target is below every rebased commit" \
  "$(target_of "$M_REBASE" "$M_REBASE $(g "$R" rev-parse "$M_REBASE^")")" "$B"
check "a rebase whose patches main's change altered: the target is still below them" \
  "$(target_of "$M_DRIFT" "$M_DRIFT $(g "$R" rev-parse "$M_DRIFT^")")" "$B2"
check "a GitHub that cannot be asked gives no target, never a guess" \
  "$(target_of "$M_SQUASH" "$M_SQUASH" NOPULLS=1)" ""
# An open PR whose base branch is gone: the base GitHub recorded, named as such; with
# none recorded, no target, and the fetch says so of an open PR.
open_target() {  # <pr_meta.json>
  echo "$1" > "$R/pr_meta.json"
  env PATH="$T/bin:$PATH" WORK="$R" PROJECT_ROOT="$R" REPO_URL=none REPO=x/y PR=1 \
    NOBRANCH=1 bash -c 'source "$1/_fetch_lib.sh"; merge_target' _ "$S" 2>/dev/null
}
check "an open PR with no base branch: its recorded base, said to be historical" \
  "$(open_target "{\"state\": \"OPEN\", \"baseRefName\": \"main\", \"baseRefOid\": \"$B\"}")" \
  "$B the base GitHub recorded for this PR, its branch having no tip (historical: staleness cannot be judged)"
check "with no recorded base either: no target" \
  "$(open_target '{"state": "OPEN", "baseRefName": "main"}' || echo none)" "none"
Wo="$T/OPEN-nobase"; mkdir -p "$Wo"
(cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$Wo" NOBRANCH=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-nobase" 2>&1
check "a fetch of an open PR with no base branch names the recorded base it took" \
  "$(grep -c "the base GitHub recorded for this PR, its branch having no tip" "$Wo/merge_target.txt")" "1"
git -C "$P" worktree remove --force --force "$Wo/merge-target" > /dev/null 2>&1

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
