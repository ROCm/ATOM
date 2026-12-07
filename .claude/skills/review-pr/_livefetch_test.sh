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
#   - a gh metadata call that fails ends the fetch with gh's own words, and run_one.sh's
#     fetch_work classifies it as the runner's (env), that output in the log.
# Exit 0 when every case holds.
set -uo pipefail
S="$1"; T=$(mktemp -d)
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
g "$O" branch -q -D pr pushed; g "$O" config uploadpack.allowAnySHA1InWant true
P="$T/repo"; git clone -q --no-local "$O" "$P"; mkdir -p "$P/.claude/skills"
ln -s "$S" "$P/.claude/skills/review-pr"
mkdir -p "$T/bin" "$T/tmp"
# fetch.sh fetches from https://github.com/x/y: here, the origin repository.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$O.insteadOf" GIT_CONFIG_VALUE_0="https://github.com/x/y"

# gh: the PR's metadata (or, with GH_META_FAIL, a failure), an empty page of reviews and
# of inline comments, the base branch's tip; no file list, no linked issue, and any
# other call -- a diff among them -- is refused and recorded.
cat > "$T/bin/gh" <<GH
#!/usr/bin/env bash
case "\$1 \$2" in
  "pr view")
    if [ -n "\${GH_META_FAIL:-}" ]; then echo "HTTP 502: Bad Gateway (https://api.github.com/graphql)" >&2; exit 1; fi
    printf '%s' '{"title": "big", "body": "", "number": 1, "labels": [], "files": [],
      "author": {"login": "someone"}, "reviews": [], "comments": [], "baseRefName": "main",
      "baseRefOid": "$BASE", "headRefOid": "$HEAD", "state": "OPEN", "mergedAt": null,
      "mergeCommit": null}' ;;
  "api graphql")
    case "\$3" in
      --paginate) echo '[{"data":{"repository":{"pullRequest":{"reviews":{"pageInfo":{"hasNextPage":false,"endCursor":null},"nodes":[]}}}}}]' ;;
      *) exit 1 ;;
    esac ;;
  "api --paginate")
    case "\$3 \$4" in
      */comments*) : ;;
      "--slurp repos/x/y/actions/runs?head_sha=$HEAD&per_page=100") echo '[{"total_count": 0, "workflow_runs": []}]' ;;
      *) exit 1 ;;
    esac ;;
  "api repos/x/y/branches/main") echo "$BASE" ;;
  "api rate_limit") echo 5000 ;;
  *) echo "\$*" >> "$T/refused"; echo "gh stub: \$*" >&2; exit 1 ;;
esac
GH
chmod +x "$T/bin/gh"

fails=0
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; else echo "  ✅ $1"; fi
}

W="$T/work"; mkdir -p "$W"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W" bash "$S/fetch.sh" 1 x/y) \
  > "$T/out" 2>&1 || rc=$?
check "a PR over GitHub's 20000-line diff cap is fetched, and the fetch goes on" "$rc" "0"
[ "$rc" -eq 0 ] || sed 's/^/    /' "$T/out"
check "its pr.diff is git's, every line of it" "$(grep -c '^+[0-9]' "$W/pr.diff" 2>/dev/null)" "$LINES"
check "the same bytes as git's diff from the merge base to the head" \
  "$(cmp -s "$W/pr.diff" <(git -C "$P" diff --no-ext-diff --no-textconv --diff-algorithm=myers -M --binary "$FORK" "$HEAD") && echo same || echo differs)" "same"
check "gh was asked for no diff, nor anything else it does not answer" \
  "$(cat "$T/refused" 2>/dev/null)" ""
check "the run's facts were recorded from it" "$([ -s "$W/scope.json" ] && echo yes || echo no)" "yes"
check "the head's CI evidence is listed for the agents, in ci/manifest.json (_ci.py)" \
  "$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["head"], m["runs"], "not_available" in m)' "$W/ci/manifest.json" 2>&1)" \
  "$HEAD [] False"
git -C "$P" worktree remove --force "$W/merge-target" > /dev/null 2>&1

# The metadata call fails: the fetch ends with gh's words, and fetch_work says env.
{ echo 'set -e'
  printf '. %q\n' "$S/_run_lib.sh"
  echo 'say() { :; }'
  echo 'fail() { printf "%s" "$1" > "$T/class"; exit 1; }'
  echo 'REVIEW_PR_RUN_DIR=$(mktemp -d "$T/review-pr-XXXXXX")'
  echo 'fetch_work'
} > "$T/region.sh"
(cd "$P" && PATH="$T/bin:$PATH" GH_META_FAIL=1 SKILL="$S" PROJ="$P" GH_FALLBACK_TOK="" PR=1 \
  REPO=x/y T="$T" bash "$T/region.sh") > "$T/log" 2>&1
check "a failed metadata call is the runner's" "$(cat "$T/class" 2>/dev/null)" "env"
check "with gh's own reason in the log" "$(grep -c 'HTTP 502: Bad Gateway' "$T/log")" "1"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
