#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# A replay's raw API records (fetch.sh RAW) never outlive fetch.sh: an unusable
# ATOM_REVIEW_HEAD is refused before the directory is made, and a step that fails after
# it is made leaves nothing behind. fetch.sh runs for real, in a git repository of its
# own, with gh stubbed. Exit 0 when every case holds.
set -uo pipefail
S="$1"; T=$(mktemp -d)
mkdir -p "$T/repo/.claude/skills" "$T/bin" "$T/tmp" "$T/work"
ln -s "$S" "$T/repo/.claude/skills/review-pr"
git -C "$T/repo" init -q

# gh: the PR's metadata and an empty page of reviews; the base branch's tip, the first
# call a replay makes after its RAW directory exists, fails.
cat > "$T/bin/gh" <<'GH'
#!/usr/bin/env bash
case "$1 $2" in
  "pr view") echo '{"baseRefName": "main", "mergeCommit": null}' ;;
  "api graphql")
    echo '[{"data":{"repository":{"pullRequest":{"reviews":{"pageInfo":{"hasNextPage":false,"endCursor":null},"nodes":[]}}}}}]' ;;
  "api --paginate") : ;;
  *) echo "gh stub: $*" >&2; exit 1 ;;
esac
GH
chmod +x "$T/bin/gh"

fails=0
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; else echo "  ✅ $1"; fi
}
fetch() {  # <ATOM_REVIEW_HEAD>: fetch.sh's exit code; its stderr in T/err
  (cd "$T/repo" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$T/work" \
    ATOM_REVIEW_HEAD="$1" bash "$S/fetch.sh" 1 x/y) > /dev/null 2> "$T/err"
}
left() { find "$T/tmp" -mindepth 1 -maxdepth 1 -name 'review-pr-raw-*' | wc -l; }

fetch not-a-sha; rc=$?
check "an unusable head is refused" "$rc $(grep -c 'full 40-hex' "$T/err")" "1 1"
check "before any raw directory is made" "$(left)" "0"

fetch 0123456789abcdef0123456789abcdef01234567; rc=$?
check "a step failing after the raw directory exists fails the fetch" \
  "$rc $(grep -c 'cannot read the tip' "$T/err")" "1 1"
check "and leaves no raw directory behind" "$(left)" "0"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
