#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Run fetch.sh's replay_repo (_fetch_lib.sh, which fetch.sh sources) on a checkout that
# has a later main, a later branch, tags (one on the replayed base, which a fetch would
# follow), a FETCH_HEAD, eval cases, tests and archived reports, and assert the repository
# the agents get holds only what the replayed head and the base tip of that time reach,
# the skill as it ships, and nothing that names the checkout it came from.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
g() { git -C "$1" -c user.name=t -c user.email=t@t "${@:2}"; }
P="$T/proj"; mkdir -p "$P/.claude/skills"
g "$P" init -q -b main
echo base > "$P/a.py"; echo "# review" > "$P/REVIEW.md"; g "$P" add -A; g "$P" commit -q -m base
BASE=$(g "$P" rev-parse HEAD)
g "$P" checkout -q -b pr; echo head >> "$P/a.py"; g "$P" commit -q -am head; HEAD=$(g "$P" rev-parse HEAD)
g "$P" checkout -q main; echo later >> "$P/a.py"; g "$P" commit -q -am "the later fix"
LATER=$(g "$P" rev-parse HEAD)
g "$P" checkout -q -b fix-branch; echo answer > "$P/b.py"; g "$P" add -A; g "$P" commit -q -m answer
ANSWER=$(g "$P" rev-parse HEAD)
g "$P" checkout -q main; g "$P" tag v9 "$LATER"; g "$P" tag v1 "$BASE"
printf '%s\t\tbranch main\n' "$LATER" > "$P/.git/FETCH_HEAD"
mkdir -p "$P/.claude/skills/review-pr/evals"
cp "$S/SKILL.md" "$S/_asof.py" "$S/_scope.py" "$S/_panel.py" "$S/_identity.py" "$S/_panel_test.py" \
  "$P/.claude/skills/review-pr/"
echo key > "$P/.claude/skills/review-pr/evals/cases.yaml"
mkdir -p "$P/.claude/skills/review-pr/reports/PR-1"; echo verdict > "$P/.claude/skills/review-pr/reports/PR-1/card.md"
WORK="$T/review-pr-abc123"; mkdir -p "$WORK"
{ echo 'set -euo pipefail'
  printf 'PROJECT_ROOT=%s\nSKILLS_ROOT=%s\nWORK=%s\nATOM_REVIEW_HEAD=%s\nAS_OF_BASE=%s\n' \
    "$P" "$P/.claude/skills" "$WORK" "$HEAD" "$BASE"
  printf '. %q\nreplay_repo\n' "$S/_fetch_lib.sh"
  echo 'echo "ROOT=$PROJECT_ROOT"'
} > "$T/block.sh"
out=$(bash "$T/block.sh" 2>&1)
R="$WORK/repo"
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; fi
}
check "every later git command works in the replay's repository" "$out" "ROOT=$R"
check "the replayed head is there" "$(g "$R" cat-file -t "$HEAD" 2>&1)" "commit"
check "the base tip of that time is there" "$(g "$R" cat-file -t "$BASE" 2>&1)" "commit"
check "today's main is not" "$(g "$R" cat-file -t "$LATER" >/dev/null 2>&1; echo $?)" "128"
check "a later branch is not" "$(g "$R" cat-file -t "$ANSWER" >/dev/null 2>&1; echo $?)" "128"
check "no remote" "$(g "$R" remote | wc -l)" "0"
check "no tag" "$(g "$R" tag | wc -l)" "0"
check "no FETCH_HEAD" "$([ -e "$R/.git/FETCH_HEAD" ] && echo yes || echo no)" "no"
check "only the two refs" "$(g "$R" for-each-ref --format='%(refname)' | tr '\n' ' ')" \
  "refs/heads/replay-base refs/heads/replay-head "
check "every object reachable from them, and nothing else" \
  "$(g "$R" cat-file --batch-all-objects --batch-check | wc -l | tr -d ' ')" \
  "$(g "$P" rev-list --objects "$HEAD" "$BASE" | wc -l | tr -d ' ')"
check "the temporary refs are gone from the checkout" \
  "$(g "$P" for-each-ref refs/review-pr-replay | wc -l)" "0"
check "the skill is copied in" "$([ -f "$R/.claude/skills/review-pr/SKILL.md" ] && echo yes)" "yes"
check "its eval cases are not" "$([ -e "$R/.claude/skills/review-pr/evals" ] && echo yes || echo no)" "no"
check "nor its tests, which may name a case" \
  "$([ -e "$R/.claude/skills/review-pr/_panel_test.py" ] && echo yes || echo no)" "no"
check "nor its archived reports" "$([ -e "$R/.claude/skills/review-pr/reports" ] && echo yes || echo no)" "no"
check "nothing in its .git names the checkout (no reflog, no remote, no FETCH_HEAD)" \
  "$(grep -rlF "$P" "$R/.git" | wc -l | tr -d ' ')" "0"
check "REVIEW.md is copied in" "$(cat "$R/REVIEW.md")" "# review"
# GitHub's file list is the PR's current head's: a replay neither asks for it nor has one,
# while a live review does.
files_of() {  # <ATOM_REVIEW_HEAD or ''> -> whether gh was asked and pr_files.jsonl written
  local w; w=$(mktemp -d "$T/fl.XXXX")
  { echo 'set -euo pipefail'
    printf 'WORK=%s\nREPO=o/r\nPR=1\nATOM_REVIEW_HEAD=%s\n' "$w" "$1"
    printf 'gh() { echo asked >> %s/gh; echo "{}"; }\n' "$w"
    printf '. %q\npr_file_list\n' "$S/_fetch_lib.sh"
  } | bash
  echo "gh:$([ -e "$w/gh" ] && echo asked || echo no) list:$([ -e "$w/pr_files.jsonl" ] && echo yes || echo no)"
}
check "a replay asks GitHub for no file list" "$(files_of "$HEAD")" "gh:no list:no"
check "a live review does" "$(files_of '')" "gh:asked list:yes"
# The reviews and inline comments (pr_reviews, inline_comments), against gh as it answers:
# the reviews' pages recorded from gh (testdata/reviews_graphql.json), one array with
# --slurp and the pages one after another without it; the REST comments, one per line.
# reviews.jsonl holds every page's reviews; the bot's own inline comment is left out.
reviews_of() {  # -> reviews.jsonl's authors, then comments.txt's lines, or "failed"
  local w; w=$(mktemp -d "$T/rv.XXXX")
  { echo 'set -euo pipefail'
    printf 'WORK=%s\nSKILLS_ROOT=%s\nREPO=o/r\nPR=1\nexport ATOM_BOT_LOGIN=aiter-bot\n' "$w" "$(dirname "$S")"
    printf 'REC=%q\n' "$S/testdata/reviews_graphql.json"
    cat <<'STUB'
gh() {
  case " $* " in
    *" graphql --paginate --slurp "*) cat "$REC" ;;
    *" graphql --paginate "*) python3 -c 'import json, sys; [print(json.dumps(p)) for p in json.load(open(sys.argv[1]))]' "$REC" ;;
    # Two pages of inline comments; gh reads past the first only with --paginate.
    *" repos/o/r/pulls/1/comments "*)
      echo '{"user": {"login": "maint", "type": "User"}, "body": "fix x", "path": "a.py", "line": 3}'
      echo '{"user": {"login": "aiter-bot", "type": "User"}, "body": "mine", "path": "a.py", "line": 4}'
      case " $* " in
        *" --paginate "*) echo '{"user": {"login": "rev2", "type": "User"}, "body": "page two", "path": "b.py", "line": 9}' ;;
      esac ;;
    *) return 1 ;;
  esac
}
STUB
    printf '. %q\npr_reviews\ninline_comments\n' "$S/_fetch_lib.sh"
  } | bash >/dev/null 2>&1 || { echo "failed"; return; }
  python3 -c 'import json, sys; print(*[json.loads(l)["user"] for l in open(sys.argv[1])])' "$w/reviews.jsonl"
  tr '\n' '|' < "$w/comments.txt"
}
check "pr_reviews reads every page gh slurps and every page of inline comments, and inline_comments leaves the bot's own out" \
  "$(reviews_of)" "copilot-pull-request-reviewer valar-cop valarLip
[INLINE maint] a.py:3|  fix x|[INLINE rev2] b.py:9|  page two|"

# Whether the PR still merges into its merge target is git's own merge of the two commits
# (applies_check), the same question live and in a replay: a binary file the diff text
# cannot carry, and the checkout's own working tree, change nothing.
Q="$T/merge"; mkdir -p "$Q"; g "$Q" init -q -b main
printf 'a\nb\nc\n' > "$Q/t.py"; printf '\x89PNG\x00\x01' > "$Q/i.png"; g "$Q" add -A; g "$Q" commit -q -m base
g "$Q" checkout -q -b pr; printf 'a\nB\nc\n' > "$Q/t.py"; printf '\x89PNG\x00\x02' > "$Q/i.png"
g "$Q" commit -q -am pr; QPR=$(g "$Q" rev-parse HEAD)
g "$Q" checkout -q main; printf 'z\n' > "$Q/other.py"; g "$Q" add -A; g "$Q" commit -q -m later
QCLEAN=$(g "$Q" rev-parse HEAD)
g "$Q" checkout -q -b conf; printf 'a\nX\nc\n' > "$Q/t.py"; g "$Q" commit -q -am conflict
QCONF=$(g "$Q" rev-parse HEAD)
g "$Q" checkout -q main; g "$Q" merge -q --no-ff -m merged pr; QM=$(g "$Q" rev-parse HEAD)
g "$Q" commit -q --allow-empty -m after; QAFTER=$(g "$Q" rev-parse HEAD)
printf 'junk\n' > "$Q/t.py"   # the checkout's working tree, dirty: it must not matter
# applies_check as fetch.sh runs it: pr_meta.json names the PR's base and head, and
# attr_source takes the run's attribute source from it (_scope.attr_source).
check_prelude() {  # <work> <repo> <base> <head> <merge commit> -> the script's first lines
  printf '{"baseRefOid": "%s", "headRefOid": "%s"}' "$3" "$4" > "$1/pr_meta.json"
  printf 'WORK=%s\nPROJECT_ROOT=%s\nSKILLS_ROOT=%s\nBASE_SHA=%s\nHEAD_SHA=%s\nMERGE_SHA=%s\n' \
    "$1" "$2" "$(dirname "$S")" "$3" "$4" "$5"
  printf '. %q\nattr_source\n' "$S/_fetch_lib.sh"
}
applies_in() {  # <repo> <base> <head> [merge commit] -> applies.json's applies and merged_into_base
  local w; w=$(mktemp -d "$T/ap.XXXX")
  { check_prelude "$w" "$1" "$2" "$3" "${4:-}"; echo 'applies_check >/dev/null'; } | bash
  python3 -c 'import json, sys; f = json.load(open(sys.argv[1])); print(f["applies"], f["merged_into_base"])' "$w/applies.json"
}
applies_of() { applies_in "$Q" "$@"; }
check "a head that merges cleanly, a binary change and a dirty checkout notwithstanding, applies" \
  "$(applies_of "$QCLEAN" "$QPR")" "True False"
check "a head that conflicts with the merge target is stale" "$(applies_of "$QCONF" "$QPR")" "False False"
check "a commit git cannot read is no answer, not stale" \
  "$(applies_of "$QCLEAN" eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee)" "None False"
check "a PR already merged into the merge target applies, and says it is merged" \
  "$(applies_of "$QAFTER" "$QPR" "$QM")" "True True"
# Two commits with no merge base: no attribute source, so no answer, never git's merge
# at the checkout's attributes.
g "$Q" checkout -q --orphan alone; printf 'q\n' > "$Q/t.py"; g "$Q" commit -q -am alone
QALONE=$(g "$Q" rev-parse HEAD); g "$Q" checkout -q -f main; printf 'junk\n' > "$Q/t.py"
check "a head with no merge base is no answer" "$(applies_of "$QCLEAN" "$QALONE")" "None False"
# hostile19: the PR adds `*.cpp merge=union` and is checked out; its line conflicts with
# the merge target's. The merge drivers are the merge base's: still stale.
U="$T/union"; mkdir -p "$U"; g "$U" init -q -b main
printf 'a\nb\nc\n' > "$U/k.cpp"; g "$U" add -A; g "$U" commit -q -m base
g "$U" checkout -q -b pr; printf 'a\nP\nc\n' > "$U/k.cpp"; printf '*.cpp merge=union\n' > "$U/.gitattributes"
g "$U" add -A; g "$U" commit -q -m pr; UPR=$(g "$U" rev-parse HEAD)
g "$U" checkout -q main; printf 'a\nM\nc\n' > "$U/k.cpp"; g "$U" commit -q -am main; UMAIN=$(g "$U" rev-parse HEAD)
g "$U" checkout -q pr
check "a PR's own merge=union, checked out, does not make a conflicting head apply" \
  "$(applies_in "$U" "$UMAIN" "$UPR")" "False False"
# A replay's pr.diff (replay_diff): git's diff from the merge base at its attributes, so
# the PR's own `*.cpp -diff`, checked out, leaves its C++ change text; no change fails.
g "$U" checkout -q pr; printf '*.cpp -diff\n' > "$U/.gitattributes"; g "$U" commit -q -am nodiff
UND=$(g "$U" rev-parse HEAD); UBASE=$(g "$U" merge-base main pr)
replay_diff_of() {  # <base> <head> -> the diff's line for k.cpp's change, or the exit code
  local w; w=$(mktemp -d "$T/rd.XXXX")
  printf '{"baseRefOid": "%s", "headRefOid": "%s"}' "$1" "$2" > "$w/pr_meta.json"
  { printf 'WORK=%s\nPROJECT_ROOT=%s\nSKILLS_ROOT=%s\n' "$w" "$U" "$(dirname "$S")"
    printf '. %q\nreplay_diff\n' "$S/_fetch_lib.sh"; } | bash 2>/dev/null || { echo "rc=$?"; return; }
  grep -E '^\+P$|^Binary' "$w/pr.diff"
}
check "a replay's pr.diff reads the merge base's attributes" "$(replay_diff_of "$UBASE" "$UND")" "+P"
check "a replay with no change fails" "$(replay_diff_of "$UBASE" "$UBASE")" "rc=1"
merged_tree_of() {  # <base> <head> -> the type git gives applies.json's merged_tree, or None
  local w; w=$(mktemp -d "$T/mt.XXXX")
  { check_prelude "$w" "$Q" "$1" "$2" ""; echo 'applies_check >/dev/null'; } | bash
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["merged_tree"])' "$w/applies.json" \
    | { read -r t; [ "$t" = None ] && echo None || git -C "$Q" cat-file -t "$t"; }
}
check "a clean merge records git's merged tree" "$(merged_tree_of "$QCLEAN" "$QPR")" "tree"
check "a conflict records none" "$(merged_tree_of "$QCONF" "$QPR")" "None"
stubbed_tree_of() {  # <git stand-in for merge-tree, as a shell function body> -> merged_tree's type
  local w; w=$(mktemp -d "$T/ms.XXXX")
  { check_prelude "$w" "$Q" "$QCLEAN" "$QPR" ""
    printf 'git() { case " $* " in *" merge-tree "*) %s ;; *) command git "$@" ;; esac; }\n' "$1"
    echo 'applies_check >/dev/null'
  } | bash
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["merged_tree"])' "$w/applies.json" \
    | { read -r t; [ "$t" = None ] && echo None || git -C "$Q" cat-file -t "$t"; }
}
check "a warning git writes on stderr is not taken for the merged tree" \
  "$(stubbed_tree_of 'echo "warning: x" >&2; command git "$@"')" "tree"
check "a first field that is not a tree is no merged tree" \
  "$(stubbed_tree_of 'printf "not-a-tree\0"')" "None"

# The head images the agents read ($WORK/head, head_images) are the head's blobs, as git
# holds them: on a PR where a directory became a file (x/y -> x), a file is renamed, one deleted,
# one named with a space or a non-ASCII byte and a symbolic link to /etc/passwd added, the
# head holds exactly the files at head, the link as a file holding its target, and the
# fetch goes on; a .gitattributes of the PR's rewrites nothing.
H="$T/hostile"
HW=$(python3 "$S/testdata/scoped_pr.py" "$H" --hostile)
HHEAD=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["headRefOid"])' "$HW/pr_meta.json")
{ echo 'set -euo pipefail'
  printf 'WORK=%s\nPROJECT_ROOT=%s\nSKILLS_ROOT=%s\nHEAD_SHA=%s\n' "$HW" "$H/repo" "$(dirname "$S")" "$HHEAD"
  printf '. %q\nhead_images\necho "rc=0"\n' "$S/_fetch_lib.sh"
} > "$T/images.sh"
check "head_images goes on past a directory that became a file" "$(bash "$T/images.sh" 2>&1)" "rc=0"
check "the head holds exactly the PR's files at head" \
  "$(python3 -c '
import json, os, sys
r = sys.argv[1]
print(json.dumps(sorted(os.path.relpath(os.path.join(d, f), r) for d, _, fs in os.walk(r) for f in fs)))' "$HW/head")" \
  '[".gitattributes", "atom/caf\u00e9.py", "atom/fast path.py", "atom/l\udce9gacy.py", "link.py", "r2.py", "x"]'
check "a link is a file holding its target, never followed" \
  "$([ -L "$HW/head/link.py" ] && echo link || cat "$HW/head/link.py")" "/etc/passwd"
check "the file where a directory was is the head's blob, no attribute applied" "$(cat "$HW/head/x")" \
  'a file where a directory was $Id$'
# And a path git cannot check out at head (here a deleted file the list calls modified)
# fails head_images, and so the fetch: no head with a file silently missing.
python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
d["files"]["old.py"] = {"status": "M", "additions": 0, "deletions": 0}
json.dump(d, open(sys.argv[1], "w"))' "$HW/scope.json"
check "a path git cannot check out at head fails head_images" \
  "$(bash "$T/images.sh" >/dev/null 2>&1 && echo went-on || echo failed)" "failed"
rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
