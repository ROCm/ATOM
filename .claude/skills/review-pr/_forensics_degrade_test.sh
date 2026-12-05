#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Step 1's forensics must fail closed and never take the review down. Drives the real
# CLI, and the REAL fetch.sh region (bytes extracted by markers, not a replica), against:
# a missing head or base object, a box that is not a repo, a git older than 2.38, a
# conflicted merge, a file that does not parse, and a crash in each step. Each says so in
# its artifact's STATUS line, none prints CALLERS BIND / NO OUT-OF-DIFF TEXT, and
# rules.txt must still be derived.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
bad() { echo "  ❌ $1"; fails=1; }
want() { grep -q -- "$2" <<<"$3" || bad "$1 -- got: $(head -c 200 <<<"$3")"; }
deny() { grep -q -- "$2" <<<"$3" && bad "$1"; }

read -r A B _C1 C _D < <(bash "$S/testdata/merged_tree_fixture.sh" "$T/repo" 2>/dev/null)
git -C "$T/repo" diff "$A" "$C" > "$T/pr.diff"
MISSING=0123456789abcdef0123456789abcdef01234567
mc() { python3 "$S/triage.py" maincallers "$@" 2>&1; }  # <diff> <root> <main> <head> <pr-base>
st() { python3 "$S/triage.py" staletext "$@" 2>&1; }

# 1) Missing objects and a non-repo: not-run with the real cause, never a verdict line.
out=$(mc "$T/pr.diff" "$T/repo" "$B" "$MISSING" "$B")
want "a missing head object is named" "^STATUS: not-run -- .*head 0123456789ab is not in the local object store" "$out"
deny "a missing head object still printed CALLERS BIND" "CALLERS BIND" "$out"
deny "a missing head object was blamed on git's version" "2.38" "$out"
out=$(mc "$T/pr.diff" "$T/repo" "$MISSING" "$C" "$B")
want "a missing main object is named" "^STATUS: not-run -- .*main 0123456789ab is not in the local object store" "$out"
out=$(mc "$T/pr.diff" "$T/repo" "$B" "$C" "$MISSING")
want "a missing PR base object is named" "^STATUS: not-run -- .*baseRefOid 0123456789ab is not in the local object store" "$out"
out=$(mc "$T/pr.diff" "$T/nonexistent" "$B" "$C" "$B")
want "a root that is not a repo is not-run" "^STATUS: not-run -- " "$out"
out=$(st "$T/pr.diff" "$T/repo" "$B" "$MISSING")
want "staletext with a missing head is not-run" "^STATUS: not-run -- .*head 0123456789ab" "$out"
deny "staletext with a missing head still printed NO OUT-OF-DIFF TEXT" "NO OUT-OF-DIFF" "$out"

# 2) git < 2.38: not-run naming the version, no main-tip fallback.
mkdir -p "$T/oldgit"; REAL_GIT=$(command -v git)
printf '#!/usr/bin/env bash\n[ "$1" = --version ] && { echo "git version 2.34.1"; exit 0; }\nexec %q "$@"\n' \
  "$REAL_GIT" > "$T/oldgit/git"; chmod +x "$T/oldgit/git"
out=$(PATH="$T/oldgit:$PATH" mc "$T/pr.diff" "$T/repo" "$B" "$C" "$B")
want "git < 2.38 is not-run with the version" "^STATUS: not-run -- .*git 2.34 < 2.38" "$out"
deny "git < 2.38 still produced caller rows" "^MAIN-CALLER" "$out"
pf=$(sed -n '/^# >>> preflight-git-version/,/^# <<< preflight-git-version/p' "$S/preflight.sh")
out=$({ echo 'ok=0; bad=0'
        echo 'chk() { if eval "$2" >/dev/null 2>&1; then echo "OK $1"; else echo "RED $1"; fi; }'
        printf '%s\n' "$pf"; } | PATH="$T/oldgit:$PATH" bash)
want "preflight refuses git < 2.38" "^RED git >= 2.38" "$out"
out=$({ echo 'chk() { if eval "$2" >/dev/null 2>&1; then echo "OK $1"; else echo "RED $1"; fi; }'
        printf '%s\n' "$pf"; } | bash)
want "preflight accepts this box's git" "^OK git >= 2.38" "$out"

# 3) A conflicted merge, with a head file that does not parse: partial, no verdict line.
g() { git -C "$T/repo" -c user.name=t -c user.email=t@example.com "$@"; }
g checkout -q -b clash "$A"
sed -i 's/def launch(x, y, \*, flush=None):/def launch(x, y, *, flush=0, mode=1):/' "$T/repo/atom/ops.py"
printf 'from atom.utils import envs\n\n\ndef gate(w):\n    if envs.ATOM_HOLD_S and w:\n        """ATOM_HOLD_S\n' \
  > "$T/repo/atom/models/minimax_m3/broken.py"
g add -A; g commit -q -m clash; X=$(git -C "$T/repo" rev-parse HEAD)
git -C "$T/repo" diff "$A" "$X" > "$T/x.diff"
out=$(mc "$T/x.diff" "$T/repo" "$B" "$X" "$B")
want "a conflicted merge is partial and names the file" "^STATUS: partial -- the merge conflicts in 1 file(s) (atom/ops.py)" "$out"
deny "a conflicted merge still printed CALLERS BIND" "CALLERS BIND" "$out"
out=$(st "$T/x.diff" "$T/repo" "$B" "$X")
want "a head file that does not parse makes staletext partial" "^STATUS: partial -- 1 Python file(s) did not parse" "$out"
deny "an unparsable file still printed NO OUT-OF-DIFF TEXT" "NO OUT-OF-DIFF" "$out"

# 4) A crash inside a step (here: a missing argument) is not-run, exit 0.
out=$(mc "$T/pr.diff" "$T/repo" "$B"); rc=$?
want "a crash in maincallers is not-run" "^STATUS: not-run -- callers on the merged tree crashed" "$out"
[ "$rc" -eq 0 ] || bad "a crash in maincallers exited $rc"
out=$(python3 "$S/triage.py" provenance "$T/nope.diff" "$T/nope.json" "$T/repo" 2>&1)
want "a crash in provenance is not-run" "^STATUS: not-run -- provenance crashed" "$out"

# 5) derive(): not-run, partial or a missing artifact is not clean.
mkdir -p "$T/w"
printf 'STATUS: not-run -- x\n' > "$T/w/main_callers.txt"
printf 'STATUS: partial -- y\n' > "$T/w/stale_text.txt"
out=$(python3 "$S/triage.py" rules "$T/pr.diff" "" "$T/w")
want "a not-run callers artifact derives B5 as not-run" "\[callers-on-main-not-run" "$out"
want "a partial stale-text artifact derives S1 as not-run" "\[text-outside-diff-not-run" "$out"
mkdir -p "$T/w2"
out=$(python3 "$S/triage.py" rules "$T/pr.diff" "" "$T/w2")
want "a work dir missing the artifacts derives both as not-run" "callers-on-main-not-run" "$out"

# 6) The REAL fetch.sh region with every forensic step crashing: rules.txt still lands.
mkdir -p "$T/skills/review-pr" "$T/fw"
cp "$S/rules.md" "$T/skills/review-pr/rules.md"
printf '#!/usr/bin/env bash\ncase "$1" in maincallers|staletext|provenance)\n  echo "half a line"; echo "Traceback: injected" >&2; exit 1;;\nesac\nexec python3 %q "$@"\n' \
  "$S/triage.py" > "$T/skills/review-pr/triage.py"; chmod +x "$T/skills/review-pr/triage.py"
cp "$T/pr.diff" "$T/fw/pr.diff"
printf '{"number": 7, "headRefOid": "%s", "baseRefOid": "%s", "title": "t"}' "$C" "$B" > "$T/fw/pr_meta.json"
from=$(grep -n "^# Step 1's three forensics" "$S/fetch.sh" | cut -d: -f1)
to=$(grep -n 'auto_validation_outcome.txt${HAVE_EVIDENCE:+ evidence.txt}"$' "$S/fetch.sh" | cut -d: -f1)
{ echo 'set -euo pipefail'
  printf 'WORK=%q; PROJECT_ROOT=%q; SKILLS_ROOT=%q; BASE_SHA=%q; HEAD_SHA=%q; PR_BASE=%q; HEAD_FILES=\n' \
    "$T/fw" "$T/repo" "$T/skills" "$B" "$C" "$B"
  sed -n "${from},${to}p" "$S/fetch.sh"; } > "$T/region.sh"
out=$(bash "$T/region.sh" 2>&1); rc=$?
[ "$rc" -eq 0 ] || bad "the fetch.sh region died ($rc) when the forensics crashed: $(tail -2 <<<"$out")"
want "a crashed maincallers leaves not-run" "^STATUS: not-run -- triage.py maincallers exited non-zero: Traceback: injected" \
  "$(cat "$T/fw/main_callers.txt" 2>/dev/null)"
want "a crashed provenance leaves not-run" "^STATUS: not-run -- triage.py provenance" "$(cat "$T/fw/provenance.txt" 2>/dev/null)"
want "rules.txt is derived after the crashes" "callers-on-main-not-run" "$(cat "$T/fw/rules.txt" 2>/dev/null)"
[ -s "$T/fw/rules_expanded.txt" ] || bad "rules_expanded.txt was not written"
printf 'Scope: full\n' > "$T/fw/card.md"
out=$(python3 "$S/triage.py" scope "$T/fw/card.md" "$T/fw" "$T/repo" 2>&1)
want "the scope gate refuses a not-run provenance" "^MALFORMED-PROVENANCE" "$out"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || echo "FAILED"
