#!/usr/bin/env bash
# Drive run_one.sh's fetch_work (_run_lib.sh, which run_one.sh sources) with fetch.sh and
# gh stubbed, and assert that a spent GitHub quota -- as GitHub's /rate_limit reports it,
# never as fetch.sh's output words it -- is named as such, and that fetch.sh is handed the
# WORK dir the run made. Exit 0 when every case holds.
set -uo pipefail
S="$1"; T=$(mktemp -d)
{
  echo 'set -e'
  printf '. %q\n' "$S/_run_lib.sh"
  echo 'say() { :; }'
  # The class, the message and the run's WORK dir, each in a file of its own.
  echo 'fail() { printf "%s" "$W" > "$T/W"; printf "%s" "$1" > "$T/class"; shift 2; printf "%s" "$*" > "$T/message"; exit 1; }'
  # The run's directory, as _run.sh makes it.
  echo 'REVIEW_PR_RUN_DIR=$(mktemp -d "$T/review-pr-XXXXXX")'
  echo 'fetch_work'
} > "$T/region.sh"

mkdir -p "$T/skill" "$T/bin"
# fetch.sh: writes where it was told to and the token it was given, then fails (FETCH_RC)
# -- and says "rate limit" whatever the cause, which must decide nothing.
printf '#!/usr/bin/env bash\necho "API rate limit exceeded"\nprintf %%s "$REVIEW_WORK" > "%s/told"\nprintf %%s "${GH_TOKEN:-${GITHUB_TOKEN:-}}" > "%s/fetchtok"\nexit "${FETCH_RC:-1}"\n' "$T" "$T" \
  > "$T/skill/fetch.sh"
# As in the workflow: gh works with the job's token, so run_one.sh found no fallback.
export SKILL="$T/skill" PROJ="$T" GH_FALLBACK_TOK="" GH_TOKEN=job-token PR=1 REPO=x/y T
unset GITHUB_TOKEN
fails=0
RESET=$(( $(date +%s) + 900 ))

limits() {  # <core limit> <core remaining> <graphql limit> <graphql remaining> <reset or "">
  # gh stub: `gh api rate_limit --jq <path>` answers each path GitHub's JSON would, for
  # the token it runs with. Like gh in Actions, an empty token is none and it refuses;
  # the quota given here is the token fetch.sh ran with, any other token's is untouched.
  { echo '#!/usr/bin/env bash'
    echo 'tok="${GH_TOKEN:-${GITHUB_TOKEN:-}}"'
    echo '[ -n "$tok" ] || { echo "gh: set the GH_TOKEN environment variable" >&2; exit 4; }'
    printf 'if [ "$tok" != "$(cat %q)" ]; then\n' "$T/fetchtok"
    echo '  case "$4" in *limit) echo 5000 ;; *remaining) echo 4999 ;; *) echo 2000000000 ;; esac; exit 0'
    echo 'fi'
    echo 'case "$4" in'
    printf '  .resources.core.limit) echo %s ;;\n' "$1"
    printf '  .resources.core.remaining) echo %s ;;\n' "$2"
    printf '  .resources.graphql.limit) echo %s ;;\n' "$3"
    printf '  .resources.graphql.remaining) echo %s ;;\n' "$4"
    if [ -n "$5" ]; then printf '  *reset*) echo %s ;;\n' "$5"; else echo '  *reset*) exit 1 ;;'; fi
    echo 'esac'
  } > "$T/bin/gh"
  chmod +x "$T/bin/gh"
}
run() {  # the run's WORK dir is made under T, and goes with it
  rm -f "$T/class" "$T/message" "$T/W" "$T/told" "$T/fetchtok"
  PATH="$T/bin:$PATH" TMPDIR="$T" bash "$T/region.sh" >/dev/null 2>&1
}
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; fi
}
EXAMINED="Nothing about this PR was examined."

# 1) Quota spent, and the refill time is readable: say the minute, not "within the hour".
limits 5000 0 5000 4000 "$RESET"
run
check "a spent quota is the environment's" "$(cat "$T/class")" "env"
check "and names the minute it refills" "$(cat "$T/message")" \
  "GitHub's API quota for this bot is spent (the token is fine) -- it refills at $(date -u -d "@$RESET" '+%H:%M UTC'), in about 15 min; re-comment then. $EXAMINED"
check "fetch.sh was handed a WORK dir the run made" "$(cat "$T/told")" "$(cat "$T/W" 2>/dev/null || echo unset)"

# 2) Quota spent and the refill time cannot be read: the vague form, never a wrong number.
limits 5000 4000 5000 0 ""
run
check "an unreadable reset time says within the hour" "$(cat "$T/message")" \
  "GitHub's API quota for this bot is spent (the token is fine) -- it refills on GitHub's own clock, within the hour; re-comment then. $EXAMINED"

# 3) A RESTRICTED account, not a throttled one: 60 core with GraphQL at 0 is what GitHub
# leaves on an account it has flagged. Telling that person to wait sends them to wait for
# something that never arrives, so it must be named as the different thing it is.
limits 60 10 0 0 "$RESET"
run
check "a restricted account is named as one, not as throttling" "$(cat "$T/message")" \
  "GitHub is not throttling this bot, it has restricted the account: an authenticated token gets 5000 API calls an hour and this one is capped at 60 with GraphQL disabled entirely. Waiting will not clear it -- the account needs to be unflagged with GitHub, or the bot needs a different one. $EXAMINED"

# 4) Quota left: whatever fetch.sh printed, the failure keeps its generic cause.
limits 5000 4999 5000 4999 "$RESET"
FETCH_RC=3 run
check "a failure with quota left is not called a quota" "$(cat "$T/message")" \
  "fetch.sh failed (exit 3), its output is above ($(cat "$T/W" 2>/dev/null)/fetch.out) -- check gh auth/token, network, git and disk on the runner"
check "and is the environment's" "$(cat "$T/class")" "env"

# 1-4 ran as the workflow runs: no fallback, fetch.sh on the job's token, and the quota
# asked of that same token. Where gh's own login failed and run_one.sh took the store's
# token, fetch.sh runs on it and its quota is the one asked: spent there, while the
# job's token has calls left, is a spent quota.
limits 5000 0 5000 4000 "$RESET"
GH_FALLBACK_TOK=store-token run
check "fetch.sh ran on the fallback token" "$(cat "$T/fetchtok")" "store-token"
check "a fallback token's spent quota is the environment's" "$(cat "$T/class")" "env"
check "and names the minute it refills" "$(cat "$T/message")" \
  "GitHub's API quota for this bot is spent (the token is fine) -- it refills at $(date -u -d "@$RESET" '+%H:%M UTC'), in about 15 min; re-comment then. $EXAMINED"

# 5) What fetch.sh prints carries the PR's text (a comment, a conflicted file name): it
# goes to WORK/fetch.out, and reaches the job log only between ::stop-commands:: and the
# token that resumes them, so a line of it is never a workflow command.
printf '#!/usr/bin/env bash\necho "::error title=forged::a file name"\nexit 1\n' > "$T/skill/fetch.sh"
rm -f "$T/W"
PATH="$T/bin:$PATH" TMPDIR="$T" bash "$T/region.sh" > "$T/log" 2>&1
check "fetch.sh's output is in WORK/fetch.out" "$(cat "$(cat "$T/W")/fetch.out")" \
  "::error title=forged::a file name"
check "and in the log only where workflow commands are stopped" "$(python3 - "$T/log" <<'PY'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
start = [i for i, x in enumerate(lines) if re.fullmatch(r"::stop-commands::[0-9a-f]{32}", x)]
forged = lines.index("::error title=forged::a file name")
if len(start) != 1 or not start[0] < forged:
    print("not stopped before it")
else:
    tok = lines[start[0]].rsplit("::", 1)[1]
    end = lines.index(f"::{tok}::") if f"::{tok}::" in lines else -1
    print("stopped" if forged < end else "not resumed after it")
PY
)" "stopped"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
