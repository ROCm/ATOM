#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Drive run_one.sh's own run_panel (_run_lib.sh, with the real run_agent and _panel.py)
# against a stub agent, and assert what reaches the card: the verifier's vote decides a
# finding, an unfinished finder or verifier stops the run, a finder whose steps are
# undone is refused, what an agent prints stays out of the job log, and a run TERMed
# mid-panel leaves no agent running.
set -uo pipefail
# usage: _panel_test.sh <skill dir>
S="$1"
T=$(mktemp -d); WR=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$S/_identity.py" "$T/skill/"
# render.sh stand-in: the prompt is just what the stub agent needs to know.
printf '#!/usr/bin/env bash\necho "$1 $2 ${VOTER:-}"\n' > "$T/skill/render.sh"
# The repository the findings point into: a.py and b.py at the base and at the head.
R="$T/repo"; mkdir -p "$R"
g() { git -C "$R" -c user.name=t -c user.email=t@t "$@"; }
g init -q; printf '1\n2\n3\n' > "$R/a.py"; cp "$R/a.py" "$R/b.py"
g add -A; g commit -q -m base; BASE=$(g rev-parse HEAD)
printf '4\n' >> "$R/a.py"; printf '4\n' >> "$R/b.py"
g add -A; g commit -q -m head; HEAD=$(g rev-parse HEAD)
cat > "$T/agent" <<'EOF'
#!/usr/bin/env python3
"""Stub agent: the last argument is the rendered prompt `<kind> <dir> <voter>`."""
import json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).resolve().parent
scen = (here / "scen").read_text().strip()
# Every call is an agent command, run as _run_lib.sh's agent_args says: its tools, MCP
# denied, dontAsk (no permission bypass), no hook and no read outside its working
# directories, read access to its own directory and the read trees, and exactly three
# allow rules: Edit under its own directory, GitHub's API through WebFetch, and union on
# its own directory as one exact command; no GitHub token or gh config directory in its
# environment. Anything else fails it, and the case.
args = sys.argv[1:-1]
own = args[11] if len(args) > 11 else ""
settings = {"disableAllHooks": True, "permissions": {"blockReadsOutsideWorkingDirectories": True}}
union = f'Bash(python3 {os.getcwd()}/.claude/skills/review-pr/_panel.py union {own} "" {own})'
if ("--dangerously-skip-permissions" in sys.argv or "bypassPermissions" in sys.argv
        or args[:12] != ["--tools", "Read,Grep,Glob,Edit,Write,Bash,WebFetch", "--disallowedTools",
                         "mcp__*", "--permission-mode", "dontAsk", "--setting-sources", "project",
                         "--settings", args[9], "--add-dir", own]
        or json.loads(args[9]) != settings
        or {"GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR"} & set(os.environ)
        or "--allowedTools" not in args
        or args[args.index("--allowedTools"):] != ["--allowedTools", f"Edit(/{own}/**)",
                                                   "WebFetch(domain:api.github.com)", union, "-p"]
        or not os.path.isabs(own)):
    sys.exit(97)
kind, d, *rest = sys.argv[-1].split()
if os.path.realpath(own) != os.path.realpath(d):  # it writes its own directory alone
    sys.exit(97)
d = pathlib.Path(d)
# What an agent prints goes to its log, never the job log: a workflow command here must
# not reach the output the harness sees.
print("::error title=forged::printed by an agent")
row = {"side": "head", "line": 3, "sev": "warn", "class": "K3", "problem": "p.",
       "action": "**Author must** a.", "refutation": "opened a.py:3; the guard is missing."}
if kind == "worker":
    if scen == "finder-fault":
        sys.exit(1)
    if scen == "hang":  # still running when the run is killed; a child of its own beside it,
        # its directory on its command line, where the check below looks for it
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(d)])
        (d / "started").write_text("1")
        time.sleep(60)
    rows = [dict(row, file="a.py")]
    steps = {
        "priors": {},
        "answers": {q: "x" for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")},
        "diagnostic": {c: "opened a.py: clean" for c in "123456"},
        "core_files": {},
        "ledger": {"K3": {"verdict": "FIRE", "why": "a.py:3"}},
    }
    if scen == "undone":
        del steps["ledger"]
    (d / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "steps.json").write_text(json.dumps(steps))
    card = {"what": "Does x.", "validation": "N/A -- nothing to run"}
    (d / "card.json").write_text(json.dumps(card) + "\n")
    sys.exit(0)
found = [json.loads(l) for l in (d / "union.jsonl").read_text().splitlines() if l.strip()]
if scen == "v-timeout":
    time.sleep(5)
vote = "KILLED" if scen == "killed" else "SURVIVED"
out = [{"id": f["id"], "vote": vote, "why": "opened it"} for f in found]
(d / "ballot.jsonl").write_text("".join(json.dumps(b) + "\n" for b in out))
EOF
chmod +x "$T/agent"

work() {  # -> a WORK as fetch.sh leaves it, for a PR changing a.py and b.py
  local W; W=$(mktemp -d "$WR/w.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%s", "baseRefOid": "%s"}\n' "$HEAD" "$BASE" > "$W/pr_meta.json"
  printf '{"coverage": "1 files", "rules": ["K3"], "tiers": {"a.py": "TIER3", "b.py": "TIER3"}}\n' > "$W/rules.json"
  printf '{"line": "Scope: full -- PR #7", "whole": true, "round": {"round": 1}, "delta": null, "root": "%s", "base_tip": "%s", "files": {"a.py": {"status": "M", "additions": 1, "deletions": 0}, "b.py": {"status": "M", "additions": 1, "deletions": 0}}}\n' "$R" "$BASE" > "$W/scope.json"
  : > "$W/prior.jsonl"; echo diff > "$W/pr.diff"
  mkdir -p "$W/head"; echo x > "$W/head/a.py"
  mkdir -p "$W/ci"; echo '[]' > "$W/ci/runs.json"
  echo "$W"
}
region() {  # <W> <agent> -> the lines that run run_panel on W with its collaborators stubbed
  echo 'set -euo pipefail'
  printf '. %q\n' "$S/_run_lib.sh"
  echo 'say() { :; }'
  echo 'fail() { echo "fail $1: $2"; exit 0; }'
  printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT=%s\nREFUTER_BIN=%s\n' \
    "$1" "$T/skill" "$T" "$2" "$2"
  echo 'DEADLINE=$(( $(date +%s) + 3600 ))'
}
panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(work)
  printf '%s\n' "$1" > "$T/scen"
  { region "$W" "$T/agent"
    echo 'ATOM_AGENT_TIMEOUT=2; ATOM_REVIEW_RETRIES=1'
    echo 'run_panel'
    echo 'python3 "$SKILL/_panel.py" gate "$W" ${SEAT_NAMES[@]+"${SEAT_NAMES[@]}"} >/dev/null || true'
    # The card's Review and Panel lines, as verdict.json holds them.
    echo 'if [ -f "$W/verdict.json" ]; then python3 -c "import json,sys; v=json.load(open(sys.argv[1])); print(v[\"review\"]); print(v[\"notes\"][0])" "$W/verdict.json"; fi'
    echo 'grep -l "::error title=forged" "$W"/.agents/*/*.log >/dev/null 2>&1 && echo "agent output: in its log"'
  } > "$T/region.sh"
  # The job's environment holds a GitHub token and a gh config directory: no agent gets them.
  env ANTHROPIC_BASE_URL=http://localhost:9 GH_TOKEN=t GITHUB_TOKEN=t GH_CONFIG_DIR="$T" \
    "${@:2}" bash "$T/region.sh" 2>&1
}
want() {  # <name> <output> <fixed string>
  if printf '%s\n' "$2" | grep -qF -- "$3"; then :; else
    echo "  ❌ $1: no '$3' in:"; printf '%s\n' "$2" | sed 's/^/       /'; fails=1; fi
}
exact() {  # <name> <output> <whole line>
  if printf '%s\n' "$2" | grep -qxF -- "$3"; then :; else
    echo "  ❌ $1: no line '$3' in:"; printf '%s\n' "$2" | sed 's/^/       /'; fails=1; fi
}
lacks() {  # <name> <output> <fixed string>
  if printf '%s\n' "$2" | grep -qF -- "$3"; then
    echo "  ❌ $1: '$3' in:"; printf '%s\n' "$2" | sed 's/^/       /'; fails=1; fi
}
out=$(panel plain)
want "one finder and one verifier seat" "$out" "Panel: 1 finder(s); 1 of 1 verifier seat(s) voted (v1-agent), 1 needed"
want "a finding the verifier defends is posted" "$out" "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"
want "what an agent prints is in its log" "$out" "agent output: in its log"
lacks "and never in the job log, where it could be a workflow command" "$out" "::error title=forged"
# What union says quotes what the finder wrote: in the log, between ::stop-commands::
# and the random token that resumes them.
got=$(printf '%s\n' "$out" | python3 -c '
import re, sys
lines = sys.stdin.read().splitlines()
at = next((i for i, x in enumerate(lines) if x.startswith("union: ")), None)
stops = [i for i, x in enumerate(lines) if re.fullmatch(r"::stop-commands::[0-9a-f]{32}", x)]
ok = at is not None and any(
    s < at < lines.index("::" + lines[s].rsplit("::", 1)[1] + "::")
    for s in stops if "::" + lines[s].rsplit("::", 1)[1] + "::" in lines)
print("stopped" if ok else "not stopped")')
exact "union's output reaches the log with workflow commands stopped" "$got" "stopped"

out=$(panel killed)
want "a finding the verifier kills is not posted" "$out" "Review: ✅ LGTM"

out=$(panel v-timeout)
want "a verifier that does not finish stops the run" "$out" "fail 6: the verifier did not finish"
lacks "and nothing is decided" "$out" "Review:"

out=$(panel finder-fault)
want "a finder that fails stops the run" "$out" "fail 6: the finder did not finish"

out=$(panel undone)
want "a finder that left a step undone is refused" "$out" "fail 8: union refused the finder's files"

# A run TERMed mid-panel (a cancel, or the job's timeout): no agent, nor anything an agent
# started, is left running.
W=$(work)
printf 'hang\n' > "$T/scen"
{ region "$W" "$T/agent"
  echo 'ATOM_AGENT_TIMEOUT=120; ATOM_REVIEW_RETRIES=2'
  echo 'run_traps'
  echo 'run_panel'
} > "$T/killed.sh"
bash "$T/killed.sh" > "$W/run.out" 2>&1 & rp=$!
for _ in $(seq 1 300); do [ -f "$W/finder-1/started" ] && break; python3 -c 'import time; time.sleep(0.1)'; done
out="running: $([ -f "$W/finder-1/started" ] && echo yes || echo no)"
kill -TERM "$rp"; wait "$rp"
python3 -c 'import time; time.sleep(0.5)'
out="$out
$(pgrep -u "$(id -u)" -af -- "$W/" | sed 's/^/process: /')"
exact "killed run: an agent was running when it was killed" "$out" "running: yes"
lacks "killed run: no agent, nor what it started, is left" "$out" "process: "

rm -rf "$T" "$WR"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
