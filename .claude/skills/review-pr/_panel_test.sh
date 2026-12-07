#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Drive run_one.sh's own run_panel (_run_lib.sh, with the real run_agent and _panel.py)
# against a stub agent, and assert what reaches the card: the counts the knobs set, a
# majority of seats posting, the verifiers folding a duplicate, a timed-out verifier
# abstaining, every verifier faulting or timing out classified, a finder that times out
# or leaves its steps undone named while the others go on, what an agent prints kept out
# of the job log, and a run TERMed mid-panel leaving no agent running.
set -uo pipefail
# usage: _panel_test.sh <skill dir>
S="$1"
T=$(mktemp -d); WR=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$S/_identity.py" "$T/skill/"
# render.sh stand-in: the prompt is just what the stub agent needs to know.
printf '#!/usr/bin/env bash\necho "$1 $2 ${VOTER:-} ${LENS:-}"\n' > "$T/skill/render.sh"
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
# denied, dontAsk (no permission bypass), read access to its own directory and the read
# trees, Edit under its own directory first among the allow rules. Anything else fails
# it, and the case.
args = sys.argv[1:-1]
own = args[7] if len(args) > 7 else ""
if ("--dangerously-skip-permissions" in sys.argv or "bypassPermissions" in sys.argv
        or args[:8] != ["--tools", "Read,Grep,Glob,Edit,Write,Bash", "--disallowedTools",
                        "mcp__*", "--permission-mode", "dontAsk", "--add-dir", own]
        or f"Edit(/{own}/**)" not in args or args[args.index(f"Edit(/{own}/**)") - 1] != "--allowedTools"
        or args[-1] != "-p" or not os.path.isabs(own)):
    sys.exit(97)
if sys.argv[-1] == "Reply with the single word: ok":  # agent_ping
    if scen == "noping":
        sys.exit(1)
    if scen == "slowping":
        time.sleep(1.2)
    print("ok")
    sys.exit(0)
kind, d, *rest = sys.argv[-1].split()
if os.path.realpath(own) != os.path.realpath(d):  # it writes its own directory alone
    sys.exit(97)
d = pathlib.Path(d)
# What an agent prints goes to its log, never the job log: a workflow command here must
# not reach the output the harness sees.
print("::error title=forged::printed by an agent")
undone = (here / "undone").read_text().strip()
row = {"side": "head", "line": 3, "sev": "warn", "class": "K3", "problem": "p.",
       "action": "**Author must** a.", "refutation": "opened a.py:3; the guard is missing."}
if kind == "worker":
    if scen == "finder-timeout" and d.name == "finder-2":
        time.sleep(5)
    if scen == "hang":  # still running when the run is killed; a child of its own beside it,
        # its directory on its command line, where the check below looks for it
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(d)])
        (d / "started").write_text("1")
        time.sleep(60)
    files = {"finder-1": ["a.py"], "finder-2": ["a.py", "b.py"]}.get(d.name, [])
    rows = [dict(row, file=f) for f in files]
    steps = {
        "priors": {},
        "answers": {q: "x" for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")},
        "diagnostic": {c: "opened a.py: clean" for c in "123456"},
        "core_files": {},
        "ledger": {"K3": {"verdict": "FIRE" if rows else "CLEAR", "why": "a.py:3"}},
    }
    if undone == d.name:
        del steps["ledger"]
    (d / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "steps.json").write_text(json.dumps(steps))
    card = {"what": "Does x.", "validation": "N/A -- nothing to run"}
    (d / "card.json").write_text(json.dumps(card) + "\n")
    sys.exit(0)
seat = rest[0].split("-")[0] if rest else ""
found = [json.loads(l) for l in (d / "union.jsonl").read_text().splitlines() if l.strip()]
if scen == "v-fault" or (scen == "mixed" and seat in ("v1", "v2")):
    sys.exit(1)
if scen in ("v-timeout", "mixed"):
    time.sleep(5)
votes = {  # (seat, file) -> vote; a missing pair is SURVIVED
    ("v2", "b.py"): "KILLED", ("v3", "a.py"): "KILLED", ("v3", "b.py"): "KILLED",
}
if scen == "verifier-timeout":
    votes = {("v3", "a.py"): "KILLED"}
out = []
for f in found:
    b = {"id": f["id"], "vote": votes.get((seat, f["file"]), "SURVIVED"), "why": "opened it"}
    if f["id"] == "r1.2.1" and seat in ("v1", "v2") and scen == "plain":
        b["duplicate_of"] = "r1.1.1"
    out.append(b)
(d / "ballot.jsonl").write_text("".join(json.dumps(b) + "\n" for b in out))
if scen == "verifier-timeout" and seat == "v2":
    time.sleep(5)  # wrote its ballot, then ran out of time: its votes must not count
EOF
chmod +x "$T/agent"

work() {  # -> a WORK as fetch.sh leaves it, for a PR changing a.py and b.py
  local W; W=$(mktemp -d "$WR/w.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%s", "baseRefOid": "%s"}\n' "$HEAD" "$BASE" > "$W/pr_meta.json"
  printf '{"coverage": "1 files", "rules": ["K3"], "tiers": {"a.py": "TIER3", "b.py": "TIER3"}}\n' > "$W/rules.json"
  printf '{"line": "Scope: full -- PR #7", "whole": true, "round": {"round": 1}, "delta": null, "root": "%s", "base_tip": "%s", "files": {"a.py": {"status": "M", "additions": 1, "deletions": 0}, "b.py": {"status": "M", "additions": 1, "deletions": 0}}}\n' "$R" "$BASE" > "$W/scope.json"
  : > "$W/prior.jsonl"; echo diff > "$W/pr.diff"
  mkdir -p "$W/head"; echo x > "$W/head/a.py"
  mkdir -p "$W/ci"; echo '{"runs": []}' > "$W/ci/manifest.json"
  echo "$W"
}
region() {  # <W> <agent> -> the lines that run run_panel on W with its collaborators stubbed
  echo 'set -euo pipefail'
  printf '. %q\n' "$S/_run_lib.sh"
  echo 'say() { :; }'
  echo 'fail() { echo "fail $1: $3"; exit 0; }'
  printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT_ROOT=%s\nAGENT=%s\nREFUTER_BIN=%s\nSTATUS=%s\n' \
    "$1" "$T/skill" "$T" "$T" "$2" "$2" "$1/status"
  echo 'DEADLINE=$(( $(date +%s) + 3600 ))'
}
panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(work)
  printf '%s\n' "$1" > "$T/scen"
  env "${@:2}" bash -c 'printf "%s\n" "${UNDONE:-}"' > "$T/undone"
  { region "$W" "${AGENT_UNDER_TEST:-$T/agent}"
    echo 'agent_fail() { echo "agent_fail $1 $2"; exit 0; }'
    echo 'ATOM_AGENT_TIMEOUT=2; ATOM_REVIEW_RETRIES=1'
    echo 'run_panel'
    echo 'python3 "$SKILL/_panel.py" gate "$W" ${SEAT_NAMES[@]+"${SEAT_NAMES[@]}"} >/dev/null || true'
    # The card's Review and Panel lines, as verdict.json holds them.
    echo 'if [ -f "$W/verdict.json" ]; then python3 -c "import json,sys; v=json.load(open(sys.argv[1])); print(v[\"review\"]); print(v[\"notes\"][0])" "$W/verdict.json"; fi'
    echo 'grep -l "::error title=forged" "$W"/.agents/*/*.log >/dev/null 2>&1 && echo "agent output: in its log"'
  } > "$T/region.sh"
  env ANTHROPIC_BASE_URL=http://localhost:9 "${@:2}" bash "$T/region.sh" 2>&1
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
three="ATOM_REVIEW_FINDERS=3 ATOM_REVIEW_VERIFIERS=3"

out=$(panel default)
want "the default is one finder and one verifier seat" "$out" "Panel: 1 finder(s); 1 of 1 verifier seat(s) voted (v1-agent), 1 needed"
want "one seat decides alone" "$out" "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"

out=$(panel plain $three)
want "the counts are the knobs'" "$out" "Panel: 3 finder(s); 3 of 3 verifier seat(s) voted"
want "a majority posts, a majority kills, the verifiers fold the duplicate" "$out" "3 found, 1 posted, 1 killed, 0 held back, 1 folded into another"
want "what an agent prints is in its log" "$out" "agent output: in its log"
lacks "and never in the job log, where it could be a workflow command" "$out" "::error title=forged"
# What union says quotes what the finders wrote: in the log, between ::stop-commands::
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

out=$(panel verifier-timeout $three)
want "a timed-out verifier abstains" "$out" "2 of 3 verifier seat(s) voted (v1-agent, v3-agent), 2 needed"
want "a finding short of a majority is held, the other posted" "$out" "3 found, 1 posted, 0 killed, 2 held back"

out=$(panel v-fault $three)
exact "every verifier faulting is a backend failure" "$out" "agent_fail verifier agent"

out=$(panel v-timeout $three)
exact "every verifier timing out is a timeout, not a fault" "$out" "agent_fail verifier timeout"

out=$(panel mixed $three)
exact "two faults and a timeout, no ballot: the fault is named" "$out" "agent_fail verifier agent"

out=$(panel finder-timeout $three)
want "a timed-out finder is named on the card" "$out" "finder-2 timed out"
want "the others' findings still go to the vote" "$out" "1 found, 1 posted"

out=$(panel plain $three UNDONE=finder-2)
want "a finder that left a step undone is dropped, the review is not" "$out" "Panel: 2 finder(s), 1 dropped (finder-2)"

out=$(panel slowping $three ATOM_SLOW_PROBE_S=0)
want "an agent slow to answer its ping runs one finder, and the card says why" "$out" \
  'Panel: 1 finder(s) (`backend slow: a one-word answer took '

out=$(panel noping $three)
exact "an agent that does not answer its ping is the model's; nothing ran" "$out" \
  "fail model: the agent $T/agent gave no answer to a one-word prompt (exit:1, within ATOM_MODEL_PROBE_TIMEOUT=120s): the model endpoint (http://localhost:9) is down, refused the agent's credential, or does not serve its model; what it printed is in .agents/ping.log; the panel did not run and nothing is posted"

out=$(AGENT_UNDER_TEST=/no/such/agent panel plain)
want "an agent that is not installed is the runner's" "$out" "fail env: the agent /no/such/agent is not installed on this runner"
lacks "and no agent ran" "$out" "Review:"

out=$(panel plain ATOM_REVIEW_VERIFIERS=0)
want "a count of zero is refused" "$out" "fail flow: ATOM_REVIEW_FINDERS / ATOM_REVIEW_VERIFIERS must be a positive count"

# The timeout's cause crosses the background subshell through its own file.
cause=$( { echo 'DEADLINE=$(date +%s); ATOM_AGENT_TIMEOUT=60'
  printf '. %q\n' "$S/_run_lib.sh"; echo 'say() { :; }'
  printf 'run_agent x /dev/null %s/o %s/c.cause %s/st true & wait $! || true; cat %s/c.cause\n' \
    "$T" "$T" "$T" "$T"
} | bash 2>&1 )
exact "a budget refusal in a background agent reaches the caller" "$cause" "budget"

# A run TERMed mid-panel (a cancel, or the job's timeout): run_one's own trap classifies
# it, and no agent, nor anything an agent started, is left running.
W=$(work)
printf 'hang\n' > "$T/scen"; : > "$T/undone"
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
status: $(cut -f1 "$W/status" 2>/dev/null)
$(pgrep -u "$(id -u)" -af -- "$W/" | sed 's/^/process: /')"
exact "killed run: an agent was running when it was killed" "$out" "running: yes"
exact "killed run: its own trap classified it" "$out" "status: flow"
lacks "killed run: no agent, nor what it started, is left" "$out" "process: "

rm -rf "$T" "$WR"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
