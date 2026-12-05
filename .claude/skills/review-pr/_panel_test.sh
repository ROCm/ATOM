#!/usr/bin/env bash
# Drive the REAL panel block of run_one.sh (bytes extracted by its markers, with the real
# run_agent and _panel.py) against stub agents, and assert what reaches the card: the
# counts the knobs set, a majority of seats posting, the verifiers folding a duplicate, a
# timed-out verifier abstaining, every verifier faulting or timing out classified, a
# finder that times out or fails its work gates named while the others go on.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$T/skill/"
# render.sh stand-in: the prompt is just what the stub agent needs to know.
printf '#!/usr/bin/env bash\necho "$1 $2 ${VOTER:-} ${LENS:-}"\n' > "$T/skill/render.sh"
# triage.py stand-in for the work gates `union` runs: green, except a finder named red.
cat > "$T/skill/triage.py" <<'EOF'
import os, sys
red = os.environ.get("RED_FINDER")
sys.exit(1 if red and any(red in a for a in sys.argv) else 0)
EOF
cat > "$T/agent" <<'EOF'
#!/usr/bin/env python3
"""Stub agent: the last argument is the rendered prompt `<kind> <dir> <voter>`."""
import json, os, pathlib, sys, time
kind, d, *rest = sys.argv[-1].split()
d, scen = pathlib.Path(d), os.environ.get("SCEN", "")
row = {"line": 3, "sev": "warn", "class": "K3", "problem": "p.", "action": "**Author must** a."}
if kind == "worker":
    if scen == "finder-timeout" and d.name == "finder-2":
        time.sleep(5)
    files = {"finder-1": ["a.py"], "finder-2": ["a.py", "b.py"]}.get(d.name, [])
    rows = [dict(row, file=f) for f in files]
    (d / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    card = {"what": "Does x.", "validation": "Validation (advisory): N/A -- no runtime surface changed"}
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

panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(mktemp -d "$T/w.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%040d"}\n' 0 > "$W/pr_meta.json"
  printf '{"coverage": "1 files / 1 added lines -- within one review pass"}\n' > "$W/rules.json"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'fail() { echo "fail $1: $3"; exit 0; }'
    echo 'agent_fail() { echo "agent_fail $1 $2 cause=${AGENT_TIMEOUT_CAUSE:-}"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT=%s\nREFUTER_BIN=%s\n' "$W" "$T/skill" "$T" "$T/agent" "$T/agent"
    echo 'WORKER_CMD=("$AGENT"); DEADLINE=$(( $(date +%s) + 3600 ))'
    echo 'ATOM_AGENT_TIMEOUT=2; ATOM_REVIEW_RETRIES=1'
    sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
    sed -n '/^# >>> panel/,/^# <<< panel/p' "$S/run_one.sh"
    echo 'python3 "$SKILL/_panel.py" gate "$W" >/dev/null'
    echo 'grep -E "^(Review|Panel):" "$W/card.md"'
  } > "$T/region.sh"
  env SCEN="$1" "${@:2}" bash "$T/region.sh" 2>&1
}
want() {  # <name> <output> <fixed string>
  if printf '%s\n' "$2" | grep -qF -- "$3"; then :; else
    echo "  ❌ $1: no '$3' in:"; printf '%s\n' "$2" | sed 's/^/       /'; fails=1; fi
}
three="ATOM_REVIEW_FINDERS=3 ATOM_REVIEW_VERIFIERS=3"

out=$(panel default)
want "the default is one finder and one verifier seat" "$out" "Panel: 1 finder(s); 1 of 1 verifier seat(s) voted (v1-agent), 1 needed"
want "one seat decides alone" "$out" "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"

out=$(panel plain $three)
want "the counts are the knobs'" "$out" "Panel: 3 finder(s); 3 of 3 verifier seat(s) voted"
want "a majority posts, a majority kills, the verifiers fold the duplicate" "$out" "3 found, 1 posted, 1 killed, 0 held back, 1 folded into another"

out=$(panel plain ATOM_REVIEW_FINDERS=2 ATOM_REVIEW_VERIFIERS=2)
want "two seats need both" "$out" "2 of 2 verifier seat(s) voted (v1-agent, v2-agent), 2 needed"

out=$(panel verifier-timeout $three)
want "a timed-out verifier abstains" "$out" "2 of 3 verifier seat(s) voted (v1-agent, v3-agent), 2 needed"
want "a finding short of a majority is held, the other posted" "$out" "3 found, 1 posted, 0 killed, 2 held back"

out=$(panel v-fault $three)
want "every verifier faulting is a backend failure" "$out" "agent_fail verifier 1 "

out=$(panel v-timeout $three)
want "every verifier timing out is a timeout, not a fault" "$out" "agent_fail verifier 124 cause=agent"

out=$(panel mixed $three)
want "two faults and a timeout, no ballot: the fault is named" "$out" "agent_fail verifier 1 "

out=$(panel finder-timeout $three)
want "a timed-out finder is named on the card" "$out" "finder-2 timed out"
want "the others' findings still go to the vote" "$out" "1 found, 1 posted"

out=$(panel plain $three RED_FINDER=finder-2)
want "a finder whose work gates are red is dropped, the review is not" "$out" "Panel: 2 finder(s), 1 dropped (finder-2)"

out=$(panel plain ATOM_REVIEW_FINDERS_WHY="backend slow: one token took 31s")
want "a forced single finder says why" "$out" "Panel: 1 finder(s) (backend slow: one token took 31s)"

out=$(panel plain ATOM_REVIEW_VERIFIERS=0)
want "a count of zero is refused" "$out" "fail flow: ATOM_REVIEW_FINDERS / ATOM_REVIEW_VERIFIERS must be a positive count"

# The timeout's cause crosses the background subshell through its file.
cause=$( { echo 'say() { :; }'; echo 'DEADLINE=$(date +%s); ATOM_AGENT_TIMEOUT=60'
  sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
  printf 'run_agent x /dev/null %s/o %s/c true & wait $! || true; cat %s/c\n' "$T" "$T" "$T"
} | bash 2>&1 )
want "a budget refusal in a background agent reaches the caller" "$cause" "budget"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || echo "FAILED"
