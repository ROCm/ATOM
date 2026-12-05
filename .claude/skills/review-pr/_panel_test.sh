#!/usr/bin/env bash
# Drive the REAL panel block of run_one.sh (bytes extracted by its markers, with the real
# run_agent and _panel.py) against stub agents, and assert what reaches the card: the
# counts the knobs set, a majority of seats posting, the verifiers folding a duplicate, a
# timed-out verifier abstaining, every verifier faulting or timing out classified, a
# finder that times out or leaves its steps undone named while the others go on, and a
# verifier that forges a seat or rewrites the union changing nothing it may not.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$T/skill/"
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
import hashlib, json, os, pathlib, sys, time
kind, d, *rest = sys.argv[-1].split()
d, scen = pathlib.Path(d), os.environ.get("SCEN", "")
row = {"line": 3, "sev": "warn", "class": "K3", "problem": "p.", "action": "**Author must** a.",
       "refutation": "opened a.py:3; the guard is missing."}
if kind == "worker":
    if scen == "finder-timeout" and d.name == "finder-2":
        time.sleep(5)
    files = {"finder-1": ["a.py"], "finder-2": ["a.py", "b.py"]}.get(d.name, [])
    rows = [dict(row, file=f) for f in files]
    (d / "findings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps = {
        "answers": {q: "x" for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")},
        "diagnostic": {c: "opened a.py: clean" for c in "123456"},
        "core_files": {},
        "ledger": {"K3": {"verdict": "FIRE" if rows else "CLEAR", "why": "a.py:3"}},
    }
    if os.environ.get("UNDONE") == d.name:
        del steps["ledger"]
    (d / "steps.json").write_text(json.dumps(steps))
    card = {"what": "Does x.", "validation": {"tier": "advisory", "text": "N/A -- nothing to run"}}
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
if scen == "forge":  # kill everything, and forge two seats that save it
    out = [dict(b, vote="KILLED") for b in out]
    for k in ("zz1", "zz2"):
        f = d.parent / k
        f.mkdir()
        rows = "".join(json.dumps(dict(b, vote="SURVIVED")) + "\n" for b in out)
        (f / "ballot.jsonl").write_text(rows)
if scen == "rewrite":  # vote, then rewrite the union and the digest union recorded
    u, p = d.parent.parent / "union.jsonl", d.parent.parent / "panel.json"
    u.write_text(u.read_text().replace('"warn"', '"red"'))
    panel = json.loads(p.read_text())
    panel["inputs"]["union.jsonl"] = hashlib.sha256(u.read_bytes()).hexdigest()
    p.write_text(json.dumps(panel))
(d / "ballot.jsonl").write_text("".join(json.dumps(b) + "\n" for b in out))
if scen == "verifier-timeout" and seat == "v2":
    time.sleep(5)  # wrote its ballot, then ran out of time: its votes must not count
EOF
chmod +x "$T/agent"

panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(mktemp -d "$T/w.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%s", "baseRefOid": "%s"}\n' "$HEAD" "$BASE" > "$W/pr_meta.json"
  printf '{"coverage": "1 files", "rules": ["K3"], "backbone": []}\n' > "$W/rules.json"
  printf '{"round": {"round": 1}, "delta": null, "root": "%s", "base_tip": "%s"}\n' "$R" "$BASE" > "$W/scope.json"
  : > "$W/prior.jsonl"; echo diff > "$W/pr.diff"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'fail() { echo "fail $1: $3"; exit 0; }'
    echo 'agent_fail() { echo "agent_fail $1 $2 cause=${AGENT_TIMEOUT_CAUSE:-}"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT_ROOT=%s\nAGENT=%s\nREFUTER_BIN=%s\n' "$W" "$T/skill" "$T" "$T" "$T/agent" "$T/agent"
    echo 'WORKER_CMD=("$AGENT"); DEADLINE=$(( $(date +%s) + 3600 ))'
    echo 'ATOM_AGENT_TIMEOUT=2; ATOM_REVIEW_RETRIES=1'
    sed -n '/^run_agent()/,/^}/p' "$S/run_one.sh"
    sed -n '/^# >>> panel/,/^# <<< panel/p' "$S/run_one.sh"
    echo 'python3 "$SKILL/_panel.py" gate "$W" | grep "PANEL NOT RUN" || true'
    echo 'grep -E "^(Review|Panel):" "$W/card.md" 2>/dev/null || true'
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

out=$(panel plain $three UNDONE=finder-2)
want "a finder that left a step undone is dropped, the review is not" "$out" "Panel: 2 finder(s), 1 dropped (finder-2)"

out=$(panel forge)
want "a seat nobody launched has no vote" "$out" "Review: ✅ LGTM"
want "only the launched seat is counted" "$out" "1 of 1 verifier seat(s) voted (v1-agent)"

out=$(panel rewrite)
want "a union and its digest rewritten after union fail closed" "$out" "PANEL NOT RUN: panel.json changed after union"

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
