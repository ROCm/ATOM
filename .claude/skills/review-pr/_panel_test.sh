#!/usr/bin/env bash
# Drive the REAL panel block of run_one.sh (bytes extracted by its markers, with the real
# run_agent and _panel.py) against stub agents, and assert what reaches the card: 2 of 3
# SURVIVED posts, a timed-out verifier abstains so a short finding is held back, a backend
# that faults on every verifier is classified, and a slow backend runs one finder and says so.
set -uo pipefail
S="$1"; T=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$T/skill/"
# render.sh stand-in: the prompt is just what the stub agent needs to know.
printf '#!/usr/bin/env bash\necho "$1 $2 ${VOTER:-} ${LENS:-}"\n' > "$T/skill/render.sh"
cat > "$T/agent" <<'EOF'
#!/usr/bin/env bash
# Stub agent: the last argument is the rendered prompt.
set -u
read -r kind dir who _ <<< "${@: -1}"
case "$kind" in
  worker)
    if [ "${SCEN:-}" = finder-timeout ] && [ "${dir##*/}" = finder-2 ]; then sleep 5; fi
    printf '{"what": "Does x.", "validation": "Validation (advisory): N/A -- no runtime surface changed"}\n' > "$dir/card.json"
    row='{"file": "a.py", "line": 3, "sev": "warn", "class": "K3", "problem": "p.", "action": "**Author must** a."}'
    printf '%s\n' "$row" > "$dir/findings.jsonl"
    if [ "${dir##*/}" = finder-2 ]; then
      printf '%s\n' "${row/a.py/b.py}" >> "$dir/findings.jsonl"
    fi ;;
  refuter)
    if [ "${SCEN:-}" = v-fault ]; then exit 1; fi
    case "${SCEN:-}:${who%%-*}" in
      *:v1) votes="SURVIVED SURVIVED" ;;
      verifier-timeout:v3) votes="KILLED SURVIVED" ;;
      *:v2) votes="SURVIVED KILLED" ;;
      *) votes="KILLED KILLED" ;;
    esac
    set -- $votes
    printf '{"id": "r1.1", "vote": "%s", "why": "opened a.py at head"}\n{"id": "r1.2", "vote": "%s", "why": "opened b.py at head"}\n' \
      "$1" "$2" > "$dir/votes/$who.jsonl"
    # v2 writes its ballot and then runs out of time: its votes must not count.
    if [ "${SCEN:-}:${who%%-*}" = verifier-timeout:v2 ]; then sleep 5; fi ;;
esac
EOF
chmod +x "$T/agent"

panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(mktemp -d "$T/w.XXXX")
  printf '{"number": 7, "title": "t"}\n' > "$W/pr_meta.json"
  printf '  coverage: 1 files / 1 added lines -- within one review pass\n' > "$W/rules.txt"
  { echo 'set -euo pipefail'
    echo 'say() { :; }'
    echo 'fail() { echo "fail $1: $3"; exit 0; }'
    echo 'agent_fail() { echo "agent_fail $1 $2"; exit 0; }'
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

out=$(panel plain)
want "2 of 3 SURVIVED is posted, 2 of 3 KILLED is not" "$out" "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"
want "the Panel line counts three finders and the vote" "$out" "Panel: 3 finder(s); 3 of 3 verifiers voted"
want "the union merged the shared finding" "$out" "2 found, 1 posted, 1 killed, 0 held back"

out=$(panel verifier-timeout)
want "a timed-out verifier abstains" "$out" "2 of 3 verifiers voted"
want "a finding short of 2 votes is held, the other posted" "$out" "1 posted, 0 killed, 1 held back"

out=$(panel v-fault)
want "every verifier faulting is a backend failure" "$out" "agent_fail verifier 1"

out=$(panel finder-timeout)
want "a timed-out finder is named on the card" "$out" "finder-2 timed out"
want "the others' findings still go to the vote" "$out" "1 found, 1 posted"

out=$(panel plain ATOM_REVIEW_FINDERS=1 ATOM_REVIEW_FINDERS_WHY="backend slow: one token took 31s")
want "a slow backend runs one finder and says why" "$out" "Panel: 1 finder(s) (one finder -- backend slow: one token took 31s)"

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || echo "FAILED"
