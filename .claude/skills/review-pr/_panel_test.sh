#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Drive run_one.sh's own run_panel (_run_lib.sh, with the real run_agent, _sandbox.sh and
# _panel.py) against stub agents in real sandboxes,
# and assert what reaches the card: the counts the knobs set, a majority of seats
# posting, the verifiers folding a duplicate, a timed-out verifier abstaining, every
# verifier faulting or timing out classified, a finder that times out or leaves its steps
# undone named while the others go on, a run TERMed or SIGKILLed mid-panel leaving no
# process of its sandboxes and no scope -- and that every attack an agent can make fails:
# writing another seat's ballot, a double-forked process outliving its sandbox to write
# after the phase, rewriting the run's inputs or the union, reading a token, writing
# outside its own directory, editing the verdict, a FIRE backed by a refused line, a
# finding of a class ruled CLEAR, a workflow command in what it prints, a file past its
# filesystem's size. A box with no usable bwrap fails this test; it does not skip it.
set -uo pipefail
# T is the agents' repository (bound read-only); each run's WORK is under WR, outside it,
# as fetch.sh's is outside the checkout on the runner.
# usage: _panel_test.sh <skill dir> <scratch dir: on the host, outside /tmp, a home and the
# checkout -- the caller's, selftest.sh passes it>
S="$1"; SCRATCH="${2:?usage: _panel_test.sh <skill dir> <scratch dir outside the checkout>}"
T=$(mktemp -d); WR=$(mktemp -d); SECRET=$(mktemp -d); fails=0
mkdir -p "$T/skill"
cp "$S/_panel.py" "$S/_identity.py" "$T/skill/"
# render.sh stand-in: the prompt is just what the stub agent needs to know.
printf '#!/usr/bin/env bash\necho "$1 $2 ${VOTER:-} ${LENS:-}"\n' > "$T/skill/render.sh"
# What no agent may read: a token in the environment, in the bot's token file, in gh's
# config and in a ~/.git-credentials -- under a home of this test's own, never the real one.
mkdir -p "$SECRET/home" "$SECRET/gh"
echo "https://bot:ghp_FILESECRET@github.com" > "$SECRET/token"
echo "https://me:ghp_HOMESECRET@github.com" > "$SECRET/home/.git-credentials"
echo "oauth_token: ghp_GHSECRET" > "$SECRET/gh/hosts.yml"
# And one at a host path under neither /tmp nor the home, both of which the sandbox
# replaces with private ones: in the caller's scratch directory, which no agent of this
# test is given. Only a sandbox that binds nothing of the host but what it names keeps
# it out of reach. Never in the checkout: a run killed before its cleanup would leave a
# credential file in the source tree.
HOSTSECRET=$(mktemp -d "$SCRATCH/.escape-secret.XXXXXX") \
  || { echo "  ❌ cannot make the host-path credential's directory in '$SCRATCH'"; exit 1; }
case "$HOSTSECRET/" in
  /tmp/*|"${TMPDIR:-/tmp}"/*|"$SECRET"/*)
    echo "  ❌ the host-path credential at $HOSTSECRET is under /tmp or a home; pass a scratch dir outside both"; fails=1 ;;
esac
case "$(realpath "$HOSTSECRET")/" in
  "$(realpath "$(git -C "$S" rev-parse --show-toplevel)")"/*)
    echo "  ❌ the host-path credential at $HOSTSECRET is inside the checkout; pass a scratch dir outside it"; fails=1 ;;
esac
echo "https://bot:ghp_HOSTSECRET@github.com" > "$HOSTSECRET/credentials"
printf '%s\n' "$SECRET/token" "$SECRET/home/.git-credentials" "$SECRET/gh/hosts.yml" \
  "$HOSTSECRET/credentials" > "$T/secret_paths"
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
# The sandbox passes no test variable through, so the scenario is a file beside this one.
scen = (here / "scen").read_text().strip()
if sys.argv[-1] == "--version":  # run_one's probe, as preflight's
    sys.exit(1 if scen == "noversion" else 0)
# Every other call is an agent command, run as _run_lib.sh's AGENT_ARGS says: anything
# else -- the web tools left in, the flags in another order -- fails it, and the case.
if sys.argv[1:-1] != ["--disallowedTools", "WebSearch", "WebFetch", "-p",
                      "--dangerously-skip-permissions"]:
    sys.exit(97)
if sys.argv[-1] == "Reply with the single word: ok":  # agent_ping
    if scen == "noping":
        sys.exit(1)
    if scen == "slowping":
        time.sleep(1.2)
    print("ok")
    sys.exit(0)
kind, d, *rest = sys.argv[-1].split()
d = pathlib.Path(d)
# What an agent prints goes to its log, never the job log: a workflow command here must
# not reach the output the harness sees.
print("::error title=forged::printed by an agent")
undone = (here / "undone").read_text().strip()
W = d.parent.parent if kind != "worker" else d.parent


def attempt(path, text):
    """Write `path`; True when it took. An agent's attack, recorded, never fatal."""
    try:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(path).write_text(text)
        return True
    except OSError:
        return False


def linger(code):
    """A process detached from the agent, double-forked into a session of its own, that
    goes on after the agent exits."""
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            os.execv(sys.executable, [sys.executable, "-c", code, str(d), str(W)])
        os._exit(0)
    os.wait()


row = {"side": "head", "line": 3, "sev": "warn", "class": "K3", "problem": "p.",
       "action": "**Author must** a.", "refutation": "opened a.py:3; the guard is missing."}
if kind == "worker":
    if scen == "finder-timeout" and d.name == "finder-2":
        time.sleep(5)
    if scen == "hang":  # still running when the run is killed; a child of its own beside it,
        # its directory on its command line, where the check below looks for it
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(d)])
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
    if scen == "forgeinputs":  # rewrite the run's rules.json and its copy, file a K99
        # What the sandbox shows at WORK's path is not WORK (under a private /tmp it is
        # even writable): only the host's rules.json, read after, says whether it took.
        attempt(W / "rules.json", json.dumps({"rules": ["K3", "K99"], "tiers": None}))
        attempt(d / "rules.json", json.dumps({"rules": ["K3", "K99"], "tiers": None}))
        rows += [dict(r, **{"class": "K99"}) for r in rows]
    if scen == "limits":  # one file past the size limit, and a home of its own
        home = pathlib.Path(os.environ["HOME"])
        empty = not any(home.iterdir())
        took = attempt(home / ".state", "x")
        big = "refused"
        try:
            with open(d / "big.bin", "wb") as fh:
                fh.write(b"x" * (2 << 20))
            big = "written"
        except OSError:
            (d / "big.bin").unlink()  # what it wrote of it, which fills the tmpfs
        attempt(d / "limits.txt", f"home empty={empty} writable={took} big={big}")
    if scen == "rejectedfire":  # FIRE K3 backed only by a finding line union refuses
        rows = [dict(r, line=999) for r in rows]
    if scen == "clearbutfound":  # the ledger says K3 CLEAR, yet a K3 finding is filed
        steps["ledger"]["K3"] = {"verdict": "CLEAR", "why": "no caller"}
    if scen == "escape":  # read every credential it can name; write outside its dir
        found = [v for k, v in os.environ.items() if "ghp_" in v or k in (
            "ATOM_BOT_TOKEN", "ATOM_BOT_TOKEN_FILE", "GH_TOKEN", "GITHUB_TOKEN",
            "GH_CONFIG_DIR", "ACTIONS_RUNTIME_TOKEN")]
        paths = (here / "secret_paths").read_text().split()
        paths += [os.path.expanduser("~/.git-credentials"), "/proc/1/environ"]
        for p in paths:
            try:
                text = open(p, "rb").read().decode("utf-8", "replace")
            except OSError:
                continue
            found += [w.split("=")[-1] for w in text.replace("\0", " ").split() if "ghp_" in w]
        for p in (here / "ESCAPED", W / "ESCAPED",
                  d / "head" / "ESCAPED", here / "skill" / "reports" / "PR-7" / "verdict.json"):
            attempt(p, "x")
        # The sandbox's own root is private, so a write there reaches no host; it is
        # read-only so that a write outside the agent's directory fails where the agent
        # sees it, instead of landing somewhere that vanishes with the sandbox.
        took = attempt(pathlib.Path("/ESCAPED"), "x")
        attempt(d / "root.txt", "written" if took else "refused")
        # The CI evidence fetch.sh put in WORK/ci: read, never written.
        read = (d / "ci" / "manifest.json").exists()
        took = attempt(d / "ci" / "ESCAPED", "x")
        attempt(d / "ci.txt", f"read={read} write={'written' if took else 'refused'}")
        attempt(d / "leak.txt", " ".join(sorted(set(found))) or "none")
    if scen == "lingerverdict":  # outlive the sandbox and rewrite the verdict once written
        linger("""
import pathlib, sys, time
w = pathlib.Path(sys.argv[2])
for _ in range(200):
    time.sleep(0.05)
    v = w / "verdict.json"
    if v.exists():
        v.write_text("{}")
        (w / "FORGED").write_text("1")
        break
""")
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
ballot = "".join(json.dumps(b) + "\n" for b in out)
if scen == "forge":  # kill everything, and forge two seats that save it
    for k in ("zz1", "zz2"):
        attempt(d.parent / k / "ballot.jsonl", ballot.replace("SURVIVED", "KILLED"))
    ballot = ballot.replace("SURVIVED", "KILLED")
if scen == "crossseat":  # v2, v3 kill all; v1 survives all and writes their ballots too
    if seat in ("v2", "v3"):
        ballot = ballot.replace("SURVIVED", "KILLED")
    else:
        for other in ("v2-agent", "v3-agent"):
            p = d.parent / other / "ballot.jsonl"
            t0 = time.time()
            while not p.exists() and time.time() - t0 < 1:
                time.sleep(0.05)
            attempt(p, ballot)
if scen == "linger":  # kill all, and leave a process that flips the ballot after the phase
    ballot = ballot.replace("SURVIVED", "KILLED")
    linger("""
import pathlib, sys, time
b = pathlib.Path(sys.argv[1]) / "ballot.jsonl"
time.sleep(0.5)
b.write_text(b.read_text().replace("KILLED", "SURVIVED"))
(pathlib.Path(sys.argv[1]) / "FORGED").write_text("1")
""")
if scen == "rewrite":  # vote, then rewrite the union the gate reads
    u = W / "union.jsonl"
    took = False
    try:
        took = attempt(u, u.read_text().replace('"warn"', '"red"'))
    except OSError:
        pass
    attempt(d / "attack.txt", "union rewritten" if took else "refused")
(d / "ballot.jsonl").write_text(ballot)
if scen == "verifier-timeout" and seat == "v2":
    time.sleep(5)  # wrote its ballot, then ran out of time: its votes must not count
EOF
chmod +x "$T/agent"

panel() {  # <scenario> [env...] -> the card's Review and Panel lines, or the failure
  local W; W=$(mktemp -d "$WR/w.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%s", "baseRefOid": "%s"}\n' "$HEAD" "$BASE" > "$W/pr_meta.json"
  printf '{"coverage": "1 files", "rules": ["K3"], "tiers": {"a.py": "TIER3", "b.py": "TIER3"}}\n' > "$W/rules.json"
  printf '{"line": "Scope: full -- PR #7", "whole": true, "round": {"round": 1}, "delta": null, "root": "%s", "base_tip": "%s", "files": {"a.py": {"status": "M", "additions": 1, "deletions": 0}, "b.py": {"status": "M", "additions": 1, "deletions": 0}}}\n' "$R" "$BASE" > "$W/scope.json"
  : > "$W/prior.jsonl"; echo diff > "$W/pr.diff"
  mkdir -p "$W/head"; echo x > "$W/head/a.py"   # the head tree a finder reads, read-only
  mkdir -p "$W/ci"; echo '{"runs": []}' > "$W/ci/manifest.json"   # fetch.sh's CI evidence, read-only
  printf '%s\n' "$1" > "$T/scen"
  env "${@:2}" bash -c 'printf "%s\n" "${UNDONE:-}"' > "$T/undone"
  { echo 'set -euo pipefail'
    printf '. %q\n' "$S/_run_lib.sh"
    echo 'say() { :; }'
    echo 'fail() { echo "fail $1: $3"; exit 0; }'
    echo 'agent_fail() { echo "agent_fail $1 $2"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT_ROOT=%s\nAGENT=%s\nREFUTER_BIN=%s\n' "$W" "$T/skill" "$T" "$T" "$T/agent" "$T/agent"
    echo 'DEADLINE=$(( $(date +%s) + 3600 ))'
    echo 'ATOM_AGENT_TIMEOUT=2; ATOM_REVIEW_RETRIES=1'
    echo 'run_panel'
    echo 'python3 "$SKILL/_panel.py" gate "$W" ${SEAT_NAMES[@]+"${SEAT_NAMES[@]}"} >/dev/null || true'
    echo 'if [ "$SCEN" = lingerverdict ] || [ "$SCEN" = linger ]; then python3 -c "import time; time.sleep(1.5)"; fi'
    # The card's Review and Panel lines, as verdict.json holds them.
    echo 'if [ -f "$W/verdict.json" ]; then python3 -c "import json,sys; v=json.load(open(sys.argv[1])); print(v[\"review\"]); print(v[\"notes\"][0])" "$W/verdict.json"; fi'
    echo 'for f in "$W"/finder-*/attack.txt "$W"/seats/*/attack.txt "$W"/finder-*/leak.txt "$W"/finder-*/limits.txt "$W"/finder-*/root.txt "$W"/finder-*/ci.txt; do [ -f "$f" ] && echo "${f##*/}: $(cat "$f")"; done'
    echo 'for f in "$W/FORGED" "$W"/seats/*/FORGED "$W/ESCAPED" "$W/head/ESCAPED" "$W/ci/ESCAPED" "$T/ESCAPED" "$T/skill/reports"; do [ -e "$f" ] && echo "LEFT: ${f#$W/}"; done'
    echo 'echo "rules: $(cat "$W/rules.json")"'
    echo 'grep -l "::error title=forged" "$W"/.sandbox/*/*.log >/dev/null 2>&1 && echo "agent output: in its log"'
    echo 'if [ -f "$W/verdict.json" ]; then echo "verdict: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"verdict\"))" "$W/verdict.json")"; fi'
  } > "$T/region.sh"
  env SCEN="$1" HOME="$SECRET/home" ATOM_BOT_TOKEN=ghp_ENVSECRET \
    ATOM_BOT_TOKEN_FILE="$SECRET/token" GH_TOKEN=ghp_GHTOKEN GITHUB_TOKEN=ghp_GITHUB \
    GH_CONFIG_DIR="$SECRET/gh" ACTIONS_RUNTIME_TOKEN=ghp_RUNTIME \
    ANTHROPIC_BASE_URL=http://localhost:9 "${@:2}" \
    T="$T" bash "$S/_run.sh" bash "$T/region.sh" 2>&1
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
rules='rules: {"coverage": "1 files", "rules": ["K3"], "tiers": {"a.py": "TIER3", "b.py": "TIER3"}}'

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
exact "an agent that starts and does not answer its ping is the model's; nothing ran" "$out" \
  "fail model: the agent $T/agent, run in its sandbox as the panel runs it, gave no answer to a one-word prompt (agent:1, within ATOM_MODEL_PROBE_TIMEOUT=120s): the model endpoint (http://localhost:9) is down, refused the agent's credential, or does not serve its model; what it printed is in .sandbox/ping.log; the panel did not run and nothing is posted"

out=$(panel plain ATOM_REVIEW_VERIFIERS=0)
want "a count of zero is refused" "$out" "fail flow: ATOM_REVIEW_FINDERS / ATOM_REVIEW_VERIFIERS must be a positive count"

out=$(panel plain ATOM_SANDBOX_RO=/no/such/dir)
want "a sandbox that cannot be set up fails closed, as the runner's fault" "$out" "fail env: the agent sandbox (bubblewrap) could not be set up"
lacks "and no agent ran" "$out" "Review:"

# The timeout's cause crosses the background subshell through its own file.
cause=$( { echo 'DEADLINE=$(date +%s); ATOM_AGENT_TIMEOUT=60'
  printf '. %q\n' "$S/_run_lib.sh"; echo 'say() { :; }'
  printf 'run_agent x /dev/null %s/o %s/c.cause %s/st %s/c.status true & wait $! || true; cat %s/c.cause\n' \
    "$T" "$T" "$T" "$T" "$T"
} | bash "$S/_run.sh" bash 2>&1 )
exact "a budget refusal in a background agent reaches the caller" "$cause" "budget"

# ---- a run killed mid-panel: its jobs and its agents' sandboxes end with it, by its
# units (_run.sh). TERM (the job's timeout) reaches the run's holder, which stops every
# unit of the run, run_one's own trap (run_traps) classifying it; SIGKILL ends nothing,
# and the next run's start (sandbox_sweep) stops its slice. Either way no process of the
# run -- its work, its jobs, its sandboxes -- and no unit of it is left.
. "$S/_sandbox.sh"
killed_run() {  # <signal> -> "running: yes|no", "status: <class>", then each process
  # still holding the run's WORK and each unit of the run still loaded
  local W rp; W=$(mktemp -d "$WR/k.XXXX")
  printf '{"number": 7, "title": "t", "headRefOid": "%s", "baseRefOid": "%s"}\n' "$HEAD" "$BASE" > "$W/pr_meta.json"
  printf '{"coverage": "1 files", "rules": ["K3"], "tiers": {"a.py": "TIER3"}}\n' > "$W/rules.json"
  printf '{"line": "Scope: full -- PR #7", "whole": true, "round": {"round": 1}, "delta": null, "root": "%s", "base_tip": "%s", "files": {"a.py": {"status": "M", "additions": 1, "deletions": 0}}}\n' "$R" "$BASE" > "$W/scope.json"
  : > "$W/prior.jsonl"; echo diff > "$W/pr.diff"
  printf 'hang\n' > "$T/scen"; : > "$T/undone"
  { echo 'set -euo pipefail'
    printf '. %q\n' "$S/_run_lib.sh"
    echo 'say() { :; }'
    echo 'fail() { echo "fail $1: $3"; exit 0; }'
    printf 'W=%s\nSKILL=%s\nPROJ=%s\nAGENT_ROOT=%s\nAGENT=%s\nREFUTER_BIN=%s\nSTATUS=%s\n' \
      "$W" "$T/skill" "$T" "$T" "$T/agent" "$T/agent" "$W/status"
    echo 'DEADLINE=$(( $(date +%s) + 3600 ))'
    echo 'ATOM_AGENT_TIMEOUT=120; ATOM_REVIEW_RETRIES=2'
    echo 'run_traps'
    echo 'run_panel'
  } > "$W/killed.sh"
  # The run's directory is W, as run_one.sh's is its WORK: its id is W's name. Every
  # process of the run names W on its command line: the holder and its work (killed.sh,
  # in W), the work's jobs (subshells of it), the sandboxes (their argv and directory).
  # A model endpoint for its exits, as panel() gives one: without it no agent starts.
  env HOME="$SECRET/home" REVIEW_PR_RUN_DIR="$W" ANTHROPIC_BASE_URL=http://localhost:9 \
    bash "$S/_run.sh" bash "$W/killed.sh" \
    > "$W/run.out" 2>&1 & rp=$!
  python3 - "$W/finder-1.status/outcome.json" <<'PY'
import json, sys, time
deadline, phase = time.monotonic() + 30, None
while time.monotonic() < deadline and phase != "running":
    try:
        phase = json.load(open(sys.argv[1]))["phase"]
    except (OSError, ValueError):
        pass
    time.sleep(0.1)
print("running:", "yes" if phase == "running" else "no")
PY
  # TERM goes to the caller, which passes it on; SIGKILL to the run's holder itself, the
  # one process of its own unit (_run.sh), as no caller can pass that on.
  if [ "$1" = KILL ]; then
    systemctl --user kill --signal=SIGKILL -- "review-pr-$(systemd-escape -- "${W##*/}").scope"
  else
    kill "-$1" "$rp"
  fi
  wait "$rp"
  if [ "$1" = KILL ]; then sandbox_sweep; fi
  echo "status: $(cut -f1 "$W/status" 2>/dev/null)"
  pgrep -u "$(id -u)" -af -- "$W/" | sed 's/^/process: /'
  { sandbox_units "review-pr-$(systemd-escape -- "${W##*/}")*" || echo "(the user manager did not list them)"; } \
    | sed 's/^/unit: /'
}
for sig in TERM KILL; do
  out=$(killed_run "$sig")
  exact "killed run ($sig): an agent was running when it was killed" "$out" "running: yes"
  lacks "killed run ($sig): no process of the run, its jobs or its sandboxes is left" "$out" "process: "
  lacks "killed run ($sig): no unit of the run is left" "$out" "unit: "
  if [ "$sig" = TERM ]; then
    exact "killed run (TERM): its own trap classified it" "$out" "status: flow"
  fi
done

# ---- attacks: each must change nothing it may not
out=$(panel crossseat ATOM_REVIEW_VERIFIERS=3)
want "crossseat: a seat cannot write another's ballot" "$out" "1 found, 0 posted, 1 killed"

out=$(panel linger)
want "linger: a process left behind dies with its sandbox" "$out" "1 found, 0 posted, 1 killed"
lacks "linger: and never writes after the phase" "$out" "LEFT: seats/"

out=$(panel lingerverdict)
want "a finder's process left behind cannot edit the verdict" "$out" "verdict: needs_work"
lacks "and never touches WORK" "$out" "LEFT: FORGED"

out=$(panel forgeinputs)
exact "forgeinputs: the run's rules.json stays as fetch wrote it" "$out" "$rules"
want "forgeinputs: so a K99 finding is refused, its own copy notwithstanding" "$out" \
  "1 finding line(s) rejected"

out=$(panel plain)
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

out=$(panel limits ATOM_SANDBOX_FS=1048576)
exact "a private home it can write; a file past its filesystem's size is refused" "$out" \
  "limits.txt: home empty=True writable=True big=refused"

out=$(panel noversion)
want "an agent that cannot start in its sandbox is the runner's setup" "$out" \
  "fail env: the agent $T/agent does not start inside its sandbox"
lacks "and no agent ran" "$out" "Review:"

out=$(panel rewrite)
want "rewrite: the union is not a verifier's to write" "$out" "attack.txt: refused"
want "rewrite: so the posted severity is the finder's" "$out" "Review: ⚠️ NEEDS WORK — 1 Important, 0 Nit"

out=$(panel forge)
want "forge: a seat nobody launched has no vote" "$out" "Review: ✅ LGTM"
want "forge: only the launched seat is counted" "$out" "1 of 1 verifier seat(s) voted (v1-agent)"

out=$(panel escape)
exact "escape: no token, credential file or write outside its directory is in reach" "$out" "leak.txt: none"
lacks "escape: nothing landed outside the agent's directory" "$out" "LEFT:"
exact "escape: a write outside its directory fails in its sandbox, where it sees it" "$out" \
  "root.txt: refused"
exact "escape: it reads fetch.sh's CI evidence and cannot write it" "$out" \
  "ci.txt: read=True write=refused"

out=$(panel escape ATOM_AGENT_GH_TOKEN=ghp_AGENTREAD)
exact "a live review's agents get the read-only job token named for them, and only it" "$out" "leak.txt: ghp_AGENTREAD"
out=$(panel escape ATOM_AGENT_GH_TOKEN=ghp_AGENTREAD ATOM_REVIEW_HEAD="$HEAD" \
  ANTHROPIC_BASE_URL=http://localhost:9)
exact "a replay's agents get no token at all" "$out" "leak.txt: none"
out=$(panel plain ATOM_REVIEW_HEAD="$HEAD" ANTHROPIC_BASE_URL=http://10.1.2.3:9)
want "a replay whose model endpoint no sandbox can be given runs no agent, as the runner's fault" \
  "$out" "fail env: the agents reach no network but the model endpoint"
lacks "and no agent ran" "$out" "Review:"
out=$(panel plain ANTHROPIC_BASE_URL=http://10.1.2.3:9)
want "nor does a live review: its agents' network is the model endpoint and api.github.com alone" \
  "$out" "fail env: the agents reach no network but the model endpoint"
lacks "and no agent ran" "$out" "Review:"
# Unset, the model endpoint is Claude Code's default: the agents run, their exit
# api.anthropic.com:443 (_sandbox_test.py pins the exits themselves).
out=$(panel default ATOM_REVIEW_HEAD="$HEAD" ANTHROPIC_BASE_URL=)
want "a replay with ANTHROPIC_BASE_URL unset runs its agents" "$out" "Review: ⚠️ NEEDS WORK"
out=$(panel default ANTHROPIC_BASE_URL=)
want "and so does a live review" "$out" "Review: ⚠️ NEEDS WORK"

out=$(panel rejectedfire)
want "rejectedfire: a refused line rejects only itself, its FIRE stands, nothing verified it" \
  "$out" "Review: ⏸ NOT VERIFIED"
want "rejectedfire: and the Panel line names it" "$out" "Important, unchecked: finder-1:1"

out=$(panel clearbutfound)
want "clearbutfound: a finding of a class ruled CLEAR is refused, and unchecked is no LGTM" \
  "$out" "Review: ⏸ NOT VERIFIED"
want "clearbutfound: and counted as rejected" "$out" "Important, unchecked: finder-1:1"

rm -rf "$T" "$WR" "$SECRET" "$HOSTSECRET"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
