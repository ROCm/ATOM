# Runner setup — atom-review-bot

The `atom-bot review` workflow (`.github/workflows/atom-review-bot.yml`) runs on a
self-hosted runner labeled `atom-bot`. This is what that runner must provide. Verify the
box with `bash .claude/skills/review-pr/preflight.sh` — it checks every item below and
prints a fix hint for each red. This doc explains how to make those checks pass.

## The runner — what to decide before copying a command

The workflow needs one self-hosted runner labeled `atom-bot`. The label is
machine-neutral, so the runner can move from one machine to another without a rename.
What varies between machines is a handful of facts, and each one has its own section
below; nothing in the repo names a machine.

| fact | where it is set |
|---|---|
| where the runner is installed (`<runner-dir>`) | section 1: a persistent volume with room for a checkout and two worktrees per review |
| systemd: real (`PID 1` is `systemd`) or absent (an agent container, `PID 1` a shell) | section 5: only a host with real systemd can keep the runner up |
| the agent entrypoint (`ATOM_REVIEW_AGENT`), and the model endpoint when it is not Claude Code's default (`ANTHROPIC_BASE_URL`) | section 2 and 2d |
| another repository's runner on the same machine | "Two runners on one machine" below |

### No GPU is the review's

The review runs nothing on the machine: no build, no test, no benchmark. Its Validation
line names a run it READ (CI at the head, the PR's own numbers), or the gap. So a machine
whose GPUs a local model server holds reviews exactly as one whose GPUs are free.
`validate-atom-pr` is a separate tool a person runs on purpose; nothing here starts it.

### Why the install path matters

Each review checks out the repo and builds two worktrees, and a runner whose volume
fills up mid-review fails mid-review, often silently if nobody is watching the disk.
Install the runner on a persistent volume with plenty of room; on a machine that already
runs another repository's runner, alongside it is a good default.

### The container/host split — do sections 1 and 5 from the host

An agent session running inside a container cannot register a runner or install a
systemd service: there is no systemd there (`systemctl is-system-running` returns
`offline`), and no amount of `nohup` or a hand-rolled keeper loop fixes that — see the
warning in section 5. Registration (section 1) and service install (section 5) are done
by a human logged in to the host itself (SSH or console). The runner's **files** can be
prepared from a container when the install path is reachable from both.

### Two runners on one machine

A second runner, not a shared one. A repository-scoped runner can only ever serve the
repository it was registered to, so a machine that already runs another repository's
runner (for example aiter's reviewer) needs ATOM's own registration token for
`ROCm/ATOM` and its own runner process. Sharing one registration across both repos would
require re-registering at the `ROCm` *organization* level, which is a decision for
whoever owns the other runner, not a prerequisite for this one.

GitHub names the units `actions.runner.<org>-<repo>.<name>.service`, so ATOM's runner
produces `actions.runner.ROCm-ATOM.<name>.service` and the other repository's
`actions.runner.ROCm-<other>.<name>.service`: the repo segment differs, so there is no
name collision whatever `<name>` is chosen.

`preflight.sh`'s persistence check reads the first unit the glob `actions.runner.*ATOM*`
names; the glob is case-sensitive, so it never matches another repository's runner.

Two bots on one machine may share one model server; neither takes a lock. A model server
batches concurrent requests, so a second stream costs latency, not a queue: on a busy
server the symptom is reviews timing out (the run budget), not refusing. The health gate
(`_run_lib.sh` `agent_ping`, a one-word answer per agent) catches a backend that is down;
an answer slower than `ATOM_SLOW_PROBE_S` drops the run to one finder. `queue_gate.py`'s
ETA sees ATOM's own queue only.

---

## 0. Going live on ROCm/ATOM — the whole list

Everything below is detail. This is what has to happen, and in what order.

**The one hard gate: the workflow must be on `main`.** GitHub runs `issue_comment`
workflows only from the default branch, so a change to the workflow takes effect once
it merges, not before — configured runner or not.

**Three things the runner's owner sets up once:**

1. **Runner — registered and service-installed** (sections 1 and 5): against
   `https://github.com/ROCm/ATOM`, labels `self-hosted,atom-bot`, `active` and
   `enabled`, so it survives a reboot rather than merely being up right now. A
   repo-scoped runner serves one repo, so ATOM needs its own service even on a machine
   that already runs another repository's; what the two share is the machine, the model
   server and the disk.

2. **Bot token — a file, not a secret.** The runner `.env` may carry
   `ATOM_BOT_TOKEN_FILE=<path to a 0600 credential file>` that authenticates as the bot
   login with `public_repo` (the scope a `COMMENT` review needs). A machine whose other
   bot already keeps its token in such a file can point at the same file, so ATOM does
   not invent a second mechanism and rotation has one place to happen.
   `_publish.py` and `preflight.sh` both accept `ATOM_BOT_TOKEN_FILE`; the workflow's
   `secrets.ATOM_BOT_TOKEN` path still works and takes precedence if someone prefers
   GitHub-managed secrets.

3. **The login is the repo variable `ATOM_BOT_LOGIN`** (section 4). `_publish.py` asks
   GitHub whose token it holds and refuses to post unless it is that login's.

**Then:** anyone on `authorized.txt` writes `atom-bot review` on a line of
its own in a PR comment. No `@` needed -- the trigger is text, not a mention, whatever
account answers.

**Write it exactly, lowercase, one space.** The gate job's literal
`contains(body, 'atom-bot review')` runs first, so a near-miss is silently ignored:

| written | triggers | |
|---|---|---|
| `atom-bot review` | yes | the documented form |
| `@atom-bot review` | yes | the `@` is just a character here |
| `@rocm-atom-bot review` | yes | old habit still works |
| `atom-bot review please` | yes | trailing words are fine |
| `please atom-bot review` | no | must open the line |
| `> atom-bot review` | no | quoted lines are skipped on purpose |
| `atom-bot  review` | no | two spaces |
| `Atom-Bot Review` | no | capitals |

**What the first run proves:** whether `aiter-bot`'s token can create a review on
ROCm/ATOM. It answers loudly: a refused post exits non-zero with the API's own words
rather than failing quietly.

## 1. Register the runner (host only — needs your GitHub credentials)

`<runner-dir>` is the install path chosen above.

```bash
sudo mkdir -p <runner-dir> && sudo chown "$(whoami)" <runner-dir>
cd <runner-dir>
curl -o actions-runner.tar.gz -L \
  https://github.com/actions/runner/releases/latest/download/actions-runner-linux-x64.tar.gz
tar xzf actions-runner.tar.gz && rm actions-runner.tar.gz
```

**>>> Credential step — run this yourself, from the host, logged in as you <<<**
Mint a registration token. The call needs **repo admin** on `ROCm/ATOM` — a `maintain`
or `push` role gets a 403 from this endpoint:

```bash
env -u GH_TOKEN -u GITHUB_TOKEN gh api -X POST \
  repos/ROCm/ATOM/actions/runners/registration-token --jq .token
```

Register with that token and the label this workflow expects; pick a `<name>` that reads
as a pair with any other runner on the machine:

```bash
cd <runner-dir>
./config.sh --url https://github.com/ROCm/ATOM --token <token-from-above> \
  --labels atom-bot --name <name> --work _work --unattended --replace
```

This registers as `actions.runner.ROCm-ATOM.<name>.service` once installed (section 5).

## 2. Machine config via the runner `.env` (loaded into every job)

The workflow sets only the run's own values (the review job's `PR`, `COMMENTER` and
`ATOM_BOT_LOGIN`; the review step's read-only job token as `GH_TOKEN`, for `fetch.sh`,
which the agents run without) and no machine fact, so machine-specific config lives in the
runner's own `<runner-dir>/.env`, which the runner injects into every job.
Every block below names each machine variable `preflight.sh --machine-vars` lists, the
one list of them (preflight checks each is set; check_prompts.py checks each block
names each). The two
blocks differ only in where the model is; `/srv/atom-runner` stands for `<runner-dir>`.

Every runner sets the agent and its credential; the model endpoint is configuration
only when it is not Claude Code's default, and the default needs none:

- `ATOM_REVIEW_AGENT` — the headless Claude Code entrypoint each finder and verifier
  runs (default `claude` on `PATH`). A runner whose agent needs a wrapper (its own
  flags) installs that wrapper outside the repo and names it here.
- `ATOM_REVIEW_REFUTER_AGENT` — optional: an entrypoint of a **different** model family
  for the verifier seats (`_run_lib.sh` `second_agent`). It must be one
  executable: the panel appends `_run_lib.sh`'s `AGENT_ARGS` (`agent_args`, section
  2e) after it, so a
  command that needs its own flags first is a one-line wrapper script the runner
  supplies (`exec <cmd> <flags> "$@"`). Unset, every seat is the worker's own family.
- The agent's credential: what Claude Code authenticates with on this runner, e.g.
  `ANTHROPIC_API_KEY`, or `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`, or the
  runner user's own `claude` login.
- `ANTHROPIC_BASE_URL` — optional, and not needed for Claude Code's default endpoint:
  the endpoint that agent talks to. Unset, the agent talks to Claude Code's default.

Whether the model answers is asked of the agent itself, either way: before the panel,
`run_one.sh` runs each agent exactly as the panel runs it, with a one-word prompt
(`_run_lib.sh` `agent_ping`), and `preflight.sh` does the same. An agent that is not
installed is `env`; one that does not answer is `model`.

**A model endpoint reached over the network:**

```bash
mkdir -p /srv/atom-runner/tmp /srv/atom-runner/gh-config
cat > /srv/atom-runner/.env <<EOF
# Machine facts only. Policy (budgets, owner map, allowlist) lives in the repo.
TMPDIR=/srv/atom-runner/tmp
GH_CONFIG_DIR=/srv/atom-runner/gh-config
PATH=/usr/local/bin:/usr/bin:/bin
ATOM_REVIEW_AGENT=claude
CLAUDE_CODE_OAUTH_TOKEN=<the token claude setup-token printed>
ANTHROPIC_BASE_URL=https://model-gateway.example.com
EOF
```

**A model served on the machine itself** (here at `localhost:30000`):

```bash
mkdir -p /srv/atom-runner/tmp /srv/atom-runner/gh-config
cat > /srv/atom-runner/.env <<EOF
TMPDIR=/srv/atom-runner/tmp
GH_CONFIG_DIR=/srv/atom-runner/gh-config
PATH=/usr/local/bin:/usr/bin:/bin
ATOM_REVIEW_AGENT=/usr/local/bin/claude   # or wherever the local claude binary lives
ANTHROPIC_API_KEY=<the key the local server accepts>
ANTHROPIC_BASE_URL=http://localhost:30000
EOF
```

Do not copy another bot's `.env` verbatim without checking that it names this runner's
agent, and its endpoint where it has one of its own: `preflight.sh`'s "headless agent"
check runs that agent with a one-word prompt.

**Not** set in either block, because they are policy, not machine fact, and already
live in the repo: `ATOM_RUN_BUDGET`, `ATOM_AGENT_TIMEOUT`, `ATOM_REVIEW_RETRIES`,
`ATOM_REVIEW_FINDERS` and `ATOM_REVIEW_VERIFIERS` (counts, 1 each by default: one finder
and the refuter, until `evals/` scores the panel; with more than one finder the run
uses 1 again when the agent's one-word answer takes over `ATOM_SLOW_PROBE_S`, default
15 s; with more
than one seat the verifiers alternate a second family and the worker's), any `*_OWNER`. A value parked in `.env` outlives the reason it was added, and nothing
reviews it — follow `run_one.sh`'s own defaults and failure-message hints instead of
pre-guessing an override here.

## 2b. Two repo *variables* (Settings -> Secrets and variables -> Actions -> Variables)

Distinct from the `.env` above: these are repo-level, read by the free `gate` job that
runs on `ubuntu-latest` and never sees the box's `.env`.

| name | unset behaviour |
|---|---|
| `ATOM_REVIEW_AUTHORIZED` | falls back to `authorized.txt` on the default branch -- the intended steady state. Set it only to change the allowlist without a commit. |
| `ATOM_MAX_WAIT_HOURS` | the gate's queue check (`queue_gate.py`, as `MAX_WAIT_HOURS`) refuses a request whose wait would exceed its built-in 8 hours. |

Neither is required for a first run.

## 2d. A run

`run_one.sh` makes the run's WORK directory (`mktemp`), runs fetch, the panel and the
gate in it, and removes it when the review succeeded; on a failure it is kept (its
worktrees dropped) for whoever is paged. Each agent runs in the repository checkout as
the runner's user, with `timeout` at `ATOM_AGENT_TIMEOUT`, without the job's GitHub
token in its environment; what it prints goes to `WORK/.agents/`, never to the job log,
where a line could be a workflow command. A cancelled run or the job's timeout sends
the step TERM, and `run_one.sh` ends its agents and classifies the run `flow`. The CI
evidence K5 reads (the head's runs, the `Pre Checkin` JUnit report, failed jobs' logs)
`fetch.sh` fetches first, bounded, into `$WORK/ci/`, with `ci/manifest.json` saying what
is there and what is not (`_ci.py`).

The runner needs git 2.41 or later (`fetch.sh` asks `git merge-tree --write-tree`
whether the PR still merges into its base, and reads `.gitattributes` from the merge
base with `git --attr-source`), a `gh` whose `api` has `--slurp`, and a `python3` that
`pyproject.toml`'s `requires-python` admits (3.10 or later). `preflight.sh --runtime`
checks the git and gh forms.

## 2e. Agent permissions (Claude Code's own, no bypass)

The agents read code, run read-only commands, and write their own output files.
Every agent command -- each finder and verifier, and the one-word answer above -- runs
in Claude Code's permission system, never past it, with the arguments `_run_lib.sh`
`agent_args` gives (selftest.sh `[agent permissions]`; `_panel_test.sh`'s stub agent
refuses any other argv):

| argument | what it does (Claude Code docs) |
|---|---|
| `--tools Read,Grep,Glob,Edit,Write,Bash` | the built-in tools the agent has: no `WebFetch`, `WebSearch`, `Agent` or any other ([CLI reference](https://code.claude.com/docs/en/cli-reference), `--tools`) |
| `--disallowedTools 'mcp__*'` | removes every MCP tool, which `--tools` does not cover |
| `--permission-mode dontAsk` | every call that would ask is denied; reads in the working directories and calls an allow rule names still run ([permission modes](https://code.claude.com/docs/en/permission-modes#allow-only-pre-approved-tools-with-dontask-mode)) |
| `--add-dir <own dir> <read trees>` | its own directory and `head/`, `merge-target/`, `ci/` become working directories, where Read, Grep and Glob need no approval; the working directory itself is the repository |
| `--allowedTools 'Edit(//<own dir>/**)' 'Bash(git log *)' ...` | writing files under its own directory alone (`Edit` rules cover every tool that edits files, `//` an absolute path); git's read subcommands, `git apply --check`, `wc`, the finder's own `_panel.py union`, and live (not in a replay) `curl -s https://api.github.com/*`. A Bash rule matches each subcommand of a compound command, so `git log && rm x` needs `rm` allowed too ([permissions](https://code.claude.com/docs/en/permissions), "Compound commands") |

## 3. gh auth off the job environment

`fetch.sh` calls `gh` to read the PR. Authenticate it under `GH_CONFIG_DIR` rather than exporting
`GH_TOKEN`; this keeps the token out of
every other process of the job too. Substitute the runner's own `GH_CONFIG_DIR` from
section 2:

```bash
GH_CONFIG_DIR=<gh-config-dir> gh auth login --with-token < <token-file>
GH_CONFIG_DIR=<gh-config-dir> gh api repos/ROCm/ATOM --jq .full_name
```

Expected output: `ROCm/ATOM`.

## 4. Bot identity

The account is **configuration**, not a constant: `ATOM_BOT_LOGIN` (a repo *variable*)
names the owner of `ATOM_BOT_TOKEN`, and defaults to `aiter-bot`. The review job sets it
once for every step; `check_prompts.py` refuses a step that sets its own.

**Set the variable whenever you change the secret.** The login decides two things that
fail quietly when it is wrong:

- the self-trigger guard. The bot's own cards arrive as `issue_comment` events and a
  card's body contains the trigger phrase, so a guard naming the wrong account means
  every card starts a run that posts a card. The gate step (`queue_gate.py`) therefore
  refuses a comment by *every* login in `_identity.KNOWN` and by `ATOM_BOT_LOGIN`
  (`_identity.is_self`; `queue_gate_test.py` runs it); the gate job's `if:` names them
  too, only to save a hosted runner.
- which reviews are the bot's: the rounds a review counts and whether a head is already
  reviewed (`_scope.py`, `_publish.py`) read the reviews of `ATOM_BOT_LOGIN` alone. After
  a switch, the new login has no review on any PR yet, so the next request on each PR is
  a round 1 and posts.

## 5. Keep it running across reboots *and* container restarts (host only)

Registering a runner does not keep it running, and there are two ways to lose it:

- **Reboot**: a hand-started runner (`./run.sh`, `nohup`, a keeper loop) dies on the
  next reboot and never comes back; nothing pages anyone, because with no runner the
  job just sits `queued` instead of failing.
- **Container lifecycle**: if the runner process is ever started from inside an agent
  container instead of the host, it dies the moment that container stops or is rebuilt —
  same silent `queued` outcome, on a schedule nobody controls.

A systemd unit, installed from the host, is the fix:

```bash
cd <runner-dir>
sudo ./svc.sh install "$(whoami)"
sudo ./svc.sh start
U=$(systemctl list-unit-files 'actions.runner.*ATOM*' --no-legend | awk '{print $1; exit}')
[ -n "$U" ] || { echo "no runner unit -- svc.sh install did not take"; exit 1; }
sudo mkdir -p "/etc/systemd/system/$U.d"
printf '[Service]\nRestart=always\nRestartSec=10\n' | sudo tee "/etc/systemd/system/$U.d/restart.conf"
sudo systemctl daemon-reload && sudo systemctl restart "$U"
systemctl is-enabled "$U"; systemctl show -p Restart "$U"
```

Expected: `enabled`, `Restart=always`. The unit `svc.sh` writes on its own carries no `Restart=`,
so it survives a reboot but not a crash — the drop-in above is the other half.

Do **not** hand-roll a unit or a keeper loop, and do **not** attempt this from inside a
container — there is no systemd to install into there, and anything you start that
way inherits the container's own lifetime, which is the second failure mode above, not a fix
for the first.

## 6. Verify

From a checkout of the repo, as the runner's user, with the runner's `.env` loaded:

```bash
bash .claude/skills/review-pr/preflight.sh; echo "exit=$?"
```

All green except one expected warning (no `ATOM_BOT_TOKEN` yet — see section 4) means
`atom-bot review` can run end to end. `preflight.sh` also runs `selftest.sh`, which holds
`run_one.sh` to its guards (timeout routes to `flow` rather than paging the model owner, an
attempt that cannot fit the run budget is refused, a finding is posted only on a
majority of the verifier seats and a timed-out verifier abstains) — run it directly to see which guard broke if it's red:

```bash
bash .claude/skills/review-pr/selftest.sh
```

## 7. Reading what comes out, and what a red gate means

### Do not edit the skill while a run is using it

Bash reads a script incrementally by byte offset, so editing `run_one.sh` under a
running hand-run makes it fail on a line that is correct. CI jobs run a pinned checkout
and are safe; for a hand-run, edit in a second checkout.


### The card

Three things to check by hand:

1. **"What it does"** is exactly one sentence, and it reads like something you would say
   to a reviewer who has not opened the diff -- not a restatement of the PR title, not a
   list of changed files.
2. **Every finding has three parts**: problem, impact, and an action ending in a verb
   phrase ("Author must fix X" / "Reviewer should ask Y"). A finding missing any of the
   three, or ending without a verb, is a gap in the worker's output, not something to
   wave through.
3. **The Validation line names a run someone made.** A CI job at this head or the
   PR's own numbers, with where; otherwise `N/A — no runtime surface changed`, or
   `NOT RUN — <reason>`, which is an evidence gap rather than a defect in the PR. The
   review runs nothing, so a result it claims to have produced itself is a regression.

### A red gate

A red gate means the review was **withheld on purpose** -- that step did not happen, or
not to the standard the gate checks. The rejection names the specific thing missing.

- **First red**: re-run the review. Most reds are the model not following the output
  format that particular time, not a defect in the pipeline.
- **The same gate red three times running**: that is not bad luck. Either the gate or
  `SKILL.md`'s instruction to the worker is wrong -- the check lives in `_panel.py` or
  `_scope.py`, the instruction in `SKILL.md`, and one of the two needs fixing. Fix that, not the symptom.
- **Never relax a gate to make it pass.** A gate exists to catch one specific way the
  model can cheat the review; loosening it to clear a red defeats the only thing it is for.
- **What the gate prints** (`_panel.py` `gate`, in `gates.out` and the job log), one
  line, red unless it begins `PANEL: `:
  - `PANEL NOT RUN: <why>` -- a file the gate reads (the union, `card.json`,
    `panel.json`, the round's facts) could not be read or broke its contract, or the
    seat names were not distinct; nothing is decided and no card is written. Re-run it;
    if it repeats, `<why>` names the file.
  - `PANEL NOT VOTED: <n> finding(s) and no verifier ballot` -- there were findings and
    no seat voted. run_one reports that itself before the gate (every verifier faulting
    is the backend's, every one timing out the budget's), so this is red only in a
    hand-run flow where no verifier ran.
  - `SCOPE NOT WHOLE: <the card's Scope line>` -- the one red a re-run of the review does
    not clear: `unverified` names a fact the box could not fetch (GitHub's file list, a
    commit git does not have); `partial` names the file where GitHub, git and `pr.diff`
    disagree, most likely a push while fetch.sh ran. Fetch again.
  - `REVIEW BODY OVER BUDGET: <...>` -- what no cut may drop does not fit in a review body.
  - `PANEL: <the Review line>; <the Panel line>` -- green.

### Why `all gates green / 0 findings` proves less than it looks

It is not evidence the gates did their work -- it may be evidence they were never asked
to. With zero findings the verifiers never run, and the Panel line says so itself:
`0 of 0 verifier seat(s) voted (none), 1 needed; 0 found, 0 posted, 0 killed, 0 held back`.
A `steps.json` whose ledger is all `CLEAR` passes `union` just the same. An empty card is therefore the cheapest path through the
whole pipeline for a worker that did not look, and every gate can read green without a
model ever having been asked to defend a finding. Read an all-green, zero-finding card
the way you would read a human reviewer who approved without comment: plausible on a
trivial PR, worth a second look on anything else.
