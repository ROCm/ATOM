# Runner setup — atom-review-bot

The `atom-bot review` workflow (`.github/workflows/atom-review-bot.yml`) runs on a
self-hosted runner labeled `atom-bot`. This is what that runner must provide. Verify the
box with `bash .claude/skills/review-pr/preflight.sh` — it checks every item below and
prints a fix hint for each red. This doc explains how to make those checks pass.

## Two boxes, two phases — read this before copying a command

This setup runs in two phases, on two different boxes, and the facts that matter invert
between them. Do not read one box's section and assume it generalizes to the other.

| | **srdc-24 — testing, now** | **box308 — production, later** |
|---|---|---|
| systemd | absent in the agent container: `PID 1` is `bash`, `systemctl is-system-running` returns `offline` | real: `PID 1` is `systemd`, `is-system-running` returns `running` |
| `/mnt/raid0` | 100% full (126G free of a much larger disk, all spoken for) | 9.3T free |
| runner install path | `/mnt/md0` instead (~9.6T free, persistent volume) | `/mnt/raid0/zufa/`, alongside aiter's own runner |
| GPUs (8× MI308X) | all idle | all held by a local GLM-5.3 server (VRAM 98–99%) |
| model endpoint | reached over the network (AMD gateway) | served locally, `localhost:30000` |
| other runners on the box | none | aiter's `actions.runner.ROCm-aiter.srdc-8-aiter-review.service` |

**Why both boxes still exist**: srdc-24 is where P0 is being built and verified, with
idle GPUs and no neighbor runner to worry about. box308 is where this eventually has to
live for real, because that is where aiter's bot already lives and where the box has
spare GPU-review capacity *in principle* — except that in practice its GPUs are all
taken (see below). The label `atom-bot` is deliberately machine-neutral so it survives
the move from one to the other without a rename.

### No GPU is the review's

The review runs nothing on the box: no build, no test, no benchmark. Its Validation line
names a run it READ (CI at the head, the PR's own numbers), or the gap. So a box whose
GPUs a local GLM holds (box308) reviews exactly as one whose GPUs are free (srdc-24).
`validate-atom-pr` is a separate tool a person runs on purpose; nothing here starts it.

### Why `/mnt/md0` on srdc-24, and `/mnt/raid0/zufa/` on box308

The common reason, on both boxes, is the same: each review checks out the repo and
builds two worktrees, and a runner whose volume fills up mid-review fails mid-review,
often silently if nobody is watching the disk. Only the path changes, because only the
disk changes: srdc-24's `/mnt/raid0` has no room, so the runner goes on `/mnt/md0`
instead; box308's `/mnt/raid0` has 9.3T free, and aiter's own runner is already there
under `/mnt/raid0/zufa/aiter-runner/`, so ATOM's runner goes alongside it at
`/mnt/raid0/zufa/atom-runner/` for the same reason aiter's does — plenty of room, a
persistent volume, consistent with the neighbor already running there.

### The container/host split — do sections 1 and 5 from the host, not from here

Agent sessions on srdc-24 (including whichever session produced this file) run inside a
Docker container: `PID 1` is `bash`, `systemctl is-system-running` returns `offline`,
and `/.dockerenv` exists. There is no systemd there, and no amount of `nohup` or a
hand-rolled keeper loop fixes that — see the warning in section 5. box308 is different:
it has real systemd (`is-system-running` returns `running`), so `svc.sh install` works
there directly. What stays true on **both** boxes is that an agent session running
inside a container cannot register a runner or install a systemd service — that still
has to be done by a human, logged in to the box itself (SSH or console), not from
inside this or any other agent container. The runner's **files** can be prepared from
a container, because the install path (`/mnt/md0` on srdc-24, `/mnt/raid0/zufa/` on
box308) is reachable from both the container and the host; registration (section 1) and
service install (section 5) cannot.

### Two runners on one box (box308 only)

A second runner, not a shared one. aiter's unit is registered against `ROCm/aiter`,
and a repository-scoped runner can only ever serve the repository it was registered
to — there is no way to point it at `ROCm/ATOM` as well. Sharing one registration
across both repos would require re-registering aiter's runner at the `ROCm`
*organization* level, which changes a setup that is working today; that is a decision
for whoever owns aiter's bot, not a prerequisite for this one. What ATOM needs is its
own registration token for `ROCm/ATOM` and its own runner process on the same box.

box308 already runs aiter's reviewer as a systemd unit named
`actions.runner.ROCm-aiter.srdc-8-aiter-review.service`. GitHub names these units
`actions.runner.<org>-<repo>.<name>.service`, so ATOM's runner — registered against
`ROCm/ATOM` — produces `actions.runner.ROCm-ATOM.<name>.service`. The repo segment
differs (`ROCm-aiter` vs `ROCm-ATOM`), so there is no name collision regardless of what
`<name>` is chosen; pick something in aiter's style, e.g. `srdc-8-atom-review`, so the
two units read as a matched pair in `systemctl list-unit-files`.

`preflight.sh`'s persistence check asks systemd for the Id of the first loaded unit the
glob `actions.runner.*ATOM*` names (`systemctl show --property=Id --value`, falling back
to `--user` scope), then that unit's `Restart`. That glob matches
`actions.runner.ROCm-ATOM.srdc-8-atom-review.service` (contains `ATOM`) and does
**not** match aiter's unit `actions.runner.ROCm-aiter.srdc-8-aiter-review.service`
(contains `aiter`, not `ATOM`, and systemd's glob matching is case-sensitive) —
confirmed by inspection of both unit strings against the pattern; a check that reported
green by finding the neighbor's runner instead of its own would be exactly the kind of
false pass this project keeps finding, so this is worth re-checking by eye any time
either runner's name changes.

The two runners also compete for something more consequential than CPU and disk: **the
same GLM**. Both bots run `claude-glm`, which resolves one remote GLM over one tunnel,
and neither side takes a lock — there is no `flock`, no cross-repo concurrency group,
nothing. Each runner takes one job at a time; an ATOM job drives one stream by default
(one finder, then one verifier) and `ATOM_REVIEW_FINDERS` / `ATOM_REVIEW_VERIFIERS`
streams at once when the panel is turned on, and an aiter job one, so the ceiling is one
more than the larger of the two counts.

Measured 2026-10-29 against `HJBOG-SRDC-8.amd.com:30000` (the GLM the box resolves to,
an SGLang server reporting `/models/GLM-5.3`): three single 120-token completions took
1.19 / 1.17 / 1.36 s, and three *pairs* fired concurrently took 1.11+1.14 / 1.27+1.14 /
1.38+1.38 s. Concurrent requests land in the same range as lone ones — the server batches
rather than serialises, so two bots are not two queues. **The bots do not collide.**

That measurement is 120-token generations against a box that was otherwise quiet; a real
review is tens of thousands of tokens over tens of minutes, alongside whatever else the
box is serving. So it settles the architectural question (does a second stream serialise
behind the first? no) without settling the capacity one. Two facts keep the latter worth
watching:

- GLM's latency already has a long tail on its own. In a seven-PR batch on this branch,
  one 7-file PR spent over 40 minutes in the worker alone and the run died in the
  refuter. The run budget is 7200 s; a second concurrent stream eats into headroom that
  a single stream has already been observed to exhaust.
- The health gate cannot see this. It deep-probes with a real one-token inference, which
  catches a wedged backend, but it does not time the response — so a GLM that is healthy
  and congested is indistinguishable from one that is healthy and idle. The failure mode
  it would produce is a timeout an hour later, not a refusal up front.

`queue_gate.py` does not close this either: it reasons about ATOM's own queue ("the box
runs one review at a time") and has no visibility into the other repo's runner. Its ETA
is about when a job *starts*, which the second runner does not delay; the contention
lands on how long the job *takes*.

No mechanism, then: a `flock` serialising the two bots would be a pessimisation against
a server built to batch. If the capacity question ever does bite, the symptom is reviews
timing out when the box is busy rather than when it is quiet, and the fix is a latency
check in the health gate that widens the budget on a slow backend — not a lock.

CPU and disk contention exists too; the review itself needs no GPU (see above).

---

## 0. Going live on ROCm/ATOM — the whole list

Everything below is detail. This is what has to happen, and in what order.

**The one hard gate: the workflow must be on `main`.** GitHub runs `issue_comment`
workflows only from the default branch, so until ROCm/ATOM#2762 merges, nobody writing
`atom-bot review` triggers anything — configured runner or not. Merging is the
prerequisite for going live, not the result of it.

**All three are already done on box308 — nothing is waiting on an admin.** Recorded
here because "what does an admin still need to do" was the question this section was
written to answer, and the answer is now "nothing".

1. **Runner — registered and service-installed.** `srdc-8-atom-review`, against
   `https://github.com/ROCm/ATOM`, labels `self-hosted,atom-bot`, coexisting with
   aiter's runner on the same box. Both are `active` and `enabled`, so they survive a
   reboot rather than merely being up right now:

   ```
   actions.runner.ROCm-ATOM.srdc-8-atom-review     active / enabled
   actions.runner.ROCm-aiter.srdc-8-aiter-review   active / enabled
   ```

   A repo-scoped runner serves one repo, so ATOM needs its own service; what the two
   share is the machine, the GLM server and the disk.

2. **Bot token — a file, not a secret.** The runner `.env` carries
   `ATOM_BOT_TOKEN_FILE=/mnt/raid0/zufa/aiter-runner/git-credentials`, which is
   aiter-bot's existing credential file (`0600`, verified to authenticate as `aiter-bot`
   with `public_repo` — the scope a `COMMENT` review needs). This is how ROCm/aiter
   already supplies its own token, so ATOM is not inventing a second mechanism.

   **No token was copied.** Both repos read the same file, so rotation has one place to
   happen. `_publish.py` and `preflight.sh` both accept `ATOM_BOT_TOKEN_FILE`; the
   workflow's `secrets.ATOM_BOT_TOKEN` path still works and takes precedence if someone
   later prefers GitHub-managed secrets.

3. **The login is the repo variable `ATOM_BOT_LOGIN`** (section 4), set to `aiter-bot`:
   `rocm-atom-bot` is suspended by GitHub (its profile 404s to everyone else, its quota is
   the anonymous tier), so aiter-bot is the publishing account until an appeal clears.
   The workflow sets it once on the whole review job, so the review step (which counts
   the rounds by it) and the publish step (which posts and marks as it) read the same
   value, and it overrides any `ATOM_BOT_LOGIN` in the `.env`; one there serves a hand
   run only, and must say the same. `_publish.py` asks GitHub whose token it holds and
   refuses to post unless it is that login's.

**Then:** anyone on `authorized.txt` (109 logins) writes `atom-bot review` on a line of
its own in a PR comment. No `@` needed -- the trigger is text, not a mention, and it
matches `atom-bot review` whatever account answers. The reply will come from `aiter-bot`
while that is the configured login; the trigger word and the answering account do not
have to match.

**Write it exactly, lowercase, one space.** The gate job is cheap and deliberately
literal (`contains(body, 'atom-bot review')`) so that most comments never take a hosted
runner slot; the script behind it is the lenient one. Where they disagree, the literal
test wins and the comment is simply ignored:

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

The last two are the ones that cost someone a minute: the regex accepts them, the
literal `contains()` in front of it does not, and a near-miss produces **silence** --
no run, no reply, nothing to notice. If that turns out to bite people, widen the gate's
`contains()` to `'atom-bot'` and let the script keep deciding; the gate only exists to
be cheap, not to be precise.

**What is still unproven at that point:** whether `aiter-bot`'s token can create a
review. Nothing has exercised it yet -- aiter's own bot has posted zero reviews since
its PR merged. The first run answers it, and answers it loudly: a refused post exits
non-zero with the API's own words rather than failing quietly.

## 1. Register the runner (host only — needs your GitHub credentials)

### On srdc-24 (testing)

```bash
sudo mkdir -p /mnt/md0/atom-runner && sudo chown "$(whoami)" /mnt/md0/atom-runner
cd /mnt/md0/atom-runner
curl -o actions-runner.tar.gz -L \
  https://github.com/actions/runner/releases/latest/download/actions-runner-linux-x64.tar.gz
tar xzf actions-runner.tar.gz && rm actions-runner.tar.gz
```

**>>> Credential step — run this yourself, from the host, logged in as you <<<**
Mint a registration token for the fork used during P0 development (self-serve, no ROCm org
admin needed — `rocm-atom-bot` does not exist yet and P0 needs no bot token for this step):

```bash
env -u GH_TOKEN -u GITHUB_TOKEN gh api -X POST \
  repos/zufayu/ATOM/actions/runners/registration-token --jq .token
```

(When this moves to `ROCm/ATOM` for real, the same call needs **repo admin** on that repo — a
`maintain` or `push` role gets a 403 from this endpoint.)

Register with that token and the label this workflow expects:

```bash
cd /mnt/md0/atom-runner
./config.sh --url https://github.com/zufayu/ATOM --token <token-from-above> \
  --labels atom-bot --name srdc24-atom-review --work _work --unattended --replace
```

### On box308 (production)

Same binary, same label, different path and a name that pairs with aiter's
`srdc-8-aiter-review`:

```bash
sudo mkdir -p /mnt/raid0/zufa/atom-runner && sudo chown "$(whoami)" /mnt/raid0/zufa/atom-runner
cd /mnt/raid0/zufa/atom-runner
curl -o actions-runner.tar.gz -L \
  https://github.com/actions/runner/releases/latest/download/actions-runner-linux-x64.tar.gz
tar xzf actions-runner.tar.gz && rm actions-runner.tar.gz

env -u GH_TOKEN -u GITHUB_TOKEN gh api -X POST \
  repos/ROCm/ATOM/actions/runners/registration-token --jq .token

cd /mnt/raid0/zufa/atom-runner
./config.sh --url https://github.com/ROCm/ATOM --token <token-from-above> \
  --labels atom-bot --name srdc-8-atom-review --work _work --unattended --replace
```

This registers as `actions.runner.ROCm-ATOM.srdc-8-atom-review.service` once installed
(section 5) — distinct from aiter's `actions.runner.ROCm-aiter.srdc-8-aiter-review.service`.

## 2. Box config via the runner `.env` (loaded into every job)

The workflow sets only the run's own values (the review job's `PR`, `COMMENTER` and
`ATOM_BOT_LOGIN`; the review step's read-only job token as `GH_TOKEN` and
`ATOM_AGENT_GH_TOKEN`) and no machine fact, so box-specific config lives in the
runner's own `.env` (`/mnt/md0/atom-runner/.env` on srdc-24,
`/mnt/raid0/zufa/atom-runner/.env` on box308), which the runner injects into every job.
Every block below names each machine variable `preflight.sh --machine-vars` lists, the
one list of them (preflight checks each is set; check_prompts.py checks each block
names each). Run a block as the runner's user: `$(id -u)` is that user's uid.

**srdc-24** (tunnel mode — model reached over the network):

```bash
mkdir -p /mnt/md0/atom-runner/tmp /mnt/md0/atom-runner/gh-config
cat > /mnt/md0/atom-runner/.env <<EOF
# Machine facts only. Policy (budgets, owner map, allowlist) lives in the repo --
# see section 3.2 of the design spec.
TMPDIR=/mnt/md0/atom-runner/tmp
GH_CONFIG_DIR=/mnt/md0/atom-runner/gh-config
XDG_RUNTIME_DIR=/run/user/$(id -u)
PATH=/usr/local/bin:/usr/bin:/bin
EOF
```

Deliberately **not** set here: `ATOM_REVIEW_AGENT`. Leaving it unset is what keeps this
box in tunnel mode (`run_one.sh` defaults `AGENT` to `claude-glm`, which resolves the
AMD gateway on its own). An agent's sandbox reaches only the endpoint
`ANTHROPIC_BASE_URL` names (section 2d), so until this `.env` names the gateway
endpoint claude-glm uses, preflight.sh's "agents' exits" line is red and this box
runs no review (`env`).

**box308** (direct-agent mode — model served locally at `localhost:30000`):

```bash
mkdir -p /mnt/raid0/zufa/atom-runner/tmp /mnt/raid0/zufa/atom-runner/gh-config
cat > /mnt/raid0/zufa/atom-runner/.env <<EOF
TMPDIR=/mnt/raid0/zufa/atom-runner/tmp
GH_CONFIG_DIR=/mnt/raid0/zufa/atom-runner/gh-config
XDG_RUNTIME_DIR=/run/user/$(id -u)
PATH=/usr/local/bin:/usr/bin:/bin
ATOM_REVIEW_AGENT=/usr/local/bin/claude   # or wherever the local claude binary lives
ANTHROPIC_BASE_URL=http://localhost:30000
EOF
```

On box308, `ATOM_REVIEW_AGENT` and `ANTHROPIC_BASE_URL` must be set **together** —
`preflight.sh`'s "headless agent" check takes the direct-agent branch only when
`ATOM_REVIEW_AGENT` is set, and then requires `ANTHROPIC_BASE_URL` too. Setting one
without the other is exactly the mismatch this section exists to prevent: do not copy
aiter's `.env` verbatim without checking which branch it puts this box on.

Also **not** set on either box, because they are policy, not machine fact, and already
live in the repo: `ATOM_RUN_BUDGET`, `ATOM_AGENT_TIMEOUT`, `ATOM_REVIEW_RETRIES`,
`ATOM_REVIEW_FINDERS` and `ATOM_REVIEW_VERIFIERS` (counts, 1 each by default: one finder
and the refuter, until `evals/` scores the panel; with more than one finder the health
probe sets 1 again when one token takes over `ATOM_SLOW_PROBE_S`, default 15 s; with more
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

## 2c. The review runs no PR code

Nothing in the review builds, tests or benchmarks the PR: validating a PR means running
its code, and ROCm/ATOM is public. The card's Validation line says which run it read, or
that none exists (`NOT RUN — <reason>`), and an action may ask the author for one.

## 2d. Agent sandbox (bubblewrap, a bounded cgroup scope)

Every finder and verifier runs in its own sandbox (`_sandbox.sh`), and `run_one.sh`
builds one before any agent starts: a runner that cannot posts nothing and reports `env`
("the agent sandbox (bubblewrap) could not be set up on this runner: <the reason>").
Each sandbox is bounded as a whole -- memory, the files it writes included, and tasks --
by a cgroup v2 scope of its own, and `_sandbox_run.py` reads its `memory.max`,
`memory.swap.max` (0), `pids.max` and `memory.oom.group` (1: an OOM kill takes the whole
sandbox, `_sandbox_run.py` included, whose outcome record then says `killed`) back from the kernel before the agent starts: where
they do not hold it refuses, so **a runner without every item below reviews nothing**. Check each by hand (`preflight.sh`'s `[agent sandbox]` runs the
same checks):

| needs | check | fix |
|---|---|---|
| cgroup v2, the unified hierarchy alone | `stat -fc %T /sys/fs/cgroup` prints `cgroup2fs` | boot the host with `systemd.unified_cgroup_hierarchy=1`; a v1 or hybrid host cannot be fixed from inside a container |
| systemd 253 or later (a scope's `OOMPolicy=kill`: an OOM kill takes the whole sandbox), as the user manager of the runner's user | `systemctl --version` (first line); `systemd-run --user --scope --collect -- true` succeeds (what `run_one.sh` probes: where it fails, the run reports `env`) | a newer distribution, with a user D-Bus (`dbus-user-session` on Debian and Ubuntu); the runner's `.env` needs `XDG_RUNTIME_DIR=/run/user/<uid>` so `systemd-run --user` finds the manager |
| that manager delegated the memory and pids controllers | `cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers` lists `memory` and `pids`; `preflight.sh` shows it by opening a bounded sandbox, whose `_sandbox_run.py` reads the limits back | systemd 249+ delegates both by default; otherwise a `user@.service` drop-in with `Delegate=memory pids` |
| linger, so that manager runs with no login session (the runner is a service) | `loginctl show-user "$(id -un)" -p Linger` prints `Linger=yes` (or `/var/lib/systemd/linger/<user>` exists) | `sudo loginctl enable-linger <user>` |
| `bwrap` (bubblewrap) 0.4 or later (`--json-status-fd`, which `_sandbox_run.py` reads the agent's start and exit from), `unshare` (util-linux), `systemd-run` on `PATH` | `bwrap --version; unshare --version; systemd-run --version` | install them |
| the runner's `python3` is a version `pyproject.toml`'s `requires-python` admits (3.10 or later). Nothing checks this: `_sandbox_run.py` itself refuses one older than 3.9 (the run reports `env`), and a product file whose syntax an older `ast` cannot parse is triaged as unparsed, which includes every family and reads it Deep, never fewer | `python3 --version` | install that Python first on the runner's `PATH` |
| git 2.41 or later: `fetch.sh` asks `git merge-tree --write-tree` (2.38) whether the PR still merges into its base, and every git call whose answer `.gitattributes` can change (that merge, the diffs `_scope.py` counts, a replay's `pr.diff`, `review-depth`'s `check-attr`) reads them from the merge base, `git --attr-source` (2.41) | `preflight.sh` runs both in the checkout: `git merge-tree --write-tree HEAD HEAD`, `git --attr-source=HEAD diff --numstat HEAD HEAD`; `selftest.sh` runs `preflight.sh`'s `[runtime]` checks on the CI runner | install a newer git |
| a `gh` whose `api` has `--slurp` (`fetch.sh` reads the PR's reviews with `gh api graphql --paginate --slurp`, one JSON array of pages) | `preflight.sh` runs `gh api --paginate --slurp rate_limit` | install a current gh |
| unprivileged user namespaces | `unshare -Urm true` succeeds | `kernel.unprivileged_userns_clone=1` where that sysctl exists; `kernel.apparmor_restrict_unprivileged_userns=0` on Ubuntu 24.04 and later; in a container, a seccomp profile that permits `clone`/`unshare` of a user namespace (Docker's default does not) |

A Docker container (srdc-24) meets the cgroup rows only on a cgroup v2 host and with a
systemd user manager running inside it, which a plain `docker run` does not have; a box
that does not meet them fails `preflight.sh` and every review, by design.

The limits, each a `.env` variable: memory of the whole sandbox, the agent's tmpfs
included (`ATOM_SANDBOX_MEMORY`, default 8 GiB); its tasks (`ATOM_SANDBOX_TASKS`,
default 1024); the one tmpfs that holds everything it can write -- its `/tmp`, its
`$HOME` and its own directory, copied in before and back after (`ATOM_SANDBOX_FS`,
default 2 GiB). There is no per-process limit besides: the memory bound covers every
process of the sandbox, the tmpfs's pages included, and the tmpfs every file it can
write. `selftest.sh`'s `[sandbox bounds]` (`_bounds_test.sh`) shows each enforced in a
real sandbox: past the memory bound the agent is OOM-killed, past the task bound a fork
gets `EAGAIN`, past the tmpfs a write gets `ENOSPC`, a tmpfs larger than the memory
bound cannot be filled past it, and a double-forked process does not outlive the
sandbox, and an agent that stops every process it can see is still killed at its time
limit. Raise a bound if the agent cannot start under it.

A review is a run (`_run.sh`; `<run>` the name of the run's WORK directory, from
`mktemp`). Its processes and units:
- the workflow step's `run_one.sh`, outside any unit of the run: it starts `_run.sh`,
  passes it a TERM or INT as TERM, and classifies how the run ended;
- `review-pr-<run>.scope`, the run's holder (`_run.sh` again): the run is live while
  this unit is active. It stops the slice whole when the work ends or it is sent TERM;
- the slice `review-pr-<run>.slice`, everything the run does: the work (`run_one.sh` in
  its run) and its background jobs in `review-pr-<run>-body.scope`, each sandbox in
  `review-pr-<run>-<agent>.scope`, with `RuntimeMaxSec` its time limit plus
  `ATOM_SANDBOX_GRACE` (default 120s).

The run started once its work runs: the work's tether (`_sandbox_run.py tether`) makes a
file just before it execs the work, in a directory `_run.sh` keeps beside WORK and out of
the work's reach; a run whose holder or body scope did not start ends `env`, exit 9 --
unless `_run.sh` was sent TERM: a run told to stop exits 143 wherever the TERM found it,
before its work started included, with no `env` message. `_run.sh` made WORK and removes
it once the run is over: whole when the review succeeded, and on a failure keeps it (its
worktrees dropped) for whoever is paged to read. The units, not the process tree, own the
lifetime. A
SIGKILL of:
- the step's `run_one.sh` ends nothing of the run: the holder runs it to its end, which
  stops the slice;
- the holder: its unit is gone, so its jobs start no further attempt (`run_live`), the
  work dies with it (the tether's `PR_SET_PDEATHSIG`), and what else is in the slice is
  stopped by the next run's start or `preflight.sh` (`sandbox_sweep`, every slice whose
  holder's unit is gone); the step's `run_one.sh` classifies it `flow`;
- the work (in the body scope): the holder sees it end and stops the slice whole;
- a sandbox's agent: its sandbox records the kill, and the run carries on.
A sandbox ends at `RuntimeMaxSec`, by systemd, even with its own runner stopped. `systemctl --user
list-units 'review-pr-*'` shows what is live.

What happened to each agent is its sandbox's outcome record (`_sandbox_run.py`, beside
the agent's directory, out of its reach), never an exit code: the agent's own exit code,
a timeout, a sandbox that did not start it or copy its directory back (`env`, not
retried), or a kill at its bounds. An agent's own failure, whatever code it exits with,
is retried.

The agent program and its configuration must be readable inside it. The sandbox sees
the system directories (`/usr /bin /sbin /lib* /etc`), the repository, the run's trees
and `~/.config/claude-glm` (or `$XDG_CONFIG_HOME/claude-glm`); `$HOME` and `/tmp` are
empty and private. An agent installed or configured anywhere else needs
`ATOM_SANDBOX_RO` in the `.env`: the paths it must read, space-separated (setting it
replaces the claude-glm default, so list that too if it is needed).

`preflight.sh`'s `[agent sandbox]` builds the same sandbox and starts each configured
agent in it (`--version`); `run_one.sh` does the same before any agent runs, and a
runner where one cannot start reports `env`.

What an agent can reach, and cannot: it writes only its own directory (and its private
`/tmp` and `$HOME`, gone when it ends), all three in one tmpfs of `ATOM_SANDBOX_FS`
bytes, and with everything it starts it stays inside its scope's memory and task limits; it reads no bot token, `~/.git-credentials`, gh
login, runner `.env` or runner credential, and its environment holds only the model
backend's variables, locale and `PATH` (no proxy) -- plus, in a live review, the run's
read-only job token (`ATOM_AGENT_GH_TOKEN`) for the PR state K1 reads on
api.github.com; a replay's agents get none. Its time limit is enforced from outside it, by
`_sandbox_run.py` (past it, the sandbox's pid 1 is killed from a namespace no process in
the sandbox can reach), and nothing it started outlives it: every process is in the sandbox's pid namespace, which the kernel
empties, killing and reaping each one, before the sandbox returns; and none of them
had the host's copy of its directory in reach, only the tmpfs copied back after.
What an agent prints goes to a file under the run's `.sandbox/`, never to the job log,
where a line could be a workflow command. Every agent, live or replay, has a network
namespace of its own -- a loopback, no route, no resolver but its own `/etc/hosts`,
none of the host's abstract UNIX sockets -- whose only ways out are `_sandbox_run.py`'s
relays (`_sandbox_net.py`) to its exits: the model endpoint `ANTHROPIC_BASE_URL` names
and, for a live review, `api.github.com:443` (PR state, K1). Each exit's host name
points at a loopback address of its own in the sandbox, where its relay listens; TLS
runs end to end; an exit with no listener bound is `env`. The CI evidence K5 reads
(the head's runs, the `Pre Checkin` JUnit report, failed jobs' logs) GitHub serves
from storage hosts no sandbox reaches (`*.blob.core.windows.net`, which rotate):
`fetch.sh` fetches it before the agents start, bounded, into `$WORK/ci/`, read-only,
with `ci/manifest.json` saying what is there and what is not (`_ci.py`,
`_ci_test.py`). `_net_test.sh` shows, from a live and a replay sandbox, each exit
answering (api.github.com over TLS) and github.com, a storage host, another host
service, an abstract socket and a proxy out of reach. Every review therefore needs
`ANTHROPIC_BASE_URL` set to the endpoint the agent uses (a host name, or a loopback
address): a runner in tunnel mode (claude-glm resolves its own endpoint) refuses
reviews, live and replay, as `env` until its `.env` names that endpoint, and so does
one whose agent can reach its endpoint only through a proxy. `selftest.sh`'s
`[sandbox network]` (`_net_test.sh`) shows it in a real sandbox.
Every agent can read the model backend's own credentials, which it needs.

## 3. gh auth off the job environment

`fetch.sh` calls `gh` to read the PR. Authenticate it under `GH_CONFIG_DIR` rather than exporting
`GH_TOKEN`. The agents' sandbox hides both anyway (section 2d); this keeps the token out of
every other process of the job too. Substitute
the runner's own `GH_CONFIG_DIR` from section 2 (`/mnt/md0/atom-runner/gh-config` on srdc-24,
`/mnt/raid0/zufa/atom-runner/gh-config` on box308):

```bash
GH_CONFIG_DIR=<gh-config-dir> gh auth login --with-token < <token-file>
GH_CONFIG_DIR=<gh-config-dir> gh api repos/ROCm/ATOM --jq .full_name
```

Expected output: `ROCm/ATOM` (or `zufayu/ATOM` while registered against the fork).

## 4. Bot identity

The account is **configuration**, not a constant: `ATOM_BOT_LOGIN` (a repo *variable*)
names the owner of `ATOM_BOT_TOKEN`, and defaults to `aiter-bot`. The review job sets it
once for every step; `check_prompts.py` refuses a step that sets its own.

It was a hard-coded literal until `rocm-atom-bot` was suspended by GitHub seven days
after it was created — `users/rocm-atom-bot` returns 404 to anyone else, while its own
token still authenticates, and its rate limit sits at the anonymous tier (60 core calls,
GraphQL disabled). An identity a third party can take away from you is configuration
whether or not you modelled it that way.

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

Appeal a suspension rather than minting a new account: `rocm-atom-bot` was 7 days old
when it was suspended, and a fresh account doing automated review is the same profile.
The two accounts that work here are 47 days and 12 years old.

## 5. Keep it running across reboots *and* container restarts (host only)

Registering a runner does not keep it running, and on srdc-24 there are **two** ways to lose
it, not aiter's one (box308, having real systemd and no container in the loop, only has the
first):

- **Reboot** (aiter's failure mode, and srdc-24's too): a hand-started runner (`./run.sh`,
  `nohup`, a keeper loop) dies on the next reboot and never comes back. aiter's box lost its
  runner to exactly this and sat silently offline for days before anyone noticed — nothing
  pages anyone, because with no runner the job just sits `queued` instead of failing.
- **Container lifecycle** (srdc-24's own extra way to lose it, while it is still a container):
  if the runner process is ever started from inside an agent container instead of the host, it
  dies the moment that container stops or is rebuilt — same silent `queued` outcome, on a
  schedule nobody controls. This does not apply to box308, which is not containerized.

A systemd unit, installed from the host, is the fix:

```bash
cd <atom-runner-dir>   # /mnt/md0/atom-runner on srdc-24, /mnt/raid0/zufa/atom-runner on box308
sudo ./svc.sh install "$(whoami)"
sudo ./svc.sh start
U=$(systemctl list-unit-files 'actions.runner.*ATOM*' --no-legend | awk '{print $1; exit}')
[ -n "$U" ] || { echo "no runner unit -- svc.sh install did not take"; exit 1; }
sudo mkdir -p "/etc/systemd/system/$U.d"
printf '[Service]\nRestart=always\nRestartSec=10\n' | sudo tee "/etc/systemd/system/$U.d/restart.conf"
sudo systemctl daemon-reload && sudo systemctl restart "$U"
systemctl is-enabled "$U"; systemctl show -p Restart "$U"
```

On box308, confirm `$U` resolved to ATOM's own unit
(`actions.runner.ROCm-ATOM.srdc-8-atom-review.service`) and not aiter's — the `*ATOM*` glob
does not match aiter's `actions.runner.ROCm-aiter.srdc-8-aiter-review.service`, but it is cheap
to eyeball `$U` before proceeding, especially the first time both units exist side by side.

Expected: `enabled`, `Restart=always`. The unit `svc.sh` writes on its own carries no `Restart=`,
so it survives a reboot but not a crash — the drop-in above is the other half.

Do **not** hand-roll a unit or a keeper loop, and do **not** attempt this from inside a
container on srdc-24 — there is no systemd to install into there, and anything you start that
way inherits the container's own lifetime, which is the second failure mode above, not a fix
for the first.

## 6. Verify

```bash
cd /mnt/raid0/zufa/atom-bot-work && bash .claude/skills/review-pr/preflight.sh; echo "exit=$?"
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

Hit for real on 2026-11-03: a review was running from this checkout, the
scripts were edited mid-run, and the job died with

    run_one.sh: line 195: e: command not found
    run_one exited unexpectedly (code 127)

Nothing was wrong with line 195. Bash reads a script incrementally by byte
offset; growing the file under a running shell leaves it resuming in the
middle of a different line. The error names a line that never failed, which
is the expensive part -- an hour can go into debugging code that is correct.

CI is safe from this: a job runs against a checkout pinned to one commit, and
a push during the run does not touch it. This is a hazard for hand-runs on a
dev box only. If you need to edit while something is running, run it from a
second checkout.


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
- **`panel` red** means there were findings and no verifier ballot at all -- run_one
  reports that itself (every verifier faulting is the backend's; every one timing out is
  the budget's), so that is red only in a hand-run flow where no reader voted -- or
  `PANEL NOT RUN: <file> changed after union` / `<seat>'s ballot changed after its
  verifier exited`: an agent wrote a file the gate reads after its writer finished. The
  review is withheld and nothing is decided. Re-run it; if it repeats, the agent's
  transcript says what it wrote.
- **`scope` red** is the one gate a re-run of the review does not clear: the card's `Scope:`
  line says why. `unverified` names a fact the box could not fetch (GitHub's file list, a
  commit git does not have); `partial` names the file where GitHub, git and `pr.diff`
  disagree, most likely a push while fetch.sh ran. Fetch again.

### Why `all gates green / 0 findings` proves less than it looks

It is not evidence the gates did their work -- it may be evidence they were never asked
to. With zero findings the verifiers never run and the panel writes the `NONE AVAILABLE`
line itself; a `steps.json` whose ledger is all `CLEAR` passes `union` just the same. An empty card is therefore the cheapest path through the
whole pipeline for a worker that did not look, and every gate can read green without a
model ever having been asked to defend a finding.

This is inherited from aiter, not a porting defect, and the fix is not to tighten the
gates here. It is to read an all-green, zero-finding card the way you would read a human
reviewer who approved without comment: plausible on a trivial PR, worth a second look on
anything else.
