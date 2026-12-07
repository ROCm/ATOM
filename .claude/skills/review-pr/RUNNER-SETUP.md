# Runner setup — atom-review-bot

The `atom-bot review` workflow (`.github/workflows/atom-review-bot.yml`) runs on one
self-hosted runner labeled `atom-bot`. The review runs nothing from the PR (no build, no
test, no GPU): it fetches the PR, has a finder and a verifier agent read it, and posts
one review. This is what the runner must provide.

## 0. Going live

1. The workflow must be on `main`: GitHub runs `issue_comment` workflows only from the
   default branch.
2. A runner registered against `https://github.com/ROCm/ATOM` with the label `atom-bot`,
   kept running by systemd (sections 1 and 4).
3. The repo secret `ATOM_BOT_TOKEN` (a token of the bot account with `public_repo`) and
   the repo variable `ATOM_BOT_LOGIN` naming that account (default `aiter-bot`).
   `_publish.py` asks GitHub whose token it holds and posts nothing unless it is that
   login's.
4. The repo secret `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`): the workflow
   hands it to the Review step alone, so the runner keeps no credential at rest.
5. Anyone in `authorized.txt` (or the repo variable `ATOM_REVIEW_AUTHORIZED`, a
   comma-separated list that replaces it) comments `atom-bot review` at the start of a
   line. Quoted (`>`) lines do not trigger. Commenting again after a push reviews the new
   head; a head the bot already reviewed is skipped.

A review that does not succeed (a failed step, a timeout, a cancel, a lost runner, or a
job GitHub cancels after 24 h in the queue) gets one PR comment with the run's URL from
the workflow's `report` job, on a GitHub-hosted runner; the job log says why. Repeated
triggers queue on the one runner and a head already reviewed stops before any agent
runs (a second runner could race two reviews of one head).

## 1. Register the runner (from the host, as a repo admin)

```bash
mkdir -p <runner-dir> && cd <runner-dir>
curl -o actions-runner.tar.gz -L \
  https://github.com/actions/runner/releases/latest/download/actions-runner-linux-x64.tar.gz
tar xzf actions-runner.tar.gz && rm actions-runner.tar.gz
TOKEN=$(gh api -X POST repos/ROCm/ATOM/actions/runners/registration-token --jq .token)
./config.sh --url https://github.com/ROCm/ATOM --token "$TOKEN" \
  --labels atom-bot --name <name> --work _work --unattended --replace
```

A repo-level self-hosted runner on a public repo takes any job labeled `atom-bot`,
including one of a workflow a pull request adds or changes, so the repo must require
approval for fork pull request workflows from all outside contributors (Settings,
Actions, General), and a run whose PR changes `.github/workflows` is never approved.

## 2. Machine config: the runner's `.env`

The runner injects `<runner-dir>/.env` into every job. It holds machine facts only:

```bash
TMPDIR=<runner-dir>/tmp
PATH=/usr/local/bin:/usr/bin:/bin
ATOM_REVIEW_AGENT=claude                      # the headless Claude Code entrypoint
# ANTHROPIC_BASE_URL=<endpoint>               # only when not Claude Code's default
# ATOM_REVIEW_REFUTER_AGENT=<entrypoint>      # optional: the verifier, another model family
```

No credential goes in `.env`: the Claude one is the repo secret (section 0), and a
`CLAUDE_CODE_OAUTH_TOKEN` left there from an older setup is to be removed. A non-default
endpoint (`ANTHROPIC_BASE_URL`) or another verifier agent that needs a credential of its
own gets it as another repo secret, added to the Review step's `env` beside
`CLAUDE_CODE_OAUTH_TOKEN`.

`ATOM_REVIEW_REFUTER_AGENT` must be one executable (the agent arguments are appended to
it); a command that needs flags of its own is a one-line wrapper
(`exec <cmd> <flags> "$@"`). Unset, the verifier is `ATOM_REVIEW_AGENT`.

The run's knobs have defaults in `_run_lib.sh` and need no `.env` entry:
`ATOM_RUN_BUDGET` (7200 s, under the job's 150-minute timeout) and `ATOM_AGENT_TIMEOUT`
(2400 s an agent). An agent runs once; a failed one fails the run, and re-commenting is
the retry.

An agent's shell is Claude Code's built-in read-only set alone (read-only `git`, `wc`,
`grep`, ...; a write- or exec-capable form prompts, and `dontAsk` denies it): Claude Code
docs, Configure permissions, "Read-only commands". The agents read only the repo's own
settings (`--setting-sources project`), so an allow rule in the runner account's
`~/.claude/settings.json` does not reach them, and `--settings` over them turns every
hook off and sets `permissions.blockReadsOutsideWorkingDirectories`: neither the file
tools nor those commands read outside the checkout, the agent's own directory and the
trees it reads (`_run_lib.sh` agent_args; Claude Code 2.1.257 or later). An agent's
environment holds no `GH_TOKEN`, `GITHUB_TOKEN` or `GH_CONFIG_DIR`.

The runner needs git 2.41 or later (`merge-tree --write-tree`, `--attr-source`), `gh`
2.48 or later (`api --slurp`), python 3.10 or later and the `claude` CLI.

## 3. gh

The review step's `gh` uses the job's read-only token (`GH_TOKEN: github.token`) to read
the PR and its CI runs, and the publish and report steps the bot's secret. The runner
keeps no `gh` login and no GitHub token; the agents run without any. For a hand run
(section 5), export a read-only token as `GH_TOKEN` in that shell alone.

## 4. Keep it running (host only)

```bash
cd <runner-dir>
sudo ./svc.sh install "$(whoami)" && sudo ./svc.sh start
U=$(systemctl list-unit-files 'actions.runner.*ATOM*' --no-legend | awk '{print $1; exit}')
sudo mkdir -p "/etc/systemd/system/$U.d"
printf '[Service]\nRestart=always\nRestartSec=10\n' | sudo tee "/etc/systemd/system/$U.d/restart.conf"
sudo systemctl daemon-reload && sudo systemctl restart "$U"
```

A runner started by hand or from inside a container dies with its shell or container,
and a job with no runner just stays `queued`.

## 5. Verify

As the runner's user, with its `.env` loaded:

```bash
export CLAUDE_CODE_OAUTH_TOKEN=<the secret's value> GH_TOKEN=<a read-only token>
claude -p 'Reply with the single word: ok'      # the agent answers
bash .claude/skills/review-pr/run_one.sh <an open PR>   # a full review, not posted
python3 .claude/skills/review-pr/_publish.py <that PR>  # the dry run: what would post
```

## 6. Reading what comes out

The card's "what" line is one sentence for a reviewer who has not opened the diff; every
finding states the problem, its impact and an action; the Validation line names a run
someone made (CI at this head, the PR's own numbers), `N/A`, or `NOT RUN — <reason>`.

A red gate (`_panel.py gate`, in the job log) means the review was withheld on purpose:

- `PANEL NOT RUN: <why>` — a file the gate reads was missing or broke its contract.
- `PANEL NOT VOTED: <n> finding(s) and no verifier ballot` — findings, and no ballot.
- `SCOPE NOT WHOLE: <Scope line>` — git could not diff the PR's commits; fetch again.
- `REVIEW BODY OVER BUDGET: <...>` — what no cut may drop does not fit a review body.

Re-comment once; the same gate red again means the gate or SKILL.md's instruction is
wrong. Never relax a gate to make it pass. A green card with zero findings had no
verifier: read it as an approval without comment.
