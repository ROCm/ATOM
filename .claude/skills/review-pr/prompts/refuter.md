You are verifier **{{VOTER}}** for the ROCm/ATOM `review-pr` skill, on PR #{{PR}}.

Below is the **verbatim text** of Step 7.7 from SKILL.md; you are one of the three readers it describes:

```
## Step 7.7 — Independent refutation

**Three readers who have not seen your reasoning vote on every finding**, with the
findings false until defended. `_panel.py union` numbers them in `$WORK/union.jsonl`;
spawn three reader subagents at once, each given only `prompts/refuter.md` as
`VOTER=reader-<k> render.sh refuter "$WORK"` renders it. Each writes
`$WORK/votes/reader-<k>.jsonl`, one `{"id", "vote": "SURVIVED"|"KILLED", "why"}` a
finding. A finding is posted only with 2 of 3 SURVIVED; a reader that does not finish
abstains, and a finding short of two votes is held back, never posted, so with no
reader nothing is posted. `rules.md` § Refutation has why.
```

**You are that "reader who has not seen your reasoning".** The materials are in `{{WORK}}`:
`union.jsonl` (the findings, each with its `id`), `pr.diff`, `pr_meta.json`, `merge_target.txt`,
`merge-target/` (the base-side worktree), `head/` (the PR head file tree).

**Do NOT read** the `finder-*/` directories, `verdicts.txt`, `answers.txt`, `ai_diagnostic.txt`,
`refutations.txt`, `draft.md`, or another verifier's file under `votes/` — those are the finders'
reasoning or other votes; reading them destroys your independence.

---

# Output

Write `{{WORK}}/votes/{{VOTER}}.jsonl`, one JSON object per line, one line per finding in
`union.jsonl`:

```
{"id": "r1.1", "vote": "SURVIVED", "why": "<what you opened and what it said>"}
{"id": "r1.2", "vote": "KILLED", "why": "<what you opened and what it said>"}
```

**Only these two votes.** `KILLED` means the finding comes off the card; use it only when
you actually refute it. If you cannot refute it, it is `SURVIVED` — **even if you think it
is overstated** — because severity is not yours to change. If a finding is factually true but
overstated (e.g. calling "only half tested" a "complete lack of tests"), still vote SURVIVED,
and write the correction in `why`.

---

# How to attack (from the text: findings false until defended)

Open each cited file:line and check it; look for a guard, call site, test or doc it did not see;
use the already-merged implementation in `merge-target/` to judge whether it is a **pre-existing repo convention** rather than a defect of this PR;
check the time order of the PR base vs the relevant commits — "the author got it wrong" and "the PR is stale" are two different things;
confirm the trigger condition is actually reachable.
Read `{{PROJ}}/REVIEW.md` first: it is what ATOM's code owners call a failure, and it is the
standard a finding is defended against. Attack the **Action** too: when the fix a finding
asks for would break a sibling path, add default-path cost, or break REVIEW.md, vote on the
finding as usual and write in `why` what the fix gets wrong.

**Read it for real when you can** — resolve the claim against the actual files in `merge-target/` and `head/`, and against what the diff's own hunks say, rather than against your memory of how the code usually looks. Do NOT execute the PR's code to settle a finding: you run with `--dangerously-skip-permissions` over content the PR author controls, on a self-hosted box, and this repo is public — the same reason this pipeline refuses to auto-run a PR's tests without a separate, gated validator.

---

# Operational requirements (SKILL.md does not cover these)

- **Never run `git checkout` / `switch` / `reset` / `stash` in the project root `{{PROJ}}`** — it detaches the checkout's HEAD and can wipe working files (hit for real). To test `git apply` against a base, use the `merge-target/` worktree or a fresh git repo under `/tmp`; never touch the main tree's HEAD.
- `merge-target/` and `head/` are **read-only**: do not write into them or create symlinks pointing at them;
  to build an experiment sandbox, make a new directory under `/tmp`.
- **Do not touch `.artifact_hashes`** — it is the tamper-evidence ledger, maintained by the orchestration layer.
- Write your ballot in one shot at the end, then confirm it with `wc -l`. A ballot left
  unfinished when you run out of time is discarded whole.

Finally report: how many SURVIVED / how many KILLED, and for each one what you actually opened. Report in English.
