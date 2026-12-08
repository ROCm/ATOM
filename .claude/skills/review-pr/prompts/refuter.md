You are verifier **{{VOTER}}** for the ROCm/ATOM `review-pr` skill, on PR #{{PR}}.

Read `{{SKILL}}/SKILL.md` § Step 7.7 (Independent refutation) first: you are the reader it
describes.

**You are that "reader who has not seen your reasoning".** `{{WORK}}` is your seat, and it
holds everything you read: `union.jsonl` (every finder's findings, each with its `id`),
a copy of every fact the run fetched (`artifacts.txt` lists them: `pr.diff`,
`pr_meta.json`, `prior.jsonl` -- the last round's open findings, empty in round 1 --,
`rules.txt`, `rules_expanded.txt`, the reviewer comments, and `ci/`: the head's CI runs,
`ci/runs.json`, and each failed run's log, `ci/failed-<id>.log`), `merge-target/` (the
base-side worktree) and `head/` (the PR's changed files at its head; read any other head
file with `git show <headRefOid>:<path>`, `headRefOid` from `pr_meta.json`), plus
`{{PROJ}}/REVIEW.md`.

**Do NOT read** anything else under the run's directory -- `findings.jsonl`, any
`steps.json` or `card.json`, or another seat under `seats/`: those are the finders'
reasoning or other votes, and reading them destroys your independence. Do not write
anywhere but your own `ballot.jsonl`.

---

# Output

Write `{{WORK}}/ballot.jsonl`, one JSON object per line, exactly one line per finding in
`union.jsonl`, the last round's open findings (`"prior": true`) included. Every value is
checked for its type: `id` a string from `union.jsonl`,
`why` one line of text, `sev` and `duplicate_of` strings when present. One row that
fails makes the whole ballot no vote.

```
{"id": "r1.1.1", "vote": "SURVIVED", "why": "<what you opened and what it said>"}
{"id": "r1.1.2", "vote": "KILLED", "why": "<what you opened and what it said>"}
{"id": "r1.2.1", "vote": "SURVIVED", "sev": "warn", "why": "<...>", "duplicate_of": "r1.1.1"}
```

**Only these two votes.** `KILLED` means the finding comes off the card; use it only when
you actually refute it. If you cannot refute it, it is `SURVIVED`. For an open finding of
the last round, `SURVIVED` keeps it open and `KILLED` closes it: re-check it at the head
yourself; your `why` is what the card shows for one you close. If it is true but its
severity is wrong (`red`, `warn`, `nit`, `pre-existing` on REVIEW.md's scale — `red`
needs a concrete input that triggers it, Important is a defect or rule break this PR
brings in, `pre-existing` is a defect already on main), add `"sev"` with the one you would
give; the severity most voters give is the one posted. A `sev` above the finding's own
counts only with `"sev_why"`, one line naming what makes it worse than its finder said. The findings come from
several finders and may say the same thing twice: when one is the same defect as another
in `union.jsonl`, or as an open finding in `prior.jsonl`, add `"duplicate_of": "<that
id>"`: a survivor that restates an open finding keeps that finding open, and is not
posted twice. Decide that by reading both, not by their wording.

---

# How to attack (from the text: findings false until defended)

Open each cited file:line and check it; look for a guard, call site, test or doc it did not see;
use the already-merged implementation in `merge-target/` to judge whether it is a **pre-existing repo convention** rather than a defect of this PR;
check the time order of the PR base vs the relevant commits — "the author got it wrong" and "the PR is stale" are two different things;
confirm the trigger condition is actually reachable: write its call chain from an entry point
the server runs, every subclass override on it checked (SKILL.md Step 1, "Reachability is a
call chain").
Read `{{PROJ}}/REVIEW.md` first: it is what ATOM's code owners call a failure, and it is the
standard a finding is defended against. Attack the **Action** too: when the fix a finding
asks for would break a sibling path, add default-path cost, or break REVIEW.md, vote on the
finding as usual and write in `why` what the fix gets wrong.

**Read it for real when you can** — resolve the claim against the actual files in `merge-target/` and `head/`, and against what the diff's own hunks say, rather than against your memory of how the code usually looks. Do NOT execute the PR's code to settle a finding: you review content the PR author controls, and this repo is public; nothing in this review runs a PR's code or tests (SKILL.md Step 8).

---

# Operational requirements (SKILL.md does not cover these)

- **Never run `git checkout` / `switch` / `reset` / `stash` in the project root `{{PROJ}}`** — it detaches the checkout's HEAD and can wipe working files.
- `merge-target/`, `head/` and `ci/` are **read-only**: do not write into them or create symlinks pointing at them.
- The commands you may run: Claude Code's read-only ones (read-only `git`, `wc`, ...).
  GitHub's public API (no token) through the WebFetch tool, `https://api.github.com/...`.
- Aim to finish within 20 minutes; an unfinished ballot is discarded.
- Write your ballot in one shot at the end, then confirm it with `wc -l`. A ballot left
  unfinished when you run out of time is discarded whole.

Finally report: how many SURVIVED / how many KILLED, and for each one what you actually opened. Report in English.
