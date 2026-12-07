# The regression set of review-pr

`cases.yaml` holds review misses (a defect a review should have reported at a given
head, with how it is known to be real), clean PRs (merged, and no other PR names them:
no revert, no fix-up) and the authors' responses to posted findings. It is a regression
set: a change to `REVIEW.md`, `rules.md`, `SKILL.md`, a prompt or a gate must not lower
recall on the misses and must not raise false alarms on the clean PRs. The misses are
what the family K items were written from, so the set overlaps the checklist by
construction; a miss may also be a `rules.md` example. This is data, not a CI job: a
change is scored by hand, before and after.

## How to score

1. For each case, review the PR at `head` with the skill as it is on main and with the
   change, and keep each card: `ATOM_REVIEW_HEAD=<full sha of head> run_one.sh <PR>`, or
   the same variable before `fetch.sh` in the interactive flow. `fetch.sh` then rebuilds
   the PR as it was at that head (`_asof.py`), and `run_one.sh`'s agents work in a
   repository holding only that head and the base tip of that time, in sandboxes whose
   one way out is the model endpoint (`_sandbox.sh` `sandbox_exits replay`,
   `_sandbox_net.py`; no GitHub, no other host service, `_net_test.sh`), and whose CI
   evidence (`$WORK/ci/`, `_ci.py`) holds only the runs GitHub updated by the head's
   time: no GitHub data dated after the head reaches a headless replay. It needs `ANTHROPIC_BASE_URL` naming that endpoint (a
   host name, or a loopback address); a runner whose agent resolves its own endpoint
   and does not name it there runs no replay. The interactive flow is not sandboxed: there,
   the reviewer's own session can still ask GitHub about today, and only the prompt
   says not to.
2. A miss is **found** when a finding on the card names the case's `at` file (and line,
   where the case gives one) and the defect `bug` describes, whatever its wording. A
   finding the verifiers killed or held back does not count. A case with `needs` is not
   scored until a replay can carry what it names (`ci-log`: the head's CI logs).
3. On a clean PR, every Important finding is a **false alarm** until someone shows the
   defect at `head`; Nits are counted apart.
4. Keep the change only if recall over `misses` does not fall and false alarms over
   `clean` do not rise. Anything else is reverted.

Model runs vary, so score each side at least twice and compare the totals.

The panel itself is held to this. `ATOM_REVIEW_FINDERS` and `ATOM_REVIEW_VERIFIERS`
default to 1 -- one finder and the refuter, the path before the panel -- and stay there
until the panel (3 and 3) is scored against it on every case here, at least twice each,
and finds more without more false alarms; record that run's cards and totals here when
it is made.

## Noise

On live PRs, noise is what the author says, not what the reviewer thinks. For every
Important finding the skill posts, record one `responses:` row once the author has
answered or the PR has merged: `fixed` (a commit addresses it), `wrong` (the finding is
false), `intentional` (true, and the author meant it), `didnt_matter` (true, and not worth
a change). `wrong`, `intentional` and `didnt_matter` are noise; the share of `fixed` is
the precision a change to the skill must not lower. Cite the PR comment or commit for
each row.

## Adding a case

Every miss a human or a later round finds goes in, with the head it was missed at, the
`file:line` where the defect is, its `rules.md` family K class, `bug` written as what was
observable at that head, and how it was confirmed (the fixing commit, a CI log, a
`git grep` on the base tip of that time). Add a clean PR a few weeks after it merges,
when `gh api -X GET search/issues -f q='repo:ROCm/ATOM is:pr "#<N>"'` returns no PR but
itself (no revert, no fix-up names it); record the date of that search.
