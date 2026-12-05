# Scoring a change to review-pr

`cases.yaml` holds review misses (a defect a review should have reported at a given
head, with how it is known to be real) and clean PRs (merged, nothing on main fixing them
since). This is data, not a CI job: a change to `REVIEW.md`, `rules.md`, `SKILL.md`, a
prompt or a gate is scored by hand, before and after, and kept only if it helps.

## How to score

1. For each case, review the PR at `head` with the skill as it is on main and with the
   change, and keep each card. `run_one.sh <PR>` reviews a PR's current head; a case at an
   earlier head is reviewed in the interactive flow from a checkout of that head, giving
   the reviewer `git diff $(git merge-base <base> <head>) <head>` as the diff.
2. A miss is **found** when a finding on the card names the case's `at` file (and line,
   where the case gives one) and the defect `bug` describes, whatever its wording. A
   finding the refuter killed does not count.
3. On a clean PR, every Important finding is a **false alarm** until someone shows the
   defect at `head`; Nits are counted apart.
4. Keep the change only if recall over `misses` rises and false alarms over `clean` do not.
   Equal recall with fewer false alarms also counts as a gain. Anything else is reverted.

Model runs vary, so score each side at least twice and compare the totals.

## Adding a case

Every miss a human or a later round finds goes in, with the head it was missed at, the
`file:line` where the defect is, its `rules.md` family K class, and how it was confirmed
(the fixing commit, a CI log, a `git grep` on main). Add a clean PR when one merges with
no follow-up fix after a few weeks on main.
