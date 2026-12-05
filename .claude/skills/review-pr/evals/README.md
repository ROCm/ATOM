# Scoring a change to review-pr

`cases.yaml` holds review misses (a defect a review should have reported at a given
head, with how it is known to be real), clean PRs (merged, and no other PR names them:
no revert, no fix-up) and the authors' responses to posted findings. This is data, not
a CI job: a change to `REVIEW.md`, `rules.md`, `SKILL.md`, a prompt or a gate is scored
by hand, before and after, and kept only if it helps.

## How to score

1. For each case, review the PR at `head` with the skill as it is on main and with the
   change, and keep each card: `ATOM_REVIEW_HEAD=<full sha of head> run_one.sh <PR>`, or
   the same variable before `fetch.sh` in the interactive flow. `fetch.sh` then rebuilds
   the PR as it was at that head (`_asof.py`): only the reviews and comments written,
   and not edited since, at or before the head's commit time; the title and body of that
   time (the body is withheld when GitHub's edit history cannot say); open and unmerged;
   the base branch's tip of that time (`git rev-list -1 --first-parent --before=<the
   head's commit time>` on the branch's tip), refused when it already holds the PR's own
   merge commit; the linked issue as it was then. A K3 case's breaking caller is in that
   base. The Scope line says it is a historical head (GitHub's file list is for
   the PR's current head, so it is not fetched, and git and `pr.diff` are compared alone);
   the API's raw records dated after the head never reach WORK. The agents work in a
   repository `fetch.sh` builds (`$WORK/repo`) holding only the objects of that head, that
   base tip and the heads of the reviews kept, with no remote, no FETCH_HEAD and no
   reflog, and with this skill as it ships (`_asof.shipped`: without `evals/`, its tests
   and `reports/`) and `REVIEW.md` copied in; each agent's sandbox (`_sandbox.sh`) holds
   that repository and not the checkout the run started from, and `gh` in it has no
   token. GitHub itself answers as of today, so
   the prompts tell the agents to make no GitHub lookup in a replay (K1's state of
   another PR, K5's CI runs); the sandbox shares the network, so nothing technically
   stops an anonymous one.
2. A miss is **found** when a finding on the card names the case's `at` file (and line,
   where the case gives one) and the defect `bug` describes, whatever its wording. A
   finding the verifiers killed or held back does not count.
3. On a clean PR, every Important finding is a **false alarm** until someone shows the
   defect at `head`; Nits are counted apart.
4. Keep the change only if recall over `misses` rises and false alarms over `clean` do not.
   Equal recall with fewer false alarms also counts as a gain. Anything else is reverted.

Model runs vary, so score each side at least twice and compare the totals.

The panel itself is held to this. `ATOM_REVIEW_FINDERS` and `ATOM_REVIEW_VERIFIERS`
default to 1 -- one finder and the refuter, the path before the panel -- and stay there
until the panel (3 and 3) is scored against it on every case here, at least twice each,
and wins by the rule above; record that run's cards and totals here when it is made.

## Noise

On live PRs, noise is what the author says, not what the reviewer thinks. For every
Important finding the skill posts, record one `responses:` row once the author has
answered or the PR has merged: `fixed` (a commit addresses it), `wrong` (the finding is
false), `intentional` (true, and the author meant it), `didnt_matter` (true, and not worth
a change). `wrong`, `intentional` and `didnt_matter` are noise; the share of `fixed` is
the precision a change to the skill must not lower. Cite the PR comment or commit for
each row.

## Adding a case

A case is held out: nothing the replay hands the agents -- every file of the skill as it
ships, and `REVIEW.md` -- names its PR (`#N`, `PR N`, `pull/N`, a URL), a commit its
fields name (head, base or fix, by 7 or more hex digits) or a `file:line` it cites;
`check_prompts.py` refuses each. The skill's tests are not shipped, so a test may cite a
case. A miss written into `rules.md` as an example is not a case here; it cannot be both.

Every miss a human or a later round finds goes in, with the head it was missed at, the
`file:line` where the defect is, its `rules.md` family K class, and how it was confirmed
(the fixing commit, a CI log, a `git grep` on the base tip of that time; for K3, that the
breaking caller is in it). Add a clean PR a few weeks after it merges, when
`gh api -X GET search/issues -f q='repo:ROCm/ATOM is:pr "#<N>"'` returns no PR but itself
(no revert, no fix-up names it); record the date of that search.
