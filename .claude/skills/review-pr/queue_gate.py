"""Decide whether to accept a review request, and tell the requester what to expect.

The box runs one review at a time and each takes the better part of an hour, so requests queue.
A queued GitHub job is cancelled after 24 h, and the notifier lives inside the job that never
ran -- so a request accepted into a queue deeper than the day can simply vanish, in silence,
from the point of view of the person who asked.

The fix is not to detect that afterwards but to stop accepting work that cannot be done: this
runs in the gate, on the hosted runner, before anything reaches the box. It answers the
requester, on their own PR, at the moment they ask -- rather than paging the runner's owner
some time later.

It also catches a runner that is not taking work at all. Nothing queued is moving and something
has been waiting a while means the box is dead or wedged; the two are indistinguishable from
here and have the same remedy, so the message does not pretend to tell them apart.

Usage (from the gate job): python3 .claude/skills/review-pr/queue_gate.py
Reads AUTHORIZED, PR, GH_TOKEN, ATOM_BOT_TOKEN, OWNER_OVERRIDE, the tuning below, and the
GITHUB_* that Actions sets for every step. Writes `ok` to GITHUB_OUTPUT. OWNER_OVERRIDE is read
but nothing in the workflow sets it -- ATOM's injection of it was removed along with the
repo-variable override channel (_notify.py's OWNERS is the only map) -- so this always falls back
to the hardcoded owner below.
"""

import datetime
import math
import os
import sys
import time

import _identity

# watchdog.py sits next to this file; sys.path[0] is the script's own directory, so this picks
# up the sibling rather than any installed package of the same name.
from watchdog import WORKFLOW, GitHub, GitHubError

AVG_REVIEW_MINUTES = 50  # measured: a full review is about this
MAX_WAIT_HOURS = 8  # refuse beyond this rather than accept it; see below
NO_RUNNER_MINUTES = (
    30  # nothing moving for this long, with work waiting, means nobody is taking it
)
RECHECK_SECONDS = (
    60  # before calling a box dead, see whether it was simply between reviews
)

# The limit is a wait, not a queue length, because the constraint it answers is a wait: GitHub
# cancels a job that has been queued for 24 h, silently. Eight hours leaves room for the estimate
# to be wrong by a factor of three and still not lose the request.


def _age_minutes(run, now):
    """How long a run has existed. Its created_at is GitHub's reply: one that is not the
    API's timestamp is a reply of another shape (GitHubError), not a bug here."""
    stamp = run.get("created_at")
    if not isinstance(stamp, str):
        raise GitHubError(f"run {run['id']} has no created_at: {stamp!r}")
    try:
        t = datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as e:
        raise GitHubError(f"run {run['id']} has created_at {stamp!r}") from e
    return (now - t.replace(tzinfo=datetime.timezone.utc)).total_seconds() / 60.0


def tunable(env, name, default):
    """Read a repo var that is a number, or fall back loudly.

    These arrive from `vars.*`, which is a text box: a typo, a stray unit, or a well-meant `0`
    all reach here as a string. The watchdog learned this the hard way with STUCK_MINUTES, where
    an unusable value made the deadline expire before the first poll and paged the runner's owner
    about a healthy box. An unusable value must never be more drastic than no value at all.
    """
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value <= 0:
        print(f"::warning::{name}={raw!r} is not a usable number; using {default}")
        return default
    return value


def survey(api, repo, own_run_id, now):
    """How many reviews are running, and how long the waiting ones have waited."""
    running, waiting = 0, []
    # Only this workflow: survey counts reviews, not whatever else holds the box.
    for run in api.in_progress_runs(repo, WORKFLOW):
        if run["id"] == own_run_id:
            continue
        review = next(
            (j for j in api.jobs(repo, run["id"]) if j["name"] == "review"), None
        )
        if review is None:
            continue
        if review["status"] == "in_progress":
            running += 1
        elif review["status"] == "queued":
            waiting.append(_age_minutes(run, now))
    return running, waiting


def decide(running, waiting, cfg):
    """Pure: (running count, list of waiting ages in minutes) -> (verdict, ahead, eta_minutes).

    Verdicts: 'idle' (start now), 'queued' (start in eta), 'too-deep' (refuse), 'no-runner'.
    """
    ahead = running + len(waiting)
    if running == 0 and waiting and max(waiting) >= cfg["no_runner_minutes"]:
        return "no-runner", ahead, int(max(waiting))
    eta = ahead * cfg["avg_minutes"]
    if eta >= cfg["max_wait_minutes"]:
        return "too-deep", ahead, eta
    if ahead == 0:
        return "idle", 0, 0
    return "queued", ahead, eta


def _hours(minutes):
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60.0:.1f} h"


def message(verdict, ahead, eta, owner):
    if verdict == "no-runner":
        return (
            "⚠️ **"
            + _identity.login()
            + f"** — {ahead:d} review(s) have been waiting {_hours(eta)} and none has "
            "started, so the self-hosted runner is not picking up work. It is either down or "
            "wedged; both need the same thing, a look at the box.\n\n"
            "This request was **not queued**, because a job queued behind a stopped runner is "
            "cancelled after 24 h without a word.\n\n"
            f"@{owner} — please check the runner, then re-comment `atom-bot review`.\n\n"
            "<sub>See `.claude/skills/review-pr/RUNNER-SETUP.md` section 5.</sub>"
        )
    if verdict == "too-deep":
        return (
            "**"
            + _identity.login()
            + f"** — the box reviews one PR at a time and is **{ahead:d} deep** right now "
            f"(roughly {_hours(eta)} of work ahead).\n\n"
            "This request was **not queued**: a job that waits more than 24 h is cancelled "
            "silently, so saying no now is better than losing it later.\n\n"
            "Re-comment `atom-bot review` once the queue is shorter."
        )
    return (
        "**"
        + _identity.login()
        + f"** — queued behind {ahead:d} review(s); expect to start in about "
        f"{_hours(eta)}. The box reviews one PR at a time."
    )


def run(api, env, now=None, sleep=time.sleep):
    """Returns (ok, verdict). Posts at most one comment."""
    out = env.get("GITHUB_OUTPUT")

    def finish(ok, verdict):
        if out:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write("ok=%s\n" % ("true" if ok else "false"))
        print(
            "::notice::queue gate: {} -> {}".format(
                verdict, "run" if ok else "not queued"
            )
        )
        return ok, verdict

    # The bot's own comments (cards, queue notices, failure reports) are issue_comment
    # events too, and a card holds the trigger phrase: a comment by any login the bot
    # has spoken as never starts a review, whatever the authorization step said. The
    # gate job's `if:` excludes them too, but only to save a runner; this is the guard.
    # No commenter named is no request: refused, never assumed someone else's.
    who = (env.get("COMMENTER") or "").strip()
    if not who or _identity.is_self(who):
        return finish(False, "the bot's own comment" if who else "no commenter")

    # The authorization step owns that decision; this one only ever narrows it.
    if (env.get("AUTHORIZED") or "").strip().lower() != "true":
        return finish(False, "unauthorized")

    now = now or datetime.datetime.now(datetime.timezone.utc)
    # An unusable tuning value already falls back to its default, loudly (tunable).
    cfg = {
        "avg_minutes": tunable(env, "AVG_REVIEW_MINUTES", AVG_REVIEW_MINUTES),
        "max_wait_minutes": tunable(env, "MAX_WAIT_HOURS", MAX_WAIT_HOURS) * 60,
        "no_runner_minutes": tunable(env, "NO_RUNNER_MINUTES", NO_RUNNER_MINUTES),
    }
    # Actions sets both for every step; a job without them fails here, as it should.
    repo = env["GITHUB_REPOSITORY"]
    own = int(env["GITHUB_RUN_ID"])

    # Authorization fails closed; measuring the queue does not. Refusing every review because
    # GitHub could not be asked about the queue would turn a network blip into an outage of
    # the whole bot -- a worse failure than the one this guards against, which is a single
    # request lost in a long queue. So GitHub's failures degrade to "run it": GitHubError is
    # every way the client's calls fail outside this code (the network, the HTTP exchange, an
    # error status, a body that is no JSON, a reply of another shape -- watchdog.py). Anything
    # else out of here is this script's own bug, and fails the job loudly.
    try:
        running, waiting = survey(api, repo, own, now)
        verdict, ahead, eta = decide(running, waiting, cfg)

        # One snapshot cannot tell a dead runner from the seconds between one review finishing
        # and the next being picked up: in both, nothing is running and something has been
        # waiting a while -- the waiting is long because it sat behind the review that just
        # ended, not because nobody is working. Look again before calling a healthy box dead. A
        # handoff closes in seconds; an outage does not.
        if verdict == "no-runner":
            pause = tunable(env, "RECHECK_SECONDS", RECHECK_SECONDS)
            sleep(pause)
            later = now + datetime.timedelta(seconds=pause)
            running, waiting = survey(api, repo, own, later)
            verdict, ahead, eta = decide(running, waiting, cfg)
            if verdict != "no-runner":
                print("::notice::the box was between reviews, not stopped")
    except GitHubError as e:
        print(f"::warning::the queue check failed ({e}); proceeding")
        return finish(True, "unmeasured")

    if verdict == "idle":
        return finish(True, verdict)  # starts at once; a comment would be noise

    # The decision is made; telling the requester is the courtesy. A notice that cannot be
    # posted -- an error status, or GitHubError, where it may even have landed -- never turns
    # the decision around: a refusal whose notice did land must not then run anyway.
    owner = (env.get("OWNER_OVERRIDE") or "").strip() or "zufayu"
    try:
        status = api.comment(repo, env["PR"], message(verdict, ahead, eta, owner))
    except GitHubError as e:
        print(f"::warning::could not post the queue notice: {e}")
    else:
        if not 200 <= status < 300:
            detail = api.last_error_detail
            print(
                "::warning::could not post the queue notice: {}{}".format(
                    status, f" -- {detail}" if detail else ""
                )
            )
    return finish(verdict == "queued", verdict)


def main():
    api = GitHub(os.environ["GH_TOKEN"], os.environ.get("ATOM_BOT_TOKEN", ""))
    ok, _ = run(api, os.environ)
    return (
        0 if ok is not None else 1
    )  # the gate's output carries the decision, not the exit


if __name__ == "__main__":
    sys.exit(main())
