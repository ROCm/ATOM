"""Report a review that never got a runner.

This is the one failure the in-job notifier cannot reach. With no runner the review job stays
`queued`: run_one.sh never starts, so _notify.py never runs, GitHub sends no failure mail, and
the run reads as "in progress" indefinitely -- this box sat dead for days that way. The job
that runs this script lives on GitHub-hosted infra, so it is alive exactly when the box is not.

Its two silences carry as much weight as its alarm. A false page here would cost exactly what
the mis-triaged GLM pages cost, so it stays quiet when the review has started and when the
single runner is merely busy with another one.

`issue_comment` workflows only ever run from the default branch, so GitHub will not execute
this on a PR branch -- watchdog_test.py drives it instead, against a fake API and clock.

Usage (from the workflow): python3 .claude/skills/review-pr/watchdog.py
Reads STUCK_MINUTES, PR, GH_TOKEN, ATOM_BOT_TOKEN, OWNER_OVERRIDE, and the GITHUB_* that
Actions sets for every step. OWNER_OVERRIDE is read but nothing in the workflow sets it --
ATOM's injection of it was removed along with the repo-variable override channel (_notify.py's OWNERS
is now the only map) -- so this always falls back to the hardcoded owner below.
"""

import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

import _identity

WORKFLOW = "atom-review-bot.yml"
# The review job's self-hosted label. box_busy asks whether anything at all is holding
# this box, so the answer stays right when another workflow legitimately uses it.
RUNNER_LABEL = "atom-bot"
POLL_SECONDS = 120
PAGE = 100


class GitHubError(Exception):
    """GitHub could not be asked, or did not answer in a form this client can use.

    The one error the client raises, for every way a call can fail outside this code: the
    network (any OSError, urllib's URLError among them), the HTTP exchange itself
    (http.client.HTTPException: a truncated body, a garbled status line), an error status
    on a read, a body that is not JSON or nests deeper than json parses, and a reply whose shape is not the one the caller
    reads (see _records). A caller that degrades on GitHub's failures catches exactly this;
    a KeyError, TypeError or AttributeError out of the caller's own code is not GitHub's
    and is not this.

    Deliberately not a RuntimeError subclass, so `except RuntimeError` does not catch it.
    """


def _records(reply, key, fields):
    """reply[key], checked to be a list of objects carrying each of `fields` with its type.

    `fields` maps a name to a check that takes the value and says whether it is usable.
    """
    items = reply.get(key) if isinstance(reply, dict) else None
    if not isinstance(items, list):
        raise GitHubError(f"a reply without a {key!r} list")
    for item in items:
        if not isinstance(item, dict):
            raise GitHubError(f"a {key!r} entry that is not an object: {item!r}")
        for name, usable in fields.items():
            if not usable(item.get(name)):
                raise GitHubError(
                    f"a {key!r} entry with an unusable {name!r}: {item!r}"
                )
    return items


def _is_str(value):
    return isinstance(value, str)


def _is_id(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


# Every field a caller reads of an entry: box_busy reads a job's runner labels.
JOB_FIELDS = {"name": _is_str, "status": _is_str, "labels": _is_str_list}
RUN_FIELDS = {"id": _is_id}


class GitHub:
    """The three calls this needs, with no dependency to install on the hosted runner.

    Transport sits behind _get/_post on purpose: the test substitutes those two and everything
    above them -- paging, URLs, which token posts the comment -- is the shipping code.
    """

    API = "https://api.github.com"

    def __init__(self, token, bot_token=""):
        self._token = token
        self._bot_token = bot_token or token
        # Set on a failed _request so a caller that only gets a status back (comment()'s
        # contract predates this and transport_checks pins it to a bare int) can still show
        # what GitHub actually said. _notify.py gets this for free from urllib's exception
        # message; these three scripts go through _post's bare status, so it has to be
        # threaded through separately instead.
        self.last_error_detail = ""

    def _request(self, path, method="GET", body=None, token=None, read_reply=True):
        """(status, the parsed reply or None). Raises GitHubError, nothing else, for a call
        that fails outside this code; an error status comes back as a status.

        A write reads no reply: what it returns is the status, and a reply it never uses
        must not be able to fail a write that GitHub has already carried out.
        """
        req = urllib.request.Request(
            self.API + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "authorization": f"token {token or self._token}",
                "accept": "application/vnd.github+json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r) if read_reply else None
        # HTTPError is an OSError too: an error status is an answer, not a lost call.
        except urllib.error.HTTPError as e:
            try:
                self.last_error_detail = (
                    e.read().decode("utf-8", errors="replace").strip()
                )
            except (OSError, http.client.HTTPException):
                self.last_error_detail = ""
            return e.code, None
        # ValueError: json's JSONDecodeError and a body that is not UTF-8; RecursionError:
        # a body nested deeper than json's parser goes.
        except (OSError, http.client.HTTPException, ValueError, RecursionError) as e:
            raise GitHubError(f"{method} {path}: {type(e).__name__}: {e}") from e

    def _get(self, path):
        status, data = self._request(path)
        if status >= 400:
            raise GitHubError(f"GET {path} -> {status}")
        return data

    def _post(self, path, body, token):
        status, _ = self._request(
            path, method="POST", body=body, token=token, read_reply=False
        )
        return status

    def jobs(self, repo, run_id):
        reply = self._get(f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page={PAGE}")
        return _records(reply, "jobs", JOB_FIELDS)

    def in_progress_runs(self, repo, workflow):
        """Every in_progress run, not just the first page.

        A batch of reviews queues up as a long list of in_progress runs and the API returns the
        newest first -- so the one actually holding the runner is last, and a single page would
        miss exactly it.

        `workflow` has no default on purpose. box_busy wants every workflow in the repo --
        the box is busy whoever is using it -- and queue_gate wants only this one, because
        it is counting reviews. When that was a default, widening it for box_busy silently
        widened queue_gate's survey too.
        """
        where = (f"/actions/workflows/{workflow}/runs") if workflow else "/actions/runs"
        out, page = [], 1
        while True:
            reply = self._get(
                f"/repos/{repo}{where}?status=in_progress&per_page={PAGE}&page={page}"
            )
            batch = _records(reply, "workflow_runs", RUN_FIELDS)
            out += batch
            if len(batch) < PAGE:
                return out
            page += 1

    def comment(self, repo, pr, body):
        # Post as the bot, like every other message this workflow sends.
        return self._post(
            f"/repos/{repo}/issues/{pr}/comments",
            {"body": body},
            self._bot_token,
        )


def box_busy(api, repo, own_run_id):
    """Is anything holding this box? The single runner serialises work, so waiting behind it
    is normal and must not page anyone.

    This used to count only this workflow's runs, which made a healthy box doing other work
    read as idle. Nothing stops another workflow from targeting the same label -- it only made
    the watchdog wrong -- so check_prompts forbade it, and a repo that added one had every
    review aborted with a message about prompt drift until someone read the gate's source.
    aiter#8255 spent 2026-11-18 that way. Asking about the label instead of about ourselves
    costs one wider query and removes the reason for the ban.
    """
    for run in api.in_progress_runs(repo, None):  # any workflow: it is one box
        if run["id"] == own_run_id:
            continue
        if any(
            j["status"] == "in_progress" and RUNNER_LABEL in j["labels"]
            for j in api.jobs(repo, run["id"])
        ):
            return True
    return False


def notice(msg):
    print(f"::notice::{msg}")


def warning(msg):
    print(f"::warning::{msg}")


def failed(msg):
    print(f"::error::{msg}")
    return 1


def stuck_body(mins, owner):
    return (
        "⚠️ **"
        + _identity.login()
        + "** — no self-hosted runner claimed this review in "
        f"{mins} min, so it has not started. Nothing is wrong with this PR.\n\n"
        "A queued job never fails on its own, so this notice is the only signal: the runner "
        "process is probably not running on the box — see "
        "`.claude/skills/review-pr/RUNNER-SETUP.md` section 5.\n\n"
        f"@{owner} — please check the runner.\n\n"
        "<sub>A queued job expires after 24 h. Re-comment `atom-bot review` once it is "
        "back.</sub>"
    )


def run(api, env, sleep=time.sleep, clock=time.monotonic):
    raw = env.get("STUCK_MINUTES", "")
    try:
        mins = float(raw)
    except ValueError:
        mins = float("nan")
    # A typo here makes the deadline expire before the first poll, so the loop never runs and
    # the alarm fires at once -- paging the runner owner about a box that is fine. That is the
    # false page this job exists to prevent, so fail as the configuration error it is.
    if not math.isfinite(mins) or mins <= 0:
        return failed(f"STUCK_MINUTES is not a usable number of minutes: {raw!r}")

    repo = env["GITHUB_REPOSITORY"]
    own_run_id = int(env["GITHUB_RUN_ID"])
    deadline = clock() + mins * 60

    # Poll rather than sleep the whole window: a watchdog that returns as soon as the review is
    # under way does not hold a hosted runner, which matters when a batch of reviews queues up
    # and each one carries its own watchdog.
    saw_review = False
    while clock() < deadline:
        sleep(POLL_SECONDS)
        review = next(
            (j for j in api.jobs(repo, own_run_id) if j["name"] == "review"), None
        )
        if review is not None:
            saw_review = True
            if review["status"] != "queued":
                return 0  # ours started

    # The job this watchdog exists to watch was never in its own run's job list -- a rename, or
    # a matrix that suffixes job names. Treating that as "ours started" would report success
    # forever while watching nothing, so name the problem; it is a workflow-structure fault and
    # not a reason to page anyone about the box.
    if not saw_review:
        return failed(
            "this run has no job named 'review', so the watchdog is watching nothing"
        )

    # Ask about the box only now. Asking inside the loop and returning on the first yes abandons
    # the PR: the runner can die a minute later with nobody left watching, and a queued job
    # never fails on its own.
    if box_busy(api, repo, own_run_id):
        notice("the runner is busy with another review; queueing is expected")
        return 0

    # Still queued, with no review running anywhere: nothing is listening for this label.
    owner = (env.get("OWNER_OVERRIDE") or "").strip() or "zufayu"
    shown = int(mins) if float(mins).is_integer() else mins
    # The notice is the page; the failed job is the alarm. A notice that cannot be posted
    # is said, and the job still fails: the error line is never lost with the notice.
    try:
        status = api.comment(repo, env["PR"], stuck_body(shown, owner))
    except GitHubError as e:
        warning(f"could not post the stuck-review notice: {e}")
    else:
        if not 200 <= status < 300:
            warning(
                "could not post the stuck-review notice: {}{}".format(
                    status,
                    f" -- {api.last_error_detail}" if api.last_error_detail else "",
                )
            )
    return failed(f"no runner claimed this review in {shown} min")


def main():
    api = GitHub(os.environ["GH_TOKEN"], os.environ.get("ATOM_BOT_TOKEN", ""))
    # A watchdog that cannot read GitHub watches nothing: it says so and fails, paging
    # nobody about a box it could not see.
    try:
        return run(api, os.environ)
    except GitHubError as e:
        return failed(f"could not read this review's state from GitHub: {e}")


if __name__ == "__main__":
    sys.exit(main())
