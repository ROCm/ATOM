"""Say so when a review job ended badly without reporting it.

Failures are reported from inside the review job (run_one.sh writes the status, _notify.py
posts it); a job whose runner lost contact runs none of its steps. This runs on hosted infra
after the review job and speaks only when that job ended badly AND did not set `notified`.
It pages the flow owner (OWNER; check_prompts.py keeps it equal to _notify.py's OWNERS).

Usage (from the report job): python3 .claude/skills/review-pr/lost_review.py
Reads REVIEW_RESULT, NOTIFIED, PR, RUN_URL, GH_TOKEN, ATOM_BOT_TOKEN and the GITHUB_* that
Actions sets.
"""

import os
import sys

import _identity

# A sibling: sys.path[0] is this script's directory.
from watchdog import GitHub, GitHubError

# Who a lost review pages: _notify.py's flow-class owner (check_prompts.py holds them equal).
OWNER = "zufayu"


def body(result, owner, run_url):
    # Names no cause: a lost runner and a failed publish both land here.
    return (
        "\u26a0\ufe0f **"
        + _identity.login()
        + "** \u2014 the review job ended as `{}` and nothing was posted "
        "for this PR: no review card, and no failure report either.\n\n"
        "Everything that reports a failure runs inside that job, so a job that stops existing, "
        "or one whose posting step is what failed, cannot report itself. The run log says which "
        "\u2014 a runner that lost contact mid-review and a card that could not be published "
        "both end up here. Nothing is wrong with this PR, and nothing on it was changed.\n\n"
        "@{} \u2014 the run below has the cause.{}\n\n"
        "<sub>Re-comment `atom-bot review` to try again.</sub>".format(
            result, owner, ("\n\nRun: " + run_url) if run_url else ""
        )
    )


def run(api, env):
    result = (env.get("REVIEW_RESULT") or "").strip()
    # The review job reports its own failures; only speak when it could not.
    if (env.get("NOTIFIED") or "").strip().lower() == "true":
        print("::notice::the review job already reported; staying quiet")
        return 0
    if result in ("", "success", "skipped"):
        print(f"::notice::review result {result!r} needs no report")
        return 0

    # A notice that cannot be posted is said, and the run still fails: the error line is
    # never lost with the notice (watchdog.py does the same).
    try:
        status = api.comment(
            env["GITHUB_REPOSITORY"],
            env["PR"],
            body(result, OWNER, (env.get("RUN_URL") or "").strip()),
        )
    except GitHubError as e:
        print(f"::warning::could not post the lost-review notice: {e}")
    else:
        if not 200 <= status < 300:
            print(
                "::warning::could not post the lost-review notice: {}{}".format(
                    status,
                    (f" -- {api.last_error_detail}" if api.last_error_detail else ""),
                )
            )
    print(f"::error::the review job ended as {result} with nothing reported")
    return 1


def main():
    api = GitHub(os.environ["GH_TOKEN"], os.environ.get("ATOM_BOT_TOKEN", ""))
    return run(api, os.environ)


if __name__ == "__main__":
    sys.exit(main())
