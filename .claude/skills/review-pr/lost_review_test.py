"""Drive lost_review.py against a fake GitHub (only _get/_post are faked).

Usage: python3 .claude/skills/review-pr/lost_review_test.py
"""

import contextlib
import http.client
import io
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # lost_review imports its siblings
import lost_review

REPO = "ROCm/ATOM"
# What a case can raise and still be reported as a red check rather than end the run.
CASE_ERRORS = (
    KeyError,
    AssertionError,
    TypeError,
    AttributeError,
    OSError,
    http.client.HTTPException,
    ValueError,
    lost_review.GitHubError,
)


def drive(mod, scn):
    rec = {"posts": [], "notices": [], "warnings": [], "errors": [], "rc": None}

    class Fake(mod.GitHub):
        def _get(self, path):
            raise AssertionError(f"this script should never read: {path}")

        def _post(self, path, body, token):
            rec["posts"].append({"path": path, "body": body["body"], "token": token})
            if scn.get("post_raises"):  # the network lost under the notice
                raise mod.GitHubError("POST: ConnectionResetError: connection reset")
            self.last_error_detail = scn.get("post_detail", "")
            return scn.get("post_status", 201)

    env = {
        "REVIEW_RESULT": "failure",
        "NOTIFIED": "",
        "PR": "42",
        "GITHUB_REPOSITORY": REPO,
        "RUN_URL": "https://github.com/ROCm/ATOM/actions/runs/1",
    }
    env.update(scn.get("env", {}))

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rec["rc"] = mod.run(Fake("gh-token", "bot-token"), env)
    for line in out.getvalue().splitlines():
        for tag, key in (
            ("::notice::", "notices"),
            ("::warning::", "warnings"),
            ("::error::", "errors"),
        ):
            if line.startswith(tag):
                rec[key].append(line[len(tag) :])
    return rec


CASES = [
    (
        "reports a review job that died without a word",
        {},
        lambda r: [
            (len(r["posts"]) == 1, f"posted {len(r['posts'])} comments, want 1"),
            (
                len(r["posts"]) == 1
                and r["posts"][0]["path"] == "/repos/ROCm/ATOM/issues/42/comments",
                "posted to the wrong path",
            ),
            (
                len(r["posts"]) == 1 and r["posts"][0]["token"] == "bot-token",
                "did not post with the bot token",
            ),
            (
                len(r["posts"]) == 1 and "@zufayu" in r["posts"][0]["body"],
                "paged nobody",
            ),
            (r["rc"] == 1 and r["errors"], "did not fail the run"),
        ],
    ),
    # The review job reports its own failures; speaking again would double-page the owner.
    (
        "stays quiet when the review job already reported",
        {"env": {"NOTIFIED": "true"}},
        lambda r: [
            (not r["posts"], "posted a second notice over the review job's own"),
            (r["rc"] == 0, "failed the run for a failure that was already reported"),
        ],
    ),
    (
        "stays quiet after a review that succeeded",
        {"env": {"REVIEW_RESULT": "success"}},
        lambda r: [
            (not r["posts"], "reported a successful review as lost"),
            (r["rc"] == 0, "failed the run after a good review"),
        ],
    ),
    (
        "stays quiet when the review never ran",
        {"env": {"REVIEW_RESULT": "skipped"}},
        lambda r: [
            (not r["posts"], "reported a review that was never meant to run"),
            (r["rc"] == 0, "failed the run for a skipped review"),
        ],
    ),
    # A cancelled job is the shape a 24 h queue expiry leaves behind, and it reports nothing either.
    (
        "reports a cancelled review too",
        {"env": {"REVIEW_RESULT": "cancelled"}},
        lambda r: [
            (
                len(r["posts"]) == 1 and "cancelled" in r["posts"][0]["body"],
                "did not name what happened",
            ),
            (r["rc"] == 1, "let a cancelled review pass as fine"),
        ],
    ),
    (
        "still fails the run when the notice cannot be posted",
        {"post_status": 403},
        lambda r: [
            (any("403" in m for m in r["warnings"]), "swallowed the failed post"),
            (r["rc"] == 1, "a token problem would have hidden a lost review entirely"),
        ],
    ),
    (
        "says what GitHub answered when the notice is rejected",
        {"post_status": 422, "post_detail": '{"message": "Validation Failed"}'},
        lambda r: [
            (
                any(
                    '422 -- {"message": "Validation Failed"}' in m
                    for m in r["warnings"]
                ),
                f"the warning dropped GitHub's answer: {r['warnings']}",
            ),
        ],
    ),
    # A notice lost to the network is said, and the run's error line and failure stand.
    (
        "still fails the run when posting the notice raises",
        {"post_raises": True},
        lambda r: [
            (
                any("could not post" in m for m in r["warnings"]),
                "swallowed the failed post",
            ),
            (
                r["rc"] == 1 and any("nothing reported" in m for m in r["errors"]),
                "a lost notice took the run's own error line with it",
            ),
        ],
    ),
]


def suite(mod):
    out = {}
    for name, scn, check in CASES:
        try:
            bad = [why for ok, why in check(drive(mod, scn)) if not ok]
            out[name] = "; ".join(bad) if bad else None
        except CASE_ERRORS as e:
            out[name] = f"threw: {type(e).__name__}: {e}"
    return out


def entry_point(mod):
    """main() is where the environment variable names actually land."""
    real = mod.GitHub
    mod.GitHub = type(
        "Fake",
        (mod.GitHub,),
        {"_get": lambda self, path: {}, "_post": lambda self, *a, **k: 201},
    )
    saved = dict(os.environ)
    os.environ.update(
        {
            "GH_TOKEN": "t",
            "ATOM_BOT_TOKEN": "b",
            "PR": "42",
            "GITHUB_REPOSITORY": REPO,
            "REVIEW_RESULT": "success",
            "NOTIFIED": "",
        }
    )
    try:
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # its workflow commands are not ours
            rc = mod.main()
    finally:
        mod.GitHub = real
        os.environ.clear()
        os.environ.update(saved)
    return [("main() runs and returns a status", rc == 0)]


def main():
    ok = bad = 0

    def t(name, err):
        nonlocal ok, bad
        if err:
            print(f"  ❌ {name} — {err}")
            bad += 1
        else:
            print(f"  ✅ {name}")
            ok += 1

    print("[lost review behaviour]")
    for name, err in suite(lost_review).items():
        t(name, err)

    print("[entry point]")
    try:
        for name, good in entry_point(lost_review):
            t(name, None if good else "main() did not wire up")
    except CASE_ERRORS as e:
        t("main() runs", f"threw: {type(e).__name__}: {e}")

    print(f"=== {ok} green / {bad} red ===")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
