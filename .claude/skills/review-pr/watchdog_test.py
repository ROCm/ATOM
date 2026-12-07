"""Drive watchdog.py against a fake GitHub and a fake clock.

The watchdog is the one guard that cannot be checked by running it: `issue_comment` workflows
only ever run from the default branch, so GitHub does not execute that job on a PR branch at
all. It would first run after merge, against a real stuck review -- the worst place to find out
it is wrong.

The fake replaces only _get/_post, so paging, URL construction and which token posts the comment
are all the shipping code. The source is read from watchdog.py rather than copied here, so these
checks cannot keep passing after it has changed underneath them.

Usage: python3 .claude/skills/review-pr/watchdog_test.py
"""

import contextlib
import http.client
import importlib.util
import io
import os
import sys
import tempfile
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "watchdog.py"
OWN_RUN = 111
REPO = "ROCm/ATOM"
# What a case can raise and still be reported as a red check rather than end the run
# (queue_gate_test.py's list): a mutant's broken call or name, the fake's AssertionError
# on a request it does not serve, and GitHubError's causes a broken translation lets out.
CASE_ERRORS = (
    KeyError,
    AssertionError,
    TypeError,
    AttributeError,
    OSError,
    http.client.HTTPException,
    ValueError,
    RecursionError,
)


def load(src):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))  # watchdog imports its siblings
    # The source as given (a mutant's included), imported from a file of its own
    # (queue_gate_test.py's load).
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "watchdog_under_test.py"
        path.write_text(src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def drive(mod, scn):
    """Run watchdog.run() once; return everything it did."""
    rec = {
        "polls": 0,
        "posts": [],
        "notices": [],
        "warnings": [],
        "errors": [],
        "scopes": set(),
        "rc": None,
    }

    class Fake(mod.GitHub):
        def _get(self, path):
            u = urllib.parse.urlparse(path)
            q = urllib.parse.parse_qs(u.query)
            if u.path.endswith("/jobs"):
                run_id = int(u.path.split("/runs/")[1].split("/")[0])
                if run_id != OWN_RUN:
                    return {"jobs": scn.get("other_jobs", {}).get(run_id, [])}
                rec["polls"] += 1
                # A watchdog that never returns would hang this test instead of failing it.
                assert rec["polls"] <= 60, "polled past any sane deadline"
                st = scn["self_status"](rec["polls"])
                return {
                    "jobs": (
                        []
                        if st is None
                        else [
                            {
                                "name": "review",
                                "status": st,
                                "labels": ["self-hosted", "atom-bot"],
                            }
                        ]
                    )
                }
            if "/runs" in u.path:
                # The two scopes are different endpoints, and the fake has to tell them
                # apart: answering both from one list let box_busy be narrowed back to this
                # workflow with every test still green.
                rec["scopes"].add("workflow" if "/workflows/" in u.path else "repo")
                live = scn.get("live_runs", [])
                live = live(rec["polls"]) if callable(live) else live
                per, page = int(q["per_page"][0]), int(q["page"][0])
                # Model what the real endpoint does: newest first, capped at per_page. A fake
                # that always returned everything would hide a paging bug entirely.
                newest_first = sorted(live, key=lambda r: -r["id"])
                return {"workflow_runs": newest_first[(page - 1) * per : page * per]}
            raise AssertionError(f"unexpected GET {path}")

        def _post(self, path, body, token):
            rec["posts"].append({"path": path, "body": body["body"], "token": token})
            if scn.get("post_raises"):  # the network lost under the notice
                raise mod.GitHubError("POST: ConnectionResetError: connection reset")
            self.last_error_detail = scn.get("post_detail", "")
            return scn.get("post_status", 201)

    env = {
        "STUCK_MINUTES": "20",
        "PR": "42",
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": str(OWN_RUN),
    }
    env.update(scn.get("env", {}))

    clock = [1000.0]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rec["rc"] = mod.run(
            Fake("gh-token", "bot-token"),
            env,
            sleep=lambda s: clock.__setitem__(0, clock[0] + s),
            clock=lambda: clock[0],
        )
    for line in out.getvalue().splitlines():
        for tag, key in (
            ("::notice::", "notices"),
            ("::warning::", "warnings"),
            ("::error::", "errors"),
        ):
            if line.startswith(tag):
                rec[key].append(line[len(tag) :])
    return rec


QUEUED_FOREVER = lambda _n: "queued"
BUSY_ELSEWHERE = {
    "live_runs": [{"id": 222}],
    "other_jobs": {
        222: [
            {
                "name": "review",
                "status": "in_progress",
                "labels": ["self-hosted", "atom-bot"],
            }
        ]
    },
}

CASES = [
    (
        "alarms when no runner ever claims the review",
        {"self_status": QUEUED_FOREVER},
        lambda r: [
            (len(r["posts"]) == 1, f"posted {len(r['posts'])} notices, want 1"),
            (
                len(r["posts"]) == 1
                and r["posts"][0]["path"] == "/repos/ROCm/ATOM/issues/42/comments",
                "posted to the wrong path",
            ),
            (
                len(r["posts"]) == 1
                and "no self-hosted runner claimed this review in 20 min"
                in r["posts"][0]["body"],
                "the notice does not say what happened",
            ),
            (
                len(r["posts"]) == 1 and r["posts"][0]["token"] == "bot-token",
                "did not post as rocm-atom-bot",
            ),
            (
                r["rc"] == 1 and r["errors"],
                "the job did not fail, so the alarm is only a comment",
            ),
        ],
    ),
    (
        "stays silent once our own review starts",
        {"self_status": lambda n: "queued" if n == 1 else "in_progress"},
        lambda r: [
            (not r["posts"], "paged someone about a review that had already started"),
            (r["rc"] == 0, "failed the job for a review that had already started"),
            (
                r["polls"] == 2,
                f"kept polling after ours started ({r['polls']} polls)",
            ),
        ],
    ),
    (
        "stays silent while the box is busy with another review",
        dict(self_status=QUEUED_FOREVER, **BUSY_ELSEWHERE),
        lambda r: [
            (
                not r["posts"],
                "paged someone for normal queueing behind the single runner",
            ),
            (
                r["rc"] == 0,
                "failed the job for normal queueing behind the single runner",
            ),
            (
                any("busy" in m for m in r["notices"]),
                "left no trace of why it went quiet",
            ),
            (r["polls"] > 1, "stopped watching the moment it saw the box busy"),
        ],
    ),
    # ...and it must ask the repo-wide endpoint to find out. Narrowing this back to the
    # review workflow is the bug this PR fixes, and nothing else would notice.
    (
        "asks about the whole box, not just its own workflow",
        {
            "self_status": QUEUED_FOREVER,
            "live_runs": [{"id": 333}],
            "other_jobs": {
                333: [
                    {
                        "name": "nightly-bench",
                        "status": "in_progress",
                        "labels": ["self-hosted", "atom-bot"],
                    }
                ]
            },
        },
        lambda r: [
            ("repo" in r["scopes"], "only ever queried its own workflow's runs"),
        ],
    ),
    # The box is busy whoever is using it. Counting only this workflow's runs made a healthy
    # box doing other work read as idle, and the only defence against that was a gate that
    # forbade anyone else from using the label -- which, when a repo did, stopped every review
    # there under a message about prompt drift (aiter#8255, 2026-11-18).
    (
        "stays silent while the box runs another workflow entirely",
        {
            "self_status": QUEUED_FOREVER,
            "live_runs": [{"id": 333}],
            "other_jobs": {
                333: [
                    {
                        "name": "nightly-bench",
                        "status": "in_progress",
                        "labels": ["self-hosted", "atom-bot"],
                    }
                ]
            },
        },
        lambda r: [
            (not r["posts"], "paged someone while the box was legitimately busy"),
            (r["rc"] == 0, "failed the job for queueing behind another workflow"),
        ],
    ),
    # ...and a job on some other runner is not this box.
    (
        "alarms when the busy job is on a different box",
        {
            "self_status": QUEUED_FOREVER,
            "live_runs": [{"id": 444}],
            "other_jobs": {
                444: [
                    {
                        "name": "review",
                        "status": "in_progress",
                        "labels": ["self-hosted", "some-other-box"],
                    }
                ]
            },
        },
        lambda r: [
            (
                len(r["posts"]) == 1,
                "stayed quiet although nothing was holding the runner",
            ),
        ],
    ),
    # Seeing another review is not a reason to stop watching: the runner can die a minute later,
    # and then this PR sits `queued` with nobody left alive to notice.
    (
        "alarms when the busy runner dies mid-wait",
        {
            "self_status": QUEUED_FOREVER,
            "live_runs": lambda n: [{"id": 222}] if n <= 2 else [],
            "other_jobs": {
                222: [
                    {
                        "name": "review",
                        "status": "in_progress",
                        "labels": ["self-hosted", "atom-bot"],
                    }
                ]
            },
        },
        lambda r: [
            (
                len(r["posts"]) == 1,
                "went quiet for a runner that died while it was watching",
            ),
            (r["rc"] == 1, "did not fail the run after the runner disappeared"),
        ],
    ),
    # The watchdog finds its subject by job name. If that name stops matching, a missing job
    # must not read as "ours started" -- that is a monitor reporting green because it has gone
    # blind.
    (
        "fails loudly when its own run has no review job",
        {"self_status": lambda _n: None},
        lambda r: [
            (
                not r["posts"],
                "paged the runner owner about a workflow-structure problem",
            ),
            (r["rc"] == 1, "reported success while watching nothing at all"),
            (
                any("review" in m for m in r["errors"]),
                "did not say what it could not find: {}".format(r["errors"]),
            ),
        ],
    ),
    # The single runner serialises reviews, so a batch piles up as a long list of in_progress
    # runs -- and the one actually holding the runner is the OLDEST, returned last.
    (
        "finds the busy runner under a large backlog",
        {
            "self_status": QUEUED_FOREVER,
            "live_runs": [{"id": 1000 + i} for i in range(120)],
            "other_jobs": {
                1000: [
                    {
                        "name": "review",
                        "status": "in_progress",
                        "labels": ["self-hosted", "atom-bot"],
                    }
                ]
            },
        },
        lambda r: [
            (
                not r["posts"],
                "paged someone although a review was running the whole time",
            ),
            (
                any("busy" in m for m in r["notices"]),
                "did not recognise the box as busy",
            ),
        ],
    ),
    # A typo makes the deadline expire before the first poll, firing the alarm on the spot --
    # the false page this job exists to prevent, caused by the workflow rather than the box.
    (
        "does not page anyone when STUCK_MINUTES is unusable",
        {"self_status": QUEUED_FOREVER, "env": {"STUCK_MINUTES": ""}},
        lambda r: [
            (
                not r["posts"],
                "paged someone because of a workflow typo, not a dead runner",
            ),
            (
                r["rc"] == 1,
                "a watchdog that cannot run must not pass for a healthy one",
            ),
            (
                any("STUCK_MINUTES" in m for m in r["errors"]),
                "blamed the runner for a workflow typo: {}".format(r["errors"]),
            ),
        ],
    ),
    (
        "still fails the job when the notice cannot be posted",
        {"self_status": QUEUED_FOREVER, "post_status": 403},
        lambda r: [
            (any("403" in m for m in r["warnings"]), "swallowed the failed post"),
            (r["rc"] == 1, "a token problem would have hidden a dead runner entirely"),
        ],
    ),
    (
        "says what GitHub answered when the notice is rejected",
        {
            "self_status": QUEUED_FOREVER,
            "post_status": 422,
            "post_detail": '{"message": "Validation Failed"}',
        },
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
    # hostile23 sibling sweep: a notice lost to the network is said, and the alarm stands.
    (
        "still fails the job when posting the notice raises",
        {"self_status": QUEUED_FOREVER, "post_raises": True},
        lambda r: [
            (
                any("could not post" in m for m in r["warnings"]),
                "swallowed the failed post",
            ),
            (
                r["rc"] == 1 and any("no runner claimed" in m for m in r["errors"]),
                "a lost notice took the job's own alarm with it",
            ),
        ],
    ),
]

# Every check above passes against code that does nothing in the path it claims to guard, unless
# it is shown to go red when that path is broken. Break them on purpose.
MUTANTS = [
    (
        "the early return for a review that started",
        'if review["status"] != "queued":',
        "if False:",
        "stays silent once our own review starts",
    ),
    (
        "the guard on an unusable STUCK_MINUTES",
        "if not math.isfinite(mins) or mins <= 0:",
        "if False:",
        "does not page anyone when STUCK_MINUTES is unusable",
    ),
    (
        "paging past the first page of in_progress runs",
        "if len(batch) < PAGE:",
        "if True:",
        "finds the busy runner under a large backlog",
    ),
    (
        "the busy-runner check",
        "if box_busy(api, repo, own_run_id):",
        "if False:",
        "stays silent while the box is busy with another review",
    ),
    # Proves the busy answer reflects the box at the end of the window, not mid-wait.
    (
        "the box-busy answer at the end of the window",
        "if box_busy(api, repo, own_run_id):",
        "if True:",
        "alarms when the busy runner dies mid-wait",
    ),
    (
        "the guard on a run with no review job",
        "if not saw_review:",
        "if False:",
        "fails loudly when its own run has no review job",
    ),
    (
        "failing the job on alarm",
        'return failed(f"no runner claimed this review in {shown} min")',
        "return 0",
        "alarms when no runner ever claims the review",
    ),
    (
        "the warning when the post is rejected",
        'warning(\n                "could not post',
        'notice(\n                "could not post',
        "still fails the job when the notice cannot be posted",
    ),
    (
        "catching a notice that raises",
        "except GitHubError as e:\n        warning(",
        "except ZeroDivisionError as e:\n        warning(",
        "still fails the job when posting the notice raises",
    ),
    (
        "GitHub's answer in the rejected-post warning",
        'f" -- {api.last_error_detail}" if api.last_error_detail else ""',
        '""',
        "says what GitHub answered when the notice is rejected",
    ),
]


QUEUED_JOB = {
    "name": "review",
    "status": "queued",
    "labels": ["self-hosted", "atom-bot"],
}
# GitHub's answer to a comment it refuses: what the warning has to carry.
REJECTED = {"message": "Validation Failed", "status": "422"}


def shape_checks(mod):
    """box_busy reads a job's runner labels: a reply whose labels are not a list of
    strings is GitHub's reply of another shape (GitHubError), never a `in` test against
    an int (TypeError) or a substring match against one string."""
    out = []
    for why, labels in (("an int", 7), ("a string", "not-atom-bot-label")):
        jobs = [{"name": "review", "status": "in_progress", "labels": labels}]

        class Fake(mod.GitHub):
            def _get(self, path, jobs=jobs):
                if path.split("?")[0].endswith("/jobs"):
                    return {"jobs": jobs}
                return {"workflow_runs": [{"id": 222}]}

        try:
            mod.box_busy(Fake("t"), REPO, OWN_RUN)
            good = False
        except mod.GitHubError:
            good = True
        except CASE_ERRORS:
            good = False
        out.append((f"box_busy refuses a job whose labels are {why}", good))
    return out


def transport_checks(mod):
    """_get/_post are the one seam the fake above replaces -- and they are hand-written, where
    an SDK used to be. Drive them against a real socket so a wrong header name or a swallowed
    error status cannot hide behind a fake that never speaks HTTP."""
    import http.server
    import json as _json
    import threading

    seen = []

    def _lower(headers):  # urllib normalises header names; compare case-insensitively
        return {k.lower(): v for k, v in headers.items()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the suite's output clean
            pass

        def _reply(self, code, obj):
            body = _json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            seen.append(("GET", self.path, _lower(self.headers), None))
            if self.path.endswith("/boom"):
                return self._reply(404, {"message": "nope"})
            self._reply(200, {"jobs": [QUEUED_JOB]})

        def do_POST(self):
            n = int(self.headers.get("content-length", 0))
            seen.append(
                (
                    "POST",
                    self.path,
                    _lower(self.headers),
                    _json.loads(self.rfile.read(n) or b"{}"),
                )
            )
            if "/issues/422/" in self.path:
                return self._reply(422, REJECTED)
            if "/issues/423/" in self.path:
                # An error status whose body is cut short: Content-Length promises more
                # than arrives before the connection closes.
                self.send_response(422)
                self.send_header("content-length", "100")
                self.end_headers()
                self.wfile.write(b'{"me')
                self.close_connection = True
                return None
            self._reply(201, {"id": 1})

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api = mod.GitHub("read-token", "bot-token")
    api.API = f"http://127.0.0.1:{srv.server_address[1]}"
    out = []
    try:
        jobs = api.jobs(REPO, 7)
        out.append(("jobs() parses the response", jobs == [QUEUED_JOB]))
        _, _, h, _ = seen[-1]
        out.append(
            (
                "a read uses the workflow token",
                h.get("authorization") == "token read-token",
            )
        )
        out.append(
            ("a read asks for the v3 media type", "vnd.github" in h.get("accept", ""))
        )
        status = api.comment(REPO, 42, "hello")
        verb, path, h, body = seen[-1]
        out.append(("comment() returns the status", status == 201))
        out.append(
            (
                "comment() POSTs the body",
                verb == "POST"
                and path.endswith("/issues/42/comments")
                and body == {"body": "hello"},
            )
        )
        out.append(
            ("comment() posts as the bot", h.get("authorization") == "token bot-token")
        )
        try:
            api._get("/boom")
            out.append(("a failed read raises rather than returning None", False))
        except mod.GitHubError:
            out.append(("a failed read raises rather than returning None", True))
        out.append(
            (
                "a rejected post returns its status and keeps what GitHub said",
                api.comment(REPO, 422, "x") == 422
                and api.last_error_detail == _json.dumps(REJECTED),
            )
        )
        # Its own check: a cut-short error body that escaped would end the suite here.
        try:
            cut = api.comment(REPO, 423, "x") == 422 and api.last_error_detail == ""
        except CASE_ERRORS:
            cut = False
        out.append(("a rejected post whose body is cut short still returns 422", cut))
    finally:
        srv.shutdown()
    return out


def suite(src):
    mod = load(src)
    out = {}
    for name, scn, check in CASES:
        try:
            bad = [why for ok, why in check(drive(mod, scn)) if not ok]
            out[name] = "; ".join(bad) if bad else None
        except (*CASE_ERRORS, mod.GitHubError) as e:
            out[name] = f"threw: {type(e).__name__}: {e}"
    return out


def entry_point(src):
    """main() is the one path the behaviour checks never touch: they call run() directly, so a
    mistyped environment variable, a changed constructor or a renamed argument lives there unseen
    until the first real run. Drive it with a tiny window so it decides without sleeping.
    """
    mod = load(src)
    seen = []

    class Fake(mod.GitHub):
        def _get(self, path):
            seen.append(path)
            return {"jobs": []}

        def _post(self, *a, **k):
            seen.append("POST")
            return 201

    mod.GitHub = Fake
    mod.POLL_SECONDS = 0.05  # main() uses the real clock; keep its one poll instant
    saved = dict(os.environ)
    os.environ.update(
        {
            "GH_TOKEN": "t",
            "ATOM_BOT_TOKEN": "b",
            "PR": "42",
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_RUN_ID": str(OWN_RUN),
            "STUCK_MINUTES": "0.0005",
        }
    )
    try:
        with contextlib.redirect_stdout(
            io.StringIO()
        ):  # its workflow commands are not ours
            rc = mod.main()
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return [
        ("main() runs and decides", rc in (0, 1)),
        ("main() built an API object that was actually used", bool(seen)),
    ]


def unreadable_entry_point(src):
    """hostile23 sibling sweep: GitHub unreadable while watching (a poll, box_busy).
    main() says so on an error line and fails, rather than end in a traceback."""
    mod = load(src)

    class Fake(mod.GitHub):
        def _get(self, path):
            raise mod.GitHubError(f"GET {path}: ConnectionResetError: reset")

        def _post(self, *a, **k):
            raise AssertionError("posted while GitHub was unreadable")

    mod.GitHub = Fake
    mod.POLL_SECONDS = 0.05
    saved = dict(os.environ)
    os.environ.update(
        {
            "GH_TOKEN": "t",
            "ATOM_BOT_TOKEN": "b",
            "PR": "42",
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_RUN_ID": str(OWN_RUN),
            "STUCK_MINUTES": "0.0005",
        }
    )
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = mod.main()
    except mod.GitHubError:
        rc = None  # it escaped main(): a traceback, no error line
    finally:
        os.environ.clear()
        os.environ.update(saved)
    errors = [ln for ln in out.getvalue().splitlines() if ln.startswith("::error::")]
    return [
        (
            "main() fails on an unreadable GitHub with an error line",
            rc == 1 and any("could not read" in ln for ln in errors),
        )
    ]


def main():
    src = SRC.read_text(encoding="utf-8")
    ok = bad = 0

    def t(name, err):
        nonlocal ok, bad
        if err:
            print(f"  ❌ {name} — {err}")
            bad += 1
        else:
            print(f"  ✅ {name}")
            ok += 1

    print("[watchdog behaviour]")
    for name, err in suite(src).items():
        t(name, err)

    print("[watchdog reply shape]")
    for name, good in shape_checks(load(src)):
        t(name, None if good else "see watchdog.py JOB_FIELDS")

    print("[watchdog transport]")
    for name, good in transport_checks(load(src)):
        t(name, None if good else "see watchdog.py GitHub._get/_post")

    print("[watchdog guards bite]")
    for why, find, repl, breaks in MUTANTS:
        if find not in src:  # the script drifted; the mutation would test nothing
            t(
                f"breaking {why} is caught",
                f"watchdog.py no longer contains `{find}`",
            )
            continue
        t(
            f'breaking {why} turns "{breaks}" red',
            (
                None
                if suite(src.replace(find, repl, 1))[breaks]
                else "it stayed green, so that check proves nothing"
            ),
        )

    print("[entry point]")
    try:
        for name, good in entry_point(src) + unreadable_entry_point(src):
            t(name, None if good else "main() did not wire up")
    except CASE_ERRORS as e:
        t("main() runs", f"threw: {type(e).__name__}: {e}")

    print(f"=== {ok} green / {bad} red ===")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
