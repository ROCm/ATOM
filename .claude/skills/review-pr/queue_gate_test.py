"""Drive queue_gate.py against a fake GitHub and a fixed clock.

Same shape as watchdog_test.py: the fake replaces only _get/_post, so paging, URLs and which
token posts the comment are the shipping code; the source is read from queue_gate.py rather
than copied, so these checks cannot keep passing after it changes underneath them.

Usage: python3 .claude/skills/review-pr/queue_gate_test.py
"""

import contextlib
import datetime
import http.client
import http.server
import importlib.util
import io
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "queue_gate.py"
OWN_RUN = 111
REPO = "ROCm/ATOM"
NOW = datetime.datetime(2026, 10, 9, 12, 0, 0, tzinfo=datetime.timezone.utc)
# What a case can raise and still be reported as a red check rather than end the run:
# GitHubError, what queue_gate.run degrades on (suite adds it: a mutant that stops catching
# it lets it out), a planted bug's KeyError outside its own case, the fake's AssertionError
# on a request it does not serve, and a TypeError or AttributeError from a mutant that
# breaks a call or a name.
CASE_ERRORS = (
    KeyError,
    AssertionError,
    TypeError,
    AttributeError,
    # What GitHub._request translates into GitHubError: a mutant that stops translating
    # one lets it out, and that is a red check, not the end of the run.
    OSError,
    http.client.HTTPException,
    ValueError,
    RecursionError,
)


def load(src):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))  # queue_gate imports its sibling watchdog
    # The source as given (a mutant's included), imported from a file of its own.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "queue_gate_under_test.py"
        path.write_text(src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def stamp(minutes_ago):
    return (NOW - datetime.timedelta(minutes=minutes_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


class ResettingServer(http.server.HTTPServer):
    """Resets every connection as it arrives (SO_LINGER 0, then close: a TCP RST)."""

    def process_request(self, request, client_address):
        request.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        request.close()


def raw_server(reply, post_reply=b""):
    """A local HTTP server that answers every GET with `reply` and every POST with
    `post_reply`, bytes as they are, then hangs up -- or, for a `reply` of None, resets the
    connection -- the broken exchanges a real network produces, met by the real client.
    """

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the suite's output clean
            pass

        def do_GET(self):
            self.close_connection = True
            self.wfile.write(reply)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.close_connection = True
            self.wfile.write(post_reply)

    cls = ResettingServer if reply is None else http.server.HTTPServer
    srv = cls(("127.0.0.1", 0), Handler)
    # shutdown() waits out one poll: serve_forever's default 0.5 s, met once a case, is
    # most of this suite's time once every mutant reruns every raw case.
    threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    return srv


def http_reply(body):
    return (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        + b"Content-Length: %d\r\n\r\n" % len(body)
        + body
    )


# A run and a job of the shape the client reads (watchdog's RUN_FIELDS, JOB_FIELDS).
GOOD_RUN = {"id": 200, "created_at": stamp(60)}
GOOD_JOB = {
    "name": "review",
    "status": "in_progress",
    "labels": ["self-hosted", "atom-bot"],
}


def shaped(runs, jobs):
    """A 200 reply carrying both lists the gate reads, as given."""
    return http_reply(json.dumps({"workflow_runs": runs, "jobs": jobs}).encode())


# Every way the transport can fail, each as the bytes that produce it.
TRANSPORT_FAILURES = [
    # A TCP reset: ConnectionResetError (an OSError and nothing of http.client's), from the
    # request's send (urllib's URLError) or the reply's read, whichever meets it first.
    ("ConnectionResetError", None),
    # The server hangs up with no answer: http.client's RemoteDisconnected.
    ("RemoteDisconnected", b""),
    # A body shorter than its Content-Length: http.client.IncompleteRead.
    (
        "IncompleteRead",
        b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n" + b'{"workflow_runs": [',
    ),
    # No status line at all: http.client.BadStatusLine.
    ("BadStatusLine", b"garbage\r\n\r\n"),
    ("JSONDecodeError", http_reply(b"<html>not json</html>")),
    # json's parser gives up on a body nested this deep: RecursionError.
    (
        "a body nested deeper than json parses",
        http_reply(b"[" * 100000 + b"]" * 100000),
    ),
    # The rest are replies of another shape, one check each: every other field as the
    # gate reads it (GOOD_RUN, GOOD_JOB), so each case reaches the one check it names.
    *[
        (why, shaped(runs, jobs))
        for why, runs, jobs in (
            (
                "a jobs entry whose status is no string",
                [GOOD_RUN],
                [{**GOOD_JOB, "status": 7}],
            ),
            (
                "a jobs entry whose labels are no list",
                [GOOD_RUN],
                [{**GOOD_JOB, "labels": 7}],
            ),
            (
                "a jobs entry whose labels are a string",
                [GOOD_RUN],
                [{**GOOD_JOB, "labels": "atom-bot"}],
            ),
            ("a jobs entry that is no object", [GOOD_RUN], [7]),
            ("a workflow_runs that is no list", GOOD_RUN, [GOOD_JOB]),
            ("a workflow_runs entry that is no object", [200], [GOOD_JOB]),
            ("a run id that is a string", [{**GOOD_RUN, "id": "200"}], [GOOD_JOB]),
            ("a run id that is a bool", [{**GOOD_RUN, "id": True}], [GOOD_JOB]),
        )
    ],
]

# Ten reviews running: too deep, so the gate refuses and posts the notice.
TEN_RUNNING = http_reply(
    json.dumps(
        {
            "workflow_runs": [
                {"id": 200 + i, "created_at": stamp(60)} for i in range(10)
            ],
            "jobs": [GOOD_JOB],
        }
    ).encode()
)
# The notice created (201), its reply cut short.
CREATED_CUT_SHORT = b"HTTP/1.1 201 Created\r\nContent-Length: 100\r\n\r\n" + b'{"id": '


def drive(mod, scn):
    rec = {
        "posts": [],
        "notices": [],
        "warnings": [],
        "gets": 0,
        "ok": None,
        "verdict": None,
        "slept": 0,
        "passes": 0,
    }

    class Fake(mod.GitHub):
        def _get(self, path):
            rec["gets"] += 1
            u = urllib.parse.urlparse(path)
            q = urllib.parse.parse_qs(u.query)
            if u.path.endswith("/jobs"):
                rid = int(u.path.split("/runs/")[1].split("/")[0])
                return {"jobs": scn.get("jobs", {}).get(rid, [])}
            if "/runs" in u.path:
                runs = scn.get("runs", [])
                if runs == "boom":  # the API being unreadable, not empty
                    raise mod.GitHubError(f"GET {path} -> 500")
                if scn.get("bug"):  # a bug of this code's own, not GitHub's
                    raise KeyError("planted")
                if callable(runs):  # the box changing between the two looks
                    if int(q["page"][0]) == 1:
                        rec["passes"] += 1
                    runs = runs(rec["passes"])
                per, page = int(q["per_page"][0]), int(q["page"][0])
                newest_first = sorted(runs, key=lambda r: -r["id"])
                return {"workflow_runs": newest_first[(page - 1) * per : page * per]}
            raise AssertionError(f"unexpected GET {path}")

        def _post(self, path, body, token):
            rec["posts"].append({"path": path, "body": body["body"], "token": token})
            if scn.get(
                "post_raises"
            ):  # the notice sent, its answer lost on the way back
                raise mod.GitHubError("POST: ConnectionResetError: connection reset")
            self.last_error_detail = scn.get("post_detail", "")
            return scn.get("post_status", 201)

    if "raw" in scn:
        # The real client, all of it, against a socket that answers with these bytes.
        api = mod.GitHub("gh-token", "bot-token")
        server = raw_server(scn["raw"], scn.get("raw_post", b""))
        api.API = f"http://127.0.0.1:{server.server_address[1]}"
    else:
        api, server = Fake("gh-token", "bot-token"), None

    with tempfile.NamedTemporaryFile("w+", suffix=".out", delete=False) as fh:
        out_path = fh.name
    env = {
        "AUTHORIZED": "true",
        "COMMENTER": "dev",
        "PR": "42",
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_RUN_ID": str(OWN_RUN),
        "GITHUB_OUTPUT": out_path,
    }
    env.update(scn.get("env", {}))

    buf = io.StringIO()
    # The login the bot speaks as now is the job's ATOM_BOT_LOGIN (_identity.login).
    saved = os.environ.get("ATOM_BOT_LOGIN")
    os.environ["ATOM_BOT_LOGIN"] = scn.get("bot_login", "aiter-bot")
    try:
        with contextlib.redirect_stdout(buf):
            rec["ok"], rec["verdict"] = mod.run(
                api,
                env,
                now=NOW,
                sleep=lambda s: rec.__setitem__("slept", rec["slept"] + s),
            )
    except KeyError as e:
        if not scn.get("bug"):
            raise
        rec["raised"] = e
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if saved is None:
            os.environ.pop("ATOM_BOT_LOGIN", None)
        else:
            os.environ["ATOM_BOT_LOGIN"] = saved
    for line in buf.getvalue().splitlines():
        if line.startswith("::notice::"):
            rec["notices"].append(line[10:])
        elif line.startswith("::warning::"):
            rec["warnings"].append(line[11:])
    rec["output_file"] = Path(out_path).read_text(encoding="utf-8")
    Path(out_path).unlink(missing_ok=True)
    return rec


REVIEW_RUNNING = [GOOD_JOB]
REVIEW_QUEUED = [{**GOOD_JOB, "status": "queued"}]


def busy(n_running, n_waiting, waited=5):
    """n runs being served, n waiting, all other runs older than ours."""
    runs, jobs = [], {}
    rid = 200
    for _ in range(n_running):
        runs.append({"id": rid, "created_at": stamp(waited + 50)})
        jobs[rid] = REVIEW_RUNNING
        rid += 1
    for _ in range(n_waiting):
        runs.append({"id": rid, "created_at": stamp(waited)})
        jobs[rid] = REVIEW_QUEUED
        rid += 1
    return {"runs": runs, "jobs": jobs}


CASES = [
    (
        "starts at once and says nothing when the box is free",
        busy(0, 0),
        lambda r: [
            (r["ok"] is True, "refused a request with an idle box"),
            (not r["posts"], "commented on a review that starts immediately"),
            ("ok=true" in r["output_file"], "did not tell the workflow to proceed"),
        ],
    ),
    (
        "tells the requester where they are in the queue",
        busy(1, 2),
        lambda r: [
            (r["ok"] is True, "refused a request the box can still take"),
            (len(r["posts"]) == 1, f"posted {len(r['posts'])} comments, want 1"),
            (
                len(r["posts"]) == 1 and "queued behind 3" in r["posts"][0]["body"],
                "did not say how many are ahead: "
                + (r["posts"][0]["body"][:80] if r["posts"] else ""),
            ),
            (
                len(r["posts"]) == 1 and "2.5 h" in r["posts"][0]["body"],
                "did not give an ETA",
            ),
        ],
    ),
    # A queue deeper than the day is the thing that loses requests: GitHub cancels a job that
    # waits 24 h, and the notifier lives inside the job that never ran.
    (
        "refuses rather than accept a queue it cannot work through",
        busy(1, 9),
        lambda r: [
            (
                r["ok"] is False,
                "accepted a request into a queue it cannot work through",
            ),
            ("ok=false" in r["output_file"], "told the workflow to proceed anyway"),
            (
                len(r["posts"]) == 1 and "not queued" in r["posts"][0]["body"],
                "did not tell the requester it was refused",
            ),
            (
                len(r["posts"]) == 1 and "10 deep" in r["posts"][0]["body"],
                "did not say how deep",
            ),
        ],
    ),
    # Nothing moving with work waiting: dead or wedged, indistinguishable from here, same remedy.
    (
        "refuses and pages the owner when nothing is being served",
        busy(0, 3, waited=45),
        lambda r: [
            (r["ok"] is False, "queued a review behind a runner that is not working"),
            (
                len(r["posts"]) == 1 and "@zufayu" in r["posts"][0]["body"],
                "did not page the owner",
            ),
            (
                len(r["posts"]) == 1 and "not queued" in r["posts"][0]["body"],
                "did not say the request was dropped",
            ),
            (r["verdict"] == "no-runner", "verdict was {!r}".format(r["verdict"])),
        ],
    ),
    # One snapshot cannot tell a dead runner from the seconds between one review ending and the
    # next being picked up -- in both, nothing is running and something has been waiting a long
    # time, because it was waiting behind the review that just finished.
    (
        "does not call a box dead while it is between reviews",
        {
            "runs": lambda n: (
                [{"id": 200, "created_at": stamp(55)}]
                if n == 1
                else [
                    {"id": 200, "created_at": stamp(55)},
                    {"id": 201, "created_at": stamp(105)},
                ]
            ),
            "jobs": {200: REVIEW_QUEUED, 201: REVIEW_RUNNING},
        },
        lambda r: [
            (r["verdict"] != "no-runner", "called a healthy box dead during a handoff"),
            (r["ok"] is True, "refused a review because of a handoff gap"),
            (
                not any("@zufayu" in p["body"] for p in r["posts"]),
                "paged the owner over a handoff",
            ),
            (r["slept"] > 0, "decided without looking again"),
        ],
    ),
    # Waiting is normal while someone is being served; only a stalled queue means trouble.
    (
        "does not cry wolf while a review is actually running",
        busy(1, 3, waited=45),
        lambda r: [
            (r["verdict"] != "no-runner", "called a working box dead"),
            (
                not any("@zufayu" in p["body"] for p in r["posts"]),
                "paged the owner over normal queueing",
            ),
        ],
    ),
    (
        "does not count its own run",
        {
            "runs": [{"id": OWN_RUN, "created_at": stamp(1)}],
            "jobs": {OWN_RUN: REVIEW_QUEUED},
        },
        lambda r: [
            (
                r["verdict"] == "idle",
                "counted itself as someone else's review ({!r})".format(r["verdict"]),
            ),
            (not r["posts"], "commented because it saw itself waiting"),
        ],
    ),
    (
        "leaves an unauthorized request alone",
        dict(busy(0, 0), env={"AUTHORIZED": "false"}),
        lambda r: [
            (r["ok"] is False, "let an unauthorized request through"),
            (not r["posts"], "replied to an unauthorized comment"),
            (r["gets"] == 0, "called the API for a request it had already refused"),
        ],
    ),
    # The bot's own cards hold the trigger phrase: a comment by any login it has spoken as
    # (KNOWN, compared as GitHub compares logins) never starts a review, authorized or not.
    *[
        (
            f"refuses a comment by {who}, a login the bot has spoken as",
            dict(busy(1, 2), env={"COMMENTER": who}),
            lambda r: [
                (r["ok"] is False, "let the bot's own comment start a review"),
                ("ok=false" in r["output_file"], "told the workflow to proceed"),
                (not r["posts"], "answered its own comment"),
                (r["gets"] == 0, "called the API for a request it had already refused"),
            ],
        )
        for who in ("aiter-bot", "ROCm-Atom-Bot", "atom-bot")
    ],
    (
        "refuses a comment by the login the bot speaks as now, KNOWN or not",
        dict(busy(0, 0), env={"COMMENTER": "New-Bot"}, bot_login="new-bot"),
        lambda r: [
            (r["ok"] is False, "let the bot's own comment start a review"),
            (not r["posts"], "answered its own comment"),
        ],
    ),
    (
        "refuses a request that names no commenter",
        dict(busy(0, 0), env={"COMMENTER": ""}),
        lambda r: [
            (r["ok"] is False, "took a comment nobody wrote for someone else's"),
            (r["gets"] == 0, "called the API for a request it had already refused"),
        ],
    ),
    # A bug here must not become an outage: the queue check is a courtesy, authorization is not.
    (
        "lets an authorized review through when the queue cannot be measured",
        {"runs": "boom"},
        lambda r: [
            (
                r["ok"] is True,
                "a failure to measure the queue stopped an authorized review",
            ),
            (r["verdict"] == "unmeasured", "verdict was {!r}".format(r["verdict"])),
            (
                any("-> 500" in m for m in r["warnings"]),
                "degraded without naming the cause: {}".format(r["warnings"]),
            ),
            (not r["posts"], "commented about a queue it could not read"),
        ],
    ),
    # The same through the real client: each way the exchange itself can break ends as
    # GitHubError in GitHub._request, and the gate lets the review through, saying why.
    *[
        (
            f"lets an authorized review through when the queue read meets {cause}",
            {"raw": reply},
            lambda r: [
                (r["ok"] is True, "a broken read stopped an authorized review"),
                ("ok=true" in r["output_file"], "did not tell the workflow to proceed"),
                (
                    r["verdict"] == "unmeasured",
                    "verdict was {!r}".format(r["verdict"]),
                ),
                (
                    any("queue check failed" in m for m in r["warnings"]),
                    "degraded in silence: {}".format(r["warnings"]),
                ),
            ],
        )
        for cause, reply in TRANSPORT_FAILURES
    ],
    *[
        (
            f"lets an authorized review through when a waiting run's created_at is {why}",
            {"runs": [{"id": 200, **stamp_field}], "jobs": {200: REVIEW_QUEUED}},
            lambda r: [
                (r["ok"] is True, "an unreadable reply stopped an authorized review"),
                (
                    r["verdict"] == "unmeasured",
                    "verdict was {!r}".format(r["verdict"]),
                ),
            ],
        )
        for why, stamp_field in (
            ("missing", {}),
            ("not GitHub's timestamp", {"created_at": "yesterday"}),
        )
    ],
    # GitHub's failures degrade; this code's own do not: a bug fails the job, loudly, rather
    # than pass every review through unmeasured for as long as nobody reads the warnings.
    (
        "fails the job on a bug of its own rather than degrade",
        dict(busy(0, 0), bug=True),
        lambda r: [
            (
                isinstance(r.get("raised"), KeyError),
                "a bug in the gate was swallowed as a GitHub failure",
            ),
            ("ok=" not in r["output_file"], "wrote a decision for a run that crashed"),
        ],
    ),
    # A repo var is a text box. An unusable value in it must never be more drastic than no value
    # at all -- the watchdog learned this with STUCK_MINUTES, where one made it page about a
    # healthy box. Here a bad one could refuse every review, or stop the bot outright.
    (
        "falls back to the default when a tuning value is unusable",
        dict(busy(0, 0), env={"MAX_WAIT_HOURS": "abc"}),
        lambda r: [
            (r["ok"] is True, "a typo in a repo variable stopped an authorized review"),
            (
                r["verdict"] == "idle",
                "verdict was {!r}, not the normal one".format(r["verdict"]),
            ),
            (
                any("MAX_WAIT_HOURS" in m for m in r["warnings"]),
                "swapped in a default in silence",
            ),
        ],
    ),
    (
        "refuses nothing when a tuning value is zero",
        dict(busy(0, 0), env={"MAX_WAIT_HOURS": "0"}),
        lambda r: [
            (
                r["ok"] is True,
                "a zero in a repo variable refused a review on an idle box",
            ),
            (not r["posts"], "told the requester an idle box was too deep"),
        ],
    ),
    # The queue was measured and the decision made; the notice went out and its answer was
    # lost. The decision stands either way -- the requester may have read it.
    (
        "keeps a queued decision when posting the notice blows up",
        dict(busy(1, 2), post_raises=True),
        lambda r: [
            (
                r["ok"] is True,
                "an error after the queue was read stopped an authorized review",
            ),
            (r["verdict"] == "queued", "verdict was {!r}".format(r["verdict"])),
            (
                any("could not post" in m for m in r["warnings"]),
                "swallowed the failed post",
            ),
        ],
    ),
    # Through the real client: a write reads no reply, so a 201 whose body is cut short is
    # the notice posted -- no failure reported, and the refusal stands.
    (
        "takes a created notice whose reply is cut short as posted",
        {"raw": TEN_RUNNING, "raw_post": CREATED_CUT_SHORT},
        lambda r: [
            (r["verdict"] == "too-deep", "verdict was {!r}".format(r["verdict"])),
            ("ok=false" in r["output_file"], "ran a review it told was not queued"),
            (
                not any("could not post" in m for m in r["warnings"]),
                "reported a notice GitHub created as not posted: {}".format(
                    r["warnings"]
                ),
            ),
        ],
    ),
    (
        "keeps a refusal when its notice landed but the answer was lost",
        dict(busy(1, 9), post_raises=True),
        lambda r: [
            (
                r["ok"] is False and "ok=false" in r["output_file"],
                "ran a review the requester was told was not queued",
            ),
            (r["verdict"] == "too-deep", "verdict was {!r}".format(r["verdict"])),
        ],
    ),
    (
        "still decides when the comment cannot be posted",
        dict(busy(1, 9), env={}, post_status=403),
        lambda r: [
            (any("403" in m for m in r["warnings"]), "swallowed the failed post"),
            (
                r["ok"] is False,
                "a token problem silently turned a refusal into an acceptance",
            ),
        ],
    ),
    (
        "says what GitHub answered when the notice is rejected",
        dict(
            busy(1, 9), post_status=422, post_detail='{"message": "Validation Failed"}'
        ),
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
]

MUTANTS = [
    (
        "the stalled-queue check",
        'if running == 0 and waiting and max(waiting) >= cfg["no_runner_minutes"]:',
        "if False:",
        "refuses and pages the owner when nothing is being served",
    ),
    (
        "looking twice before calling a box dead",
        'if verdict == "no-runner":\n            pause = tunable(env, "RECHECK_SECONDS", RECHECK_SECONDS)',
        'if False:\n            pause = tunable(env, "RECHECK_SECONDS", RECHECK_SECONDS)',
        "does not call a box dead while it is between reviews",
    ),
    (
        "the wait limit",
        'if eta >= cfg["max_wait_minutes"]:',
        "if False:",
        "refuses rather than accept a queue it cannot work through",
    ),
    (
        "skipping its own run",
        'if run["id"] == own_run_id:',
        "if False:",
        "does not count its own run",
    ),
    (
        "refusing the bot's own comments",
        "if not who or _identity.is_self(who):",
        "if not who:",
        "refuses a comment by ROCm-Atom-Bot, a login the bot has spoken as",
    ),
    (
        "refusing the login the bot speaks as now",
        "if not who or _identity.is_self(who):",
        "if not who:",
        "refuses a comment by the login the bot speaks as now, KNOWN or not",
    ),
    (
        "refusing a request with no commenter",
        "if not who or _identity.is_self(who):",
        "if _identity.is_self(who):",
        "refuses a request that names no commenter",
    ),
    (
        "the authorization short-circuit",
        'if (env.get("AUTHORIZED") or "").strip().lower() != "true":',
        "if False:",
        "leaves an unauthorized request alone",
    ),
    (
        "staying quiet when the box is free",
        "if ahead == 0:",
        "if False:",
        "starts at once and says nothing when the box is free",
    ),
    (
        "the degrade-on-error path",
        'except GitHubError as e:\n        print(f"::warning::the queue check',
        'except ZeroDivisionError as e:\n        print(f"::warning::the queue check',
        "lets an authorized review through when the queue cannot be measured",
    ),
    *[
        (
            f"degrading on RuntimeError, not GitHubError ({cause})",
            'except GitHubError as e:\n        print(f"::warning::the queue check',
            'except RuntimeError as e:\n        print(f"::warning::the queue check',
            f"lets an authorized review through when the queue read meets {cause}",
        )
        for cause, _ in TRANSPORT_FAILURES
    ],
    (
        "degrading on everything, a bug of its own included",
        'except GitHubError as e:\n        print(f"::warning::the queue check',
        'except Exception as e:\n        print(f"::warning::the queue check',
        "fails the job on a bug of its own rather than degrade",
    ),
    (
        "letting a lost answer to a refusal's notice run the review",
        '    except GitHubError as e:\n        print(f"::warning::could not post',
        (
            "    except GitHubError as e:\n        return finish(True, 'unmeasured')\n"
            '        print(f"::warning::could not post'
        ),
        "keeps a refusal when its notice landed but the answer was lost",
    ),
    (
        "the fallback for an unusable tuning value",
        "if not math.isfinite(value) or value <= 0:",
        "if False:",
        "falls back to the default when a tuning value is unusable",
    ),
    (
        "GitHub's answer in the rejected-post warning",
        'status, f" -- {detail}" if detail else ""',
        'status, ""',
        "says what GitHub answered when the notice is rejected",
    ),
    (
        "counting a running review as work in progress",
        'if review["status"] == "in_progress":',
        "if False:",
        "does not cry wolf while a review is actually running",
    ),
]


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
    """See watchdog_test.py: main() is where the environment variable names actually land.
    Its GITHUB_OUTPUT is a file of this test's: the step running the suite has one of
    its own, which a test never writes (hostile25 P1)."""
    mod = load(src)
    mod.GitHub = type(
        "Fake",
        (mod.GitHub,),
        {
            "_get": lambda self, path: {"workflow_runs": []},
            "_post": lambda self, *a, **k: 201,
        },
    )
    saved = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "github_output"
        os.environ.update(
            {
                "GH_TOKEN": "t",
                "ATOM_BOT_TOKEN": "b",
                "PR": "42",
                "GITHUB_REPOSITORY": REPO,
                "GITHUB_RUN_ID": str(OWN_RUN),
                "GITHUB_OUTPUT": str(out),
                "AUTHORIZED": "false",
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
        written = out.read_text(encoding="utf-8") if out.exists() else None
    return [
        ("main() runs and returns a status", rc == 0),
        (
            "main() writes its verdict to the GITHUB_OUTPUT it is given",
            written == "ok=false\n",
        ),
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

    print("[queue gate behaviour]")
    for name, err in suite(src).items():
        t(name, err)

    print("[queue gate guards bite]")
    for why, find, repl, breaks in MUTANTS:
        if find not in src:
            t(
                f"breaking {why} is caught",
                f"queue_gate.py no longer contains `{find}`",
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
        for name, good in entry_point(src):
            t(name, None if good else "main() did not wire up")
    except CASE_ERRORS as e:
        t("main() runs", f"threw: {type(e).__name__}: {e}")

    print(f"=== {ok} green / {bad} red ===")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
