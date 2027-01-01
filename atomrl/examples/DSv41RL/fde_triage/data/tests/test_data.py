# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The ticket data path on made-up tickets. Run: pytest test_data.py (needs pyarrow, scipy)."""

from __future__ import annotations

import base64
import copy
import json
import re
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE), str(HERE / "example")]

import build
import fake_jira
import fetch
import owners
import prompts
from common import load_config, read_jsonl
from filed_view import filed_view
from mask import Credentials, Masker, people_in

TICKETS = {t["issue"]["key"]: t for t in read_jsonl(HERE / "example/tickets.jsonl")}


def view(key, **kw):
    t = copy.deepcopy(TICKETS[key])
    return filed_view(t["issue"], {"values": t["changelog"]}, **kw)


@pytest.fixture(scope="module")
def site():
    s = fake_jira.server()
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


@pytest.fixture(scope="module")
def saved(site, tmp_path_factory):
    out = tmp_path_factory.mktemp("tickets")
    jira = fetch.Jira(site, "me", "secret", wait=0)
    done = fetch.fetch(jira, list(TICKETS), out, "*all", pause=0)
    assert sorted(done["ok"]) == sorted(TICKETS)
    assert not done["failed"]
    return out


@pytest.fixture(scope="module")
def cfg():
    return load_config(HERE / "example/config.yaml")


def test_fetch_saves_the_whole_history_and_skips_what_is_there(site, saved):
    for key, t in TICKETS.items():
        got = json.loads((saved / key / "changelog.json").read_text())
        assert got["values"] == t["changelog"]
    jira = fetch.Jira(site, "me", "secret", wait=0)
    again = fetch.fetch(jira, list(TICKETS), saved, "*all", pause=0)
    assert len(again["skipped"]) == len(TICKETS)


def test_fetch_reports_a_missing_ticket_and_never_shows_the_token(
    site, tmp_path, capsys
):
    jira = fetch.Jira(site, "me", "secret-token", wait=0)
    done = fetch.fetch(jira, ["DEMO-999"], tmp_path, "*all", pause=0)
    assert done["failed"] == ["DEMO-999"]
    shown = capsys.readouterr()
    coded = base64.b64encode(b"me:secret-token").decode()
    for secret in ("secret-token", coded):
        assert secret not in shown.out + shown.err
    assert not (tmp_path / "DEMO-999/issue.json").exists()


@pytest.fixture
def scripted():
    """A server that gives the next of ``answers`` (code, headers, data) to each request."""
    answers, seen = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            code, head, data = answers.pop(0)
            body = json.dumps(data).encode()
            self.send_response(code)
            for k, v in {"Content-Length": str(len(body)), **head}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    jira = fetch.Jira(f"http://127.0.0.1:{s.server_address[1]}", "me", "t", wait=0)
    yield jira, answers, seen
    s.shutdown()


def test_fetch_follows_no_redirect(scripted, site):
    jira, answers, seen = scripted
    answers.append((302, {"Location": site + "/rest/api/3/issue/DEMO-1"}, {}))
    with pytest.raises(urllib.error.HTTPError):
        jira.issue("DEMO-1", "*all")
    assert len(seen) == 1


def test_fetch_tries_again_when_the_site_is_busy_or_hangs_up(scripted):
    jira, answers, seen = scripted
    answers += [
        (503, {}, {}),
        (200, {"Content-Length": "999"}, {}),
        (200, {}, {"a": 1}),
    ]
    assert jira.issue("DEMO-1", "*all") == {"a": 1}
    assert len(seen) == 3


def test_a_history_that_came_in_part_fails_the_ticket(scripted, tmp_path):
    jira, answers, _ = scripted
    row = {"created": "2025-01-01T00:00:00.000+0000", "items": []}
    answers += [
        (200, {}, {"values": [row], "total": 2}),
        (200, {}, {"values": [row], "total": 2}),
    ]
    assert (
        len(jira.history("DEMO-1")["values"]) == 2
    )  # no "isLast": goes on to the total
    answers += [
        (200, {}, {"values": [row], "total": 2}),
        (200, {}, {"values": [], "total": 2}),
    ]
    with pytest.raises(ValueError, match="1 of 2"):
        jira.history("DEMO-1")
    answers.append((200, {}, {"fields": {}}))
    assert fetch.fetch(jira, ["X-1"], tmp_path, "*all", pause=0)["failed"] == ["X-1"]
    assert not (tmp_path / "X-1/issue.json").exists()


def test_the_title_is_taken_back_to_the_filing_time():
    assert view("DEMO-2")["title"] == "Fan loud after resume from suspend"
    assert "must restore" not in view("DEMO-2")["text"]


ANN = TICKETS["DEMO-1"]["issue"]["fields"]["reporter"]
CHO = TICKETS["DEMO-3"]["issue"]["fields"]["reporter"]


def at(hours, zone="+0000"):
    """A time so many hours after 2025-01-01 09:00 UTC, when the ticket below was filed."""
    day, hour = divmod(9 + hours + int(zone[:3]), 24)
    return f"2025-01-{1 + day:02d}T{hour:02d}:00:00.000{zone}"


def says(text, when, who=ANN, edited=None):
    return {"author": who, "created": when, "updated": edited or when, "body": text}


def changed(field, when, old, new, **ids):
    item = {"field": field, "fromString": old, "toString": new, **ids}
    return {"created": when, "items": [item]}


def text_of(comments=(), changes=(), names=None, **fields):
    base = {
        "summary": "title",
        "description": "now",
        "created": at(0),
        "reporter": ANN,
        "comment": {"comments": list(comments)},
    }
    issue = {"key": "DEMO-50", "fields": {**base, **fields}, "names": names or {}}
    return filed_view(issue, {"values": list(changes)})["text"]


@pytest.mark.parametrize(
    ("comment", "stays"),
    [
        (says("HINT", at(23)), True),
        (says("HINT", at(25)), False),
        (says("HINT", at(1), who=CHO), False),
        (says("HINT", at(1), edited=at(30)), False),
        (says("HINT", at(23, "+0900")), True),
        (says("HINT", at(25, "-0700")), False),
    ],
)
def test_only_early_comments_of_the_reporter_stay(comment, stays):
    assert ("HINT" in text_of([comment])) == stays


def test_only_early_attachments_of_the_reporter_stay():
    files = [
        {"filename": "early.log", "author": ANN, "created": at(1)},
        {"filename": "late.log", "author": ANN, "created": at(30)},
        {"filename": "other.log", "author": CHO, "created": at(1)},
    ]
    text = text_of(attachment=files)
    assert "early.log" in text
    assert "late.log" not in text
    assert "other.log" not in text


def test_text_fields_go_back_to_their_oldest_value():
    changes = [
        changed("description", at(50), "second", "now"),
        changed("description", at(2), "first", "second"),
        changed("environment", at(3), None, "the fixed build"),
    ]
    text = text_of(changes=changes, environment="the fixed build")
    assert "first" in text
    for later in ("second", "now", "fixed build"):
        assert later not in text


def test_the_reporter_is_the_one_who_filed_it():
    move = changed(
        "reporter", at(5), "Ann", "Cho", **{"from": "acc-ann", "to": "acc-cho"}
    )
    comments = [says("BY ANN", at(1)), says("BY CHO", at(1), who=CHO)]
    text = text_of(comments, [move], reporter=CHO)
    assert "BY ANN" in text
    assert "BY CHO" not in text


TABLE = {
    "type": "table",
    "content": [
        {"content": [{"type": "tableHeader", "content": [{"text": "Commit time"}]}]},
        {"content": [{"type": "tableCell", "content": [{"text": at(2)}]}]},
    ],
}


@pytest.mark.parametrize(
    "sign",
    [
        {"changes": [changed("status", at(2), "Open", "Resolved")]},
        {"changes": [changed("resolution", at(2), None, "Fixed")]},
        {"changes": [changed("PRs", at(2), None, "https://x/a/b/pull/7")]},
        {"resolutiondate": at(2)},
        {"customfield_1": at(2), "names": {"customfield_1": "Fix date"}},
        {"customfield_1": TABLE},
        {"attachment": [{"filename": "fix.img", "author": CHO, "created": at(2)}]},
    ],
)
def test_nothing_after_the_first_fix_sign_stays(sign):
    text = text_of([says("BEFORE", at(1)), says("AFTER", at(3))], **sign)
    assert "BEFORE" in text
    assert "AFTER" not in text


def test_a_planned_fix_date_is_no_fix_sign():
    names = {"customfield_1": "Target fix date"}
    text = text_of([says("AFTER", at(3))], names=names, customfield_1=at(2))
    assert "AFTER" in text


def test_links_to_a_fix_are_blanked():
    t = copy.deepcopy(TICKETS["DEMO-3"])
    t["issue"]["fields"]["description"] = "see https://git.example.com/a/b/pull/12 now"
    text = filed_view(t["issue"], {"values": []})["text"]
    assert "pull/12" not in text
    assert "see [link removed: T0] now" in text


def test_the_project_is_the_one_the_ticket_was_filed_in():
    assert view("DEMO-13")["project"] == "INTAKE"
    assert view("DEMO-14")["project"] == "DEMO"


def test_owners(cfg):
    rules = cfg["owners"]
    fix = lambda repo, *files: {
        "area": "memory",
        "fixes": [{"repo": repo, "files": files}],
    }
    assert owners.answer(fix("power", "src/thermal/resume.c"), rules) == ["power"]
    assert owners.answer(fix("power", "src/x/fan_curve.c"), rules) == ["power"]
    assert owners.answer(fix("power", "doc/readme"), rules) == ["boot"]  # by area
    assert owners.answer(fix("NIC-FW"), rules) == ["network"]
    assert owners.answer({"area": "setup"}, rules) == ["boot"]
    both = {"area": "x", "fixes": [{"repo": "platform"}, {"repo": "nic-fw"}]}
    assert owners.answer(both, rules) == ["boot", "network"]
    assert owners.answer(both, {**rules, "never": ["boot"]}) == ["network"]
    shared = [
        {"repos": ["platform", "nic-fw"], "when": ["boot", "network"], "then": ["boot"]}
    ]
    assert owners.answer(both, {**rules, "shared": shared}) == ["boot"]


def test_near_duplicates_need_half_of_the_text():
    near = prompts.Near()
    text = "one two three four five six seven eight nine ten"
    near.add("a", text)
    assert near.find(text + " eleven") == {"a"}
    assert (
        near.find("one two three four five something else entirely here now") == set()
    )


def test_long_text_is_cut():
    text = prompts.evidence("x" * 7000, "y" * 5000)
    assert text.count("x") == prompts.MAX_ITEM
    assert "[... 1000 more characters cut]" in text
    assert text.count("y") == prompts.MAX_LOGS


def test_the_five_most_similar_solved_tickets():
    def row(n, words, resolved):
        text = f"{prompts.FILED}{words}"
        return {"evidence": text, "created": n, "resolved": resolved, "group": n}

    rows = [row(n, " ".join(f"w{i}" for i in range(n)), n + 0.5) for n in range(2, 9)]
    rows += [row(100 + n, f"filler{n} other{n}", None) for n in range(30)]
    rows.append(row(50, " ".join(f"w{i}" for i in range(8)), None))
    usable = [True] * len(rows)
    got = prompts.most_similar(rows, usable)[-1]
    assert [rows[j]["created"] for j in got] == [8, 7, 6, 5, 4]
    usable[6] = False
    nearest = prompts.most_similar(rows, usable)[-1][0]
    assert rows[nearest]["created"] == 7


def test_build(cfg, saved):
    rows, _, summary = build.build(cfg, saved, workers=2)
    by = {r["key"]: r for r in rows}
    out = summary["left out"]
    assert out["rejected, duplicate or not fixed"] == 1  # DEMO-10
    assert out["not a bug"] == 1  # DEMO-11
    assert out["still open"] == 1  # DEMO-12
    assert out["held out"] == 1  # DEMO-9
    assert sorted(by) == sorted(set(TICKETS) - {f"DEMO-{n}" for n in (9, 10, 11, 12)})
    assert by["DEMO-1"]["group"] == by["DEMO-2"]["group"]  # the same fix
    assert by["DEMO-1"]["teams"] == ["power"]
    assert "thermal target 0 (expected 65)" in by["DEMO-1"]["prompt"]
    late = by["DEMO-6"]
    assert any(
        s.startswith("- [DEMO] boot: summary: Boot stops") for s in late["similar"]
    )
    assert not by["DEMO-1"]["similar"]  # nothing was solved before it was filed
    for r in rows:
        assert r["title"]
        assert not any("Example" in p for p in r["prompt"].split("\n"))
        assert "Passw0rd123" not in r["prompt"]
        assert "10.1.2.3" not in r["prompt"]


def test_an_old_ticket_is_quoted_only_when_it_was_solved_before(cfg, saved):
    rows, _, _ = build.build(cfg, saved, mask=False, workers=2)
    by = {r["quote"]: r for r in rows}
    for r in rows:
        for line in r["similar"]:
            assert by[line]["resolved"] < r["created"]
            assert by[line]["group"] != r["group"]


def test_holdout_uses(cfg, saved, tmp_path):
    lines = {
        "DEMO-3": "skip",
        "DEMO-5": "reserved ",
        "DEMO-8": "unquoted",
        "DEMO-4": "blank",
    }
    (tmp_path / "h.tsv").write_text("".join(f"{k}\t{v}\tx\n" for k, v in lines.items()))
    changed = {**cfg, "files": {**cfg["files"], "holdout": tmp_path / "h.tsv"}}
    full, _, _ = build.build({**cfg, "files": {**cfg["files"], "holdout": None}}, saved)
    rows, _, _ = build.build(changed, saved, workers=2)
    keys = [r["key"] for r in rows]
    assert keys == [
        r["key"] for r in full if r["key"] not in ("DEMO-3", "DEMO-5", "DEMO-8")
    ]
    blank = rows[keys.index("DEMO-4")]
    assert blank["prompt"] == build.BLANK_PROMPT
    assert blank["teams"] == []
    quoted = "\n".join(s for r in rows for s in r.get("similar", ()))
    assert "no carrier on port 2 until the cable" not in quoted


@pytest.mark.parametrize("line", ["DEMO-3\treserve\tx", "DEMO-3\tReserved", "DEMO-3"])
def test_an_unknown_use_stops_the_build(line, tmp_path):
    (tmp_path / "h.tsv").write_text(f"# ticket\tuse\n{line}\n")
    with pytest.raises(SystemExit, match="h.tsv:2"):
        build.read_holdout(tmp_path / "h.tsv")


def copied(saved, tmp_path, new, old, link=None):
    """The saved tickets plus NEW, a copy of OLD."""
    for d in saved.iterdir():
        (tmp_path / d.name).symlink_to(d)
    d = tmp_path / new
    d.mkdir()
    issue = json.loads((saved / old / "issue.json").read_text())
    issue["key"], issue["fields"]["issuelinks"] = new, []
    (d / "issue.json").write_text(json.dumps(issue))
    (d / "changelog.json").write_text((saved / old / "changelog.json").read_text())
    return tmp_path


@pytest.mark.parametrize(
    "new", ["DEMO-70", "DEMO-90"]
)  # before and after DEMO-8 in order
def test_a_copy_of_a_reserved_ticket_is_left_out(cfg, saved, tmp_path, new):
    tickets = copied(saved, tmp_path, new, "DEMO-8")
    records = cfg["files"]["records"].read_text() + json.dumps(
        {"key": new, "area": "thermal"}
    )
    (tmp_path / "r.jsonl").write_text(records)
    (tmp_path / "h.tsv").write_text("DEMO-8\treserved\tx\n")
    files = {
        **cfg["files"],
        "records": tmp_path / "r.jsonl",
        "holdout": tmp_path / "h.tsv",
    }
    rows, _, summary = build.build({**cfg, "files": files}, tickets, workers=2)
    assert not {"DEMO-8", new} & {r["key"] for r in rows}
    assert summary["left out"]["repeats a reserved ticket"] == 1
    # without the hold-out list both stay, in one group
    rows, _, _ = build.build(
        {**cfg, "files": {**files, "holdout": None}}, tickets, workers=2
    )
    groups = {r["key"]: r["group"] for r in rows}
    assert groups["DEMO-8"] == groups[new]


def test_a_copy_with_a_fix_record_is_reported(cfg, saved, tmp_path):
    tickets = copied(saved, tmp_path, "DEMO-70", "DEMO-8")
    fix = {"key": "DEMO-70", "area": "x", "fixes": [{"repo": "platform"}]}
    (tmp_path / "r.jsonl").write_text(
        cfg["files"]["records"].read_text() + json.dumps(fix)
    )
    (tmp_path / "h.tsv").write_text("DEMO-8\treserved\tx\n")
    files = {
        **cfg["files"],
        "records": tmp_path / "r.jsonl",
        "holdout": tmp_path / "h.tsv",
    }
    rows, _, summary = build.build({**cfg, "files": files}, tickets, workers=2)
    assert "DEMO-70" in [r["key"] for r in rows]
    assert next(v for k, v in summary.items() if k.startswith("kept although")) == [
        "DEMO-70"
    ]


def test_a_linked_duplicate_of_a_reserved_ticket_is_left_out(cfg, saved, tmp_path):
    (tmp_path / "h.tsv").write_text("DEMO-1\treserved\tx\n")
    filters = {
        **cfg["filters"],
        "bad_outcome": "reject",
    }  # lets the duplicate DEMO-10 in
    files = {**cfg["files"], "holdout": tmp_path / "h.tsv"}
    rows, _, _ = build.build({**cfg, "files": files, "filters": filters}, saved)
    assert "DEMO-10" not in [r["key"] for r in rows]


def test_tickets_without_a_fix_record(cfg, saved):
    d = {"key": "DEMO-1", "area": "thermal"}
    assert "lid is closed" not in build.load_ticket(d, saved)["text"]
    d["fixes"] = [{"repo": "power"}]
    assert "lid is closed" in build.load_ticket(d, saved)["text"]
    rules = {**cfg["filters"], "min_chars": 10_000}
    _, _, summary = build.build({**cfg, "filters": rules}, saved, workers=2)
    assert summary["left out"]["too short"] == 7


def test_order_and_masked_titles(cfg, saved, tmp_path):
    tickets = copied(saved, tmp_path, "DEMO-20", "DEMO-9")
    issue = json.loads((tickets / "DEMO-20/issue.json").read_text())
    issue["fields"]["summary"] = "Ann Example sees no link"
    (tickets / "DEMO-20/issue.json").write_text(json.dumps(issue))
    fix = {"key": "DEMO-20", "area": "x", "fixes": [{"repo": "nic-fw"}]}
    old = cfg["files"]["records"].read_text()
    (tmp_path / "r.jsonl").write_text(json.dumps(fix) + "\n" + old)
    files = {**cfg["files"], "records": tmp_path / "r.jsonl"}
    rows, _, _ = build.build({**cfg, "files": files}, tickets, workers=2)
    keys = [r["key"] for r in rows]
    assert keys[:5] == [f"DEMO-{n}" for n in (1, 2, 3, 5, 20)]  # by number, not as text
    assert "first report):\n[NAME] sees no link" in rows[4]["prompt"]


def test_a_team_that_is_no_candidate_is_left_out(cfg, saved):
    fewer = {**cfg, "candidates": ["boot", "power"]}
    rows, _, summary = build.build(fewer, saved, workers=2)
    assert all(set(r["teams"]) <= {"boot", "power"} for r in rows)
    assert summary["left out"]["team not a candidate"] == 4


def test_written_file(cfg, saved, tmp_path):
    import pyarrow.parquet as pq

    rows, _, _ = build.build(cfg, saved, workers=2)
    build.write(rows, cfg["candidates"], tmp_path, "train")
    got = pq.read_table(tmp_path / "train.parquet").to_pylist()
    assert [r["extra_info"]["index"] for r in got] == list(range(len(rows)))
    truth = json.loads(got[0]["reward_model"]["ground_truth"])
    assert truth == {"owners": ["power"], "candidates": ["boot", "network", "power"]}
    assert "DEMO-1" not in json.dumps(got[0]["extra_info"])


@pytest.mark.parametrize(
    "text",
    [
        "curl -k -u root:S3cretPw! https://x",
        "ipmitool -I lanplus -H h -U admin -P S3cretPw!",
        "password: S3cretPw!",
        '{"Password": "S3cretPw!"}',
        "sshpass -p S3cretPw! ssh me",
        "https://me:S3cretPw!@host/",
    ],
)
def test_credentials(text):
    c = Credentials({})
    c.learn(text)
    assert "S3cretPw!" not in c.hide(text)
    assert "S3cretPw!" not in c.hide("later just S3cretPw! alone")


def test_a_private_key_goes_as_a_whole():
    key = "-----BEGIN RSA PRIVATE KEY-----\nMIIEabc+/=\nQUJD\n-----END RSA PRIVATE KEY-----"
    c = Credentials({})
    assert c.hide(f"a {key} b") == "a [REDACTED-CREDENTIAL] b"
    assert "QUJD" not in c.hide("a " + key[:55])


def test_names_of_every_spelling():
    people = [
        "Jos\u00e9 Garc\u00eda",
        "M\u00fcller, J\u00fcrgen",
        "Jean-Luc Picard",
        "Pat O'Brien",
    ]
    m = Masker({}, [(p, "") for p in people], [])
    for text in (
        *people,
        "J\u00fcrgen M\u00fcller",
        "Garc\u00eda",
        "Picard",
        "Jean-Luc",
        "O'Brien",
    ):
        left = m(f"ask {text} about it")
        assert left.startswith("ask [NAME")
        assert left.endswith(" about it")
        assert not set(re.findall(r"[^\W\d_]{3,}", left)) - {"ask", "NAME", "about"}


def test_the_test_file(cfg, saved, tmp_path):
    (tmp_path / "h.tsv").write_text(
        "DEMO-9\ttest\tx\nDEMO-14\ttest\tx\nDEMO-8\tblank\n"
    )
    files = {**cfg["files"], "holdout": tmp_path / "h.tsv"}
    rows, test, summary = build.build({**cfg, "files": files}, saved, mask=False)
    assert [r["key"] for r in test] == ["DEMO-14", "DEMO-9"]
    assert summary["test rows"] == 2
    trained = {r["key"]: r["quote"] for r in rows if r["teams"]}
    assert not {"DEMO-9", "DEMO-14"} & set(trained)
    for r in test:
        assert r["teams"] == ["network"]
        assert r["similar"]
        assert "first report):" in r["prompt"]
    quoted = {q for r in (*rows, *test) for q in r.get("similar", ())}
    assert quoted <= set(trained.values())  # only from training rows


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["build.py", *map(str, args)])
    build.main()


def test_main_writes_both_files(cfg, saved, tmp_path, monkeypatch):
    import pyarrow.parquet as pq
    import yaml

    (tmp_path / "h.tsv").write_text("DEMO-9\ttest\nDEMO-7\treserved\nDEMO-4\tblank\n")
    files = {k: str(v) for k, v in cfg["files"].items()}
    files["holdout"] = str(tmp_path / "h.tsv")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({**cfg, "files": files}))
    args = ("--config", tmp_path / "c.yaml", "--tickets", saved, "--workers", 2)
    run_main(monkeypatch, *args, "--out", tmp_path / "a")
    run_main(monkeypatch, *args, "--out", tmp_path / "b", "--no-mask")
    test = pq.read_table(tmp_path / "a/test.parquet").to_pylist()
    assert len(test) == 1
    assert (tmp_path / "a/test_keys.tsv").read_text() == "0\tDEMO-9\n"
    keys = (tmp_path / "a/train_keys.tsv").read_text().split("\n")
    assert keys[1] == "1\tDEMO-2"
    assert not any("DEMO-7" in k or "DEMO-9" in k for k in keys)
    masked, whole = (
        pq.read_table(tmp_path / f"{d}/train.parquet").to_pylist()[0]["prompt"][0][
            "content"
        ]
        for d in "ab"
    )
    assert "Ann Example" not in masked
    assert "Ann Example" in whole
    summary = json.loads((tmp_path / "a/summary.json").read_text())
    assert summary["test rows"] == 1
    assert summary["blank rows"] == 1


def test_a_wrong_tickets_folder_stops_main(tmp_path, monkeypatch):
    args = ("--config", HERE / "example/config.yaml", "--tickets", tmp_path / "none")
    with pytest.raises(SystemExit, match="no training row.*no saved copy"):
        run_main(monkeypatch, *args, "--workers", 2, "--out", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_test_row_is_masked_and_quotes_only_what_was_solved(cfg, saved, tmp_path):
    tickets = copied(saved, tmp_path, "DEMO-21", "DEMO-4")  # the same report as DEMO-4
    issue = json.loads((tickets / "DEMO-21/issue.json").read_text())
    late = "Ann Example, Serial Number: QX12345678. QX12345678 was swapped."
    issue["fields"]["description"]["content"].append({"type": "text", "text": late})
    issue["fields"]["created"] = "2025-01-25T09:00:00.000+0000"
    (tickets / "DEMO-21/issue.json").write_text(json.dumps(issue))
    fix = {
        "key": "DEMO-4",
        "area": "network",
        "fixes": [{"repo": "nic-fw", "sha": "1234567"}],
    }
    old = [
        x for x in cfg["files"]["records"].read_text().split("\n") if "DEMO-4" not in x
    ]
    more = [json.dumps(fix), json.dumps({"key": "DEMO-21", "area": "network"})]
    (tmp_path / "r.jsonl").write_text("\n".join(more + old))
    (tmp_path / "h.tsv").write_text("DEMO-21\ttest\nDEMO-3\tblank\nDEMO-5\treserved\n")
    files = {
        **cfg["files"],
        "records": tmp_path / "r.jsonl",
        "holdout": tmp_path / "h.tsv",
    }
    rows, test, summary = build.build({**cfg, "files": files}, tickets, workers=2)
    assert [r["key"] for r in test] == ["DEMO-21"]  # a reserved ticket is not written
    for gone in ("Ann Example", "QX12345678"):
        assert gone not in test[0]["prompt"]
    by = {r["quote"]: r for r in rows}
    quoted = [by[q] for q in test[0]["similar"] if q in by]
    assert quoted
    assert all(r["resolved"] < test[0]["created"] for r in quoted)
    assert not {"DEMO-4", "DEMO-3"} & {
        r["key"] for r in quoted
    }  # its copy; the blank one
    assert next(v for k, v in summary.items() if k.startswith("kept although")) == [
        "DEMO-4"
    ]


def test_a_ticket_fixed_by_the_same_commit_is_reported(cfg, saved, tmp_path):
    (tmp_path / "h.tsv").write_text("DEMO-2\treserved\nDEMO-99\ttest\nDEMO-12\ttest\n")
    files = {**cfg["files"], "holdout": tmp_path / "h.tsv"}
    _, test, summary = build.build({**cfg, "files": files}, saved, workers=2)
    assert next(v for k, v in summary.items() if k.startswith("kept although")) == [
        "DEMO-1"
    ]
    lost = next(v for k, v in summary.items() if k.startswith("held out but"))
    assert lost == ["DEMO-12", "DEMO-99"]
    assert test == []


def test_a_ticket_listed_twice_stops_the_build(cfg, saved, tmp_path):
    (tmp_path / "r.jsonl").write_text(cfg["files"]["records"].read_text() * 2)
    files = {**cfg["files"], "records": tmp_path / "r.jsonl"}
    with pytest.raises(SystemExit, match="listed twice"):
        build.build({**cfg, "files": files}, saved, workers=2)


def test_masking_that_depends_on_the_data():
    app = {"displayName": "Link Helper", "accountType": "app"}
    assert people_in([{"author": app}, {"author": {"displayName": "Ann Example"}}]) == {
        ("Ann Example", "")
    }
    many = [f"Serial Number: QZ12X345678 in ticket {n}" for n in range(12)]
    m = Masker(
        {"tickets": [r"\b(case) (\d{6})"], "name_forms": [r"(?<=asked )Will\b"]},
        [("Will Stone", "")],
        many,
        projects=["AB"],
    )
    for text, want in {
        "QZ12X345678 is a part": None,
        "see build.lab.example.com": "see [HOST]",
        "in /home/someone/x": "in /home/[USER]/x",
        "case 123456 and ab-7": "case-[N] and ab-[N]",
        "thanks will do, thanks Will": "thanks will do, thanks [NAME]",
        "Will Stone K. said so": "[NAME] said so",
        "asked Will, and it will": "asked [NAME], and it will",
        "/home/ubuntu/x syslogd@lab-x": "/home/ubuntu/x syslogd@[HOST]",
    }.items():
        assert m(text) == (want or text)


def test_mask_numbers_and_addresses():
    people = [("Marcello Quintanova", "x@example.com"), ("Will Granite", "")]
    words = ["it will be granite"] * 3
    logs = ["Serial Number: QX12345678 seen", *words]
    m = Masker({}, people, logs)
    for text, want in {
        "ip 10-12-3-4, 192.168.4 and 10.1.2.3": "ip [IP], [IP] and [IP]",
        "version 10.1.0 or 10.2.0a2026, v10.1.2.3": None,
        "MAC: a0b1c2d3e4f5": "MAC: [MAC]",
        "MAC a0b1c2d3e4f5\na0b1c2d3e4f6": "MAC [MAC]\n[MAC]",
        "a0b1c2d3e4f5 is no address here": None,
        "key /" + "aB3" * 20 + "/x": "key /[REDACTED-CREDENTIAL]/x",
        "QX12345678 failed": "[SN] failed",
        "ask marquint or marquint_x": "ask [NAME] or [NAME]_x",
        "Hi Granite, it is granite": "Hi [NAME], it is granite",
        '"Members@odata.count": 3, x@1.service, bridge@usb-a.service': None,
        "SHA-256 and ABC-123": None,
        r"see \\server\share\x but not \\Source\\Pkg": r"see [SHARE] but not \\Source\\Pkg",
    }.items():
        assert m(text) == (want or text)
    title, text, similar = m.row(
        "DEMO-4321 again", "like 4321, not 1234", ["- [D] t: 4321"]
    )
    assert (title, text, similar) == (
        "DEMO-[N] again",
        "like [N], not 1234",
        ["- [D] t: [N]"],
    )
    assert m.row("x", "4321", [])[1] == "4321"  # only the numbers of this prompt
    text = (
        "https://x.example.com/browse/AB-5678, 5678, Rack: G12, moved G12, AB-9999/8888"
    )
    assert (
        m.row("", text, [])[1]
        == "[LINK], [N], Rack: [HOST], moved [HOST], AB-9999/8888"
    )
    assert m.row("", "G12 and ABC-9999/8888", [])[1] == "G12 and ABC-[N]/[N]"


def test_placeholders_are_no_credentials():
    text = "password: <password> or -u root:$PASS https://x, password is required"
    assert Credentials({}).hide(text) == text


def test_mask():
    people = [
        ("Example, Ann", "ann.example@example.com"),
        ("Will Stone", "wstone@example.com"),
    ]
    usual = ["it will boot", "it will stop", "it will hang"]
    m = Masker({"hosts": [r"\blab-\d+"], "serials": ["ZX9[0-9]{5}"]}, people, usual)
    text = (
        "Ann saw it, Will Stone too (wstone, ann.example@example.com). It will boot from RAM. "
        "root@lab-12:~# ssh 192.168.4.7, a0:b1:c2:d3:e4:f5, DEMO-1234, ZX900001, "
        "https://bmc.example.com/redfish/v1/Systems and https://wiki.example.com/x."
    )
    got = m(text)
    assert got.count("[EMAIL]") == 1
    for gone in (
        "Ann",
        "Stone",
        "wstone",
        "lab-12",
        "192.168",
        "a0:b1",
        "1234",
        "ZX9",
        "wiki",
    ):
        assert gone not in got
    for stays in (
        "It will boot from RAM",
        "root@[HOST]",
        "/redfish/v1/Systems",
        "DEMO-[N]",
    ):
        assert stays in got
    assert (
        m.quote("- [DEMO] Ann-team: Ann saw it") == "- [DEMO] Ann-team: [NAME] saw it"
    )
