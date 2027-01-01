# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Build the training file from the downloaded tickets.

    python3 build.py --config config.yaml --tickets tickets/ --out out/

Steps: take each listed ticket back to its filing time, find the team that owned the fix, leave out
tickets that are open, rejected, not bugs, too short, held out for evaluation or repeating one
that is, group near duplicates, add the five most similar tickets that were already solved, write the
prompts. ``--no-mask`` keeps names, addresses and ticket numbers (for a comparison on the machine
that holds the tickets; do not share that file).

Output: ``train.parquet`` (prompt, accepted teams, candidates) and, when the hold-out list marks
tickets ``test``, ``test.parquet`` with the same columns; ``*_keys.tsv`` (row number to ticket) and
``summary.json`` (counts, reasons, tickets to look at), both private: they hold ticket numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import owners
import prompts
from common import load_config, one_line, read_json, read_jsonl
from filed_view import filed_view
from mask import Credentials, Masker, people_in

SAME = re.compile(r"clon|duplicat|split", re.IGNORECASE)
# What the hold-out list may say of a ticket. Rows are drawn by number in training, so taking one
# ticket out later would change every batch; "blank" avoids that.
SKIP = "skip"  # never read
RESERVED = "reserved"  # kept for evaluation: left out, and so is what repeats it
TEST = "test"  # the same, and its prompt goes to test.parquet
UNQUOTED = "unquoted"  # left out after the word weights were counted
BLANK = "blank"  # the same, but its row stays, without text and without an answer
USES = (SKIP, RESERVED, TEST, UNQUOTED, BLANK)
BLANK_PROMPT = "(left out: not for training)"


def load_ticket(record, tickets, comments_need_fix=True):
    """The filed view of one record plus what the filters need, or None without a copy."""
    d = Path(tickets) / record["key"]
    if not (d / "issue.json").is_file() or not (d / "changelog.json").is_file():
        return None
    issue, history = read_json(d / "issue.json"), read_json(d / "changelog.json")
    f, strong = issue["fields"], bool(record.get("fixes"))
    # early comments of the reporter often name the cause; they are kept only where the
    # answer does not depend on a person's filing, that is where a fix is on record
    view = filed_view(issue, history, comments=strong or not comments_need_fix)
    links, same = set(), set()
    for link in f.get("issuelinks") or []:
        kind = json.dumps(link.get("type") or {})
        for side in ("inwardIssue", "outwardIssue"):
            other = (link.get(side) or {}).get("key")
            if other:
                links.add(other)
                if SAME.search(kind):
                    same.add(other)
    name = lambda k: (f.get(k) or {}).get("name") or ""
    return {
        **view,
        "key": record["key"],
        "strong": strong,
        "same": same,
        "outcome": f"{name('status')} {name('resolution')}",
        "status": name("status"),
        "type": name("issuetype"),
        "people": people_in([issue, history]),
    }


def why_not(t, rules):
    """Why a ticket without a fix record is not used, or None."""
    if re.search(rules["bad_outcome"], t["outcome"], re.IGNORECASE):
        return "rejected, duplicate or not fixed"
    if t["status"] not in rules["closed"]:
        return "still open"
    if t["type"] in rules["not_bugs"]:
        return "not a bug"
    if len(t["text"]) < rules["min_chars"]:
        return "too short"
    return None


def number(key):
    a, b = key.rsplit("-", 1)
    return a, int(b)


def same_fix(records):
    """Pairs of tickets fixed by the same commit."""
    seen, out = {}, []
    for r in records:
        for f in r.get("fixes") or []:
            if f.get("sha"):
                k = (f["repo"].lower(), f["sha"][:7].lower())
                out += [(seen[k], r["key"])] if k in seen else []
                seen.setdefault(k, r["key"])
    return out


def read_holdout(path):
    """{ticket: use}; stops at a line it does not understand, which would train on the ticket."""
    out = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        key, use = ([x.strip() for x in line.split("\t")] + [""])[:2]
        if use not in USES:
            raise SystemExit(f"{path}:{n}: {use!r} is none of {', '.join(USES)}")
        out[key] = use
    return out


def group(rows, reserved, pairs, listed):
    """(rows with a group, number left out, tickets to look at)

    Tickets with a fix record come first and are grouped by shared fixes and links. The others are
    then taken one by one: one that repeats a reserved ticket is left out, one near a kept ticket
    joins its group. A ticket with a fix record that repeats a reserved one is only reported.
    ``listed``: every ticket with a fix record, also those without a copy, as they can link two others.
    """
    listed = set(listed)
    strong = [r for r in rows if r["strong"]]
    weak = sorted((r for r in rows if not r["strong"]), key=lambda r: r["key"])
    pairs = pairs + [(r["key"], o) for r in strong for o in r["same"]]
    groups = prompts.joined(sorted(listed), pairs)
    near, back = prompts.Near(), {}
    text = lambda r: r["title"] + " " + r["text"]
    for r in strong:
        r["group"] = groups[r["key"]]
        near.add(r["key"], text(r))
        for o in r["same"]:
            back.setdefault(o, set()).add(r["key"])

    def repeats(r):
        return near.find(text(r)) | r["same"] | back.get(r["key"], set())

    def join(r, found):
        """Put R into the group of a ticket it repeats, one without a fix record first."""
        known = sorted(k for k in found if k in groups)
        known.sort(key=lambda k: k in listed)
        r["group"] = groups[known[0]] if known else r["key"]
        groups[r["key"]] = r["group"]

    for r in weak:
        if r["key"] in reserved:
            join(r, repeats(r))
            near.add(r["key"], text(r))
            for o in r["same"]:
                back.setdefault(o, set()).add(r["key"])
    held = {groups[k] for k in reserved if k in groups}
    look = [
        r["key"]
        for r in strong
        if r["key"] not in reserved and (r["group"] in held or repeats(r) & reserved)
    ]
    out, dropped = list(strong), 0
    for r in weak:
        if r["key"] not in reserved:
            found = repeats(r)
            if found & reserved:
                dropped += 1
                continue
            join(r, found)
            near.add(r["key"], text(r))
        out.append(r)
    return out, dropped, look


def build(cfg, tickets, mask=True, workers=8):
    """(training rows, test rows, summary)"""
    files, rules, candidates = cfg["files"], cfg["filters"], cfg["candidates"]
    covers = dict(
        x.split(": ", 1) for x in files["teams"].read_text().strip().split("\n")
    )
    covers = {t: covers[t].strip() for t in candidates}
    hold = read_holdout(files["holdout"]) if files.get("holdout") else {}
    logs = {}
    if files.get("logs"):
        logs = {r["key"]: r["text"] for r in read_jsonl(files["logs"])}
    records = read_jsonl(files["records"])
    twice = [k for k, n in Counter(r["key"] for r in records).items() if n > 1]
    if twice:
        raise SystemExit(f"{files['records']}: listed twice: {', '.join(twice[:5])}")
    records = [r for r in records if hold.get(r["key"]) != SKIP]
    why = Counter()
    with ProcessPoolExecutor(workers) as pool:
        loaded = list(
            pool.map(partial(load_ticket, tickets=tickets), records, chunksize=16)
        )
    creds, rows = Credentials(cfg.get("mask") or {}), []
    for r, t in zip(records, loaded):
        if t is None:
            why["no saved copy"] += 1
            continue
        t["teams"] = owners.answer(r, cfg["owners"])
        no = None if t["strong"] else why_not(t, rules)
        if not no and (not t["teams"] or not set(t["teams"]) <= set(candidates)):
            no = "team not a candidate"
        if no:
            why[no] += 1
            continue
        if t["strong"]:
            t["title"] = one_line(t["title"])
        t["evidence"] = prompts.evidence(t["text"], logs.get(r["key"], ""))
        creds.learn(t["title"])
        creds.learn(t["evidence"])
        rows.append(t)
    rows.sort(
        key=lambda r: (
            not r["strong"],
            number(r["key"]) if r["strong"] else (r["key"], 0),
        )
    )
    listed = [r["key"] for r in records if r.get("fixes")]
    reserved = {k for k, use in hold.items() if use in (RESERVED, TEST)}
    rows, dropped, look = group(rows, reserved, same_fix(records), listed)
    why["repeats a reserved ticket"] = dropped
    for r in rows:
        r["title"], r["evidence"] = creds.hide(r["title"]), creds.hide(r["evidence"])
    out = [r for r in rows if r["key"] not in reserved]
    why["held out"] = len(rows) - len(out)
    use = [hold.get(r["key"]) not in (UNQUOTED, BLANK) for r in out]
    found = prompts.most_similar(out, use)
    hide = None
    if mask:
        people = [p for t in loaded if t for p in t["people"]]
        kept = {r["key"] for r in out}
        hide = Masker(
            cfg.get("mask") or {},
            people,
            [r["evidence"] for r in out],
            [r["evidence"] for r in rows if r["key"] not in kept],
            {r["key"].rsplit("-", 1)[0] for r in records},
        )
    for r in out:
        r["quote"] = prompts.quote(r)

    def finish(r, idx):
        row = {**r, "similar": [out[j]["quote"] for j in idx]}
        if hide:
            parts = hide.row(row["title"], row["evidence"], row["similar"])
            row["title"], row["evidence"], row["similar"] = parts
        row["prompt"] = prompts.prompt(row, covers)
        return row

    done = []
    for r, ok, idx in zip(out, use, found):
        if ok:
            done.append(finish(r, idx))
            continue
        why["not for training"] += 1
        if hold[r["key"]] == BLANK:
            done.append({**r, "prompt": BLANK_PROMPT, "teams": []})
    test = [r for r in rows if hold.get(r["key"]) == TEST]
    if test:
        found = prompts.most_similar(out, use, test)
        test = [finish(r, idx) for r, idx in zip(test, found)]
    summary = {
        "records": len(records),
        "left out": dict(why),
        "kept although near a reserved ticket (has a fix record)": [
            k for k in look if hold.get(k) != BLANK
        ],
        "held out but not compared (filtered out, no copy or not listed)": sorted(
            reserved - {r["key"] for r in rows}
        ),
        "rows": len(done),
        "test rows": len(test),
        "blank rows": sum(not r["teams"] for r in done),
        "with a fix record": sum(r["strong"] for r in done),
        "teams": dict(Counter(r["teams"][0] for r in done if r["teams"]).most_common()),
    }
    if hide:
        summary["masked"] = dict(hide.count)
    return done, test, summary


def write(rows, candidates, out, name):
    """``name``.parquet and ``name``_keys.tsv"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    groups, table = {}, []
    for n, r in enumerate(rows):
        g = groups.setdefault(r["group"], len(groups) + 1)
        truth = json.dumps({"owners": r["teams"], "candidates": candidates})
        table.append(
            {
                "data_source": "ticket_triage",
                "prompt": [{"content": r["prompt"], "role": "user"}],
                "ability": "TICKET_TRIAGE",
                "reward_model": {"ground_truth": truth, "style": "rule"},
                "extra_info": {"index": n, "group": f"G{g:05d}"},
            }
        )
    pq.write_table(pa.Table.from_pylist(table), out / f"{name}.parquet")
    keys = "".join(f"{n}\t{r['key']}\n" for n, r in enumerate(rows))
    (out / f"{name}_keys.tsv").write_text(keys)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--tickets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-mask", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    os.umask(0o077)
    cfg = load_config(a.config)
    rows, test, summary = build(cfg, a.tickets, not a.no_mask, a.workers)
    if not rows:
        raise SystemExit(
            f"{a.tickets}: no training row, nothing written; left out: {summary['left out']}"
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write(rows, cfg["candidates"], out, "train")
    if test:
        write(test, cfg["candidates"], out, "test")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
