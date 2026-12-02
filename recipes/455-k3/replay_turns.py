# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Replay recorded agentic turns to tell length from content in DSpark's
acceptance drop (LLM-Booster #878).

Three categories, from a past run's MLPerf Endpoints ``events.jsonl``:

- ``early``: turns whose request (messages + tools) is small, i.e. early turns,
  short context.
- ``deep``: turns whose request is large, i.e. deep turns, long context.
- ``deep_cut``: the same deep turns with the middle of their history dropped
  (system prompt, first user message, then the newest messages that fit the
  ``early`` size), so they keep a deep turn's content at a short context.

If ``deep_cut`` accepts like ``early``, length explains the drop; if it accepts
like ``deep``, the content does. Acceptance comes from D's ``ATOM_REQUEST_LOG``,
joined on each request's prompt and output tokens.

    python3 replay_turns.py select --events events.jsonl --out turns.jsonl --n 64
    python3 replay_turns.py run --turns turns.jsonl --url http://<ROUTER>:8100 --out manifest.jsonl
    python3 replay_turns.py report --manifest manifest.jsonl --reqlog <D request-log dir>
"""

import argparse
import glob
import json
import os
import random
import statistics
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

ISSUED = b'{"event_type":"sample.issued"'


def request_bytes(messages, tools):
    return len(json.dumps(messages)) + len(json.dumps(tools or []))


def cut_history(messages, tools, limit):
    """System prompt and first user message, then the newest whole exchanges
    that fit ``limit`` bytes. The kept suffix never starts with a tool result,
    so every tool message still follows the assistant call it answers."""
    head = messages[:2]
    budget = limit - request_bytes(head, tools)
    tail = []
    for msg in reversed(messages[2:]):
        size = len(json.dumps(msg))
        if size > budget:
            break
        tail.insert(0, msg)
        budget -= size
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    if not tail or tail[-1] is not messages[-1]:
        return None
    return head + tail


CONV = b'"conversation_id":"'


def scan_issued(path):
    """(offset, line length, conversation id) of every issued turn, without
    parsing the (large) prompts."""
    rows = []
    with open(path, "rb") as fh:
        offset = 0
        for line in fh:
            if line.startswith(ISSUED):
                i = line.find(CONV, 0, 400)
                conv = (
                    line[i + len(CONV) : line.find(b'"', i + len(CONV))]
                    if i >= 0
                    else b""
                )
                rows.append((offset, len(line), conv.decode(errors="replace")))
            offset += len(line)
    return rows


def read_turn(fh, offset):
    fh.seek(offset)
    e = json.loads(fh.readline())
    data = e.get("data") or []
    messages = data[3] if len(data) > 3 else None
    tools = data[4] if len(data) > 4 else None
    return e, messages, tools


def cmd_select(args):
    rng = random.Random(args.seed)
    short_b, long_b = args.short_kb * 1024, args.long_kb * 1024
    rows = scan_issued(args.events)

    # one turn per conversation where possible, so no trajectory dominates
    def spread(cands, n):
        by_conv = {}
        for c in cands:
            by_conv.setdefault(c[2], []).append(c)
        picks = [rng.choice(v) for v in by_conv.values()]
        rng.shuffle(picks)
        return picks[: n * 2]  # spares: a pick can fail the exact size check

    early = spread([r for r in rows if r[1] <= short_b], args.n)
    deep = spread([r for r in rows if r[1] >= long_b], args.n)
    out_rows = {"early": [], "deep": [], "deep_cut": []}
    with open(args.events, "rb") as fh:
        for cat, picks, lo, hi in (
            ("early", early, 0, short_b),
            ("deep", deep, long_b, 1 << 60),
        ):
            for offset, _, _ in picks:
                if len(out_rows[cat]) >= args.n:
                    break
                e, messages, tools = read_turn(fh, offset)
                size = request_bytes(messages or [], tools)
                if not messages or not lo <= size <= hi:
                    continue
                row = {
                    "conv": e.get("conversation_id"),
                    "turn": e.get("turn"),
                    "bytes": size,
                    "messages": messages,
                    "tools": tools,
                }
                out_rows[cat].append(row)
                if cat == "deep":
                    cut = cut_history(messages, tools, short_b)
                    if cut is not None:
                        out_rows["deep_cut"].append(
                            {**row, "messages": cut, "bytes": request_bytes(cut, tools)}
                        )
    with open(args.out, "w") as out:
        for cat, rs in out_rows.items():
            out.writelines(json.dumps({"cat": cat, **r}) + "\n" for r in rs)
            sizes = [r["bytes"] / 1024 for r in rs]
            if sizes:
                print(
                    f"{cat:9s} {len(rs):4d} turns, request {min(sizes):.0f}-{max(sizes):.0f} KB "
                    f"(median {statistics.median(sizes):.0f}), turn index median "
                    f"{statistics.median(r['turn'] or 0 for r in rs):.0f}"
                )


def post(url, body, session):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Session-ID": session},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def cmd_run(args):
    with open(args.turns) as fh:
        rows = [json.loads(line) for line in fh]
    url = args.url.rstrip("/") + "/v1/chat/completions"
    with open(args.out, "w") as out:
        for cat in ("early", "deep", "deep_cut"):
            todo = [r for r in rows if r["cat"] == cat]
            if not todo:
                continue

            def one(r, cat=cat):
                body = {
                    "model": args.model,
                    "messages": r["messages"],
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "stream": False,
                }
                if r.get("tools"):
                    body["tools"] = r["tools"]
                t0 = time.time()
                kind, excerpt = None, None
                try:
                    resp = post(url, body, f"replay-{uuid.uuid4().hex}")
                    usage = resp.get("usage") or {}
                    message = (resp.get("choices") or [{}])[0].get("message") or {}
                    calls = message.get("tool_calls") or []
                    # What the turn generated, to tell content apart: prose,
                    # or a tool call and its arguments.
                    kind = "tool_call" if calls else "text"
                    text = (
                        calls[0].get("function", {}).get("arguments", "")
                        if calls
                        else message.get("content") or ""
                    )
                    excerpt = text[:200]
                    status = "ok"
                except (OSError, ValueError) as error:
                    # One failed request (HTTP error, timeout, bad body) must
                    # not stop the replay; it is recorded and skipped.
                    usage, status = {}, f"error: {error}"
                return {
                    "kind": kind,
                    "excerpt": excerpt,
                    "cat": cat,
                    "conv": r["conv"],
                    "turn": r["turn"],
                    "bytes": r["bytes"],
                    "prompt": usage.get("prompt_tokens"),
                    "out": usage.get("completion_tokens"),
                    "t0": t0,
                    "t1": time.time(),
                    "status": status,
                }

            start = time.time()
            with ThreadPoolExecutor(args.concurrency) as pool:
                results = list(pool.map(one, todo))
            out.writelines(json.dumps(res) + "\n" for res in results)
            ok = sum(r["status"] == "ok" for r in results)
            print(f"{cat:9s} {ok}/{len(results)} ok in {time.time() - start:.0f} s")
            time.sleep(args.gap_s)  # keep the categories apart in D's log


def cmd_report(args):
    with open(args.manifest) as fh:
        sent = [json.loads(line) for line in fh]
    logged = []
    for p in args.reqlog:
        for path in (
            sorted(glob.glob(os.path.join(p, "*.jsonl"))) if os.path.isdir(p) else [p]
        ):
            with open(path) as fh:
                for line in fh:
                    try:
                        logged.append(json.loads(line))
                    except ValueError:
                        pass
    by_prompt = {}
    for r in logged:
        if r.get("drafted"):
            by_prompt.setdefault(r.get("prompt"), []).append(r)
    stats = {}
    for s in sent:
        cands = [
            r
            for r in by_prompt.get(s.get("prompt"), [])
            if s["t0"] - 5 <= r["t"] <= s["t1"] + 5
        ]
        if len(cands) > 1 and s.get("out") is not None:
            cands = sorted(cands, key=lambda r: abs(r.get("out", 0) - s["out"]))[:1]
        if cands:
            stats.setdefault(s["cat"], []).append((s, cands[0]))
    print(
        f"{'category':9s} {'matched':>8} {'context med':>12} {'acc/draft':>10} {'tok/fwd':>8}"
    )
    for cat in ("early", "deep", "deep_cut"):
        pairs = stats.get(cat, [])
        if not pairs:
            continue
        acc = sum(r["accepted"] for _, r in pairs) / sum(r["drafted"] for _, r in pairs)
        tpf = 1 + sum(r["accepted"] for _, r in pairs) / sum(
            r["steps"] for _, r in pairs
        )
        ctx = statistics.median(r["prompt"] for _, r in pairs)
        total = sum(s["cat"] == cat for s in sent)
        print(
            f"{cat:9s} {len(pairs):>4}/{total:<3} {ctx:>12.0f} {acc:>10.3f} {tpf:>8.2f}"
        )
    # The same split by what each turn generated (prose or a tool call): a
    # category whose acceptance follows its mix of the two is a content effect.
    print(f"\n{'category':9s} {'output':>9} {'n':>4} {'acc/draft':>10} {'tok/fwd':>8}")
    for cat in ("early", "deep", "deep_cut"):
        for kind in ("text", "tool_call"):
            pairs = [(s, r) for s, r in stats.get(cat, []) if s.get("kind") == kind]
            if not pairs:
                continue
            acc = sum(r["accepted"] for _, r in pairs) / sum(
                r["drafted"] for _, r in pairs
            )
            tpf = 1 + sum(r["accepted"] for _, r in pairs) / sum(
                r["steps"] for _, r in pairs
            )
            print(f"{cat:9s} {kind:>9} {len(pairs):>4} {acc:>10.3f} {tpf:>8.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--events", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--short-kb", type=int, default=120)
    s.add_argument("--long-kb", type=int, default=280)
    s.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--turns", required=True)
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="moonshotai/Kimi-K3")
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--gap-s", type=float, default=10.0)
    p = sub.add_parser("report")
    p.add_argument("--manifest", required=True)
    p.add_argument("--reqlog", nargs="+", required=True)
    args = ap.parse_args()
    {"select": cmd_select, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
