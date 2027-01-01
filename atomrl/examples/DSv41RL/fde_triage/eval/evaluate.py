# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ask a served model every test ticket and score its first choice.

  python3 evaluate.py TEST.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl [--samples 8]
  python3 evaluate.py TEST.parquet --score answers.jsonl [--keep keep.txt] [--weights weights.json]

The file has the training file's columns (../data/FORMAT.md). Each ticket is asked --samples times, with
the prompt formatted by the server's chat template at the training's reasoning effort. An answer is right when
the first entry of the JSON's "ranking" is one of the right teams; an answer cut before its JSON is wrong.

Reported: the accuracy of one answer, averaged over a ticket's answers, then over the tickets, each
with its weight when --weights gives {index: weight} (a sampled test set weighted back to the real mix).
--keep names the tickets to count, one extra_info.index a line; the others are left out for every model.
The standard error is over tickets. Answers hold ticket text: keep the file where the tickets are.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def first_object(text: str) -> dict | None:
    """The first JSON object of a reply, one in a fenced block before others."""
    decoder = json.JSONDecoder()
    m = BLOCK.search(text)
    starts = [m.start(1)] if m else []
    for at in (*starts, *(i for i, c in enumerate(text) if c == "{")):
        try:
            found, _ = decoder.raw_decode(text, at)
        except ValueError:
            continue
        if isinstance(found, dict):
            return found
    return None


def first_choice(reply: str | None) -> str | None:
    """The team a reply puts first, in lower case; None when it names none."""
    ranking = (first_object(reply or "") or {}).get("ranking")
    ranking = [ranking] if isinstance(ranking, str) else ranking
    if not isinstance(ranking, list):
        return None
    names = [str(x).strip().lower() for x in ranking if str(x).strip()]
    return names[0] if names else None


def tickets(path: Path) -> dict[str, dict]:
    import pyarrow.parquet as pq

    columns = ["prompt", "reward_model", "extra_info"]
    out = {}
    for r in pq.read_table(path, columns=columns).to_pylist():
        truth = json.loads(r["reward_model"]["ground_truth"])
        if truth["owners"]:
            index = str(r["extra_info"]["index"])
            if index in out:
                sys.exit(f"{path}: extra_info.index {index} is there twice")
            out[index] = {"prompt": r["prompt"], "owners": truth["owners"]}
    return out


def ask(args: argparse.Namespace, rows: dict[str, dict]) -> None:
    """Every ticket args.samples times; answers already in args.out are not asked again."""
    done: dict[str, int] = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            index = json.loads(line)["index"]
            done[index] = done.get(index, 0) + 1
    todo = [i for i in rows for _ in range(args.samples - done.get(i, 0))]
    lock = threading.Lock()

    def one(index: str) -> bool:
        body = {
            "model": args.model,
            "messages": rows[index]["prompt"],
            "temperature": args.temperature,
            "top_p": 1.0,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
        }
        request = urllib.request.Request(
            f"{args.url.rstrip('/')}/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as r:
                    choice = json.load(r)["choices"][0]
                break
            except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                print(f"retry {attempt + 1}: {type(e).__name__}", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
        else:
            return False
        answer = {
            "index": index,
            "content": choice["message"].get("content"),
            "finish_reason": choice.get("finish_reason"),
        }
        with lock, open(args.out, "a") as f:
            f.write(json.dumps(answer, ensure_ascii=False) + "\n")
        return True

    with ThreadPoolExecutor(args.concurrency) as pool:
        failed = list(pool.map(one, todo)).count(False)
    print(f"{len(todo) - failed} answers written to {args.out}")
    if failed:
        sys.exit(f"{failed} requests failed; run it again to ask those only")


def score(args: argparse.Namespace, rows: dict[str, dict]) -> dict[str, float]:
    right: dict[str, list[bool]] = {}
    unanswered = 0
    for line in args.score.read_text().splitlines():
        a = json.loads(line)
        if a["index"] not in rows:
            sys.exit(f"{args.score}: ticket {a['index']} is not in the test file")
        choice = first_choice(a["content"])
        unanswered += choice is None
        owners = {o.strip().lower() for o in rows[a["index"]]["owners"]}
        right.setdefault(a["index"], []).append(choice in owners)
    if right.keys() != rows.keys() or len({len(v) for v in right.values()}) != 1:
        sys.exit("not every ticket has the same number of answers: ask the rest first")
    weights = json.loads(args.weights.read_text()) if args.weights else {}
    keep = set(args.keep.read_text().split()) if args.keep else set(rows)
    if keep - set(rows):
        sys.exit(f"{args.keep}: {len(keep - set(rows))} tickets are not in the file")
    w = {i: float(weights[i]) if weights else 1.0 for i in keep}
    acc = {i: sum(right[i]) / len(right[i]) for i in keep}
    total = sum(w.values())
    mean = sum(w[i] * acc[i] for i in keep) / total
    error = sum((w[i] * (acc[i] - mean)) ** 2 for i in keep) ** 0.5 / total
    samples = len(next(iter(right.values())))
    print(
        f"first choice right: {100 * mean:.1f}% +- {100 * error:.1f} (standard error), "
        f"{len(keep)} of {len(rows)} tickets x {samples} answers"
        f"{', weighted' if weights else ''}; answers naming no team: {unanswered}"
    )
    return {"accuracy": mean, "standard_error": error, "unanswered": unanswered}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("test", type=Path)
    p.add_argument("--url", help="an OpenAI-compatible server, up to /v1")
    p.add_argument("--model", default="triage", help="the served model's name")
    p.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--score", type=Path, help="score this file of answers, ask nothing")
    p.add_argument("--keep", type=Path)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    rows = tickets(args.test)
    if not args.score:
        if not args.url:
            p.error("--url or --score")
        ask(args, rows)
        args.score = args.out
    score(args, rows)


if __name__ == "__main__":
    main()
