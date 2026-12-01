#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""warmup_synth.py <router url> [--concurrency 384] [--duration 300] [--min-tokens 8000] [--max-tokens 32000]
                                [--turns 6] [--max-new 256]

Synthetic warmup, once per deployment (the 578 12-01 method: no performance-dataset samples in the warmup, MLPerf
Endpoints rules 6.3). It brings the JIT caches, the first-use kernel specializations of every P stage and D's
DSpark / verify paths up to temperature before the measured run, without leaving any prefix the measured run could
hit: every session has its own random system prompt (pseudo-English drawn from a fixed word list with a per-session
seed), and the measured run's prompts are salted by the client anyway.

Each worker runs sessions back to back: turn 1 = [system ~U(min, max) tokens, user ~120 words]; turn t > 1 appends
the reply and a new ~150-word user / tool message, so turns 2.. are cached-prefix prefills on P. temperature 1.0,
max_tokens --max-new, non-streaming chat completions with X-Session-ID. Stops issuing after --duration s, then waits
for the turns in flight. Stdlib only. Last line: "WARMUP OK <turns> turns, <failed> failed ..." (exit 1 if > 2% fail).
"""

import argparse
import json
import random
import threading
import time
import urllib.request
import uuid

WORDS = (  # noqa: SIM905 (a readable word list)
    "account action address agent amount answer apply area arrive article basis batch begin behavior benefit bill "
    "block board branch budget build buyer cable cache call capacity carrier case change channel charge check choice "
    "claim class client close code column comment common company compare complete condition confirm connect contact "
    "content context contract control copy cost count country course cover create credit current customer cycle data "
    "date deadline debit decide default define delay deliver demand depend deploy design detail device direct discount "
    "display document domain draft driver due edit effect email enable end entry error estimate event exchange expect "
    "export factor feature fee field file filter final finance first fix flag flow follow form format forward frame "
    "function gateway general goal group guide handle header help history hold home host hour image impact import "
    "include income index input inside install issue item job join keep key label language large last layer lead "
    "level limit line link list load local lock log lookup manage manual map margin market match member memory message "
    "method metric middle mode model module month move name network node note notice number object offer office open "
    "option order origin output owner package page panel parent part partner pass path pattern payment period permit "
    "phase plan platform point policy pool port position post price print priority problem process product profile "
    "program project property protocol provide purchase quality quantity query queue quote range rate reason receive "
    "record reduce refund region register release remote remove render repair report request require reserve reset "
    "resolve resource response result return review route rule run sample save scale schedule scope screen search "
    "section secure select send sequence serial server service session setting share shift ship signal size slot "
    "source space split stage standard start state status step stock store stream structure subject submit summary "
    "supply support switch system table target task team term test thread ticket time token tool total track trade "
    "transfer trigger type unit update upload usage user value vendor version view volume wait warehouse window work"
).split()
MODEL = "moonshotai/Kimi-K3"


def text(rng, n_words):
    out, line = [], []
    for _ in range(n_words):
        line.append(rng.choice(WORDS))
        if len(line) >= rng.randint(8, 18):
            out.append(" ".join(line).capitalize() + ".")
            line = []
    if line:
        out.append(" ".join(line).capitalize() + ".")
    return " ".join(out)


def chat(url, messages, session, max_new, timeout=900):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_new,
        "temperature": 1.0,
        "top_p": 1.0,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Session-ID": session},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    m = out["choices"][0]["message"]
    return (m.get("content") or m.get("reasoning_content") or "")[:2000], out.get(
        "usage", {}
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--concurrency", type=int, default=384)
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--min-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    stop_at = time.time() + a.duration
    lock = threading.Lock()
    st = {"turns": 0, "failed": 0, "prompt": 0, "gen": 0, "lat": 0.0, "errors": []}

    def worker(w):
        rng = random.Random(uuid.uuid4().int)
        time.sleep(rng.uniform(0, min(30.0, a.duration / 4)))  # stagger the first turns
        while time.time() < stop_at:
            session = f"warmup-{uuid.uuid4().hex[:16]}"
            sys_words = int(rng.randint(a.min_tokens, a.max_tokens) / 1.3)
            msgs = [
                {
                    "role": "system",
                    "content": f"Session {session}. " + text(rng, sys_words),
                },
                {
                    "role": "user",
                    "content": text(rng, 120) + " Summarize the open items.",
                },
            ]
            for _ in range(a.turns):
                if time.time() >= stop_at:
                    break
                t0 = time.time()
                try:
                    reply, usage = chat(url, msgs, session, a.max_new)
                    with lock:
                        st["turns"] += 1
                        st["lat"] += time.time() - t0
                        st["prompt"] += usage.get("prompt_tokens", 0)
                        st["gen"] += usage.get("completion_tokens", 0)
                except Exception as e:  # noqa: BLE001
                    with lock:
                        st["failed"] += 1
                        if len(st["errors"]) < 5:
                            st["errors"].append(repr(e)[:200])
                    break
                msgs += [
                    {"role": "assistant", "content": reply or "Noted."},
                    {"role": "user", "content": "[TOOL RESULT] " + text(rng, 150)},
                ]

    def reporter():
        t0 = time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            with lock:
                print(
                    f"[warmup {time.time() - t0:5.0f}s] turns {st['turns']} failed {st['failed']} "
                    f"prompt {st['prompt'] / 1e6:.1f}M gen {st['gen'] / 1e3:.0f}K tok",
                    flush=True,
                )

    threads = [
        threading.Thread(target=worker, args=(i,), daemon=True)
        for i in range(a.concurrency)
    ]
    for t in threads:
        t.start()
    rep = threading.Thread(target=reporter, daemon=True)
    rep.start()
    for t in threads:
        t.join()
    n = st["turns"] + st["failed"]
    for e in st["errors"]:
        print("error:", e)
    ok = n > 0 and st["failed"] <= 0.02 * n
    print(
        f"WARMUP {'OK' if ok else 'FAIL'} {st['turns']} turns, {st['failed']} failed, "
        f"prompt {st['prompt'] / 1e6:.1f}M tok, gen {st['gen'] / 1e3:.0f}K tok, "
        f"mean turn {st['lat'] / max(1, st['turns']):.1f}s"
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
