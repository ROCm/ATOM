#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""multiturn_check.py <router url> [n conversations, default 8] [D0 url for /debug/mtp_stats] --data <agentic dataset .jsonl>

The recipe's multi-turn check (do not skip it): GSM8K and gate.py are single-turn, so they miss bugs on prefills that
hit a cached prefix, which the agentic benchmark has on almost every turn (12-01: FlyDSL prefill gave garbage on
cache hits and DSpark acceptance 5%). For n Workato conversations of the MLPerf agentic dataset (~30K-token system
prompt), greedy:
  turn 1  [system, user1]                                  session S
  turn 2a [system, user1, assistant1, user2]               session S, right after turn 1 -> hits P's prefix cache
  turn 2b the same turn 2 with another salt in front        fresh session                  -> hits nothing
Every system prompt carries a random salt (the check never puts unsalted dataset content in the caches).
2a and 2b need not be identical (FP8 numerics), but both must read sensibly. A pair is SUSPECT when they share
almost nothing and 2a has far more non-ASCII than 2b (the 12-01 garbage mixed CJK into English).
Stdlib only. Last line: "MULTITURN OK n/n" or "MULTITURN SUSPECT k/n".
"""

import argparse
import difflib
import json
import sys
import time
import urllib.request
import uuid

_ap = argparse.ArgumentParser()
_ap.add_argument("url")
_ap.add_argument("n", nargs="?", type=int, default=8)
_ap.add_argument("d0", nargs="?", default=None)
_ap.add_argument("--data", required=True, help="mlperf_agentic_inference_dataset.jsonl")
_a = _ap.parse_args()
URL = _a.url.rstrip("/")
N = _a.n
D0 = _a.d0.rstrip("/") if _a.d0 else None
DATA = _a.data
MODEL = "moonshotai/Kimi-K3"


def chat(messages, session, max_tokens=160):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
    }
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Session-ID": session},
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    m = out["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + (m.get("content") or "")
    return text, time.time() - t, out.get("usage", {})


def mtp():
    if not D0:
        return None
    try:
        with urllib.request.urlopen(D0 + "/debug/mtp_stats", timeout=10) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def conversations():
    convs = {}
    with open(DATA) as f:
        for line in f:
            d = json.loads(line)
            if d.get("_source") != "Workato" or "conversation_id" not in d:
                continue
            convs.setdefault(d["conversation_id"], []).append(d)
    for cid, rows in convs.items():
        rows.sort(key=lambda r: r["turn"])
        users = [r for r in rows if r["role"] == "user"]
        asst = [r for r in rows if r["role"] == "assistant" and r.get("content")]
        if len(users) >= 2 and asst and users[0].get("system"):
            yield cid, users[0]["system"], users[0]["content"], asst[0][
                "content"
            ], users[1]["content"]


def non_ascii(s):
    return sum(ord(c) > 127 for c in s) / max(1, len(s))


print(f"mtp_stats before: {json.dumps(mtp())[:300]}")
suspect = 0
done = 0
for cid, system, u1, a1, u2 in conversations():
    if done >= N:
        break
    s = f"mtcheck-{uuid.uuid4().hex[:12]}"
    # a per-check salt in front of the dataset's system prompt: nothing unsalted from the performance dataset enters
    # the caches, and the measured run (salted by the client) can never hit this check's prefixes
    system = f"[mtcheck salt {uuid.uuid4().hex}]\n" + system
    t1, dt1, us1 = chat(
        [{"role": "system", "content": system}, {"role": "user", "content": u1}], s
    )
    turn2 = [
        {"role": "system", "content": system},
        {"role": "user", "content": u1},
        {"role": "assistant", "content": a1},
        {"role": "user", "content": u2},
    ]
    ta, dta, usa = chat(turn2, s)
    salt = f"[salt {uuid.uuid4().hex}]\n"
    tb, dtb, usb = chat(
        [{"role": "system", "content": salt + system}] + turn2[1:],
        f"mtcheck-{uuid.uuid4().hex[:12]}",
    )
    ratio = difflib.SequenceMatcher(None, ta, tb).ratio()
    bad = ratio < 0.2 and non_ascii(ta) > non_ascii(tb) + 0.05
    suspect += bad
    done += 1
    print(
        f"[{done}] {cid}: prompt {usa.get('prompt_tokens')} tok | turn1 {dt1:.1f}s | 2a(hit) {dta:.1f}s | 2b(fresh) {dtb:.1f}s"
        f" | similarity {ratio:.2f} | non-ascii 2a {non_ascii(ta):.2f} 2b {non_ascii(tb):.2f}{'  <- SUSPECT' if bad else ''}"
    )
    print(f"     2a: {ta[:150]!r}\n     2b: {tb[:150]!r}")
print(f"mtp_stats after: {json.dumps(mtp())[:300]}")
print(
    f"MULTITURN {'OK' if suspect == 0 else 'SUSPECT'} {suspect if suspect else done}/{done}"
)
sys.exit(1 if suspect else 0)
