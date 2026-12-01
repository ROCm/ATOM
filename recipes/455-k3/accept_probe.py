#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""accept_probe.py <router url> <D0 url> --data <agentic dataset .jsonl> [--n 64] [--temperature 1.0] [--max-new 256]

DSpark acceptance by phase under concurrency (12-01's accept_probe2 idea, #273): n Workato conversations of the MLPerf
agentic dataset (~26K-token system prompt, each with its own salt), sent n at a time so P batches the prefills:
  phase 1   turn 1 of every conversation                                    (cold prefix)
  phase 2a  turn 2 right after, same session                                (hits turn 1's cached prefix on P)
  phase 2b  the same turn 2 under another salt, fresh session              (hits nothing)
For each phase: D's /debug/mtp_stats delta -> acceptance, tokens per forward, share of verify steps accepting none.
Healthy at k=4, temperature 1: ~0.40 in every phase (12-01: turn 1 0.43, 2a 0.21 with the broken FlyDSL path, 0.38 ASM).
Stdlib only.
"""

import argparse
import json
import threading
import time
import urllib.request
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("d0")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--max-new", type=int, default=256)
ap.add_argument("--data", required=True, help="mlperf_agentic_inference_dataset.jsonl")
a = ap.parse_args()
URL, D0 = a.url.rstrip("/"), a.d0.rstrip("/")


def mtp():
    with urllib.request.urlopen(D0 + "/debug/mtp_stats", timeout=10) as r:
        return json.load(r)


def chat(messages, session):
    body = {
        "model": "moonshotai/Kimi-K3",
        "messages": messages,
        "max_tokens": a.max_new,
        "temperature": a.temperature,
        "top_p": 1.0,
    }
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Session-ID": session},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        m = json.load(r)["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + (m.get("content") or "")


convs = {}
with open(a.data) as f:
    for line in f:
        d = json.loads(line)
        if d.get("_source") == "Workato" and "conversation_id" in d:
            convs.setdefault(d["conversation_id"], []).append(d)
items = []
for cid, rows in convs.items():
    rows.sort(key=lambda r: r["turn"])
    users = [r for r in rows if r["role"] == "user"]
    asst = [r for r in rows if r["role"] == "assistant" and r.get("content")]
    if len(users) >= 2 and asst and users[0].get("system"):
        items.append(
            (
                cid,
                users[0]["system"],
                users[0]["content"],
                asst[0]["content"],
                users[1]["content"],
            )
        )
    if len(items) >= a.n:
        break


def run_phase(name, jobs):
    before = mtp()
    out = [None] * len(jobs)
    t0 = time.time()

    def go(i, msgs, sess):
        try:
            out[i] = chat(msgs, sess)
        except Exception as e:  # noqa: BLE001
            out[i] = f"ERROR {e!r}"

    th = [threading.Thread(target=go, args=(i, m, s)) for i, (m, s) in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    after = mtp()
    dd = after["total_draft_tokens"] - before["total_draft_tokens"]
    da = after["total_accepted_tokens"] - before["total_accepted_tokens"]
    dist = {
        k: after["distribution"][k] - before["distribution"].get(k, 0)
        for k in after["distribution"]
    }
    steps = sum(dist.values())
    errs = sum(1 for o in out if o.startswith("ERROR"))
    print(
        f"{name:9s}: {len(jobs)} requests in {time.time() - t0:5.1f}s, {errs} errors | acceptance {da / max(1, dd):.3f}"
        f" | tokens/forward {(da + steps) / max(1, steps):.2f} | zero-accept {dist.get('0', 0) / max(1, steps):.1%}"
        f" | sample: {out[0][:110]!r}",
        flush=True,
    )
    return out


sess = [f"probe-{uuid.uuid4().hex[:12]}" for _ in items]
salted = [f"[probe salt {uuid.uuid4().hex}]\n" + s for (_, s, _, _, _) in items]
t1 = [
    (
        [{"role": "system", "content": salted[i]}, {"role": "user", "content": it[2]}],
        sess[i],
    )
    for i, it in enumerate(items)
]
run_phase("turn 1", t1)
t2 = [
    (
        [
            {"role": "system", "content": salted[i]},
            {"role": "user", "content": it[2]},
            {"role": "assistant", "content": it[3]},
            {"role": "user", "content": it[4]},
        ],
        sess[i],
    )
    for i, it in enumerate(items)
]
run_phase("turn 2a", t2)
t2b = [
    (
        [{"role": "system", "content": f"[probe salt {uuid.uuid4().hex}]\n" + it[1]}]
        + m[0][1:],
        f"probe-{uuid.uuid4().hex[:12]}",
    )
    for it, m in zip(items, t2)
]
run_phase("turn 2b", t2b)
