# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Switch a parallel switch pair (two ATOM servers on one GPU group, one
weight arena a GPU; atom/parallel_switch) from one server to the other.

Launch the pair on the same GPUs, same CUDA_VISIBLE_DEVICES order, one
directory (empty, local to the node):

  # guest, e.g. the PP4 prefill server
  python -m atom.entrypoints.openai_server --model M -pp 4 --enforce-eager \\
      --parallel-switch-dir D --parallel-switch-role guest \\
      --gpu-memory-utilization 0.9 --port 8001 ...
  # owner, e.g. the TP4 decode server; its utilization is its share of a GPU
  python -m atom.entrypoints.openai_server --model M -tp 4 \\
      --parallel-switch-dir D --parallel-switch-role owner \\
      --gpu-memory-utilization 0.55 --port 8002 ...

The owner serves first; the guest answers /health 503 "parallel switch:
stopped" until it is switched to (a router sends it nothing meanwhile).

  python switch.py --owner http://host:8002 --guest http://host:8001 --to guest
  python switch.py --owner ... --guest ... --to owner

A switch: drain the serving server (/health 503: a router sends it nothing
new) and wait ``--drain-s`` (a router's health interval), stop it (what runs
waits, nothing more is scheduled), move the weights on the owner's ranks,
start the other server. Prints each step's seconds. Under ATOMesh give the
router short health checks (--health-check-interval-secs 1
--health-failure-threshold 1 --health-success-threshold 1).
"""

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request


def post(url: str, body: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(
        url + "/parallel_switch",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url} {body}: {e.code} {e.read().decode(errors='replace')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--owner", required=True)
    ap.add_argument("--guest", required=True)
    ap.add_argument("--to", required=True, choices=["guest", "owner"])
    ap.add_argument("--drain-s", type=float, default=2.0)
    ap.add_argument(
        "--shared-kv",
        action="store_true",
        help="servers launched with --parallel-switch-share-kv: the leaving "
        "server clears its KV (beside the move), the coming one before it starts",
    )
    ap.add_argument(
        "--warm",
        type=int,
        default=0,
        help="after the start, warm up this many recent conversations",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="after the move, compare every tensor with its server's loaded bytes",
    )
    a = ap.parse_args()
    leaving, coming = (a.owner, a.guest) if a.to == "guest" else (a.guest, a.owner)
    t0 = time.perf_counter()

    def step(name: str, url: str, body: dict) -> None:
        reply = post(url, body)
        print(f"{name:5s} {reply['seconds']:8.3f} s  {reply.get('results')}")

    post(leaving, {"action": "drain"})
    time.sleep(a.drain_s)
    step("stop", leaving, {"action": "stop"})
    move = {"action": "move", "to": a.to, "check": a.check}
    if a.shared_kv and leaving == a.owner:
        # one engine runs one utility command at a time
        step("clear", leaving, {"action": "clear"})
        step("move", a.owner, move)
        step("clear", coming, {"action": "clear"})
    elif a.shared_kv:
        # the leaving guest's KV transfers finish while the owner moves the
        # weights
        with concurrent.futures.ThreadPoolExecutor(2) as ex:
            jobs = [
                ex.submit(step, "clear", leaving, {"action": "clear"}),
                ex.submit(step, "move", a.owner, move),
            ]
            for j in jobs:
                j.result()
        step("clear", coming, {"action": "clear"})
    else:
        step("move", a.owner, move)
    step("start", coming, {"action": "start", "warm": a.warm})
    print(f"total {time.perf_counter() - t0:8.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
