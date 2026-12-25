# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Writes vllm_store_keys_dsv41.jsonl: keys a running DeepSeek-V4.1 vLLM engine wrote to its
Mooncake Store, with the hashes its KV events carried of the same blocks.

Against prefill rank servers started with `--kv-events-config` (the zmq publisher) and a
`MooncakeStoreConnector` among their KV connectors, on one Mooncake Store:

    # 1. the engines' KV event batches as they publish them, while prompts are sent to them
    python gen_vllm_store_keys_dsv41.py capture capture.jsonl <seconds> tcp://<host>:<port> ...
    # 2. the keys of the prompts in the capture, asked of the Store's master
    python gen_vllm_store_keys_dsv41.py keys http://<master host>:<its metrics port> \
        vllm_store_keys_dsv41.jsonl capture.jsonl

`capture` needs pyzmq, `keys` msgspec. For every store in the capture that starts a chain
(a prompt's first blocks, with their tokens), `keys` chains the block hashes from the tokens by
the rule the engines were found to use (sha256 over pickle, PYTHONHASHSEED 0, hash blocks of
the block size, no lookahead), requires them to end in the 64 bits the event carries, and asks
the master's admin service for each block's key under `<model dir>@tp_rank:0@pcp0@dcp0@
pp_rank:0@group:0`, the prefix the engines' connector logs. A prompt is written as a case
only if the master holds every one of its keys, so a case's `keys` are keys the engine wrote
and its `event_hashes` are what the engine published. Prompts are told apart by their first
block, and a first block counts as written only once a prompt with it is a case: a prompt
left out does not hide a later one that starts with the same block. When no prompt is a
case, `keys` exits with an error and leaves the output file as it was. Both steps only read:
a SUB socket, and `GET /batch_query_keys`, which leases nothing.

The fixture in the tree: vLLM image vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 (vLLM
commit 8a13616), four prefill rank servers (DEP4) on MI355X, 2026-12-03. Its keys are that
revision's connector's: another vLLM revision can key the same blocks otherwise (see the
module doc of `src/kv_storage/vllm_keys.rs`), and PREFIX and SEED below are this deployment's.
"""

import hashlib
import json
import pickle
import sys
import time
import urllib.parse
import urllib.request

SEED = "0"
PREFIX = "DeepSeek-V4.1-Flash@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0"
# The keys one `GET /batch_query_keys` asks of the master: a key is of 122 bytes with PREFIX,
# and 16 of them make a request line of 2.3 kB.
KEYS_PER_QUERY = 16


def capture(out, seconds, endpoints):
    import zmq

    ctx, poller, socks = zmq.Context(), zmq.Poller(), {}
    for endpoint in endpoints:
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.connect(endpoint)
        poller.register(sock, zmq.POLLIN)
        socks[sock] = endpoint
    end, count = time.time() + seconds, 0
    with open(out, "w") as f:
        while time.time() < end:
            for sock, _ in poller.poll(500):
                frames = sock.recv_multipart()
                if len(frames) != 3:
                    continue
                _topic, seq, payload = frames
                row = {
                    "endpoint": socks[sock],
                    "seq": int.from_bytes(seq, "big"),
                    "payload": payload.hex(),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                count += 1
    print(f"{count} batches -> {out}")


def chain(tokens, block_size):
    """The engine's block hash after each block of `block_size` tokens."""
    link, links = hashlib.sha256(pickle.dumps(SEED, protocol=5)).digest(), []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = (link, tuple(tokens[start : start + block_size]), None)
        link = hashlib.sha256(pickle.dumps(block, protocol=5)).digest()
        links.append(link)
    return links


def held(admin, keys):
    states = {}
    for i in range(0, len(keys), KEYS_PER_QUERY):
        asked = keys[i : i + KEYS_PER_QUERY]
        query = urllib.parse.urlencode({"keys": ",".join(asked)})
        data = json.load(
            urllib.request.urlopen(f"{admin}/batch_query_keys?{query}", timeout=10)
        ).get("data", {})
        for key in asked:
            states[key] = bool((data.get(key) or {}).get("ok"))
    return states


def batches(captures):
    """The events of each captured batch."""
    import msgspec

    for path in captures:
        with open(path) as f:
            for line in f:
                payload = bytes.fromhex(json.loads(line)["payload"])
                _ts, events, *_rank = msgspec.msgpack.decode(payload)
                yield events


def select(batches, held):
    """The cases of the captured `batches`; `held(keys)` tells which keys the Store holds."""
    cases, seen = [], set()
    for events in batches:
        for ev in events:
            starts = (
                ev.get("type") == "BlockStored" and ev.get("parent_block_hash") is None
            )
            kind = ev.get("kv_cache_spec_kind") in ("mla_attention", "full_attention")
            device = ev.get("medium") in (None, "GPU")
            if not (starts and kind and device and ev.get("token_ids")):
                continue
            block_size, tokens = ev["block_size"], list(ev["token_ids"])
            first = tuple(tokens[:block_size])
            if first in seen:
                continue
            links = chain(tokens, block_size)
            event_hashes = ev["block_hashes"]
            if [int.from_bytes(h[-8:], "big") for h in links] != event_hashes:
                print("  a store whose event hashes the rule does not give: left out")
                continue
            wanted = [f"{PREFIX}@{h.hex()}" for h in links]
            states = held(wanted)
            print(
                f"  {len(wanted)} blocks, {sum(states.values())} keys held by the Store"
            )
            if not all(states.values()):
                continue
            seen.add(first)  # not before: a store left out must not hide a later one
            cases.append(
                {
                    "name": f"dsv41-engine/{len(cases)}",
                    "hash_algo": "sha256",
                    "seed": SEED,
                    "hash_block_size": block_size,
                    "block_size": block_size,
                    "num_lookahead_tokens": 0,
                    "key_prefix": PREFIX,
                    "tokens": tokens,
                    "keys": wanted,
                    "event_hashes": [str(e) for e in event_hashes],
                }
            )
    return cases


def keys(admin, out, captures):
    cases = select(batches(captures), lambda wanted: held(admin, wanted))
    if not cases:
        sys.exit(f"no case in {' '.join(captures)}: {out} is not written")
    with open(out, "w") as f:  # one case a line
        f.writelines(json.dumps(case, separators=(",", ":")) + "\n" for case in cases)
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(sys.argv[2], float(sys.argv[3]), sys.argv[4:])
    elif sys.argv[1] == "keys":
        keys(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)
