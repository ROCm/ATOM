# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Capture a full-cold, split-cold, or warm arm of the prefix shape control.

The P worker must load qwen4_exp_prefix_probe/sitecustomize.py. Use separate
startup configurations: split_cold has radix disabled and chunk size 4992;
full_cold uses a flushed cache and chunk size 16384; warm has radix enabled
and chunk size 16384. Never flush a shared production service with this client.
"""

import argparse
import concurrent.futures
import json
import time
import urllib.request
import uuid
from pathlib import Path

from check_qwen4_exp_pd_prefix_reuse import make_prompts, post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("split_cold", "full_cold", "warm"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--router-port", type=int, default=7180)
    parser.add_argument("--prefill-port", type=int, default=7181)
    parser.add_argument("--decode-port", type=int, default=7182)
    parser.add_argument(
        "--model-path", default="/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--mixed", action="store_true", help="Also run four simultaneous HTTP requests"
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two repeats to record run-to-run variation")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    shared, prompts, _ = make_prompts(tok, 5000, 24000)
    report = {
        "arm": args.arm,
        "run_id": uuid.uuid4().hex[:8],
        "samples": [],
        "probe_dir": str(args.probe_dir),
        "servers": {},
    }
    for role, port in (("prefill", args.prefill_port), ("decode", args.decode_port)):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/server_info", timeout=10
        ) as response:
            info = json.load(response)
        config = info.get("server_args", info)
        report["servers"][role] = {
            key: config.get(key)
            for key in (
                "tp_size",
                "ep_size",
                "disable_radix_cache",
                "chunked_prefill_size",
                "prefill_max_requests",
                "speculative_algorithm",
                "speculative_num_steps",
                "speculative_num_draft_tokens",
                "page_size",
                "max_running_requests",
            )
        }
    p = report["servers"]["prefill"]
    expected_chunk = 4992 if args.arm == "split_cold" else 16384
    cache_wrong = (args.arm == "split_cold" and not p["disable_radix_cache"]) or (
        args.arm == "warm" and p["disable_radix_cache"]
    )
    if cache_wrong or p["chunked_prefill_size"] != expected_chunk:
        raise ValueError(f"Wrong P configuration for {args.arm}: {p}")
    for config in report["servers"].values():
        if (
            config["speculative_num_steps"] != 3
            or config["speculative_num_draft_tokens"] != 4
        ):
            raise ValueError(f"This control requires MTP 3/4: {config}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    def flush():
        for port in (args.prefill_port, args.decode_port):
            post(port, "/flush_cache", {})

    def generate(label, ids, max_tokens=32):
        rid = "shape_" + report["run_id"] + "_" + label
        payload = {
            "rid": rid,
            "input_ids": ids,
            "return_logprob": True,
            "sampling_params": {
                "temperature": 0,
                "top_k": 1,
                "top_p": 1,
                "max_new_tokens": max_tokens,
            },
        }
        if args.arm != "warm":
            # Concurrent cold requests must not warm one another's prefix.
            payload["cache_salt"] = rid
        result = post(
            args.router_port,
            "/generate",
            payload,
        )
        sample = {"label": label, "rid": rid, "input_ids": ids, "response": result}
        report["samples"].append(sample)
        expected_hit = 4992 if args.arm == "warm" and not label.endswith("_seed") else 0
        if result["meta_info"].get("cached_tokens") != expected_hit:
            save()
            raise RuntimeError(f"{rid}: expected cached_tokens={expected_hit}")
        print(
            label,
            "cached=",
            result["meta_info"].get("cached_tokens"),
            repr(result["text"][:120]),
            flush=True,
        )
        return sample

    for mixed in ([False, True] if args.mixed else [False]):
        for repeat in range(args.repeats):
            flush()
            label = f"{args.arm}_{'mixed' if mixed else 'serial'}_{repeat}"
            if args.arm == "warm":
                generate(label + "_seed", shared, 1)
            if mixed:
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    futures = [
                        executor.submit(generate, label + "_" + name, ids)
                        for name, ids in prompts.items()
                    ]
                    for future in futures:
                        future.result()
            else:
                generate(label + "_code", prompts["code"])
            save()
    # A completed request has already passed the observer's synchronous write.
    events = []
    rids = {sample["rid"] for sample in report["samples"]}
    for file in sorted(args.probe_dir.glob("*.json")):
        event = json.loads(file.read_text())
        if any(row["rid"] in rids for row in event["rows"]):
            events.append({"file": str(file), **event})
    report["events"] = events
    report["collected_at"] = time.time()
    save()
    if not events:
        raise RuntimeError(
            "No forward trace was captured; this is not a shape-matched control"
        )
    print("Captured", len(events), "rank forwards:", args.output, flush=True)


if __name__ == "__main__":
    main()
