# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise a running Native Flash PD cluster's P-side prefix cache.

CPU client only; ports default to the isolated development cluster. Checks
cache-hit counts, greedy token IDs, and output logprobs against flushed runs.
"""

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(port, endpoint, payload, timeout=300):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read().decode()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body


def make_prompts(tok, prefix_tokens=5000, long_input_tokens=12000):
    marker = "UNIQUE_PREFIX_INSERTION_POINT"
    template = tok.apply_chat_template(
        [{"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    header, footer = template.split(marker)
    filler = "\n".join(f"Record {i}: value {(i * 7919) % 10007}." for i in range(3000))
    shared = tok.encode(header + filler, add_special_tokens=False)[:prefix_tokens]
    assert len(shared) == prefix_tokens

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    long_tail = encode(
        "\nIgnore the records. Output only the result of 19 * 31." + footer
    )
    extra = encode("\nAdditional unrelated background record." * long_input_tokens)
    extra_length = long_input_tokens - len(shared) - len(long_tail)
    if extra_length < 64:
        raise ValueError(
            "long-input-tokens must exceed prefix-tokens plus the question"
        )
    prompts = {
        "math": shared
        + encode("\nIgnore the records. Output only the result of 17 * 23." + footer),
        "capital": shared
        + encode(
            "\nIgnore the records. What is the capital of France? City name only."
            + footer
        ),
        "code": shared
        + encode(
            "\nIgnore the records. Write a Python function add(a,b). Code only."
            + footer
        ),
        "long": shared + extra[:extra_length] + long_tail,
    }
    return shared, prompts, footer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router-port", type=int, default=7180)
    parser.add_argument("--prefill-port", type=int, default=7181)
    parser.add_argument("--decode-port", type=int, default=7182)
    parser.add_argument(
        "--model-path", default="/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16"
    )
    parser.add_argument("--prefix-tokens", type=int, default=5000)
    parser.add_argument("--long-input-tokens", type=int, default=12000)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    # Same floor as check_gdn_prefix_reuse.py; still record raw gaps and the
    # cold-repeat spread rather than claiming bitwise FP8 equivalence.
    parser.add_argument("--logprob-tolerance", type=float, default=0.06)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.cold_runs < 2 or args.prefix_tokens < 64 or args.max_new_tokens < 1:
        parser.error("Require cold-runs >= 2, prefix-tokens >= 64, max-new-tokens >= 1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    try:
        shared, prompts, footer = make_prompts(
            tok, args.prefix_tokens, args.long_input_tokens
        )
    except ValueError as exc:
        parser.error(str(exc))

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    report = {"config": vars(args), "samples": [], "comparisons": []}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    def flush():
        for port in (args.prefill_port, args.decode_port):
            for attempt in range(40):
                try:
                    result = post(port, "/flush_cache", {})
                    if not isinstance(result, dict) or result.get("success", True):
                        break
                except urllib.error.HTTPError as exc:
                    if exc.code not in (400, 503):
                        raise
                time.sleep(0.25)
            else:
                raise RuntimeError(f"Failed to flush {port}")

    def generate(label, ids, max_tokens=None):
        result = post(
            args.router_port,
            "/generate",
            {
                "input_ids": ids,
                "return_logprob": True,
                "sampling_params": {
                    "temperature": 0,
                    "top_k": 1,
                    "top_p": 1,
                    "max_new_tokens": max_tokens or args.max_new_tokens,
                },
            },
        )
        meta = result["meta_info"]
        print(
            label,
            "cached=",
            meta.get("cached_tokens"),
            "output=",
            repr(result["text"][:160]),
            flush=True,
        )
        report["samples"].append(
            {"label": label, "input_tokens": len(ids), "response": result}
        )
        return result

    def gap_between(a, b):
        al = a["meta_info"].get("output_token_logprobs") or []
        bl = b["meta_info"].get("output_token_logprobs") or []
        if not al or [x[1] for x in al] != [x[1] for x in bl]:
            return float("inf")
        return max(abs(x[0] - y[0]) for x, y in zip(al, bl))

    def compare(label, warm, colds):
        cold = colds[0]
        wl = warm["meta_info"].get("output_token_logprobs") or []
        cl = cold["meta_info"].get("output_token_logprobs") or []
        same = [x[1] for x in wl] == [x[1] for x in cl] and bool(wl)
        # Compare with every cold control; never choose the closest repeat.
        gap = max(gap_between(warm, reference) for reference in colds)
        noise = max(
            (gap_between(a, b) for i, a in enumerate(colds) for b in colds[i + 1 :]),
            default=0.0,
        )
        assert noise != float(
            "inf"
        ), "Cold runs diverged; inspect results before comparing prefix reuse"
        bound = max(args.logprob_tolerance, 2 * noise)
        item = {
            "label": label,
            "same_token_ids": same,
            "same_text": warm["text"] == cold["text"],
            "cached_tokens": warm["meta_info"].get("cached_tokens", 0),
            "max_logprob_gap": gap,
            "cold_logprob_spread": noise,
            "logprob_bound": bound,
        }
        report["comparisons"].append(item)
        save()
        assert same and item["same_text"], item
        assert gap <= bound, item
        assert item["cached_tokens"] >= (args.prefix_tokens // 64) * 64, item

    try:
        colds = {}
        for name, ids in prompts.items():
            colds[name] = []
            for repeat in range(args.cold_runs):
                flush()
                result = generate(f"cold_{name}_{repeat}", ids)
                assert result["meta_info"].get("cached_tokens", 0) == 0
                colds[name].append(result)
                save()
        flush()
        generate("seed_prefix", shared, max_tokens=1)
        save()
        for name, ids in prompts.items():
            compare("warm_" + name, generate("warm_" + name, ids), colds[name])

        # A longer first request initially caches only its last Mamba boundary.
        # Visiting the shared branching point materializes its checkpoint.
        flush()
        generate(
            "seed_long_branch",
            shared + encode("\n" + "Background record. " * 200 + footer),
            max_tokens=1,
        )
        generate("materialize_branch", prompts["math"])
        compare(
            "branch_hit", generate("branch_hit", prompts["capital"]), colds["capital"]
        )

        flush()
        generate("concurrent_seed", shared, max_tokens=1)
        jobs = [(name, ids) for _ in range(2) for name, ids in prompts.items()]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(generate, f"parallel_{i}_{name}", ids)
                for i, (name, ids) in enumerate(jobs)
            ]
            for i, ((name, _), future) in enumerate(zip(jobs, futures)):
                compare(f"parallel_{i}_{name}", future.result(), colds[name])
        report["passed"] = True
        save()
        print("PASS", out, flush=True)
    except Exception as exc:
        report["passed"] = False
        report["error"] = repr(exc)
        save()
        raise


if __name__ == "__main__":
    main()
