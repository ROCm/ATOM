#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Serial native ATOM benchmark using caller-provided public JSONL prompts.

Each row has an id (or question_id) and a prompt (or first entry in turns).
The sampled mode measures speculative acceptance, not distributional parity.
The greedy comparison checks returned text (including reasoning), token counts
and finish reasons; the chat API does not expose generated token IDs.
"""

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "Kimi-K3.1-Pro"
WIDTH = 7
MODES = {
    "target-greedy": (0.0, 1.0, 0),
    "dspark-greedy": (0.0, 1.0, WIDTH),
    "dspark-sampled": (1.0, 0.95, WIDTH),
}
ARMED = re.compile(
    r"Lossless speculative sampling armed: draft q store [1-9]\d* slots x "
    rf"\[{WIDTH}, top [1-9]\d* of [1-9]\d*\] \([\d.]+ MiB\) "
    r"\+ [\d.]+ MiB draft scratch$"
)


def _read_config(directory):
    return json.loads((directory / "config.json").read_text(encoding="utf-8"))


def check_configs(target_dir, draft_dir=None):
    target = _read_config(target_dir)
    text = target.get("text_config", target)
    dsa = text.get("dsa_config", {})
    if not (
        target.get("model_type") == "kimi_k31"
        and text.get("num_hidden_layers") == 93
        and text.get("hidden_size") == 7168
        and dsa.get("index_topk") == 2048
        and len(dsa.get("dsa_layers", [])) == 24
    ):
        raise ValueError(f"{target_dir}: expected the Kimi-K3.1 Pro DSA checkpoint")
    if draft_dir is None:
        return
    draft = _read_config(draft_dir)
    expected = {
        "architectures": ["K3DSparkModel"],
        "num_hidden_layers": 5,
        "hidden_size": 7168,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "mask_token_id": 163839,
        "block_size": WIDTH,
        "sample_from_anchor": True,
        "full_attention_causal": True,
    }
    for key, value in expected.items():
        if draft.get(key) != value:
            raise ValueError(f"{draft_dir}: expected {key}={value!r} in the Pro export")
    if draft.get("dtype", draft.get("torch_dtype")) != "bfloat16" or draft.get(
        "quantization_config"
    ):
        raise ValueError(f"{draft_dir}: expected an unquantized BF16 draft export")


def require_lossless_arm(server_log):
    """Require the rank-zero message from DSparkLossless.arm and no fallback."""
    for line in server_log.splitlines():
        normalized = line.lower()
        if "atom_spec_lossless_sampling" in normalized and any(
            reason in normalized
            for reason in (
                "falling back",
                "keeping greedy",
                "has no sampled",
                "only a dspark drafter",
            )
        ):
            raise ValueError(f"DSpark lossless verifier fell back: {line.strip()}")
    for line in server_log.splitlines():
        match = ARMED.search(line.rstrip())
        if match:
            return match.group()
    raise ValueError(
        f"no positive {WIDTH}-wide lossless arming signal in this server's startup log"
    )


def _read_questions(file, limit):
    questions = []
    seen = set()
    with file.open(encoding="utf-8") as lines:
        for line_num, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("id", row.get("question_id"))
            turns = row.get("turns")
            prompt = row.get("prompt")
            if prompt is None and isinstance(turns, list) and turns:
                prompt = turns[0]
            if type(qid) not in (int, str) or not str(qid).strip():
                raise ValueError(
                    f"question line {line_num}: expected id or question_id"
                )
            qid = str(qid)
            if qid in seen:
                raise ValueError(f"question line {line_num}: duplicate id {qid!r}")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"question line {line_num}: expected prompt or first turns entry"
                )
            questions.append((qid, prompt))
            seen.add(qid)
            if limit and len(questions) == limit:
                break
    if not questions:
        raise ValueError("the question file has no prompts")
    return questions


def _call_json(url, timeout, body=None):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _stats(base_url, width):
    raw = _call_json(f"{base_url}/debug/mtp_stats", 30)
    if raw.get("enabled") is not bool(width):
        raise ValueError("/debug/mtp_stats does not match the requested benchmark mode")
    if not width:
        return None
    distribution = raw.get("distribution")
    if not isinstance(distribution, dict) or set(distribution) != {
        str(k) for k in range(width + 1)
    }:
        raise ValueError(f"/debug/mtp_stats requires a {width}-wide distribution")
    counts = [distribution[str(k)] for k in range(width + 1)]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("/debug/mtp_stats has invalid distribution counters")
    return counts


def _acceptance(before, after, width):
    delta = [end - start for start, end in zip(before, after)]
    steps = sum(delta)
    if any(n < 0 for n in delta):
        raise ValueError("/debug/mtp_stats counters decreased during the run")
    if not steps:
        raise ValueError("no speculative decode steps recorded; use longer generations")
    accepted = sum(k * n for k, n in enumerate(delta))
    return {
        "forward_steps": steps,
        "accepted_draft_tokens": accepted,
        "tok_per_fwd": 1 + accepted / steps,
        "acceptance_rate": accepted / (width * steps),
        "accepted_length_distribution": dict(enumerate(delta)),
    }


def _fingerprint(value):
    encoded = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _completion(response):
    (choice,) = response["choices"]
    message = choice["message"]
    content = message.get("content")
    reasoning = message.get("reasoning_content")
    if not all(
        value is None or isinstance(value, str) for value in (content, reasoning)
    ):
        raise ValueError("expected text content and reasoning in chat completion")
    if choice.get("finish_reason") not in {"stop", "length"}:
        raise ValueError(
            f"unexpected chat finish reason: {choice.get('finish_reason')}"
        )
    usage = response["usage"]
    prompt_ids = response["prompt_token_ids"]
    if (
        not isinstance(prompt_ids, list)
        or not prompt_ids
        or any(type(token) is not int for token in prompt_ids)
        or usage["prompt_tokens"] != len(prompt_ids)
        or type(usage["completion_tokens"]) is not int
        or usage["completion_tokens"] <= 0
    ):
        raise ValueError("invalid token counts or missing prompt token IDs")
    return {
        "prompt_token_ids_sha256": _fingerprint(prompt_ids),
        "output_text_sha256": _fingerprint([content, reasoning]),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": choice["finish_reason"],
    }


def run(args):
    temperature, top_p, width = MODES[args.mode]
    if args.num_prompts < 0 or args.max_tokens <= 0:
        raise ValueError("num-prompts must be nonnegative and max-tokens positive")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        raise ValueError("request-timeout must be finite and positive")
    arm_evidence = None
    if args.mode == "dspark-sampled":
        if args.server_log is None:
            raise ValueError("sampled mode requires this server's startup log")
        arm_evidence = require_lossless_arm(
            args.server_log.read_text(encoding="utf-8", errors="replace")
        )
    questions = _read_questions(args.questions, args.num_prompts)
    base_url = args.base_url.rstrip("/")
    before = _stats(base_url, width)
    start = time.perf_counter()
    records = []
    for qid, prompt in questions:
        begin = time.perf_counter()
        response = _call_json(
            f"{base_url}/v1/chat/completions",
            args.request_timeout,
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": -1,
                "stream": False,
                "return_token_ids": True,
            },
        )
        records.append(
            {
                "id": qid,
                "seconds": time.perf_counter() - begin,
                **_completion(response),
            }
        )
    elapsed = time.perf_counter() - start
    report = {
        "model": MODEL,
        "mode": args.mode,
        "image_id": args.image_id,
        "questions_sha256": _fingerprint(questions),
        "protocol": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": -1,
            "num_speculative_tokens": width,
            "max_tokens": args.max_tokens,
            "concurrency": 1,
        },
        "n": len(records),
        "elapsed_s": elapsed,
        "tok_per_s": sum(row["completion_tokens"] for row in records) / elapsed,
        "per_prompt": records,
    }
    if width:
        report["speculative_acceptance"] = _acceptance(
            before, _stats(base_url, width), width
        )
    if arm_evidence is not None:
        report["lossless_arm_evidence"] = arm_evidence
    return report


def compare_greedy(baseline, draft):
    if baseline.get("mode") != "target-greedy" or draft.get("mode") != "dspark-greedy":
        raise ValueError("comparison requires target-greedy and dspark-greedy results")
    for key in ("model", "image_id", "questions_sha256", "n"):
        if baseline[key] != draft[key]:
            raise ValueError(f"greedy results used different {key}")
    if baseline["protocol"] | {"num_speculative_tokens": WIDTH} != draft["protocol"]:
        raise ValueError("greedy results used different protocols")
    if not baseline["per_prompt"] or len(baseline["per_prompt"]) != baseline["n"]:
        raise ValueError("invalid greedy baseline record count")
    if len(draft["per_prompt"]) != draft["n"]:
        raise ValueError("invalid greedy draft record count")
    mismatches = []
    for expected, actual in zip(baseline["per_prompt"], draft["per_prompt"]):
        if expected["id"] != actual["id"]:
            raise ValueError("greedy results contain different question IDs or order")
        fields = [
            key
            for key in (
                "prompt_token_ids_sha256",
                "output_text_sha256",
                "prompt_tokens",
                "completion_tokens",
                "finish_reason",
            )
            if expected[key] != actual[key]
        ]
        if fields:
            mismatches.append({"id": expected["id"], "fields": fields})
    return {
        "comparison": "greedy_decoded_output",
        "n": baseline["n"],
        "matches": baseline["n"] - len(mismatches),
        "mismatches": mismatches,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("check-configs")
    config.add_argument("--target", type=Path, required=True)
    config.add_argument("--draft", type=Path)
    measure = commands.add_parser("run")
    measure.add_argument("--mode", choices=MODES, required=True)
    measure.add_argument("--base-url", required=True)
    measure.add_argument("--questions", type=Path, required=True)
    measure.add_argument("--num-prompts", type=int, default=0, help="0 = all prompts")
    measure.add_argument("--max-tokens", type=int, default=2048)
    measure.add_argument("--request-timeout", type=float, default=900.0)
    measure.add_argument("--server-log", type=Path)
    measure.add_argument("--image-id")
    compare = commands.add_parser("compare-greedy")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("draft", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "check-configs":
            check_configs(args.target, args.draft)
            return 0
        if args.command == "run":
            print(json.dumps(run(args), indent=2))
            return 0
        with (
            args.baseline.open(encoding="utf-8") as expected,
            args.draft.open(encoding="utf-8") as actual,
        ):
            result = compare_greedy(json.load(expected), json.load(actual))
        print(json.dumps(result, indent=2))
        return int(bool(result["mismatches"]))
    except urllib.error.HTTPError as error:
        print(
            f"benchmark failed: {error}: {error.read(4096).decode(errors='replace')}",
            file=sys.stderr,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
