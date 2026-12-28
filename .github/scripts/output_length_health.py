# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Flag an accuracy run whose every request ran to the generation limit.

Run after lm_eval, while the server is still up. It sends no request: it reads
the server's cumulative ``atom:requests_finished_total`` and
``atom:generation_tokens_total`` from ``/metrics``. A healthy GSM8K run stops on
its stop sequence well before ``max_gen_toks``; a run whose average output is
within ``--threshold`` of the limit never emitted a stop, i.e. the model was
producing wrong tokens from the start. Reporting only: the verdict goes into the
result JSON's ``atom_ci_metadata.output_length_health`` and pass/fail is
unchanged.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

LM_EVAL_DEFAULT_MAX_GEN_TOKS = 256
REQUESTS = "atom:requests_finished_total"
TOKENS = "atom:generation_tokens_total"


def read_counters(port):
    url = f"http://localhost:{port}/metrics"
    with urllib.request.urlopen(url, timeout=30) as r:
        text = r.read().decode()
    counters = {}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name in (REQUESTS, TOKENS):
            counters[name] = float(value)
    return counters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-file", required=True)
    ap.add_argument("--port", default="8000")
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    with open(args.result_file, encoding="utf-8") as f:
        data = json.load(f)
    limits = {
        cfg.get("generation_kwargs", {}).get(
            "max_gen_toks", LM_EVAL_DEFAULT_MAX_GEN_TOKS
        )
        for cfg in data.get("configs", {}).values()
    }
    if len(limits) != 1:
        print(f"output_length_health: skipped, generation limits {sorted(limits)}")
        return 0
    max_gen_toks = limits.pop()
    samples = sum(n.get("effective", 0) for n in data.get("n-samples", {}).values())

    # The exporter refreshes on an interval; wait until it has every sample.
    counters = {}
    for _ in range(15):
        try:
            counters = read_counters(args.port)
        except (urllib.error.URLError, OSError) as e:
            print(f"output_length_health: skipped, /metrics unreachable: {e!r}")
            return 0
        if counters.get(REQUESTS, 0) >= samples:
            break
        time.sleep(2)
    requests = counters.get(REQUESTS, 0)
    tokens = counters.get(TOKENS, 0)
    if requests < samples or requests == 0:
        print(
            f"output_length_health: skipped, {requests:.0f} finished requests "
            f"for {samples} samples"
        )
        return 0

    avg = tokens / requests
    ratio = avg / max_gen_toks
    verdict = "all_hit_max_tokens" if ratio >= args.threshold else "ok"
    health = {
        "verdict": verdict,
        "requests_finished": int(requests),
        "generation_tokens": int(tokens),
        "samples": samples,
        "max_gen_toks": max_gen_toks,
        "avg_tokens_per_request": round(avg, 1),
        "avg_to_limit_ratio": round(ratio, 3),
    }
    data.setdefault("atom_ci_metadata", {})["output_length_health"] = health
    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"output_length_health: {json.dumps(health)}")
    if verdict != "ok":
        print(
            "::error title=Every request ran to max_gen_toks::"
            f"{int(requests)} requests averaged {avg:.1f} of {max_gen_toks} "
            "tokens; the model never emitted a stop sequence."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
