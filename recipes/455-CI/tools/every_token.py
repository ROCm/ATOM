#!/usr/bin/env python3
"""Decode speed of an MLPerf Endpoint run over every generated token (reasoning + answer), from its events.jsonl.

    python3 every_token.py <tokenizer dir> <report dir> <gpus>

The client's `tps` counts each output as the model's chat template renders it
(mlcommons/endpoints 4b385eb, `metrics_aggregator/tokenization.py` `extract_tokenization_input`), and DeepSeek R1's
template renders only an assistant turn's content: the reasoning is never counted, so R1's `tps` moves with its
outputs rather than its speed (455-CI guide §4.1). This counts what the model generated, with its tokenizer, and
prints the generated tok/s per GPU over the run (first issue to last completion), TPOT over every generated token
and the reasoning share; the last line is the `note` for perf.csv.

events.jsonl, as the client writes it: one JSON object a line with `event_type`, `sample_uuid` and `timestamp_ns`;
a `sample.complete` event's `data` is a `TextModelOutput` (client `core/types.py`, array-like): `data[0]` the type
tag "TextModelOutput", `data[1]` the content and `data[2]` the reasoning, each a list of streamed text pieces or
null, `data[3]` structured tool calls; `data` is null for a query that failed after its first chunk
(client `endpoint_client/worker.py` `_handle_error`), and such samples are left out and counted in the note. Tool calls are not counted: DeepSeek R1 returned none (0 of the 2,751
samples of the 2026-12-12 and 2026-12-19 sessions).
"""

import json
import os
import statistics
import sys


def measure(lines, encode, gpus):
    """lines: events.jsonl lines; encode: text -> token ids. Returns a dict of the run's numbers."""
    issued, first, rows, errored = {}, {}, [], 0
    for line in lines:
        e = json.loads(line)
        kind, key, ts = e["event_type"], e.get("sample_uuid"), e["timestamp_ns"]
        if kind == "sample.issued":
            issued[key] = ts
        elif kind == "sample.recv_first":
            first[key] = ts
        elif kind == "sample.complete" and key in issued and key in first:
            data = e.get("data")
            # a query that failed after its first chunk: COMPLETE with null data
            if not data:
                errored += 1
                continue
            answer = len(encode("".join(data[1] or [])))
            reasoning = (
                len(encode("".join(data[2] or []))) if len(data) > 2 and data[2] else 0
            )
            rows.append((answer, reasoning, ts - first[key], ts))
    if not rows:
        raise SystemExit("no completed sample with issue and first-token events")
    gen = [a + r for a, r, _, _ in rows]
    tpot = sorted(d / (g - 1) / 1e6 for (_, _, d, _), g in zip(rows, gen) if g > 1)
    span = (max(r[3] for r in rows) - min(issued.values())) / 1e9
    return {
        "samples": len(rows),
        "tokens_per_turn": statistics.mean(gen),
        "reasoning_share": sum(r for _, r, _, _ in rows) / sum(gen),
        "tok_s_per_gpu": sum(gen) / span / gpus,
        "answer_tok_s_per_gpu": sum(a for a, _, _, _ in rows) / span / gpus,
        "tpot_p50_ms": statistics.median(tpot),
        "span_s": span,
        "errored": errored,
    }


def note(m):
    skipped = f", {m['errored']} failed samples left out" if m["errored"] else ""
    return (
        f"every generated token: {m['tok_s_per_gpu']:.2f} tok/s/GPU, TPOT p50 {m['tpot_p50_ms']:.1f} ms, "
        f"reasoning {m['reasoning_share']:.1%}{skipped} (tools/every_token.py)"
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
    with open(os.path.join(sys.argv[2], "events.jsonl")) as f:
        m = measure(
            f, lambda s: tok.encode(s, add_special_tokens=False), int(sys.argv[3])
        )
    print(
        f"samples {m['samples']} ({m['errored']} failed left out), generated tokens per turn {m['tokens_per_turn']:.1f}, "
        f"reasoning share {m['reasoning_share']:.1%}, over {m['span_s']:.0f} s"
    )
    print(
        f"generated tok/s/GPU {m['tok_s_per_gpu']:.2f} (answer only {m['answer_tok_s_per_gpu']:.2f}), "
        f"TPOT p50 {m['tpot_p50_ms']:.1f} ms"
    )
    print(note(m))


if __name__ == "__main__":
    main()
