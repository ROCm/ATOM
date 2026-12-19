"""Tests for every_token.py on a made-up events.jsonl (whitespace words as tokens, no tokenizer)."""

import json

import pytest
from every_token import measure, note


def event(kind, key, t_s, data=None):
    e = {"event_type": kind, "sample_uuid": key, "timestamp_ns": int(t_s * 1e9)}
    if data is not None:
        e["data"] = data
    return json.dumps(e)


def sample(key, t_issue, t_first, t_done, answer, reasoning):
    out = ["TextModelOutput", [answer], [reasoning] if reasoning else None, None]
    return [
        event("sample.issued", key, t_issue),
        event("sample.recv_first", key, t_first),
        event("sample.complete", key, t_done, out),
    ]


LINES = [
    event("session.start_performance_tracking", None, 0.0),
    # 3 answer + 7 reasoning tokens, 9 gaps over 0.9 s after the first token: TPOT 100 ms
    *sample("a", 0.0, 0.5, 1.4, "w " * 3, "r " * 7),
    # 5 answer tokens, no reasoning, 4 gaps over 0.2 s: TPOT 50 ms
    *sample("b", 1.0, 1.6, 1.8, "w " * 5, ""),
    # completed without an issue event: not counted
    event("sample.recv_first", "c", 1.0),
    event("sample.complete", "c", 1.5, ["TextModelOutput", ["w w"], None, None]),
]


def test_counts_reasoning_and_answer():
    m = measure(LINES, str.split, 2)
    assert m["samples"] == 2
    assert m["tokens_per_turn"] == 7.5  # (10 + 5) / 2
    assert m["reasoning_share"] == pytest.approx(7 / 15)
    # 15 tokens from the first issue (0.0 s) to the last completion (1.8 s), over 2 GPUs
    assert m["tok_s_per_gpu"] == pytest.approx(15 / 1.8 / 2)
    assert m["answer_tok_s_per_gpu"] == pytest.approx(8 / 1.8 / 2)
    assert m["tpot_p50_ms"] == pytest.approx(75.0)  # median of 100 and 50


def test_note_is_one_line():
    n = note(measure(LINES, str.split, 2))
    assert n.startswith(
        "every generated token: 4.17 tok/s/GPU, TPOT p50 75.0 ms, reasoning 46.7%"
    )
    assert "\n" not in n


def test_skips_a_sample_without_first_token_and_keeps_one_token_outputs_out_of_tpot():
    lines = [
        *LINES,
        # completed without a first-token event: not counted (no KeyError)
        event("sample.issued", "d", 1.0),
        event("sample.complete", "d", 1.5, ["TextModelOutput", ["w w w"], None, None]),
        # one generated token: counted, but has no gap for TPOT (no ZeroDivisionError)
        *sample("e", 1.0, 1.2, 1.2, "w", ""),
    ]
    m = measure(lines, str.split, 2)
    assert m["samples"] == 3  # a, b, e
    assert m["tok_s_per_gpu"] == pytest.approx(16 / 1.8 / 2)
    assert m["tpot_p50_ms"] == pytest.approx(75.0)  # still the median of a and b


def test_leaves_out_failed_samples_and_reads_a_short_data_array():
    lines = [
        *LINES,
        # failed after its first chunk: the client logs COMPLETE with null data
        event("sample.issued", "f", 1.0),
        event("sample.recv_first", "f", 1.1),
        json.dumps(
            {
                "event_type": "sample.complete",
                "sample_uuid": "f",
                "timestamp_ns": int(1.5e9),
                "data": None,
            }
        ),
        # an array without the reasoning element: counted, reasoning 0
        event("sample.issued", "g", 1.0),
        event("sample.recv_first", "g", 1.2),
        event("sample.complete", "g", 1.7, ["TextModelOutput", ["w " * 6]]),
    ]
    m = measure(lines, str.split, 2)
    assert m["samples"] == 3  # a, b, g
    assert m["errored"] == 1
    assert m["reasoning_share"] == pytest.approx(7 / 21)
    assert note(m).endswith(", 1 failed samples left out (tools/every_token.py)")
    assert "left out" not in note(measure(LINES, str.split, 2))


def test_no_samples():
    with pytest.raises(SystemExit):
        measure([event("session.started", None, 0.0)], str.split, 1)
