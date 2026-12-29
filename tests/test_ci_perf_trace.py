# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests for the opt-in perf-trace collection: the profile window, the PR
body tags and recipe lookup, and the sweep's trace layout."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from atom.model_engine.profile_window import ProfileWindow

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


request = load_script("perf_trace_request")
sweep = load_script("profile_sweep")
extract = load_script("extract_atom_shapes")


def run_window(window, has_prefill_per_forward):
    """The forwards the window captures before it closes."""
    captured = 0
    for has_prefill in has_prefill_per_forward:
        if window.is_closed():
            break
        window.record_forward(has_prefill)
        captured += 1
    return captured


def test_window_keeps_prefill_phase_then_decode_steps():
    # 3 prefill chunks interleaved with decodes, then steady decode.
    forwards = [True, False, True, False, True] + [False] * 100
    assert run_window(ProfileWindow(32, 0), forwards) == 5 + 32


def test_window_restarts_decode_count_after_a_prefill():
    forwards = [True] + [False] * 31 + [True] + [False] * 100
    assert run_window(ProfileWindow(32, 0), forwards) == 1 + 31 + 1 + 32


def test_window_max_forwards_bounds_a_prefill_heavy_run():
    assert run_window(ProfileWindow(32, 10), [True] * 100) == 10


def test_window_without_bounds_never_closes():
    assert run_window(ProfileWindow(0, 0), [False] * 1000) == 1000


def test_window_rejects_negative_bounds():
    with pytest.raises(ValueError):
        ProfileWindow(-1, 0)


BODY = """Trace-only run.
[perf-trace:Kimi-K3=kimi-k3]
[perf-trace:Kimi-K3 DSpark=kimi-k3-dspark]
[perf-trace-sweep:8192,1024,1,8,128,256]
[perf-trace-only]
"""


def test_tags_name_accuracy_models_and_cells():
    assert request.requested_cells(BODY) == {
        "Kimi-K3": "kimi-k3",
        "Kimi-K3 DSpark": "kimi-k3-dspark",
    }
    assert request.requested_sweep(BODY) == (8192, 1024, (1, 8, 128, 256))
    assert request.requested_sweep("") == request.DEFAULT_SWEEP


def test_sweep_tag_needs_a_concurrency():
    with pytest.raises(ValueError):
        request.requested_sweep("[perf-trace-sweep:8192,1024]")


MODELS = [
    {"model_name": "Kimi-K3", "test_level": "nightly"},
    {"model_name": "Kimi-K3 DSpark", "test_level": "nightly"},
    {"model_name": "Kimi-K3.1-Pro", "test_level": "pr"},
]


def test_only_tag_keeps_just_the_traced_models():
    names = [m["model_name"] for m in request.filter_matrix(MODELS, {"pr"}, BODY)]
    assert names == ["Kimi-K3", "Kimi-K3 DSpark"]


def test_trace_tag_adds_a_nightly_model_to_the_pr_matrix():
    body = "[perf-trace:Kimi-K3=kimi-k3]"
    names = [m["model_name"] for m in request.filter_matrix(MODELS, {"pr"}, body)]
    assert names == ["Kimi-K3", "Kimi-K3.1-Pro"]


def test_no_tags_leaves_the_matrix_alone():
    names = [m["model_name"] for m in request.filter_matrix(MODELS, {"pr"}, "")]
    assert names == ["Kimi-K3.1-Pro"]


def test_unknown_accuracy_model_fails_fast():
    with pytest.raises(ValueError):
        request.filter_matrix(MODELS, {"pr"}, "[perf-trace:Kimi-K9=kimi-k3]")


@pytest.mark.parametrize(
    ("cell", "expected_tail"),
    [
        (
            "kimi-k3",
            "--gpu-memory-utilization 0.93 --block-size 128 --no-enable_prefix_caching",
        ),
        (
            "kimi-k3-dspark",
            (
                "--method dspark --draft-model Inferact/Kimi-K3-DSpark "
                "--num-speculative-tokens 7 --max-num-seqs 64"
            ),
        ),
    ],
)
def test_recipe_is_the_benchmark_catalog_cell(cell, expected_tail):
    variant = request.recipe(cell)
    assert variant["path"] == "moonshotai/Kimi-K3"
    assert variant["args"].startswith("--kv_cache_dtype fp8 -tp 8 --trust-remote-code")
    assert variant["args"].endswith(expected_tail)


def test_recipe_rejects_an_unknown_cell():
    with pytest.raises(ValueError):
        request.recipe("kimi-k9")


def test_recipe_outputs_for_one_matrix_job(monkeypatch, capsys):
    monkeypatch.setenv("PR_BODY", BODY)
    assert request.main(["recipe", "Kimi-K3 DSpark"]) == 0
    out = capsys.readouterr().out
    assert "enabled=true\ncell=kimi-k3-dspark\n" in out
    assert "concurrencies=1,8,128,256\n" in out
    monkeypatch.setenv("PR_BODY", "")
    assert request.main(["recipe", "Kimi-K3"]) == 0
    assert capsys.readouterr().out == "enabled=false\n"


def write_gz(path, events=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as out:
        json.dump({"traceEvents": list(events)}, out)


def test_sweep_files_traces_per_concurrency_and_keeps_rank_dirs(tmp_path):
    for rank in ("rank_0", "rank_1"):
        write_gz(tmp_path / rank / "capture_traces" / f"bs_8_q_8_{rank}.json.gz")
        write_gz(tmp_path / rank / "Kimi-K3_ts_1.pt.trace.json.gz")
    assert sweep.move_traces(tmp_path, "kimi-k3-graph-capture", "capture_traces/*") == 2
    assert sweep.move_traces(tmp_path, "kimi-k3-8192-1024-8", "*.pt.trace.json.gz") == 2
    # The server keeps writing into its rank dirs: they must stay.
    assert (tmp_path / "rank_0").is_dir() and (tmp_path / "rank_1").is_dir()
    assert (
        tmp_path / "kimi-k3-8192-1024-8/rank_1/Kimi-K3_ts_1.pt.trace.json.gz"
    ).is_file()
    assert (
        tmp_path / "kimi-k3-graph-capture/rank_0/capture_traces/bs_8_q_8_rank_0.json.gz"
    ).is_file()
    # extract_atom_shapes.py reads the config from the directory above the rank.
    cfg, rank, kind, _, _ = extract.metadata(
        "kimi-k3-8192-1024-8/rank_1/Kimi-K3_ts_1.pt.trace.json.gz", "fallback"
    )
    assert (cfg, rank, kind) == ("kimi-k3-8192-1024-8", "rank_1", "runtime")


def test_sweep_prompts_are_exact_and_reproducible():
    first = sweep.prompt_token_ids(8 * 10**4, 8192)
    assert len(first) == 8192 and first == sweep.prompt_token_ids(8 * 10**4, 8192)
    assert first != sweep.prompt_token_ids(8 * 10**4 + 1, 8192)
