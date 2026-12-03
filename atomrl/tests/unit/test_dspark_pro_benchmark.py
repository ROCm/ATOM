# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from atomrl.core.config import load_config

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/SDDD/Kimi_K3_1_Pro_SDDD_MI350_ATOM"
)
ARMED = (
    "INFO Lossless speculative sampling armed: draft q store 8 slots x "
    "[7, top 2048 of 163840] (1.0 MiB) + 2.0 MiB draft scratch"
)


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location(
        "pro_benchmark_client", EXAMPLE / "benchmark/run_client.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("recipe", "steps"), [("train_from_scratch", 0), ("smoke_test", 1)]
)
def test_shipped_recipe_requests_the_exact_teacher_backend(recipe, steps, monkeypatch):
    from atomrl.engine.inference.atom_teacher_engine import (
        _prepare_atom_teacher_settings,
    )

    monkeypatch.setenv("MODEL_PATH", "/model")
    monkeypatch.setenv("DATASET_PATH", "/data/train.jsonl")
    config = load_config(EXAMPLE / "configs" / f"{recipe}.yaml")
    teacher, spec = config.algorithm.teacher, config.algorithm.spec_distill
    settings, allocator, variant = _prepare_atom_teacher_settings(
        teacher.atom, teacher.tensor_parallel_size, spec.aux_hidden_state_layer_ids
    )
    assert variant == "kimi_k3_1_pro" and allocator == "expandable_segments:True"
    assert settings["runner_qualname"].endswith(".KimiK31ProTeacherRunner")
    assert settings["decode_context_parallel_size"] == teacher.tensor_parallel_size == 8
    assert config.algorithm.draft.block_causal and spec.require_compiled_flex
    assert config.num_training_steps == steps


@pytest.mark.parametrize(
    "log",
    [
        "",
        ARMED.replace("[7,", "[6,"),
        ARMED + "\nATOM_SPEC_LOSSLESS_SAMPLING needs aiter. Falling back to greedy.",
    ],
)
def test_sampled_benchmark_refuses_unarmed_or_fallback_servers(
    client, tmp_path, monkeypatch, log
):
    log_path = tmp_path / "server.log"
    log_path.write_text(log)
    calls = []
    monkeypatch.setattr(client, "_call_json", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="arming signal|fell back"):
        client.run(
            SimpleNamespace(
                mode="dspark-sampled",
                num_prompts=1,
                max_tokens=8,
                request_timeout=1,
                server_log=log_path,
            )
        )
    assert not calls


def test_sampled_benchmark_records_verified_mode_and_request(
    client, tmp_path, monkeypatch
):
    log_path = tmp_path / "server.log"
    log_path.write_text(ARMED)
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"id":"q1","prompt":"What is two plus two?"}\n')
    seen = []

    def request(url, timeout, body):
        seen.append((url, body))
        return {
            "prompt_token_ids": [71, 3],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2},
            "choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(client, "_call_json", request)
    monkeypatch.setattr(client, "_stats", lambda *args: None)
    monkeypatch.setattr(client, "_acceptance", lambda *args: {"verified": True})
    report = client.run(
        SimpleNamespace(
            mode="dspark-sampled",
            num_prompts=1,
            max_tokens=8,
            request_timeout=1,
            server_log=log_path,
            questions=questions,
            base_url="http://localhost",
            image_id="test-image",
        )
    )
    assert report["lossless_arm_evidence"] in ARMED
    assert report["protocol"]["num_speculative_tokens"] == 7
    [(url, body)] = seen
    assert url.endswith("/v1/chat/completions")
    assert body["temperature"] == 1 and body["top_p"] == 0.95
