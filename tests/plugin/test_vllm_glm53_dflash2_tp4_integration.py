# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in real TP4 GLM-5.3-Flash DFlash2 lifecycle validation.

Each matrix cell starts fresh target-only and DFlash servers. Forced cells
replace accepted draft IDs with target greedy IDs before rejection sampling,
so committed output remains a target-only state oracle while every accepted
prefix, rejection, relocation, and next step is exercised.

Run widths 1/3/7, private draft KV bf16/fp8, accepted counts 0..S, then real:

    ATOM_RUN_GLM53_DFLASH2_TP4_INTEGRATION=1
    ATOM_GLM53_TARGET_MODEL=/models/GLM-5.3-Flash
    ATOM_GLM53_DFLASH2_MODEL=/models/GLM-5.3-Flash-DFlash2
    ATOM_GLM53_DFLASH2_WIDTH=1|3|7
    ATOM_GLM53_DFLASH2_DRAFT_KV_DTYPE=bf16|fp8
    ATOM_GLM53_DFLASH2_ACCEPTED_DRAFTS=0..S|real
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest
import requests

from tests.plugin.dflash2_tp4_helpers import (
    accepted_per_position,
    accepted_values,
    assert_semantic_state,
    completion,
    free_port,
    gfx950_tp4_available,
    metric_sum,
    speculative_config,
    wait_ready,
)

_OPT_IN = os.getenv("ATOM_RUN_GLM53_DFLASH2_TP4_INTEGRATION") == "1"
_TARGET = os.getenv("ATOM_GLM53_TARGET_MODEL", "")
_DRAFT = os.getenv("ATOM_GLM53_DFLASH2_MODEL", "")
_WIDTH = int(os.getenv("ATOM_GLM53_DFLASH2_WIDTH", "0") or 0)
_ACCEPTED = os.getenv("ATOM_GLM53_DFLASH2_ACCEPTED_DRAFTS", "")
_DRAFT_KV_DTYPE = os.getenv("ATOM_GLM53_DFLASH2_DRAFT_KV_DTYPE", "")
_completion = partial(completion, model=_TARGET)
_VLLM_DRAFT_KV_DTYPE = {
    "bf16": "bfloat16",
    "fp8": "fp8",
}.get(_DRAFT_KV_DTYPE)
_TIMEOUT = int(os.getenv("ATOM_GLM53_DFLASH2_TIMEOUT", "2400"))


_ENABLED = (
    _OPT_IN
    and bool(_TARGET)
    and bool(_DRAFT)
    and _WIDTH in {1, 3, 7}
    and _ACCEPTED in accepted_values(_WIDTH)
    and _DRAFT_KV_DTYPE in {"bf16", "fp8"}
    and gfx950_tp4_available()
)
pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason=(
        "set GLM-5.3-Flash TP4 target/draft paths, width 1|3|7, accepted "
        "drafts 0..S|real and draft KV bf16|fp8, and expose four gfx950 GPUs"
    ),
)


def _common_command(port: int) -> list[str]:
    launcher = (
        [os.getenv("ATOM_GLM53_VLLM_LAUNCHER", "vllm")]
        if _ACCEPTED == "real"
        else [
            sys.executable,
            "-m",
            "tests.plugin.dflash2_target_preserving_launcher",
        ]
    )
    return [
        *launcher,
        "serve",
        _TARGET,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "4",
        "--trust-remote-code",
        "--kv-cache-dtype",
        "fp8",
        "--block-size",
        "64",
        "--max-model-len",
        "16384",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-prefix-caching",
    ]


@contextmanager
def _server(command: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_env = {
        **os.environ,
        "AITER_LOG_LEVEL": "WARNING",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    server_env.pop("ATOM_DISABLE_VLLM_PLUGIN", None)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=server_env,
            start_new_session=True,
        )
    try:
        port = int(command[command.index("--port") + 1])
        wait_ready(process, f"http://127.0.0.1:{port}", log_path, timeout=_TIMEOUT)
        yield f"http://127.0.0.1:{port}"
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


def test_real_tp4_capture_draft_verify_and_state_settlement(tmp_path):
    from transformers import AutoConfig, AutoTokenizer

    from atom.spec_decode.dflash2_contract import validate_dflash2_admission

    target_config = AutoConfig.from_pretrained(_TARGET, trust_remote_code=True)
    draft_config = AutoConfig.from_pretrained(_DRAFT, trust_remote_code=True)
    geometry = validate_dflash2_admission(
        draft_config,
        target_config,
        _WIDTH,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert geometry.profile.profile_id == "glm53_flash"
    assert geometry.target_layer_ids == (5, 14, 24, 33, 42)
    assert geometry.tap_width == 5 * 4096
    assert geometry.num_hidden_layers == 5
    assert target_config.get_text_config().hc_mult == 4
    assert target_config.get_text_config().index_kpool == 4
    assert target_config.get_text_config().index_topk == 2048

    speculative = speculative_config(_WIDTH, _DRAFT_KV_DTYPE, _ACCEPTED, _DRAFT)
    reference_port = free_port()
    dflash_port = free_port()
    reference_log = Path(
        os.getenv(
            "ATOM_GLM53_REFERENCE_LOG",
            str(tmp_path / "glm53-flash-target-only.log"),
        )
    )
    dflash_log = Path(
        os.getenv(
            "ATOM_GLM53_DFLASH2_INTEGRATION_LOG",
            str(
                tmp_path / f"glm53-flash-dflash2-s{_WIDTH}-"
                f"{_DRAFT_KV_DTYPE}-{_ACCEPTED}.log"
            ),
        )
    )
    prefix = "Analyze integer arithmetic carefully. " * 450
    first_prompt = prefix + "\nCompute 37 * 19."
    second_prompt = prefix + "\nCompute 41 * 23."
    tokenizer = AutoTokenizer.from_pretrained(_TARGET, trust_remote_code=True)

    with _server(_common_command(reference_port), reference_log) as reference_url:
        reference_first = _completion(reference_url, first_prompt)
        reference_second = _completion(reference_url, second_prompt)
        completion_ids = tokenizer.encode(
            reference_first["choices"][0]["text"], add_special_tokens=False
        )
        committed_count = (
            min(_WIDTH + 1, len(completion_ids))
            if _ACCEPTED == "real"
            else min(int(_ACCEPTED) + 1, len(completion_ids))
        )
        committed_text = tokenizer.decode(
            completion_ids[:committed_count], skip_special_tokens=False
        )
        committed_prompt = first_prompt + committed_text
        reference_next = _completion(reference_url, committed_prompt, max_tokens=8)

    command = [
        *_common_command(dflash_port),
        "--speculative-config",
        json.dumps(speculative, separators=(",", ":")),
    ]
    with _server(command, dflash_log) as base_url:
        # This exceeds index_topk=2048, so target verification consumes the
        # pooled index cache. The next-step continuation is the observable
        # digest of KDA, MLA, index/k-pool-tail and draft proposal-KV state.
        first = _completion(base_url, first_prompt)
        second = _completion(base_url, second_prompt)
        next_step = _completion(base_url, committed_prompt, max_tokens=8)
        assert first["usage"]["prompt_tokens"] > 2048
        assert second["usage"]["prompt_tokens"] > 2048
        assert_semantic_state(first, reference_first)
        assert_semantic_state(second, reference_second)
        assert_semantic_state(next_step, reference_next)

        if _ACCEPTED == "real":
            sampled = _completion(
                base_url,
                "Complete exactly: 2 + 2 = ",
                max_tokens=16,
                temperature=1.0,
                top_p=0.95,
            )
            assert sampled["usage"]["completion_tokens"] > 0

        metrics_response = requests.get(f"{base_url}/metrics", timeout=30)
        metrics_response.raise_for_status()
        metrics = metrics_response.text
        num_drafts = metric_sum(metrics, "vllm:spec_decode_num_drafts")
        draft_tokens = metric_sum(metrics, "vllm:spec_decode_num_draft_tokens")
        accepted_tokens = metric_sum(metrics, "vllm:spec_decode_num_accepted_tokens")
        prefix_hits = metric_sum(metrics, "vllm:prefix_cache_hits")
        assert num_drafts is not None and num_drafts > 1
        assert draft_tokens is not None and draft_tokens >= num_drafts * _WIDTH
        assert accepted_tokens is not None
        assert prefix_hits is not None and prefix_hits > 0

        if _ACCEPTED == "real":
            assert 0 < accepted_tokens <= draft_tokens
            print(
                json.dumps(
                    {
                        "width": _WIDTH,
                        "draft_kv_dtype": _DRAFT_KV_DTYPE,
                        "num_drafts": num_drafts,
                        "draft_tokens": draft_tokens,
                        "accepted_tokens": accepted_tokens,
                        "acceptance_rate": accepted_tokens / draft_tokens,
                    },
                    sort_keys=True,
                )
            )
        else:
            expected = int(_ACCEPTED)
            assert accepted_tokens == pytest.approx(num_drafts * expected)
            per_position = accepted_per_position(metrics)
            assert set(range(_WIDTH)) <= set(per_position)
            for position in range(_WIDTH):
                expected_count = num_drafts if position < expected else 0
                assert per_position[position] == pytest.approx(expected_count)

    log = dflash_log.read_text(encoding="utf-8", errors="replace")
    assert (
        "DFlash2 private KV bound: profile=glm53_flash layers=5 "
        f"requested={_VLLM_DRAFT_KV_DTYPE}"
    ) in log
