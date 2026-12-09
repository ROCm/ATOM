# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU tests of the engine-level half of the SWA window pool's decision
(`swa_pool_refusal`) and of its sizing (`swa_pool_plan`).
"""

from types import SimpleNamespace

from atom.model_engine.swa_window_pool import (
    DECODE_SLACK_TOKENS,
    swa_pool_plan,
    swa_pool_refusal,
)


def _config(**kw):
    base = {
        "swa_window_kv_pool": True,
        "kv_cache_dtype": "fp8",
        "kv_transfer_config": {},
        "enable_rapidserve": False,
        "enable_mixed_prefill_decode": False,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "speculative_config": None,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_the_pool_is_on_for_a_plain_engine_and_says_why_it_is_not_otherwise():
    assert swa_pool_refusal(_config()) is None
    assert swa_pool_refusal(_config(kv_cache_dtype="bf16")) is None
    assert "--no-swa-window-kv-pool" in swa_pool_refusal(
        _config(swa_window_kv_pool=False)
    )
    assert "connector" in swa_pool_refusal(
        _config(kv_transfer_config={"kv_connector": "x"})
    )
    for key, value, word in (
        ("kv_cache_dtype", "fp4", "fp4"),
        ("enable_rapidserve", True, "RapidServe"),
        ("enable_mixed_prefill_decode", True, "mixed"),
        ("pipeline_parallel_size", 2, "pipeline"),
        ("decode_context_parallel_size", 2, "decode context"),
        ("prefill_context_parallel_size", 2, "prefill context"),
        ("sequence_parallel_size", 2, "sequence"),
        ("enable_tbo", True, "two-batch"),
        ("enable_tbo_decode", True, "two-batch"),
        ("enable_dp_attention", True, "data-parallel attention"),
    ):
        assert word in swa_pool_refusal(_config(**{key: value})), key


def test_speculative_tokens_must_fit_the_decode_slack():
    ok = SimpleNamespace(num_speculative_tokens=DECODE_SLACK_TOKENS - 1)
    too_many = SimpleNamespace(num_speculative_tokens=DECODE_SLACK_TOKENS)
    assert swa_pool_refusal(_config(speculative_config=ok)) is None
    assert "speculative" in swa_pool_refusal(_config(speculative_config=too_many))


def test_pool_plan_numbers():
    # a 2K window over 64-token blocks, 13 sequences, 24K-token chunks
    per_req, extra = swa_pool_plan(13, 24576, 2048, 64)
    assert per_req == 69
    assert 4000 < 13 * per_req + extra < 6000
    # a 128-token window over 16-token blocks (8 blocks behind a boundary)
    per_req, extra = swa_pool_plan(256, 8192, 128, 16)
    assert per_req == 2 * 8 + 2 + 3
    pages = 256 * per_req + extra
    # a request's window is a few dozen tokens of a block's worth each: the pool
    # is a rounding error beside the history it replaces
    assert 4096 < pages < 12000
