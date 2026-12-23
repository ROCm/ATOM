# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native prefill graph metadata published through device buffers."""

import pytest


@pytest.mark.parametrize("cache_dtype", ["fp4", "fp8"])
@pytest.mark.parametrize(
    "phase", ["prefill", "single_token_prefill", "decode", "verify"]
)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("publication", ["packed"])
def test_prefill_attention_graph_fixes_only_prefill_request_capacity(
    monkeypatch, cache_dtype, phase, bounded, publication
):
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_attention_graph_fixes_only_prefill_request_capacity,
    )

    check_prefill_attention_graph_fixes_only_prefill_request_capacity(
        monkeypatch, cache_dtype, phase, bounded, publication
    )


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("token_bucket", [12, 24])
def test_prefill_slots_cover_the_padded_dspark_batch(token_bucket, device):
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_slots_cover_the_padded_dspark_batch,
    )

    check_prefill_slots_cover_the_padded_dspark_batch(token_bucket, device)


@pytest.mark.parametrize("publication", ["packed"])
def test_prefill_replay_boundaries_publish_before_layers(monkeypatch, publication):
    """Resumed/empty transitions reuse addresses, with no layer-local upload."""
    from tests.attentions.deepseek_v41.prefill_graph_checks import (
        check_prefill_replay_boundaries_publish_before_layers,
    )

    check_prefill_replay_boundaries_publish_before_layers(monkeypatch, publication)
