# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Prefill SWA window fusion: where it is enabled, and its ring boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module", autouse=True)
def backend_imports():
    with atom_without_aiter():
        yield


@pytest.mark.parametrize(
    "dtype,dpa,decoder_replay,exclusion,fusion",
    [
        ("fp8", False, False, None, True),
        ("fp8", True, False, None, True),
        ("fp8", False, True, None, True),
        ("fp8", True, True, None, True),
        ("fp4", False, False, None, True),
        ("fp4", True, False, None, True),
        ("fp4", False, True, None, True),
        ("fp4", True, True, None, True),
        ("fp4", False, False, "a8w4_off", False),
        ("fp4", True, True, "a8w4_off", False),
        ("bf16", False, False, None, False),
        ("bf16", True, False, None, False),
        ("bf16", False, True, None, False),
        ("bf16", True, True, None, False),
        ("fp8", False, True, "plugin_config", False),
        ("fp8", True, False, "plugin_config", False),
        ("fp4", False, True, "disagg_is_decode", False),
        ("fp4", True, False, "disagg_is_decode", False),
        ("fp8", False, True, "enable_tbo", False),
        ("fp4", True, False, "enable_tbo", False),
        ("fp8", False, False, "other_arch", False),
        ("fp8", True, True, "other_arch", False),
        ("fp4", False, True, "other_arch", False),
        ("fp4", True, False, "other_arch", False),
    ],
)
def test_prefill_window_fusion_policy(
    monkeypatch, dtype, dpa, decoder_replay, exclusion, fusion
):
    import json
    from pathlib import Path

    from atom.model_ops.attentions.backends import CommonAttentionBuilder
    from atom.model_ops.attentions.deepseek_v41 import backend
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.models.deepseek_v41.config import normalize_hf_config
    from tests.attentions.deepseek_v41.helpers import metadata_buffers

    fixture = Path(__file__).parents[2] / "models/deepseek_v41/fixtures/config.json"
    runner = SimpleNamespace(
        block_size=256,
        forward_vars=metadata_buffers(2, 16, 8, "cpu"),
        config=SimpleNamespace(
            hf_config=normalize_hf_config(json.loads(fixture.read_text())),
            speculative_config=None,
            plugin_config=None,
            disagg_is_decode=False,
            enable_dp_attention=dpa,
            enable_decoder_swa_bounded_replay=decoder_replay,
            kv_cache_dtype=dtype,
            index_cache_dtype="fp8",
            index_cache_layout="fp8",
            enable_tbo=False,
            load_dummy=True,
            gpu_memory_utilization=0.75,
        ),
    )
    if exclusion not in (None, "a8w4_off", "other_arch"):
        setattr(runner.config, exclusion, True)

    def initialize_base(self, model_runner):
        self.model_runner, self.device = model_runner, "cpu"
        self.max_bs, self.max_num_batched_tokens, self.block_table_cols = 2, 16, 8

    monkeypatch.setattr(CommonAttentionBuilder, "__init__", initialize_base)
    monkeypatch.setattr(DeepseekV41MetadataBuilder, "_page_bound", lambda *_: 4)
    monkeypatch.setattr(
        backend.envs, "_runs_on_gfx950", lambda: exclusion != "other_arch"
    )
    monkeypatch.setattr(
        backend,
        "configured_a8w4_attention",
        lambda cfg, _: cfg.kv_cache_dtype == "fp4" and exclusion != "a8w4_off",
    )
    builder = DeepseekV41MetadataBuilder(runner)
    assert builder._decoder_replays is decoder_replay
    assert builder._prefill_window_fusion is fusion


@pytest.mark.parametrize("device", ["cpu"])
@pytest.mark.parametrize("fused", [False, True])
def test_zero_floor_resume_publishes_cached_boundaries_only_when_fused(device, fused):
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

    geo = V41PoolGeometry(1, (), 32, 4, 512, 32, kv_dtype="fp8", layer_ratios=(0,))
    cache = PagedAttentionCache(
        geo, 4, 5, device, max_tokens=8, fuse_norm_prefill=fused
    )

    def publish(floors, cached, decode=False):
        step = SimpleNamespace(
            request_floors=np.array(floors, dtype=np.int32),
            request_cached_until=np.array(cached, dtype=np.int32),
            positions=torch.zeros(8, dtype=torch.int32, device=device),
            decode=decode,
        )
        cache.publish_replay_layout(step, 4)
        return step

    step = publish([0, 0], [16, 0])
    if fused:
        assert step.swa_replay_start.tolist() == [0, 0, 0, 0]
        # A resume from position zero still needs the commit boundary: keeping
        # the five-row shared zero buffer would overwrite already-cached rows.
        # The fused producer indexes by padded query row, so the rows pad.
        assert step.swa_cached_until.tolist() == [16, 0, 0, 0]
    else:
        # Without the fused producer the cache's shared zeros stay, as before.
        zeros = cache._replay_start_zeros(4)
        assert step.swa_replay_start is zeros
        assert step.swa_cached_until is zeros
        assert not zeros.any()
    # Nonzero floors: the fused rows pad to the step width, the others keep the
    # request-count upload.
    step = publish([3, 0], [16, 0])
    expected = [3, 0, 0, 0] if fused else [3, 0]
    assert step.swa_replay_start.tolist() == expected
    assert step.swa_cached_until.tolist() == [16, 0, 0, 0][: len(expected)]
    # A decode step keeps the zeros.
    step = publish([3, 0], [16, 0], decode=True)
    assert not step.swa_replay_start.any() and not step.swa_cached_until.any()
