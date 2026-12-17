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


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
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
    monkeypatch, arch, dtype, dpa, decoder_replay, exclusion, fusion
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
    gfx = "gfx942" if exclusion == "other_arch" else arch
    monkeypatch.setattr(backend.envs, "_runs_on_gfx950", lambda: gfx == "gfx950")
    monkeypatch.setattr(backend.envs, "_runs_on_gfx1250", lambda: gfx == "gfx1250")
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


def _handoff_builder(flag):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    geo = V41PoolGeometry(
        1, (), 32, 4, 512, 32, kv_dtype="fp8", speculative_tokens=2, layer_ratios=(0,)
    )
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geo, "cpu", 32
    builder.max_bs = 4
    builder.score_workspace = None
    builder._prefill_window_staging = None
    builder._prefill_window_fusion = flag
    builder.cache = PagedAttentionCache(
        geo, 4, 4, "cpu", max_tokens=8, fuse_norm_prefill=flag
    )
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(4, 8, 2, "cpu", geo)
    )
    return builder


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("phase", ["prefill", "decode", "verify", "dummy_prefill"])
def test_builder_hands_the_fusion_policy_to_its_steps(flag, phase):
    """The policy flag reaches `BatchStep.prefill_window_fusion` through the
    builder's own step production, for prefill steps alone."""
    builder = _handoff_builder(flag)
    is_prefill = phase in ("prefill", "dummy_prefill")
    length = {"prefill": 2, "dummy_prefill": 2, "decode": 1, "verify": 3}[phase]
    count = 2
    batch = SimpleNamespace(
        is_dummy_run=phase == "dummy_prefill",
        is_final_chunk=None,
        replaying={},
        state_slots_committed=[] if phase == "dummy_prefill" else list(range(count)),
        req_ids=(-1,) * count if phase == "dummy_prefill" else tuple(range(count)),
        num_scheduled_tokens=(length,) * count,
        context_lens=(8 + length,) * count,
        block_tables=((0, 1),) * count,
        total_seqs_num=count,
        total_tokens_num=count * length,
    )
    counts = builder.prepare_query_metadata(
        np.asarray((length,) * count, dtype=np.int32), count, 8
    )
    for name, width in counts.items():
        builder.model_runner.forward_vars[name].copy_to_gpu(width)
    metadata, _ = builder._prepare(
        batch,
        count,
        8,
        is_prefill=is_prefill,
        tentative=phase == "verify",
        max_q_len=None if is_prefill else length,
    )
    step = metadata.step
    assert step.decode is (not is_prefill)
    # A dummy prefill runs on a private scratch cache, built with the same flag.
    assert metadata.cache._fuse_norm_prefill is flag
    assert step.prefill_window_fusion is (flag and is_prefill)


@pytest.mark.parametrize("flag", [False, True])
def test_decoder_tail_step_stays_unfused(flag):
    """A bounded-replay tail records in a request graph and is built apart from
    the forward's step: it keeps the deferred commit whatever the policy says."""
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DECODER_ROWS,
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    geom = V41PoolGeometry(2, (), 32, 128, 512, 32, kv_dtype="fp8", layer_ratios=(0, 0))
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geom, "cpu", 32
    builder.max_bs, builder.max_num_batched_tokens = 8, 256
    builder._decoder_replays = True
    builder._prefill_window_fusion = flag
    buffers = metadata_buffers(8, 256, 16, "cpu", geom)
    builder.model_runner = SimpleNamespace(forward_vars=buffers)
    buffers.update(
        builder._step_buffer_copies(DECODER_ROWS, builder._step_buffer_names())
        | builder._decoder_layout_buffers()
    )
    builder.cache = PagedAttentionCache(
        geom, 16, 8, "cpu", max_tokens=256, fuse_norm_prefill=flag
    )
    lengths = (128, 128)
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_final_chunk=np.ones(2, dtype=np.bool_),
        replaying={},
        state_slots_committed=[1, 0],
        req_ids=(0, 1),
        num_scheduled_tokens=lengths,
        context_lens=tuple(32 + x for x in lengths),
        block_tables=(tuple(range(16)),) * 2,
        total_seqs_num=2,
        total_tokens_num=256,
    )
    counts = builder.prepare_query_metadata(np.array(lengths, dtype=np.int32), 2, 256)
    for name, width in counts.items():
        buffers[name].copy_to_gpu(width)
    meta, _ = builder._prepare(batch, 2, 256, is_prefill=True)
    assert meta.step.prefill_window_fusion is flag
    assert meta.step.decoder.tail.prefill_window_fusion is False
