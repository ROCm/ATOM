# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The GDN prefill front's host wiring, on CPU.

What the SGLang plugin hands the front for an extend batch, and when the front's
128-token conv schedule is built: by the first layer aiter accepts, once a batch,
and never for layers aiter rejects. The kernel runs in
tests/model_ops/test_gdn_prefill_front_gpu.py.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

LENGTHS = (8, 12)
# One TP2 rank of Qwen3.8's GDN: 8 key and 24 value heads of dim 128.
K_HEADS, V_HEADS, HEAD_DIM = 8, 24, 128
CONV_DIM = (2 * K_HEADS + V_HEADS) * HEAD_DIM


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            front=load("atom.model_ops.fla_ops.gdn_prefill_front"),
            plugin=load("atom.plugin.sglang.attention_backend.attention_gdn"),
        )


class _Aiter:
    """aiter's front: whether it accepts a layer, the schedules it builds, and
    the schedule each launch is given."""

    def __init__(self, accepts):
        self.accepts, self.builds, self.launches = accepts, [], []

    def supported(self, qkv, weight, conv_state, num_k_heads, num_v_heads, **_):
        return self.accepts

    def build(self, lengths, *, query_start_loc, block_sizes):
        self.builds.append((lengths, query_start_loc, block_sizes))
        return object()

    def run(self, qkv, weight, conv_state, *args, metadata, **_):
        self.launches.append(metadata)
        num_tokens = qkv.shape[0]
        return (
            qkv.new_zeros(1, num_tokens, K_HEADS, HEAD_DIM),
            qkv.new_zeros(1, num_tokens, K_HEADS, HEAD_DIM),
            qkv.new_zeros(1, num_tokens, V_HEADS, HEAD_DIM),
        )


@pytest.fixture
def fake_aiter(mods, monkeypatch):
    """The flag on, and CPU tensors standing in for the GPU ones the front takes."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mods.front, "_ENABLED", True)
    monkeypatch.setenv("ATOM_ENABLE_GDN_PREFILL_FRONT", "1")
    monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", "0")
    # The conv1d program map is a Triton kernel.
    monkeypatch.setattr(
        mods.plugin,
        "compute_causal_conv1d_metadata",
        lambda query_start_loc, num_tokens: (None, None, None),
    )

    def install(accepts):
        aiter = _Aiter(accepts)
        monkeypatch.setattr(
            mods.front, "_ops", lambda: (aiter.run, aiter.supported, aiter.build)
        )
        return aiter

    return install


def _extend_metadata(mods, **forward_batch):
    """The GDN metadata the plugin builds for a two-request extend batch."""
    extend = SimpleNamespace(
        is_target_verify=lambda: False,
        is_decode_or_idle=lambda: False,
        is_extend=lambda: True,
    )
    linear_backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            query_start_loc=torch.tensor([0, 8, 20], dtype=torch.int32),
            mamba_cache_indices=torch.tensor([3, 5], dtype=torch.int32),
            logical_num_tokens=sum(LENGTHS),
        )
    )
    batch = SimpleNamespace(
        forward_mode=extend,
        batch_size=len(LENGTHS),
        extend_prefix_lens=torch.tensor([0, 4]),
        **forward_batch,
    )
    return mods.plugin.SGLangGDNForwardContext._build_gdn_metadata(
        batch, linear_backend
    )


def _layer(mods, metadata):
    """One GDN layer's call to the front, as GatedDeltaNet.forward makes it."""
    return mods.front.try_prefill_front(
        torch.zeros(sum(LENGTHS), CONV_DIM, dtype=torch.bfloat16),
        torch.zeros(CONV_DIM, 4, dtype=torch.bfloat16),
        torch.zeros(6, CONV_DIM, 3, dtype=torch.bfloat16),
        metadata.non_spec_state_indices_tensor,
        metadata.non_spec_state_indices_in_tensor,
        metadata.has_initial_state,
        metadata.non_spec_query_start_loc,
        K_HEADS,
        V_HEADS,
        head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM,
        bias=None,
        activation="silu",
        schedule=metadata.prefill_front_metadata,
        block_state_updates=False,
    )


def test_plugin_hands_over_the_host_lengths_and_builds_nothing(
    mods, fake_aiter, monkeypatch
):
    aiter = fake_aiter(accepts=True)
    metadata = _extend_metadata(mods, extend_seq_lens_cpu=list(LENGTHS))
    schedule = metadata.prefill_front_metadata
    assert schedule.lengths == LENGTHS
    assert schedule.query_start_loc is metadata.non_spec_query_start_loc
    # Without the scheduler's host lengths there is no device-to-host fallback.
    assert _extend_metadata(mods).prefill_front_metadata is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    capturing = _extend_metadata(mods, extend_seq_lens_cpu=list(LENGTHS))
    assert capturing.prefill_front_metadata is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv("ATOM_ENABLE_GDN_PREFILL_FRONT")
    flag_off = _extend_metadata(mods, extend_seq_lens_cpu=list(LENGTHS))
    assert flag_off.prefill_front_metadata is None
    assert aiter.builds == []


def test_layers_aiter_rejects_build_no_schedule(mods, fake_aiter):
    aiter = fake_aiter(accepts=False)
    metadata = _extend_metadata(mods, extend_seq_lens_cpu=list(LENGTHS))
    assert [_layer(mods, metadata) for _ in range(3)] == [None] * 3
    assert aiter.builds == []
    assert aiter.launches == []


def test_the_first_layer_aiter_accepts_builds_the_schedule_once(mods, fake_aiter):
    aiter = fake_aiter(accepts=True)
    metadata = _extend_metadata(mods, extend_seq_lens_cpu=list(LENGTHS))
    for _ in range(3):
        q, k, v = _layer(mods, metadata)
        assert q.shape == k.shape == (sum(LENGTHS), K_HEADS * HEAD_DIM)
        assert v.shape == (sum(LENGTHS), V_HEADS * HEAD_DIM)
    ((lengths, query_start_loc, block_sizes),) = aiter.builds
    assert lengths == LENGTHS and block_sizes == (128,)
    assert query_start_loc is metadata.non_spec_query_start_loc
    assert len(aiter.launches) == 3
    assert all(schedule is aiter.launches[0] for schedule in aiter.launches)
