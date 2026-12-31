# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mixed metadata uses independent publication banks across steps and slots,
here on CPU-staged buffers. The V4 builder's steps through the runner's GPU H2D
publication are in tests/gpu/test_mixed_metadata_publication.py."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils import CpuGpuBuffer
from tests.test_mixed_decode_view import make_batch


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


def _cpu_query_runner(monkeypatch, slots=1):
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
    )
    from atom.utils.h2d import PublicationOwner, PublicationRegistry

    registry = PublicationRegistry()

    def bind(variables, event=None, *, partial=False):
        owner = PublicationOwner("cpu", registry=registry)
        bindings = [owner.bind(buffer, name) for name, buffer in variables.items()]
        early = owner.group("early", bindings)
        return owner, {"early": early, "token_inputs": early}

    ring = [
        {
            name: CpuGpuBuffer(
                32,
                dtype=torch.int32,
                device="cpu",
                pin_memory=False,
                publication_group="early",
            )
            for name in ("cu_seqlens_q", "batch_id_per_q_token")
        }
        for _ in range(slots)
    ]
    owners, groups = zip(*(bind(variables) for variables in ring))
    runner = SimpleNamespace(
        forward_vars=ring[0],
        _fv_ring=ring,
        _fv_idx=0,
        h2d_owner=owners[0],
        h2d_groups=groups[0],
        build_h2d_slot=bind,
    )
    builder = DeepseekV4AttentionMetadataBuilder.__new__(
        DeepseekV4AttentionMetadataBuilder
    )
    builder.model_runner = runner
    runner.attn_metadata_builder = builder
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    builder.build_mixed_prefill_banks()
    return runner, builder, owners, groups


@pytest.mark.parametrize("slots", [1, 2])
@pytest.mark.parametrize("fail", [False, True])
def test_bank_publishes_prefill_spans_and_restores_live_owner(monkeypatch, slots, fail):
    from atom.utils.h2d import PublicationError

    runner, builder, owners, groups = _cpu_query_runner(monkeypatch, slots)
    batch = make_batch()
    prefill = batch.slice_rows(0, batch.total_seqs_num_prefill)
    for slot in range(slots):
        runner._fv_idx = slot
        live = runner.forward_vars = runner._fv_ring[slot]
        live_owner = runner.h2d_owner = owners[slot]
        live_groups = runner.h2d_groups = groups[slot]
        live_owner.begin()
        builder.publish_query_metadata(np.array([2, 1, 2]), 3, 5)
        bank, owner, bank_groups = builder._get_mixed_prefill_bank()

        def prepare(bank=bank, owner=owner, bank_groups=bank_groups):
            with builder.mixed_prefill_bank_active(prefill):
                assert runner.forward_vars is bank
                assert runner.h2d_owner is owner and runner.h2d_groups is bank_groups
                assert bank["cu_seqlens_q"].gpu[:3].tolist() == [0, 8, 16]
                assert (
                    bank["batch_id_per_q_token"].gpu[:16].tolist() == [0] * 8 + [1] * 8
                )
                with pytest.raises(PublicationError):
                    builder.publish_query_metadata(np.array([8, 8]), 2, 16)
                if fail:
                    raise ValueError("prefill failed")

        if fail:
            with pytest.raises(ValueError, match="prefill failed"):
                prepare()
        else:
            prepare()
        assert runner.forward_vars is live
        assert runner.h2d_owner is live_owner and runner.h2d_groups is live_groups
        assert live["cu_seqlens_q"].gpu[:4].tolist() == [0, 2, 3, 5]
        assert live["batch_id_per_q_token"].gpu[:5].tolist() == [0, 0, 1, 2, 2]
        # finish seals a successful bank; failure prevents reuse altogether.
        with pytest.raises(PublicationError, match="failed" if fail else "sealed"):
            bank_groups["early"].check_writable()
        if fail:
            with pytest.raises(PublicationError, match="failed"):
                owner.begin()
        else:
            with builder.mixed_prefill_bank_active(prefill):
                assert bank["cu_seqlens_q"].gpu[:3].tolist() == [0, 8, 16]
        live_owner.finish()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("graphs_off", [False, True])
def test_prepare_model_forwards_v4_prefill_graph_vote(monkeypatch, mixed, graphs_off):
    from atom.model_engine import model_runner

    batch = make_batch()
    if not mixed:
        batch = batch.slice_rows(0, batch.total_seqs_num_prefill)
    runner, _, _, _ = _cpu_query_runner(monkeypatch)
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_dwdp=False,
        enable_tbo=False,
        enable_tbo_decode=False,
    )
    runner._dspark_apply_q_bucket = lambda batch: None
    runner._local_tbo_eligibility = lambda batch: (False, False, 0, 0)
    runner._producer_graph_shapes = lambda: None
    runner.graphs_off = graphs_off
    runner.capture_sizes_np = np.array([], dtype=np.int32)
    runner.running_tokens_per_dp_rank = np.zeros(1, dtype=np.int32)
    runner.tbo_decode_graphs = False

    class VoteObserved(Exception):
        pass

    def decide(*, prefill_graph_eligible=True, **kwargs):
        assert prefill_graph_eligible is (mixed and not graphs_off)
        raise VoteObserved

    monkeypatch.setattr(model_runner.ForwardMode, "decide", decide)
    with pytest.raises(VoteObserved):
        model_runner.ModelRunner.prepare_model(runner, batch)


@pytest.mark.parametrize("spec", [0, 1])
def test_prepare_model_publishes_decode_local_query_spans(monkeypatch, spec):
    from atom.model_engine import model_runner

    batch = make_batch(num_spec_step=spec)
    runner, _, _, _ = _cpu_query_runner(monkeypatch)
    mode = SimpleNamespace(
        sync=SimpleNamespace(any_rank_has_prefill=True),
        is_prefill=True,
        running_bs=batch.total_seqs_num,
        running_tokens=batch.total_tokens_num,
        max_seqlen_q=spec + 1,
        decode_ubatch_slices=None,
    )
    monkeypatch.setattr(model_runner.ForwardMode, "decide", lambda **kwargs: mode)
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_dwdp=False,
    )
    runner._dspark_apply_q_bucket = lambda batch: None
    runner._local_tbo_eligibility = lambda batch: False
    runner._producer_graph_shapes = lambda: None
    runner._cut_ubatches = lambda mode, batch: mode
    runner._verify_spans = lambda batch: None
    # the sampler stages at the padded batch the draft runs at (the race
    # draft's host and device must take the same batch size)
    sampled_at = []
    runner.prepare_sample = lambda batch, group, running_bs: (
        sampled_at.append(running_bs) or (None, None, None, True, False)
    )
    runner.enforce_eager = True
    runner.graphs_off = True
    runner.capture_sizes_np = np.array([], dtype=np.int32)
    runner.running_tokens_per_dp_rank = None
    runner.tbo_decode_graphs = False
    calls = []

    def assemble(batch, width, group):
        # Token assembly is the first consumer of the real query publication.
        group.publish()
        calls.append("tokens")
        cu = runner.forward_vars["cu_seqlens_q"].gpu[:4].tolist()
        assert cu == ([0, 2, 3, 5] if spec else [0, 1, 2, 3])
        return object(), model_runner.TokenLocations(
            np.array([2, 3, 4]), np.array([1, 2, 0]), np.array([0, 1])
        )

    def inputs(batch, input_ids, *, forward_mode, spec_decode_indices):
        assert forward_mode is mode
        calls.append("attention")
        # The carried decode rows must use the previous verify's rejections
        # before attention derives their positions, despite is_prefill=True.
        decode_ctx = np.asarray(batch.context_lens[2:])
        np.testing.assert_array_equal(
            processor.verify_ctx_lens(decode_ctx, processor.num_rejected[2:]),
            decode_ctx - np.array([0, 1, 1]) * spec,
        )

    processor = model_runner.tokenIDProcessor.__new__(model_runner.tokenIDProcessor)
    processor.runner = runner
    processor.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    processor.draft_tokens_per_seq = spec
    processor.prev_batch = SimpleNamespace(total_seqs_num=3)
    processor.is_deferred_out = True
    processor.spec_status_owed = False
    processor._stage_input_ids = assemble
    processor.recv_spec_status = lambda: (
        np.array([1, 0, 1], dtype=np.int32) * spec,
        np.zeros(3, dtype=np.int32),
    )
    runner.h2d_groups["input_ids"] = runner.h2d_groups["token_inputs"]
    runner.tokenID_processor = processor
    runner.prepare_inputs = inputs
    runner.h2d_owner.begin()
    model_runner.ModelRunner.prepare_model(runner, batch)
    assert calls == ["tokens", "attention"]
    assert sampled_at == [mode.running_bs]
    ids = runner.forward_vars["batch_id_per_q_token"].gpu[
        : batch.total_tokens_num_decode
    ]
    assert ids.tolist() == ([0, 0, 1, 2, 2] if spec else [0, 1, 2])
    runner.h2d_owner.finish()
