# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Speculative decode (DSpark) inside a mixed prefill+decode batch: the token
inputs staged through the GPU (the runner's real H2D publication and staging
kernel). The layout and the CPU wiring are in tests/test_mixed_spec_decode.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

K = 3  # mtp_k: a decode row is its anchor + 3 drafts


@pytest.mark.parametrize("speculative", [False, True])
def test_idle_decode_keeps_padding_and_deferred_status_contract(
    monkeypatch, speculative
):
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
    )
    from gpu.test_h2d_runner_publication import runner_with_buffers

    runner = runner_with_buffers(
        monkeypatch,
        speculative=speculative,
        builder_cls=DeepseekV4AttentionMetadataBuilder,
    )
    runner.enforce_eager = False
    runner.capture_sizes = [4, 2, 1]
    processor = runner.tokenID_processor
    processor.use_spec = speculative
    processor.num_spec_tokens = K if speculative else 0
    processor.prev_batch = SimpleNamespace(req_ids=[10], is_dummy_run=False)
    processor.prev_token_ids = torch.tensor([42], dtype=torch.int32, device="cuda")
    processor.num_rejected = np.array([2], dtype=np.int32)
    processor.num_bonus = np.array([1], dtype=np.int32)
    processor.prev_rejected_num = processor.num_rejected.copy()
    processor.prev_bonus_num = processor.num_bonus.copy()
    processor.pre_num_decode_token_per_seq = 1
    batch = SimpleNamespace(
        is_mixed=False,
        is_dummy_run=True,
        has_prefill=False,
        req_ids=[],
        total_tokens_num=0,
        total_tokens_num_prefill=0,
        total_tokens_num_decode=0,
        total_seqs_num=0,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=0,
        num_spec_step=0,
        scheduled_tokens=np.array([], dtype=np.int32),
        num_scheduled_tokens=np.array([], dtype=np.int32),
        num_rejected=np.array([], dtype=np.int32),
        num_bonus=np.array([], dtype=np.int32),
        produces_output=lambda: False,
    )
    runner._gate_staging_reuse()
    processor.input_ids.gpu.fill_(77)
    group = runner.h2d_groups["token_inputs"]
    group.set_counts(
        runner.attn_metadata_builder.prepare_query_metadata(
            batch.num_scheduled_tokens, 0, 0
        )
    )
    q = K + 1 if speculative else 1
    ids = processor.prepare_input_ids(batch, q, group)
    runner._mark_staging_h2d_enqueued()
    assert ids.numel() == 0
    assert processor.input_ids.gpu[:q].cpu().tolist() == [0] * q
    assert processor.input_ids.gpu[q : q + 1].cpu().item() == 77
    assert processor.carries_over
    assert processor.num_rejected.size == processor.num_bonus.size == 0


# ── token inputs: the mixed branch of prepare_input_ids, end to end ─────────


@pytest.mark.parametrize("previous_dummy", [False, True])
def test_mixed_deferred_inputs_under_spec(monkeypatch, previous_dummy):
    """Every kind of row a mixed spec step can hold, in one batch:

    - 40: a prefill middle chunk that was ALSO in the previous batch -- must not
      be taken for a carried-over decode (why the map runs over decode rows).
    - 10: a decode row carried over: anchor + drafts from last step's device
      buffers, and its rejected/bonus remapped from last step's status.
    - 30: last step's PREFILL row, decoding for the first time: its anchor and
      drafts come from the propose on that prefill row.
    - 50: a decode row not in the previous batch: scheduler-staged drafts.
    """
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
    )
    from gpu.test_h2d_runner_publication import runner_with_buffers

    runner = runner_with_buffers(
        monkeypatch, speculative=True, builder_cls=DeepseekV4AttentionMetadataBuilder
    )
    processor = runner.tokenID_processor
    processor.use_spec = True
    processor.num_spec_tokens = K
    runner._gate_staging_reuse()

    processor.prev_batch = SimpleNamespace(
        req_ids=[] if previous_dummy else [10, 20, 30, 40], is_dummy_run=previous_dummy
    )
    processor.prev_token_ids = torch.tensor(
        [100, 200, 300, 400], dtype=torch.int32, device="cuda"
    )
    processor.draft_token_ids = torch.tensor(
        [[r + 1, r + 2, r + 3] for r in (100, 200, 300, 400)],
        dtype=torch.int32,
        device="cuda",
    )
    processor.pre_num_decode_token_per_seq = K + 1
    processor.prev_rejected_num = np.array([1, 0, 2, 0], dtype=np.int32)
    processor.prev_bonus_num = np.array([2, 3, 1, 3], dtype=np.int32)

    spec = np.zeros((4, K), dtype=np.int32)
    spec[3] = [501, 502, 503]
    batch = SimpleNamespace(
        num_spec_step=K,
        has_prefill=True,
        is_mixed=True,
        is_dummy_run=False,
        req_ids=[40, 10, 30, 50],
        scheduled_tokens=np.array(
            [7, 8, 9] + [-1] * 4 + [-1] * 4 + [500, -1, -1, -1], dtype=np.int32
        ),
        total_tokens_num=15,
        total_tokens_num_prefill=3,
        total_tokens_num_decode=12,
        total_seqs_num_prefill=1,
        total_seqs_num_decode=3,
        total_seqs_num=4,
        num_scheduled_tokens=np.array([3, 4, 4, 4], dtype=np.int32),
        scheduled_spec_decode_tokens=spec,
        num_rejected=np.array([5, 0, 0, 0], dtype=np.int32),
        num_bonus=np.array([5, 0, 0, 0], dtype=np.int32),
        # False: keep the status set above rather than drain the (empty) queue.
        produces_output=lambda: False,
    )
    group = runner.h2d_groups["token_inputs"]
    group.set_counts(
        runner.attn_metadata_builder.prepare_query_metadata(
            batch.num_scheduled_tokens[1:], 3, 12
        )
    )
    # Decode-local spans, from 0, anchor + 3 drafts each.
    assert runner.forward_vars["cu_seqlens_q"].np[:4].tolist() == [0, 4, 8, 12]

    ids = processor.prepare_input_ids(batch, K + 1, group).clone()
    runner._mark_staging_h2d_enqueued()
    runner.h2d_owner.completion.synchronize()
    expected = (
        [7, 8, 9]  # prefill middle chunk, as scheduled
        + [100, 101, 102, 103]  # 10: carried-over decode
        + [300, 301, 302, 303]  # 30: first decode after its prefill row
        + [500, 501, 502, 503]  # 50: scheduler-staged
    )
    if previous_dummy:
        expected = [7, 8, 9] + [-1, 0, 0, 0] * 2 + [500, 501, 502, 503]
    assert ids.cpu().tolist() == expected
    # The whole batch's counts reach the device: MoE routes rows past
    # `scheduled_tokens_gpu` (batch_info[1]) to no expert.
    assert runner.forward_vars["batch_info"].gpu[:2].tolist() == [4, 15]
    # Prefill row: nothing rejected. Carried-over rows: last step's status.
    assert processor.num_rejected.tolist() == (
        [0] * 4 if previous_dummy else [0, 1, 2, 0]
    )
    assert processor.num_bonus.tolist() == ([0] * 4 if previous_dummy else [0, 2, 1, 0])
