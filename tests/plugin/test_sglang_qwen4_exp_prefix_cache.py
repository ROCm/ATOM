# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""PLE checkpoints must describe the same prefix as GDN, not the final state."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from atom.plugin.sglang.qwen4_exp_pd import NativePLESlotState
from atom.plugin.sglang.qwen4_exp_prefix_cache import (
    attach_prefill_ple_checkpoint_targets,
    write_prefill_ple_checkpoints,
)


class _TrackingBatch(SimpleNamespace):
    def mamba_track_aligned_lens(self):
        return ForwardBatch.mamba_track_aligned_lens(self)


def make_case(monkeypatch, device="cpu"):
    from sglang.srt import runtime_context

    monkeypatch.setattr(runtime_context, "mamba_cache_chunk_size", lambda: 64)
    # ForwardBatch imported the helper separately.
    import sglang.srt.model_executor.forward_batch_info as fb_module

    monkeypatch.setattr(fb_module, "mamba_cache_chunk_size", lambda: 64)
    # Include a branching +1 marker, nonzero cached prefixes, and a masked row
    # whose track length would point outside the packed input if read.
    batch = _TrackingBatch(
        batch_size=3,
        mamba_prefill_track_mask_cpu=[True, False, True],
        mamba_track_seqlens_cpu=[193, -1, 394],
        extend_prefix_lens_cpu=[128, 0, 256],
        extend_seq_lens_cpu=[101, 3, 138],
        mamba_track_mask=torch.tensor([True, False, True], device=device),
        mamba_track_indices=torch.tensor([5, -1, 2], device=device),
        mamba_track_seqlens=torch.tensor([193, -1, 394], device=device),
        extend_prefix_lens=torch.tensor([128, 0, 256], device=device),
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor(
            [0, 101, 104, 242], dtype=torch.int32, device=device
        ),
        conv_state=torch.full((8, 4, 9), -99, dtype=torch.bfloat16, device=device),
        ngram_state=torch.full((8, 2), -99, dtype=torch.int64, device=device),
        num_accepted_tokens=None,
    )
    ids = torch.arange(242, dtype=torch.int64, device=device) + 1000
    z = (
        torch.arange(242 * 4, dtype=torch.float32, device=device)
        .reshape(242, 4)
        .to(torch.bfloat16)
    )
    return batch, metadata, ids, z


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
def test_boundary_snapshot_and_slot_restore(monkeypatch, device):
    batch, meta, ids, z = make_case(monkeypatch, device)
    attach_prefill_ple_checkpoint_targets(meta, batch)
    rows, slots, offsets = meta.sglang_checkpoint_targets
    assert rows.tolist() == [0, 2]
    assert slots.tolist() == [5, 2]  # already physical: do not translate again
    assert offsets.tolist() == [64, 128]
    write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
    for slot, end in ((5, 64), (2, 104 + 128)):
        torch.testing.assert_close(meta.conv_state[slot], z[end - 9 : end].T)
        torch.testing.assert_close(meta.ngram_state[slot], ids[end - 2 : end])
    assert torch.all(meta.conv_state[[0, 1, 3, 4, 6, 7]] == -99)
    assert not torch.equal(meta.conv_state[5], z[101 - 9 : 101].T)
    # A radix hit COWs the tracked prefix into an independent live slot.
    sibling = NativePLESlotState(meta.conv_state, meta.ngram_state, 0)
    sibling.copy_slots(
        torch.tensor([5], device=device), torch.tensor([7], device=device)
    )
    torch.testing.assert_close(meta.conv_state[7], z[55:64].T)
    sibling.reset_slots(torch.tensor([5], device=device))
    torch.testing.assert_close(meta.conv_state[7], z[55:64].T)


def test_masked_batch_does_not_touch_state(monkeypatch):
    batch, meta, ids, z = make_case(monkeypatch)
    batch.mamba_prefill_track_mask_cpu = [False] * 3
    attach_prefill_ple_checkpoint_targets(meta, batch)
    assert not hasattr(meta, "sglang_checkpoint_targets")
    write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
    assert torch.all(meta.conv_state == -99)


@pytest.mark.parametrize("track_length", [192, 193, 194, 229])
def test_aligned_marker_and_off_grid_lengths_use_sglang_boundary(
    monkeypatch, track_length
):
    batch, meta, ids, z = make_case(monkeypatch)
    batch.mamba_track_seqlens_cpu[0] = track_length
    batch.mamba_track_seqlens[0] = track_length
    attach_prefill_ple_checkpoint_targets(meta, batch)
    assert meta.sglang_checkpoint_targets[2].tolist() == [64, 128]
    write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
    torch.testing.assert_close(meta.conv_state[5], z[55:64].T)
    torch.testing.assert_close(meta.ngram_state[5], ids[62:64])


@pytest.mark.parametrize("helper_offset", [8, 102])
def test_validate_helper_result_not_a_separately_derived_offset(
    monkeypatch, helper_offset
):
    batch, meta, _, _ = make_case(monkeypatch)
    # The old CPU formula would accept 64. The actual helper result is either
    # too short for history or crosses this row's 101-token extend boundary.
    monkeypatch.setattr(
        ForwardBatch,
        "mamba_track_aligned_lens",
        lambda self: torch.tensor([helper_offset, -1, 128], device="cpu"),
    )
    with pytest.raises(RuntimeError, match=f"offset={helper_offset}"):
        attach_prefill_ple_checkpoint_targets(meta, batch)
    assert not hasattr(meta, "sglang_checkpoint_targets")
    assert torch.all(meta.conv_state == -99)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="GPU required"
            ),
        ),
    ],
)
def test_writer_uses_the_checked_helper_result_and_preserves_forward_batch(
    monkeypatch, device
):
    batch, meta, ids, z = make_case(monkeypatch, device)
    originals = (
        batch.mamba_track_mask,
        batch.mamba_track_seqlens,
        batch.extend_prefix_lens,
    )
    calls = []

    def different_boundary(cpu_batch):
        assert cpu_batch is not batch
        for field in ("mamba_track_mask", "mamba_track_seqlens", "extend_prefix_lens"):
            assert getattr(cpu_batch, field).device.type == "cpu"
        calls.append(cpu_batch)
        # Emulate a helper policy change: the selected value is valid but is
        # different from the old locally re-derived 64-token offset.
        return torch.tensor([66, -999, 128], dtype=torch.int64, device="cpu")

    monkeypatch.setattr(ForwardBatch, "mamba_track_aligned_lens", different_boundary)
    attach_prefill_ple_checkpoint_targets(meta, batch)
    assert len(calls) == 1
    assert batch.mamba_track_mask is originals[0]
    assert batch.mamba_track_seqlens is originals[1]
    assert batch.extend_prefix_lens is originals[2]
    offsets = meta.sglang_checkpoint_targets[2]
    assert offsets.device == meta.conv_state.device
    assert offsets.tolist() == [66, 128]
    write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
    torch.testing.assert_close(meta.conv_state[5], z[57:66].T)
    torch.testing.assert_close(meta.ngram_state[5], ids[64:66])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_restored_prefix_runs_native_ple_suffix_like_full_prefill(monkeypatch):
    from atom.model_ops.qwen4_exp.ops.ple import (
        advance_ngram_state,
        dilated_causal_conv1d,
    )

    batch, meta, ids, z = make_case(monkeypatch, "cuda")
    attach_prefill_ple_checkpoint_targets(meta, batch)
    write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
    sibling = NativePLESlotState(meta.conv_state, meta.ngram_state, 0)
    source = torch.tensor([5], device="cuda", dtype=torch.int32)
    live = torch.tensor([7], device="cuda", dtype=torch.int32)
    sibling.copy_slots(source, live)
    # A new branch has different tokens/activations after the cached boundary.
    suffix = (z[64:73] / 4 - 10).contiguous()
    branch = torch.cat((z[:64], suffix))
    weights = torch.arange(16, device="cuda", dtype=z.dtype).reshape(4, 4) / 16
    cold_slot = torch.zeros(1, device="cuda", dtype=torch.int32)
    cold = dilated_causal_conv1d(
        branch,
        weights,
        torch.zeros_like(meta.conv_state[:1]),
        torch.tensor([0, 73], device="cuda", dtype=torch.int32),
        cold_slot,
        cold_slot,
        torch.tensor([False], device="cuda"),
        dilation=3,
    )
    starts = torch.tensor([0, 9], device="cuda", dtype=torch.int32)
    warm = dilated_causal_conv1d(
        suffix,
        weights,
        meta.conv_state,
        starts,
        live,
        live,
        torch.tensor([True], device="cuda"),
        dilation=3,
    )
    torch.testing.assert_close(warm, cold[64:], rtol=0, atol=0)
    branch_ids = ids[64:73] + 10000
    context = advance_ngram_state(
        branch_ids,
        starts,
        meta.ngram_state,
        live,
        live,
        torch.tensor([True], device="cuda"),
        eos_token_id=0,
        history_width=2,
    )
    torch.testing.assert_close(context[0], ids[62:64])
    torch.testing.assert_close(meta.ngram_state[7], branch_ids[-2:])
    # Advancing the branch must not change the reusable prefix checkpoint.
    torch.testing.assert_close(meta.conv_state[5], z[55:64].T)
    torch.testing.assert_close(meta.ngram_state[5], ids[62:64])


@pytest.mark.parametrize("track_length", [129, 9999])
def test_invalid_checkpoint_cannot_read_another_request(monkeypatch, track_length):
    batch, meta, _, _ = make_case(monkeypatch)
    batch.mamba_track_seqlens_cpu[0] = track_length
    with pytest.raises(RuntimeError, match="complete current-chunk history"):
        attach_prefill_ple_checkpoint_targets(meta, batch)


def test_missing_tracking_metadata_is_not_silently_ignored(monkeypatch):
    batch, meta, _, _ = make_case(monkeypatch)
    batch.mamba_track_seqlens_cpu = None
    with pytest.raises(RuntimeError, match="CPU prefill track metadata"):
        attach_prefill_ple_checkpoint_targets(meta, batch)


def test_speculative_snapshot_is_refused(monkeypatch):
    batch, meta, ids, z = make_case(monkeypatch)
    attach_prefill_ple_checkpoint_targets(meta, batch)
    meta.num_accepted_tokens = torch.ones(3, dtype=torch.int32)
    with pytest.raises(ValueError, match="non-speculative prefill"):
        write_prefill_ple_checkpoints(ids, z, meta, history_width=2, conv_state_len=9)
