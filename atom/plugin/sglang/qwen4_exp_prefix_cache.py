# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native PLE snapshots at SGLang's prefill Mamba checkpoint boundaries."""

from __future__ import annotations

from copy import copy

import torch


def bind_prefill_ple_checkpoints(model) -> None:
    """Attach to this P worker's Native PLE instance, never to other backends."""
    from atom.model_ops.qwen4_exp.ple_layer import Qwen4ExpPLELayer

    bound = False
    for module in model.modules():
        if isinstance(module, Qwen4ExpPLELayer):
            module._state_checkpoint_writer = write_prefill_ple_checkpoints
            bound = True
    model._atom_sglang_ple_prefix_cache = bound


def attach_prefill_ple_checkpoint_targets(metadata, forward_batch) -> None:
    """Use the same boundary and physical track slots as the GDN backend.

    This runs only for eager P prefills. Evaluate SGLang's boundary helper on
    the CPU metadata mirror, validate its result, then transfer those same
    offsets for the writer. This avoids both a second boundary formula and a
    device-to-host synchronization. SGLang owns the +1 marker semantics.
    """
    mask = getattr(forward_batch, "mamba_track_mask", None)
    destinations = getattr(forward_batch, "mamba_track_indices", None)
    if mask is None or destinations is None:
        return
    cpu_mask = getattr(forward_batch, "mamba_prefill_track_mask_cpu", None)
    seqs = getattr(forward_batch, "mamba_track_seqlens_cpu", None)
    prefixes = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    lengths = getattr(forward_batch, "extend_seq_lens_cpu", None)
    bs = int(forward_batch.batch_size)
    if any(
        values is None or len(values) < bs
        for values in (cpu_mask, seqs, prefixes, lengths)
    ):
        raise RuntimeError(
            "Native PLE radix snapshots require CPU prefill track metadata"
        )
    rows = [i for i in range(bs) if cpu_mask[i]]
    if not rows:
        return
    cpu_batch = copy(forward_batch)
    cpu_batch.mamba_track_mask = torch.tensor(
        cpu_mask[:bs], dtype=torch.bool, device="cpu"
    )
    cpu_batch.mamba_track_seqlens = torch.tensor(
        seqs[:bs], dtype=torch.int64, device="cpu"
    )
    cpu_batch.extend_prefix_lens = torch.tensor(
        prefixes[:bs], dtype=torch.int64, device="cpu"
    )
    aligned = cpu_batch.mamba_track_aligned_lens()
    if aligned is None:
        raise RuntimeError("Native PLE checkpoint boundary is missing")
    if aligned.device.type != "cpu":
        raise RuntimeError("Native PLE checkpoint helper must preserve CPU metadata")
    selected_cpu = torch.tensor(rows, dtype=torch.long, device="cpu")
    offsets_cpu = aligned.index_select(0, selected_cpu).long()
    history = max(metadata.conv_state.shape[-1], metadata.ngram_state.shape[-1])
    for row, offset in zip(rows, offsets_cpu.tolist()):
        if not history <= offset <= lengths[row]:
            raise RuntimeError(
                f"Native PLE checkpoint row {row} lacks a complete current-chunk "
                f"history: offset={offset}, history={history}, extend={lengths[row]}"
            )
    selected = selected_cpu.to(device=destinations.device, non_blocking=True)
    # HybridLinearAttnBackend has already translated mamba_track_indices to
    # physical slots. Do not apply the pool's translation a second time.
    metadata.sglang_checkpoint_targets = (
        selected,
        destinations.index_select(0, selected).long(),
        offsets_cpu.to(device=destinations.device, non_blocking=True),
    )


def write_prefill_ple_checkpoints(
    input_ids, normalized, metadata, history_width: int, conv_state_len: int
) -> None:
    """Snapshot the tracked prefix, which may precede the end of this forward.

    The working slot already contains the final state when this hook runs.
    Read input_ids / pre-convolution activations at the requested boundary;
    copying the working slot would associate the wrong history with the key.
    Only prefill tracking is supported, so windows have no speculative tail.
    """
    targets = getattr(metadata, "sglang_checkpoint_targets", None)
    if targets is None:
        return
    if metadata.num_accepted_tokens is not None:
        raise ValueError("Native PLE prefix snapshots require non-speculative prefill")
    rows, slots, offsets = targets
    if normalized.ndim != 2 or normalized.shape[1] != metadata.conv_state.shape[1]:
        raise ValueError("Native PLE checkpoint convolution width mismatch")
    if (
        history_width != metadata.ngram_state.shape[1]
        or conv_state_len != metadata.conv_state.shape[2]
    ):
        raise ValueError(
            "Native PLE prefill checkpoint pool has an unexpected window size"
        )
    ends = metadata.query_start_loc.index_select(0, rows).long() + offsets
    conv_positions = (
        ends[:, None]
        - conv_state_len
        + torch.arange(conv_state_len, device=ends.device)
    )
    snapshots = normalized.index_select(0, conv_positions.flatten()).view(
        rows.numel(), conv_state_len, normalized.shape[1]
    )
    metadata.conv_state[slots] = snapshots.transpose(1, 2)
    ngram_positions = (
        ends[:, None] - history_width + torch.arange(history_width, device=ends.device)
    )
    metadata.ngram_state[slots] = input_ids.reshape(-1)[ngram_positions]
