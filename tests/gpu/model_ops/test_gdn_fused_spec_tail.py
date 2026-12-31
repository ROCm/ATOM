# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one-launch GDN spec decode tail writes what each step's inputs give.

A builder runs spec decode steps, and every buffer a step leaves behind --
masks, query start loc, accepted counts, the ReplaySSM record cursors -- must
equal the values computed from the step's inputs, the cursors by
`replayssm_commit` on a copy. Here on the GPU (the compiled kernel);
tests/compile_only/model_ops/test_gdn_fused_spec_tail.py loads this file in a
child process and runs `check_spec_tail` under Triton's interpreter.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton

from atom.model_ops.attentions import gdn_attn
from atom.model_ops.fla_ops.replayssm import replayssm_commit

MAX_BS, NUM_SPEC, SLOTS, CACHE_LEN = 8, 4, 24, 16


def _builder(replay, device):
    b = object.__new__(gdn_attn.GDNAttentionMetadataBuilder)
    b.device = device
    b.max_bs = MAX_BS
    b.num_spec = NUM_SPEC
    b.use_spec_decode = True
    b.replayssm = replay
    b.replayssm_max_query_len = NUM_SPEC + 1
    b.replayssm_cache_len = CACHE_LEN
    b.replayssm_route = "auto"
    b.spec_tail_block = triton.next_power_of_2(MAX_BS + 1)
    b._has_state_fork = False
    b._fork_slots = []
    width = NUM_SPEC + 1
    b.spec_sequence_masks = torch.ones(MAX_BS, dtype=torch.bool, device=device)
    b.spec_token_indx = torch.arange(MAX_BS * width, dtype=torch.int32, device=device)
    b.non_spec_token_indx = torch.empty(
        MAX_BS * width, dtype=torch.int32, device=device
    )
    b.spec_query_start_loc = torch.arange(
        0, (MAX_BS + 1) * width, width, dtype=torch.int32, device=device
    )
    b.non_spec_query_start_loc = torch.arange(
        MAX_BS + 1, dtype=torch.int32, device=device
    )
    b.num_accepted_tokens = torch.ones(MAX_BS, dtype=torch.int32, device=device)
    b.model_runner = SimpleNamespace(
        tokenID_processor=SimpleNamespace(num_bonus=None),
        replayssm_write_pos=torch.zeros(SLOTS, dtype=torch.int32, device=device),
        forward_vars={
            "spec_state_indices": SimpleNamespace(
                gpu=torch.zeros(MAX_BS, width, dtype=torch.int32, device=device)
            ),
            "non_spec_state_indices": SimpleNamespace(
                gpu=torch.zeros(MAX_BS, dtype=torch.int32, device=device)
            ),
            "non_spec_state_indices_in": SimpleNamespace(
                gpu=torch.zeros(MAX_BS, dtype=torch.int32, device=device)
            ),
        },
    )
    return b


def _steps():
    """Spec decode steps: a larger batch, a smaller one (stale tails), a full
    one, an empty one; cursors at the prefill sentinel, inside the record
    buffer and at the flush edge; a PAD slot among the live rows."""
    rng = np.random.default_rng(0)
    for n in (5, 2, MAX_BS, 0, 3, MAX_BS, 1):
        width = NUM_SPEC + 1
        slots = rng.permutation(SLOTS)[:MAX_BS].astype(np.int32)
        slots[n:] = -1
        if n > 2:
            slots[1] = -1
        num_bonus = rng.integers(0, NUM_SPEC + 1, size=n).astype(np.int32)
        cursors = rng.integers(-1, CACHE_LEN - width + 3, size=SLOTS).astype(np.int32)
        cursors[slots[: min(n, 1)]] = -1
        cu = np.zeros(MAX_BS + 1, dtype=np.int32)
        cu[1 : n + 1] = np.cumsum(np.full(n, width))
        cu[n + 1 :] = 12345  # never read past the live prefix
        yield n, slots, num_bonus if n else None, cursors, cu


def _run(builder, n, slots, num_bonus, cursors, cu):
    runner = builder.model_runner
    runner.tokenID_processor.num_bonus = num_bonus
    runner.replayssm_write_pos.copy_(torch.from_numpy(cursors))
    builder.non_spec_state_indices_tensor.gpu.copy_(torch.from_numpy(slots))
    builder._fork_slots = []
    width = NUM_SPEC + 1
    batch = SimpleNamespace(
        total_seqs_num=n,
        total_seqs_num_decode=n,
        total_seqs_num_prefill=0,
        total_tokens_num=n * width,
        total_tokens_num_decode=n * width,
        total_tokens_num_prefill=0,
    )
    attn_metadata = SimpleNamespace(
        cu_seqlens_q=torch.from_numpy(cu).to(builder.device), num_cached_tokens=None
    )
    builder._attach_gdn_decode_metadata(
        batch, attn_metadata, prepare_block_tables=False
    )
    md = attn_metadata.gdn_metadata
    return {
        "masks": builder.spec_sequence_masks.clone(),
        "query_start_loc": builder.spec_query_start_loc.clone(),
        "num_accepted": builder.num_accepted_tokens.clone(),
        "write_pos": runner.replayssm_write_pos.clone(),
        "md.masks": md.spec_sequence_masks.clone(),
        "md.query_start_loc": md.spec_query_start_loc.clone(),
        "md.num_accepted": md.num_accepted_tokens.clone(),
    }


def _expected(replay, device, n, slots, num_bonus, cursors, cu):
    masks = torch.arange(MAX_BS) < n
    query_start_loc = torch.from_numpy(cu[np.minimum(np.arange(MAX_BS + 1), n)])
    num_accepted = torch.ones(MAX_BS, dtype=torch.int32)
    if n:
        num_accepted[:n] = torch.from_numpy(num_bonus) + 1
    write_pos = torch.from_numpy(cursors).to(device)
    if replay:
        replayssm_commit(
            write_pos,
            torch.from_numpy(slots[:n]).to(device),
            num_accepted[:n].to(device),
            NUM_SPEC + 1,
            CACHE_LEN,
        )
    return {
        "masks": masks,
        "query_start_loc": query_start_loc,
        "num_accepted": num_accepted,
        "write_pos": write_pos.cpu(),
        "md.masks": masks[:n],
        "md.query_start_loc": query_start_loc[: n + 1],
        "md.num_accepted": num_accepted[:n],
    }


def check_spec_tail(replay, device):
    builder = _builder(replay, device)
    buffers = (
        builder.spec_sequence_masks,
        builder.spec_query_start_loc,
        builder.num_accepted_tokens,
    )
    addresses = [t.data_ptr() for t in buffers]
    for step in _steps():
        got = _run(builder, *step)
        want = _expected(replay, device, *step)
        for name in want:
            assert got[name].dtype == want[name].dtype, name
            assert torch.equal(got[name].cpu(), want[name]), (name, step[0])
    # Captured graphs read these buffers by address.
    assert addresses == [t.data_ptr() for t in buffers]


@pytest.mark.parametrize("replay", [True, False])
def test_spec_tail_writes_what_the_step_inputs_give(replay):
    check_spec_tail(replay, "cuda")
