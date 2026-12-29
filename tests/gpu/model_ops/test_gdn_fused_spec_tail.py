# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_GDN_FUSED_SPEC_TAIL writes what the separate launches write.

Two builders run the same spec decode steps, one per path, and every buffer
the step leaves behind -- masks, query start loc, accepted counts, the
ReplaySSM record cursors -- must match bit for bit. Here on the GPU (the
compiled kernel); tests/compile_only/model_ops/test_gdn_fused_spec_tail.py
loads this file in a child process and runs `check_fused_tail` under Triton's
interpreter. Which steps take the tail: tests/test_gdn_fused_spec_tail_gate.py.

ATOM_DECODE_TAIL_ONE_LAUNCH (`check_tail_one`): the same buffers and the token
block tables from one launch, the accepted counts from the step's upload.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions import gdn_attn

MAX_BS, NUM_SPEC, SLOTS, CACHE_LEN = 8, 4, 24, 16


def _builder(fused, replay, device):
    b = object.__new__(gdn_attn.GDNAttentionMetadataBuilder)
    b.device = device
    b.max_bs = MAX_BS
    b.num_spec = NUM_SPEC
    b.use_spec_decode = True
    b.replayssm = replay
    b.replayssm_max_query_len = NUM_SPEC + 1
    b.replayssm_cache_len = CACHE_LEN
    b.replayssm_route = "auto"
    b._fused_spec_tail = fused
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


COLS = 40


def _tail_one(builder):
    """``builder`` with ``ATOM_DECODE_TAIL_ONE_LAUNCH``."""
    builder._tail_one = builder.indexes_by_token_table = True
    builder.model_runner.forward_vars.update(
        staged_accepted_tokens=SimpleNamespace(
            gpu=torch.full((MAX_BS,), -9, dtype=torch.int32, device=builder.device)
        ),
        batch_id_per_q_token=SimpleNamespace(gpu=None),
    )
    return builder


def _run(builder, n, slots, num_bonus, cursors, cu, tables=None):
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
        is_dummy_run=False,
        num_spec_step=NUM_SPEC,
    )
    attn_metadata = SimpleNamespace(
        cu_seqlens_q=torch.from_numpy(cu).to(builder.device), num_cached_tokens=None
    )
    if tables is not None:
        attn_metadata.block_tables, batch_ids, rows = tables
        attn_metadata.token_block_tables = rows
        runner.forward_vars["batch_id_per_q_token"].gpu = batch_ids
        # what `_stage_decode_state_indices` stages and the step's upload brings
        runner.forward_vars["staged_accepted_tokens"].gpu.copy_(
            torch.from_numpy(builder._accepted_tokens(MAX_BS))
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


def check_fused_tail(replay, device):
    fused, separate = _builder(True, replay, device), _builder(False, replay, device)
    buffers = (
        fused.spec_sequence_masks,
        fused.spec_query_start_loc,
        fused.num_accepted_tokens,
    )
    addresses = [t.data_ptr() for t in buffers]
    for step in _steps():
        got, want = _run(fused, *step), _run(separate, *step)
        for name in want:
            assert got[name].dtype == want[name].dtype, name
            assert torch.equal(got[name], want[name]), (name, step[0])
    # Captured graphs read these buffers by address.
    assert addresses == [t.data_ptr() for t in buffers]


def check_tail_one(replay, device, word=None):
    one = _tail_one(_builder(True, replay, device))
    if word is not None:
        one.model_runner.h2d_owner = SimpleNamespace(completion=word)
    separate = _builder(False, replay, device)
    rng = np.random.default_rng(1)
    for n, *step in _steps():
        width = NUM_SPEC + 1
        ids = np.full(MAX_BS * width, -1, dtype=np.int32)
        ids[: n * width] = np.repeat(np.arange(n), width)
        batch_ids = torch.from_numpy(ids).to(device)
        blocks = rng.integers(0, 1 << 20, size=(MAX_BS, COLS)).astype(np.int32)
        block_tables = torch.from_numpy(blocks).to(device)
        rows = torch.full((MAX_BS * width + 1, COLS), -7, device=device).int()
        got = _run(one, n, *step, tables=(block_tables, batch_ids, rows[:-1]))
        want = _run(separate, n, *step)
        for name in want:
            assert torch.equal(got[name], want[name]), (name, n)
        gathered = torch.index_select(block_tables, 0, batch_ids.clamp(min=0))
        assert torch.equal(rows[:-1], gathered), n
        assert bool((rows[-1] == -7).all())
        if word is not None:
            word.record()  # no event: the launch is the word's
            word.synchronize()
            assert word.query()


@pytest.mark.parametrize("replay", [True, False])
def test_fused_tail_matches_the_separate_launches(replay):
    check_fused_tail(replay, "cuda")


@pytest.mark.parametrize("replay", [True, False])
def test_the_tail_with_the_token_tables_matches_the_separate_launches(replay):
    check_tail_one(replay, "cuda")


def test_the_tail_tells_the_host_that_the_uploads_are_done():
    from atom.utils.host_words import StoredWord

    word = StoredWord(None)  # an event would raise
    check_tail_one(True, "cuda", word)
    assert int(word.word[0]) == word._count == len(list(_steps()))
