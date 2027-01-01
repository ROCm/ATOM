# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one-launch GDN spec decode tail against each step's inputs: masks, query
start loc, accepted-count padding and record cursors all computed directly in
the test. The compile-only twin runs it interpreted."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions import gdn_attn

MAX_BS, NUM_SPEC, SLOTS, CACHE_LEN = 8, 4, 24, 16
WIDTH = NUM_SPEC + 1


def check_spec_tail(replay, device):
    b = object.__new__(gdn_attn.GDNAttentionMetadataBuilder)
    b.max_bs, b.device, b._has_state_fork, b._fork_slots = MAX_BS, device, False, []
    pool = torch.zeros(SLOTS + 1, dtype=torch.int32, device=device)  # [0]: a guard
    b.model_runner = runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_next")),
        num_spec_tokens=NUM_SPEC,
        forward_vars={},
        tokenID_processor=SimpleNamespace(num_bonus=None),
        replayssm_write_pos=pool[1:],
    )
    b._init_gdn_state(runner)
    b.replayssm, b.replayssm_cache_len = replay, CACHE_LEN
    bufs = (b.spec_sequence_masks, b.spec_query_start_loc, b.num_accepted_tokens)
    rng = np.random.default_rng(0)
    # Larger, smaller (stale tails), full, empty and single-request batches.
    for n in (5, 2, MAX_BS, 0, 3, MAX_BS, 1):
        slots = rng.permutation(SLOTS)[:MAX_BS].astype(np.int32)
        slots[n:] = -1
        if n > 2:
            slots[1] = -1  # a PAD slot among the live rows
        # Cursors at the prefill sentinel, inside the buffer, past the flush edge.
        cursors = rng.integers(-1, CACHE_LEN - WIDTH + 3, SLOTS).astype(np.int32)
        cursors[slots[: min(n, 1)]] = -1
        bonus = rng.integers(0, WIDTH, n).astype(np.int32)
        # Past the live prefix: never read.
        cu = np.full(MAX_BS + 1, 12345, dtype=np.int32)
        cu[: n + 1] = np.arange(n + 1) * WIDTH
        runner.tokenID_processor.num_bonus = bonus
        runner.replayssm_write_pos.copy_(torch.from_numpy(cursors))
        b.non_spec_state_indices_tensor.gpu.copy_(torch.from_numpy(slots))
        batch = SimpleNamespace(total_seqs_num_prefill=0, total_tokens_num_prefill=0)
        batch.total_seqs_num = batch.total_seqs_num_decode = n
        batch.total_tokens_num = batch.total_tokens_num_decode = n * WIDTH
        md = SimpleNamespace(cu_seqlens_q=torch.tensor(cu, device=device))
        md.num_cached_tokens = None
        b._attach_gdn_decode_metadata(batch, md, prepare_block_tables=False)
        accepted = torch.from_numpy(np.r_[bonus + 1, np.ones(MAX_BS - n, np.int32)])
        want_cursors = cursors.copy()
        if replay:
            # -1 (prefill) gives 0; else restart past the flush edge, then add accepts.
            for slot, count in zip(slots[:n], accepted[:n].tolist()):
                if slot >= 0:
                    cursor = int(cursors[slot])
                    want_cursors[slot] = (
                        0
                        if cursor < 0
                        else (0 if cursor + 2 * WIDTH > CACHE_LEN else cursor) + count
                    )
        want_pos = torch.tensor(want_cursors, device=device)
        loc = torch.from_numpy(cu[np.minimum(np.arange(MAX_BS + 1), n)])
        g = md.gdn_metadata
        for got, view, want, k in (
            (bufs[0], g.spec_sequence_masks, torch.arange(MAX_BS) < n, n),
            (bufs[1], g.spec_query_start_loc, loc, n + 1),
            (bufs[2], g.num_accepted_tokens, accepted, n),
        ):
            assert got.dtype == want.dtype and torch.equal(got.cpu(), want), n
            assert torch.equal(view.cpu(), want[:k]), n
        assert torch.equal(pool[1:], want_pos) and pool[0] == 0, n


@pytest.mark.parametrize("replay", [True, False])
def test_spec_tail_writes_what_the_step_inputs_give(replay):
    check_spec_tail(replay, "cuda")
