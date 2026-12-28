# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_K31_TAIL keeps a speculative step's masks and query offsets on the device
while the requests and lengths stay those of the step before. Whatever the steps are,
and with ATOM_GDN_FUSED_SPEC_TAIL writing some of them, every step reads what the
separate launches would have written for it."""

import random
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

MAX_BS, NUM_SPEC = 6, 3


@pytest.fixture(scope="module")
def gdn():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attentions.gdn_attn")


def _builder(gdn, fused):
    builder = object.__new__(gdn.GDNAttentionMetadataBuilder)
    tokens = MAX_BS * (NUM_SPEC + 1)
    builder.__dict__.update(
        max_bs=MAX_BS,
        num_spec=NUM_SPEC,
        device="cpu",
        use_spec_decode=True,
        replayssm=False,
        _has_state_fork=False,
        _fused_spec_tail=fused,
        spec_token_indx=torch.arange(tokens),
        non_spec_token_indx=torch.arange(tokens),
        # What an earlier life of the buffers may have left.
        spec_sequence_masks=torch.tensor([i % 2 == 0 for i in range(MAX_BS)]),
        spec_query_start_loc=torch.full((MAX_BS + 1,), 99, dtype=torch.int32),
        num_accepted_tokens=torch.full((MAX_BS,), 7, dtype=torch.int32),
        model_runner=SimpleNamespace(
            forward_vars={
                "spec_state_indices": SimpleNamespace(gpu=torch.zeros(MAX_BS, 1))
            }
        ),
        prepare_num_accepted_tokens=lambda batch: None,
    )

    def tail(metadata, num_decodes):
        """`_gdn_spec_decode_tail_kernel`, on the host."""
        live = torch.arange(MAX_BS) < num_decodes
        builder.spec_sequence_masks.copy_(live)
        rows = torch.arange(MAX_BS + 1).clamp(max=num_decodes)
        builder.spec_query_start_loc.copy_(metadata.spec_query_start_loc[rows])
        builder.num_accepted_tokens[num_decodes:] = 1

    builder._spec_decode_tail = tail
    return builder


def _step(builder, lengths, prefills=0):
    """One decode of `lengths`, with `prefills` rows of a mixed step behind it."""
    rows = [*lengths, *[1] * prefills]
    ends = torch.tensor([0, *rows], dtype=torch.int32).cumsum(0)
    published = torch.cat([ends, ends[-1:].expand(MAX_BS - len(rows))]).to(torch.int32)
    batch = SimpleNamespace(
        total_seqs_num=len(rows),
        total_seqs_num_decode=len(lengths),
        total_seqs_num_prefill=prefills,
        total_tokens_num=sum(rows),
        total_tokens_num_decode=sum(lengths),
        total_tokens_num_prefill=prefills,
        num_scheduled_tokens=rows,
    )
    builder._attach_gdn_decode_metadata(
        batch, SimpleNamespace(cu_seqlens_q=published), prepare_block_tables=False
    )
    return (
        builder.spec_sequence_masks.tolist(),
        builder.spec_query_start_loc.tolist(),
        builder.num_accepted_tokens[len(lengths) :].tolist(),
    )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_a_kept_layout_reads_as_a_written_one(gdn, monkeypatch, fused, seed):
    rnd = random.Random(seed)
    kept, plain = _builder(gdn, fused), _builder(gdn, False)
    # Few layouts, so that steps come back to one the buffers no longer hold.
    layouts = [
        ([rnd.randint(1, NUM_SPEC + 1) for _ in range(rnd.randint(1, 4))], mixed)
        for mixed in (0, 0, 1, 2)
    ]
    steps, last = 0, layouts[0]
    for _ in range(80):
        if rnd.random() < 0.5:
            last = rnd.choice(layouts)
        # With the fused tail on, a step with a state fork takes the other route.
        kept._fused_spec_tail = fused and rnd.random() < 0.6
        if rnd.random() < 0.1:
            # A capture in between leaves its own values.
            kept._build_gdn_capture_metadata(MAX_BS)
            kept.spec_sequence_masks.fill_(True)
            kept.spec_query_start_loc.copy_(torch.arange(MAX_BS + 1) * 4)
        monkeypatch.setenv("ATOM_K31_TAIL", "1")
        got = _step(kept, *last)
        steps += kept._spec_layout_kept
        monkeypatch.setenv("ATOM_K31_TAIL", "0")
        assert got == _step(plain, *last)
        assert plain._spec_layout is None and not plain._spec_layout_kept
    assert steps > 20  # a good part of them found their layout
