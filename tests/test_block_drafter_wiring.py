# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import numpy as np
import torch
from aiter_stub import atom_under_stubs


class _Profile:
    proposer_class = "atom.spec_decode.dspark_proposer.DFlash2Proposer"
    starts_at_bonus = True
    needs_tp_verdict_sync = True

    def __init__(self, query_bonus=1):
        self.query_bonus = query_bonus
        self.calls = []

    def query_rows(self, draft_tokens):
        self.calls.append(draft_tokens)
        return draft_tokens + self.query_bonus


def test_bind_drafter_widths_reads_registered_query_rows():
    with atom_under_stubs() as load:
        processor_type = load("atom.model_engine.model_runner").tokenIDProcessor

    processor = processor_type.__new__(processor_type)
    drafter = SimpleNamespace(draft_tokens_per_seq=5, query_rows_per_seq=8)

    processor.bind_drafter_widths(drafter)

    assert processor.draft_tokens_per_seq == 5
    assert processor.draft_query_rows_per_seq == 8


def test_tp_verdict_collective_is_only_added_for_dflash2():
    with atom_under_stubs() as load:
        runner = load("atom.model_engine.model_runner")

    class Group:
        def __init__(self):
            self.calls = 0

        def broadcast(self, packed, src):
            self.calls += 1
            assert src == 0
            return packed

    ids = torch.tensor([[11, 12]], dtype=torch.int32)
    status = tuple(torch.tensor([n], dtype=torch.int32) for n in (1, 2, 3))
    for verdict_sync, expected in ((False, 0), (True, 1)):
        group = Group()
        if verdict_sync:
            got_ids, got_status = runner._sync_tp_verdict(group, ids, status)
        else:
            got_ids, got_status = ids, status
        assert group.calls == expected
        assert torch.equal(got_ids, ids)
        assert all(torch.equal(a, b) for a, b in zip(got_status, status))


def test_bind_drafter_widths_preserves_serial_drafter_query_rows():
    with atom_under_stubs() as load:
        processor_type = load("atom.model_engine.model_runner").tokenIDProcessor

    processor = processor_type.__new__(processor_type)
    serial = SimpleNamespace(draft_tokens_per_seq=5, query_rows_per_seq=1)

    processor.bind_drafter_widths(serial)

    assert processor.draft_tokens_per_seq == 5
    assert processor.draft_query_rows_per_seq == 1


def test_batch_info_publishes_query_rows_not_emitted_tokens():
    with atom_under_stubs() as load:
        processor_type = load("atom.model_engine.model_runner").tokenIDProcessor

    processor = processor_type.__new__(processor_type)
    processor.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    processor.bind_drafter_widths(
        SimpleNamespace(draft_tokens_per_seq=7, query_rows_per_seq=8)
    )
    processor._stage_input_ids = lambda *_args: (np.zeros(4, dtype=np.int32), None)
    processor.is_deferred_out = False
    processor.runner = SimpleNamespace(h2d_groups=None)
    batch = SimpleNamespace(
        total_seqs_num=2,
        total_tokens_num=4,
        produces_output=lambda: False,
    )

    processor.prepare_input_ids(batch, 1, None)

    assert processor.batch_info.np.tolist() == [2, 4, 16]


def test_factory_selects_profile_registered_proposer_class():
    with atom_under_stubs() as load:
        factory = load("atom.spec_decode.factory")
        proposer = load("atom.spec_decode.dspark_proposer")
        profile = _Profile()
        config = SimpleNamespace(
            speculative_config=SimpleNamespace(block_drafter_profile=profile)
        )

        assert factory.drafter_class(config) is proposer.DFlash2Proposer


def test_proposer_block_shift_comes_from_registered_profile():
    with atom_under_stubs() as load:
        proposer_type = load("atom.spec_decode.dspark_proposer").DSparkProposer

    profile = _Profile()
    proposer = proposer_type.__new__(proposer_type)
    proposer.mtp_k = 7
    proposer.speculative_config = SimpleNamespace(block_drafter_profile=profile)

    model = SimpleNamespace(window_size=None)
    proposer._bind_drafter_widths(model)

    assert proposer._block_shift == 1
    assert proposer._block_write_rows == 8
    assert proposer.query_rows_per_seq == 8
