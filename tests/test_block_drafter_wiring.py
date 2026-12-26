# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import numpy as np
from aiter_stub import atom_under_stubs


class _Profile:
    proposer_class = "atom.spec_decode.dspark_proposer.DFlash2Proposer"

    def __init__(self, query_bonus=1):
        self.query_bonus = query_bonus
        self.calls = []

    def query_rows(self, draft_tokens):
        self.calls.append(draft_tokens)
        return draft_tokens + self.query_bonus


def test_batch_info_publishes_draft_query_rows():
    with atom_under_stubs() as load:
        processor_type = load("atom.model_engine.model_runner").tokenIDProcessor

    processor = processor_type.__new__(processor_type)
    processor.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    # DFlash2 at 7 drafts: the block's 8 query rows are the draft rows.
    processor.draft_query_rows_per_seq = 8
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


def test_proposer_query_rows_come_from_registered_profile():
    with atom_under_stubs() as load:
        proposer_type = load("atom.spec_decode.dspark_proposer").DSparkProposer

    profile = _Profile()
    proposer = proposer_type.__new__(proposer_type)
    proposer.mtp_k = 7
    proposer.speculative_config = SimpleNamespace(block_drafter_profile=profile)

    model = SimpleNamespace(window_size=None)
    proposer._bind_drafter_widths(model)

    assert proposer.draft_tokens_per_seq == 7
    assert proposer.query_rows_per_seq == 8
    assert profile.calls == [7]
