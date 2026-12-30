# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


class _Profile:
    proposer_class = "atom.spec_decode.dspark_proposer.DFlash2Proposer"
    draft_block_has_anchor = False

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


# (proposer class, profile, window_size, rows past mtp_k): plain DSpark
# stages main's mtp_k rows, a window caps them, Muse's block adds its anchor
# row (its profile's `draft_block_has_anchor`), and native DFlash2 its bonus
# row.
_STAGING_WIDTHS = {
    "plain_dspark": ("DSparkProposer", "DSPARK_BLOCK_DRAFTER", None, 0),
    "windowed_dspark": ("DSparkProposer", "DSPARK_BLOCK_DRAFTER", 3, 0),
    "muse_dflash2": ("DSparkProposer", "MUSE_DFLASH2_BLOCK_DRAFTER", None, 1),
    "native_dflash2": ("DFlash2Proposer", "DFLASH2_BLOCK_DRAFTER", None, 1),
}


@pytest.mark.parametrize("flavor", sorted(_STAGING_WIDTHS))
@pytest.mark.parametrize("mtp_k", [1, 5])
def test_pooled_block_tail_stages_each_drafters_width(monkeypatch, flavor, mtp_k):
    """`_pooled_block_tail` on CPU tensors (its torch branch, not the Triton
    kernel): each request's context is its anchor, plus one, plus the block
    rows, and the block is exactly as wide as the drafter's own width."""
    class_name, profile_name, window_size, extra_rows = _STAGING_WIDTHS[flavor]
    with atom_under_stubs() as load:
        proposer_module = load("atom.spec_decode.dspark_proposer")
        profile = getattr(load("atom.spec_decode.block_drafter"), profile_name)
        buffer_type = load("atom.utils").CpuGpuBuffer
    proposer_type = getattr(proposer_module, class_name)

    num_draft = mtp_k if window_size is None else min(mtp_k, window_size)
    query_rows = num_draft + extra_rows
    prepared = {}

    def prepare_paged_block(
        metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
    ):
        del metadata, block_tables, allocated_pages, scheduled_bs, entry_tokens
        prepared["positions"] = block_positions.clone()
        prepared["slots"] = slots.clone()
        prepared["ctx_lens"] = ctx_lens.clone()

    model = SimpleNamespace(
        window_size=window_size,
        block_attention_is_mla=False,
        kv_pool_spec=None,
        prepare_paged_block=prepare_paged_block,
    )
    proposer = proposer_type.__new__(proposer_type)
    proposer.device = torch.device("cpu")
    proposer.model = model
    proposer.mtp_k = mtp_k
    proposer.dcp_world_size = 1
    proposer.dcp_rank = 0
    proposer.speculative_config = SimpleNamespace(block_drafter_profile=profile)
    proposer._bind_drafter_widths(model)
    proposer._fused_meta = False
    proposer.config = SimpleNamespace(max_num_seqs=4, max_model_len=64)
    block_size = 4
    tables = buffer_type(4, 16, dtype=torch.int32, device="cpu", pin_memory=False)
    tables.gpu.copy_(torch.arange(64, dtype=torch.int32).view(4, 16) + 10)
    proposer.runner = SimpleNamespace(
        block_size=block_size, forward_vars={"block_tables": tables}
    )
    proposer._init_draft_block_buffers()
    proposer._blk_dtype_q = torch.bfloat16
    monkeypatch.setattr(
        proposer_type, "_bound_draft_k_cache", lambda self, forward_context: 1
    )

    assert proposer.query_rows_per_seq == query_rows
    anchors = torch.tensor([5, 9], dtype=torch.int64)
    metadata = SimpleNamespace()
    forward_context = SimpleNamespace(
        context=SimpleNamespace(running_bs=2), attn_metadata=metadata
    )
    proposer._build_paged_block_metadata(
        forward_context,
        metadata,
        anchors,
        scheduled_bs=2,
        max_seqlen_k=10 + query_rows,
    )

    # Plain DSpark: anchor + 1 + mtp_k; windowed: anchor + 1 + min(mtp_k,
    # window); Muse: anchor + 2 + mtp_k; native DFlash2: anchor + 2 + S.
    expected_ctx = anchors + 1 + query_rows
    assert metadata.context_lens.tolist() == expected_ctx.tolist()
    assert prepared["ctx_lens"].tolist() == expected_ctx.tolist()
    assert metadata.max_seqlen_q == query_rows
    assert metadata.cu_seqlens_q.tolist() == [0, query_rows, 2 * query_rows]
    expected_positions = anchors[:, None] + 1 + torch.arange(query_rows)
    assert prepared["positions"].tolist() == expected_positions.tolist()
    # Each row's slot is its position's page (the table's column) and offset.
    pages = torch.gather(tables.gpu[:2].long(), 1, expected_positions // block_size)
    expected_slots = pages * block_size + expected_positions % block_size
    assert prepared["slots"].tolist() == expected_slots.tolist()
    assert metadata.slot_mapping.tolist() == expected_slots.flatten().tolist()


def test_dflash2_proposer_names_the_profile_admission_resolved(monkeypatch):
    """`DFlash2Proposer` names the model class of the profile `Config`
    admission stored (`SpeculativeConfig.dflash2_profile`), not the one the
    architecture table holds for the shared `DFlash2DraftModel` key, and hands
    that profile to the model; nothing resolves it again."""
    with atom_under_stubs() as load:
        proposer_module = load("atom.spec_decode.dspark_proposer")
        contract = load("atom.spec_decode.dflash2_contract")
    (profile,) = (p for p in contract.DFLASH2_PROFILES if p.profile_id == "qwen38")

    def resolve_again(*_args):
        raise AssertionError("the DFlash2 profile is resolved once, at admission")

    monkeypatch.setattr(contract, "resolve_dflash2_profile", resolve_again)
    monkeypatch.setattr(proposer_module, "resolve_obj_by_qualname", lambda name: name)
    proposer_type = proposer_module.DFlash2Proposer
    proposer = proposer_type.__new__(proposer_type)
    proposer.speculative_config = SimpleNamespace(dflash2_profile=profile)

    assert proposer._draft_model_class() == profile.model_class
    assert proposer._draft_model_kwargs() == {"profile": profile}


def test_dflash2_proposer_arms_dflash2_lossless_state(monkeypatch):
    import sys

    with atom_under_stubs() as load:
        proposer_module = load("atom.spec_decode.dspark_proposer")
    armed = []
    state = object()

    class DFlash2Lossless:
        @classmethod
        def arm(cls, drafter):
            armed.append(drafter)
            return state

    # The proposer imports the DFlash2 state where it arms it.
    monkeypatch.setitem(
        sys.modules,
        "atom.spec_decode.dflash2_lossless",
        SimpleNamespace(DFlash2Lossless=DFlash2Lossless),
    )
    proposer_type = proposer_module.DFlash2Proposer
    proposer = proposer_type.__new__(proposer_type)

    assert proposer._arm_lossless_draft() is state
    assert armed == [proposer]


def test_dflash2_block_head_stages_draw_counters_from_the_anchors(monkeypatch):
    """Each block's draws are keyed by the positions after its anchor: the
    head stages them on the draft's sampling binding before it samples."""
    with atom_under_stubs() as load:
        proposer_module = load("atom.spec_decode.dspark_proposer")
        model_module = load("atom.models.dflash2.model")
    heads = []
    monkeypatch.setattr(
        proposer_module.DSparkProposer,
        "_block_head",
        lambda self, out, running_bs, *, anchor_ids, **kwargs: heads.append(
            (running_bs, anchor_ids, kwargs)
        )
        or "head",
    )
    batch, length = 3, 4
    binding = SimpleNamespace(
        draw_position_offsets=torch.arange(1, length + 1, dtype=torch.int64),
        draw_counter_positions=torch.zeros(batch, length, dtype=torch.int64),
    )
    model = SimpleNamespace(block_size=length + 1, dflash2_sampling=binding)
    model._check_num_draft = lambda num_draft: (
        model_module.DFlash2Model._check_num_draft(model, num_draft)
    )
    model.stage_dflash2_draw_counter_positions = lambda positions, num_draft: model_module.DFlash2Model.stage_dflash2_draw_counter_positions(
        model, positions, num_draft
    )
    proposer_type = proposer_module.DFlash2Proposer
    proposer = proposer_type.__new__(proposer_type)
    proposer.model = model
    proposer.draft_tokens_per_seq = length
    anchor_ids = torch.tensor([7, 8, 9])

    out = proposer._block_head(
        "out",
        2,
        anchor_ids=anchor_ids,
        anchor_positions=torch.tensor([10, 20, 30]),
    )

    assert out == "head"
    # The two running rows are keyed anchor + 1 .. anchor + length.
    assert binding.draw_counter_positions[:2].tolist() == [
        [11, 12, 13, 14],
        [21, 22, 23, 24],
    ]
    assert binding.draw_counter_positions[2].tolist() == [0] * length
    assert heads == [(2, anchor_ids, {})]
