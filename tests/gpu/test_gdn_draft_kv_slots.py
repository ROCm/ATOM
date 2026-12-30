# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where an MTP draft mid-step writes its KV on a GDN hybrid (Qwen3.5 / Next).

`EagleProposer._propose` writes the draft's KV at the slots
`prepare_mtp_decode` returns: every builder with a flat KV returns its own,
-1 on a pad row. The GDN builder used to return none, and the proposer then
fell back to `kv_indices[kv_indptr[1:] - 1]`, a token slot only at page size 1
(MLA). At `block_size` 16 that is a PAGE id, so the draft wrote its K/V into
block `id // 16` -- another request's KV or the units of a PAGE state
checkpoint. A Qwen3.5 checkpoint image overwritten that way restores as
garbage, and the resumed request answers in one token (multi-turn GSM8K,
ATOM_GDN_STATE_MIDSTEP=1).
"""

from types import SimpleNamespace

import torch

from atom.model_ops.attentions import gdn_attn
from atom.model_ops.attentions.gdn_attn import GDNAttentionMetadataBuilder

BLOCK = 16
COLS = 8
# Three real rows and one pad row. Page ids are far apart from anything a
# token slot of these rows could be, so `id` read as a slot is never right.
TABLES = [
    [700, 701, 702, 0, 0, 0, 0, 0],
    [300, 905, 0, 0, 0, 0, 0, 0],
    [41, 42, 43, 44, 45, 0, 0, 0],
    [0] * COLS,
]
# Context after the proposer's bump: the newest token sits at ctx - 1.
CTX = [35, 17, 80, 0]


def expected(rows=3):
    out = []
    for table, ctx in zip(TABLES[:rows], CTX[:rows]):
        pos = ctx - 1
        out.append(table[pos // BLOCK] * BLOCK + pos % BLOCK)
    return out + [-1] * (len(TABLES) - rows)


def _cpu_kv_indices(block_tables, kv_indices, kv_indptr, block_ratio, max_seqlen_k):
    del block_ratio, max_seqlen_k
    for r in range(block_tables.shape[0]):
        a, b = int(kv_indptr[r]), int(kv_indptr[r + 1])
        kv_indices[a:b] = block_tables[r, : b - a]


def builder(monkeypatch):
    """The GDN builder with just what `prepare_mtp_decode` reads."""
    monkeypatch.setattr(gdn_attn, "kv_indices_generate_triton", _cpu_kv_indices)
    # Not a dummy run. `raising=False`: the builder did not read the forward
    # context before the fix, and the test has to load against that tree too.
    monkeypatch.setattr(
        gdn_attn,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_dummy_run=False)),
        raising=False,
    )
    tables = torch.tensor(TABLES, dtype=torch.int32)
    ctx = torch.tensor(CTX, dtype=torch.int32)
    blocks = [(c + BLOCK - 1) // BLOCK for c in CTX]
    indptr = torch.tensor([0] + list(torch.tensor(blocks).cumsum(0)), dtype=torch.int32)
    var = {
        "block_tables": SimpleNamespace(gpu=tables),
        "context_lens": SimpleNamespace(gpu=ctx),
        "kv_indptr": SimpleNamespace(gpu=indptr),
        "kv_indices": SimpleNamespace(gpu=torch.zeros(64, dtype=torch.int32)),
        "slot_mapping": SimpleNamespace(
            gpu=torch.full((16,), 12345, dtype=torch.int64)
        ),
    }
    b = object.__new__(GDNAttentionMetadataBuilder)
    b.model_runner = SimpleNamespace(forward_vars=var, block_size=BLOCK)
    b.block_ratio = 1
    b.block_size = BLOCK
    b.refresh_flydsl_plan = lambda context_lens: None
    return b, var


def proposer_slots(workinfos, var, running_bs):
    """The slots `EagleProposer._propose` hands the draft's KV write."""
    if "slot_mapping" in workinfos:
        return workinfos["slot_mapping"][:running_bs]
    indptr = var["kv_indptr"].gpu
    return var["kv_indices"].gpu[(indptr[1 : running_bs + 1] - 1).long()].long()


def test_the_draft_writes_where_the_target_would(monkeypatch):
    b, var = builder(monkeypatch)
    running_bs = len(TABLES)
    workinfos = b.prepare_mtp_decode(
        3, 1, max(CTX), torch.zeros(running_bs, dtype=torch.int32)
    )
    slots = proposer_slots(workinfos, var, running_bs)
    assert slots[:3].tolist() == expected()[:3]


def test_no_slot_lands_in_a_block_the_row_does_not_own(monkeypatch):
    b, var = builder(monkeypatch)
    running_bs = len(TABLES)
    workinfos = b.prepare_mtp_decode(
        3, 1, max(CTX), torch.zeros(running_bs, dtype=torch.int32)
    )
    slots = proposer_slots(workinfos, var, running_bs)
    for row in range(3):
        assert (
            int(slots[row]) // BLOCK in TABLES[row][: (CTX[row] + BLOCK - 1) // BLOCK]
        )


def test_pad_rows_write_nowhere():
    out = torch.full((len(TABLES),), 7, dtype=torch.int64)
    gdn_attn.draft_kv_write_slots(
        torch.tensor(CTX, dtype=torch.int32),
        torch.tensor(TABLES, dtype=torch.int32),
        BLOCK,
        out,
        3,
    )
    assert out.tolist() == expected()


def test_the_kernel_matches_the_reference():
    tables = torch.tensor(TABLES, dtype=torch.int32)
    ctx = torch.tensor(CTX, dtype=torch.int32)
    ref = torch.empty(len(TABLES), dtype=torch.int64)
    gdn_attn.draft_kv_write_slots(ctx, tables, BLOCK, ref, 3)
    got = torch.full((len(TABLES),), 7, dtype=torch.int64, device="cuda")
    gdn_attn.draft_kv_write_slots(ctx.cuda(), tables.cuda(), BLOCK, got, 3)
    assert got.cpu().tolist() == ref.tolist() == expected()


def test_a_dummy_mid_step_writes_no_kv():
    """The MHA builder's dummy run (`skip_update`, the kernel GDN's slots go
    through): no length or position is touched, and every one of the step's
    rows gets -1, which is what the drafter installs; the buffer past them
    stays as it is."""
    tables = torch.tensor(TABLES, dtype=torch.int32, device="cuda")
    ctx = torch.tensor(CTX, dtype=torch.int32, device="cuda")
    positions = torch.arange(len(TABLES), dtype=torch.int64, device="cuda")
    slots = torch.full((len(TABLES) + 2,), 7, dtype=torch.int64, device="cuda")
    rows = len(TABLES)
    gdn_attn._mtp_prepare_decode_metadata_kernel[(1,)](
        ctx,
        tables,
        slots,
        positions,
        positions,
        slots,
        rows,
        3,
        True,  # skip_update: a dummy run
        True,  # update_context_lens
        True,  # update_positions
        False,  # select_positions
        BLOCK,
        tables.stride(0),
        1,
        BLOCK=128,
    )
    assert slots.cpu().tolist() == [-1] * rows + [7, 7]
    assert ctx.cpu().tolist() == CTX
    assert positions.cpu().tolist() == list(range(rows))
