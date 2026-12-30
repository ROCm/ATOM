# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where an EAGLE/MTP mid-step writes its draft token's KV, and the positions
step 0 hands the mid-steps.

The slots: an MLA builder returns them from ``prepare_mtp_decode``
(``AiterMLAMetadataBuilder._draft_kv_write_slots``), -1 on a pad row, and
under DCP -1 on a row whose newest token another rank owns; Qwen4-exp's
builder blanks its pad rows before its pools exist. The positions: the real
``_enter_decode_metadata`` with serving inputs (selected into the mid-step's
staged buffer, 1-D positions only) and with warmup inputs (whose positions
already are that buffer). On a host without a usable AITER (the CPU job) the
modules load against its stand-ins. The two slot launches (the default entry
and the DCP one) are stubbed here with each kernel's arithmetic in torch, as
the other launches are; the kernels themselves are checked against the
drafter's eager derivation in tests/gpu/test_mla_draft_kv_write_slots.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

UNTOUCHED = 12345


@pytest.fixture(scope="module")
def m():
    """The modules under test, kept for the module's tests; on a host without
    a usable AITER (the CPU job) against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            aiter_mla=load("atom.model_ops.attentions.aiter_mla"),
            block_convert=load("atom.utils.block_convert"),
            eagle_proposer=load("atom.spec_decode.eagle_proposer"),
            qwen4_exp_attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
        )


def _store_slots(kv_indices, kv_indptr, out, num_rows, writes):
    """`_store_draft_kv_write_slots` in torch: a writing row's last
    `kv_indices` entry, -1 on every other row."""
    ends = kv_indptr[1 : num_rows + 1].long() - 1
    slots = kv_indices[ends.clamp(min=0)].to(out.dtype)
    out[:num_rows] = torch.where(writes, slots, -1)


def _draft_kv_write_slots_kernel(
    kv_indices, kv_indptr, out, num_rows, num_real_rows, *, BLOCK
):
    """`_mla_draft_kv_write_slots_kernel` in torch, its arguments alone: a
    real row's last `kv_indices` entry, -1 on a pad row."""
    writes = torch.arange(num_rows) < num_real_rows
    _store_slots(kv_indices, kv_indptr, out, num_rows, writes)


def _dcp_draft_kv_write_slots_kernel(
    kv_indices,
    kv_indptr,
    out,
    num_rows,
    num_real_rows,
    context_lens,
    dcp_world_size,
    dcp_rank,
    cp_kv_cache_interleave_size,
    *,
    BLOCK,
):
    """`_mla_dcp_draft_kv_write_slots_kernel` in torch: as the default entry,
    and -1 on a row whose newest token another rank owns."""
    owner = (
        (context_lens[:num_rows].long() - 1) // cp_kv_cache_interleave_size
    ) % dcp_world_size
    writes = (torch.arange(num_rows) < num_real_rows) & (owner == dcp_rank)
    _store_slots(kv_indices, kv_indptr, out, num_rows, writes)


@pytest.fixture(autouse=True)
def slot_launch(m, monkeypatch):
    """Both slot launch entries, stubbed, each with its kernel's own
    arguments; records each launch as (entry, positional arguments)."""
    launches = []

    class Launch:
        def __init__(self, entry, kernel):
            self.entry, self.kernel = entry, kernel

        def __getitem__(self, grid):
            def run(*args, **constexprs):
                launches.append((self.entry, args))
                self.kernel(*args, **constexprs)

            return run

    monkeypatch.setattr(
        m.block_convert,
        "_mla_draft_kv_write_slots_launch",
        Launch("default", _draft_kv_write_slots_kernel),
    )
    monkeypatch.setattr(
        m.block_convert,
        "_mla_dcp_draft_kv_write_slots_launch",
        Launch("dcp", _dcp_draft_kv_write_slots_kernel),
    )
    return launches


def _buffers(**tensors) -> dict:
    return {name: SimpleNamespace(gpu=t) for name, t in tensors.items()}


def _flat_kv(num_tokens: list[int], running_bs: int):
    """A page-size-1 flat KV layout: each real row's token slots, far from any
    index so an index read as a slot is never right, and a pad row one token
    past the last real end (as ``prepare_mtp_decode`` closes the tail)."""
    kv_indptr = torch.zeros(running_bs + 1, dtype=torch.int32)
    ends = torch.tensor(num_tokens, dtype=torch.int32).cumsum(0)
    kv_indptr[1 : len(num_tokens) + 1] = ends
    kv_indptr[len(num_tokens) + 1 :] = ends[-1] + torch.arange(
        1, running_bs - len(num_tokens) + 1, dtype=torch.int32
    )
    total = int(kv_indptr[-1])
    gen = torch.Generator().manual_seed(total)
    kv_indices = (torch.randperm(total + 8, generator=gen) + 1_000_000).to(torch.int32)
    return kv_indices, kv_indptr


def _mla_builder(m, var, *, dcp_world_size=1, dcp_rank=0, interleave_size=1):
    builder = m.aiter_mla.AiterMLAMetadataBuilder.__new__(
        m.aiter_mla.AiterMLAMetadataBuilder
    )
    builder.model_runner = SimpleNamespace(forward_vars=var)
    builder.dcp_world_size = dcp_world_size
    builder.dcp_rank = dcp_rank
    builder.cp_kv_cache_interleave_size = interleave_size
    return builder


def _run_context(monkeypatch, module, *, is_dummy_run=False):
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_dummy_run=is_dummy_run)),
    )


@pytest.mark.parametrize(
    "num_tokens, running_bs", [([3, 1, 4], 3), ([3, 1, 4], 5), ([2], 4)]
)
def test_the_mla_builder_writes_each_rows_last_kv_slot(
    m, monkeypatch, slot_launch, num_tokens, running_bs
):
    """A real row's slot is the last entry of its `kv_indices` range, a pad
    row's -1 (int64, sign-extended), written into the step's `slot_mapping`
    rows and returned as those rows; the buffer past them is untouched. The
    launch is the default entry, carrying none of the DCP arguments, and
    reads the `kv_indptr` view it is handed."""
    bs = len(num_tokens)
    kv_indices, kv_indptr = _flat_kv(num_tokens, running_bs)
    slot_mapping = torch.full((running_bs + 3,), UNTOUCHED, dtype=torch.int64)
    var = _buffers(
        kv_indices=kv_indices, kv_indptr=kv_indptr, slot_mapping=slot_mapping
    )
    _run_context(monkeypatch, m.aiter_mla)

    slots = _mla_builder(m, var)._draft_kv_write_slots(bs, running_bs, kv_indptr)

    ((entry, args),) = slot_launch
    assert entry == "default"
    # kv_indices, kv_indptr, out, num_rows, num_real_rows: nothing else to key.
    assert len(args) == 5
    assert args[1] is kv_indptr
    assert slots.data_ptr() == slot_mapping.data_ptr()
    assert slots.shape == (running_bs,)
    expected = [int(kv_indices[int(kv_indptr[r + 1]) - 1]) for r in range(bs)]
    assert slot_mapping.tolist() == (
        expected + [-1] * (running_bs - bs) + [UNTOUCHED] * 3
    )


def test_a_dummy_run_writes_no_draft_kv(m, monkeypatch):
    """A warmup's or an idle rank's rows write nowhere, as GDN's do."""
    kv_indices, kv_indptr = _flat_kv([3, 1, 4], 4)
    slot_mapping = torch.full((6,), UNTOUCHED, dtype=torch.int64)
    var = _buffers(
        kv_indices=kv_indices, kv_indptr=kv_indptr, slot_mapping=slot_mapping
    )
    _run_context(monkeypatch, m.aiter_mla, is_dummy_run=True)

    _mla_builder(m, var)._draft_kv_write_slots(3, 4, kv_indptr)

    assert slot_mapping.tolist() == [-1] * 4 + [UNTOUCHED] * 2


@pytest.mark.parametrize("is_dummy_run", [False, True])
@pytest.mark.parametrize("interleave_size", [1, 2])
@pytest.mark.parametrize("dcp_rank", [0, 1])
def test_under_dcp2_the_mla_builder_writes_the_slots_its_rank_owns(
    m, monkeypatch, slot_launch, dcp_rank, interleave_size, is_dummy_run
):
    """Under DCP a rank's `kv_indptr` grew only for the tokens it owns, so the
    last index is a stale slot on the others: a row writes its last
    `kv_indices` entry on the rank owning the token at `context_lens - 1`,
    `((ctx - 1) // interleave) % 2`, and -1 on the other; a pad row and a
    dummy run's rows -1 on both. The launch is the DCP entry, handed the
    step's `context_lens` and the rank's DCP layout."""
    kv_indices, kv_indptr = _flat_kv([3, 1, 4, 2], 5)
    context_lens = torch.tensor([7, 8, 3, 6, 1], dtype=torch.int32)
    slot_mapping = torch.full((6,), UNTOUCHED, dtype=torch.int64)
    var = _buffers(
        kv_indices=kv_indices,
        kv_indptr=kv_indptr,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
    )
    _run_context(monkeypatch, m.aiter_mla, is_dummy_run=is_dummy_run)
    builder = _mla_builder(
        m, var, dcp_world_size=2, dcp_rank=dcp_rank, interleave_size=interleave_size
    )

    slots = builder._draft_kv_write_slots(4, 5, kv_indptr)

    assert slots.data_ptr() == slot_mapping.data_ptr()
    ((entry, args),) = slot_launch
    assert entry == "dcp"
    launched_context_lens, *dcp_args = args[5:]
    assert launched_context_lens.data_ptr() == context_lens.data_ptr()
    assert dcp_args == [2, dcp_rank, interleave_size]
    owners = [((c - 1) // interleave_size) % 2 for c in context_lens.tolist()[:4]]
    expected = [
        int(kv_indices[int(kv_indptr[r + 1]) - 1]) if owner == dcp_rank else -1
        for r, owner in enumerate(owners)
    ]
    if is_dummy_run:
        expected = [-1] * 4
    assert slot_mapping.tolist() == expected + [-1, UNTOUCHED]


def _advance_kv_indptr(
    kv_indptr,
    cu_seqlens_q,
    sparse_kv_indptr,
    positions,
    context_lens,
    running_bs,
    index_topk,
    position_stride,
    **constexprs,
):
    """`mtp_prepare_decode_mla_kernel` (dense) in torch: `kv_indptr +=
    cu_seqlens_q` and the fused position / length bumps."""
    assert not constexprs["IS_SPARSE"]
    kv_indptr += cu_seqlens_q
    if constexprs["UPDATE_POSITIONS"]:
        positions[: running_bs * position_stride : position_stride] += 1
    if constexprs["UPDATE_CONTEXT_LENS"]:
        context_lens += 1


def _rebuild_kv_indices(block_tables, kv_indices, kv_indptr, ratio, max_ctx_len):
    """`kv_indices_generate_triton` in torch: each row's table entries, laid
    out at its `kv_indptr` range."""
    assert ratio == 1
    for r in range(block_tables.shape[0]):
        start, end = int(kv_indptr[r]), int(kv_indptr[r + 1])
        kv_indices[start:end] = block_tables[r, : end - start]
    return kv_indices


def test_the_mla_builder_writes_the_slots_after_advancing_the_kv_layout(m, monkeypatch):
    """Through the real `prepare_mtp_decode`: the slots are read off the
    `kv_indptr` the step advanced (pad tail closed, `+= cu_seqlens_q`) and the
    `kv_indices` rebuilt from it, so each real row writes its new token's
    slot. Read any earlier and a row gets the verify layout's entry instead,
    which here is always another token's slot."""
    bs, running_bs = 3, 4
    num_kv_tokens = [5, 6, 4]  # each sequence's KV after the drafter's reject rebase
    num_blocks_per_seq = max(num_kv_tokens) + 1
    block_tables = torch.arange(
        running_bs * num_blocks_per_seq, dtype=torch.int32
    ).view(running_bs, num_blocks_per_seq)
    block_tables = block_tables * 10 + 1_000
    kv_indptr = torch.zeros(running_bs + 1, dtype=torch.int32)
    kv_indptr[1 : bs + 1] = torch.tensor(num_kv_tokens, dtype=torch.int32).cumsum(0)
    kv_indptr[bs + 1 :] = 999  # a stale pad entry, which the step closes
    # The verify layout the step starts from, and no entry past it.
    kv_indices = torch.full((64,), -7, dtype=torch.int32)
    _rebuild_kv_indices(block_tables[:bs], kv_indices, kv_indptr[: bs + 1], 1, 0)
    slot_mapping = torch.full((running_bs + 2,), UNTOUCHED, dtype=torch.int64)
    positions = torch.tensor([40, 50, 30, 0], dtype=torch.int64)
    var = _buffers(
        kv_indptr=kv_indptr,
        cu_seqlens_q=torch.arange(running_bs + 1, dtype=torch.int32),
        context_lens=torch.tensor(num_kv_tokens + [1], dtype=torch.int32),
        block_tables=block_tables,
        kv_indices=kv_indices,
        slot_mapping=slot_mapping,
    )
    builder = _mla_builder(m, var)
    builder.is_sparse = False
    builder.block_size = 1
    builder.block_ratio = 1
    builder._publishes_dcp_local_lens = False
    builder._mtp_fuse_block = 8
    builder.set_mla_persistent_worker_buffers = lambda *args, **kwargs: {}
    _run_context(monkeypatch, m.aiter_mla)
    monkeypatch.setattr(
        m.aiter_mla,
        "mtp_prepare_decode_mla_kernel",
        {(1,): _advance_kv_indptr},
    )
    monkeypatch.setattr(m.aiter_mla, "kv_indices_generate_triton", _rebuild_kv_indices)

    out = builder.prepare_mtp_decode(
        bs,
        1,
        num_blocks_per_seq,
        positions,
        update_context_lens=True,
        positions_out=positions,
    )

    assert out["slot_mapping"].data_ptr() == slot_mapping.data_ptr()
    new_tokens = [int(block_tables[r, n]) for r, n in enumerate(num_kv_tokens)]
    assert slot_mapping.tolist() == new_tokens + [-1, UNTOUCHED, UNTOUCHED]
    assert positions.tolist() == [41, 51, 31, 1]


@pytest.mark.parametrize("dcp_rank", [0, 1])
def test_under_dcp2_the_mla_builder_reads_the_slots_off_the_local_layout(
    m, monkeypatch, dcp_rank
):
    """Through the real `prepare_mtp_decode` at DCP2 (dense): the step bumps
    `context_lens`, rebuilds this rank's `kv_indptr` from its local token
    counts and `kv_indices` from its block table, and only then reads the
    slots, on the return that skips the dense persistent build. The rank
    owning a row's newest token writes that token's local slot (the last of
    the row's local tokens), the other rank -1, a pad row -1 on both."""
    bs, running_bs = 3, 4
    context_lens = [5, 6, 4]  # before the step's bump; 6, 7, 5 after it
    max_ctx = max(context_lens) + 1
    block_tables = torch.arange(running_bs * max_ctx, dtype=torch.int32).view(
        running_bs, max_ctx
    )
    block_tables = block_tables * 10 + 1_000
    kv_indptr = torch.zeros(running_bs + 1, dtype=torch.int32)
    kv_indptr[bs + 1 :] = 999  # a stale pad entry
    slot_mapping = torch.full((running_bs + 2,), UNTOUCHED, dtype=torch.int64)
    positions = torch.tensor([40, 50, 30, 0], dtype=torch.int64)
    var = _buffers(
        kv_indptr=kv_indptr,
        cu_seqlens_q=torch.arange(running_bs + 1, dtype=torch.int32),
        context_lens=torch.tensor(context_lens + [0], dtype=torch.int32),
        block_tables=block_tables,
        kv_indices=torch.full((64,), -7, dtype=torch.int32),
        kv_last_page_lens=torch.zeros(running_bs, dtype=torch.int32),
        slot_mapping=slot_mapping,
    )
    builder = _mla_builder(m, var, dcp_world_size=2, dcp_rank=dcp_rank)
    builder.is_sparse = False
    builder.block_size = 1
    builder.block_ratio = 1
    builder._publishes_dcp_local_lens = False
    builder._mtp_fuse_block = 8
    builder.set_mla_persistent_worker_buffers = lambda *args, **kwargs: {}
    _run_context(monkeypatch, m.aiter_mla)
    monkeypatch.setattr(
        m.aiter_mla,
        "mtp_prepare_decode_mla_kernel",
        {(1,): _advance_kv_indptr},
    )
    monkeypatch.setattr(m.aiter_mla, "kv_indices_generate_triton", _rebuild_kv_indices)

    out = builder.prepare_mtp_decode(
        bs,
        1,
        max_ctx,
        positions,
        update_context_lens=True,
        positions_out=positions,
    )

    assert out["slot_mapping"].data_ptr() == slot_mapping.data_ptr()
    expected = []
    for r, n in enumerate(context_lens):
        ctx = n + 1
        num_local = sum(1 for t in range(ctx) if t % 2 == dcp_rank)
        owned = (ctx - 1) % 2 == dcp_rank
        expected.append(int(block_tables[r, num_local - 1]) if owned else -1)
    assert -1 in expected and any(s != -1 for s in expected)
    assert slot_mapping.tolist() == expected + [-1, UNTOUCHED, UNTOUCHED]


# --- the drafter: `_propose` and `_enter_decode_metadata` ---------------------

_HIDDEN = 4
_MAX_ROWS = 8


class _Step:
    """A declared mid-step pass: fixed buffers, and a run that records the
    slots the step's KV write would go through. The positions buffer is
    batch-last, `(_MAX_ROWS,)` or MRoPE's `(3, _MAX_ROWS)`; each buffer the
    loop asks for is recorded."""

    def __init__(self, positions_shape=(_MAX_ROWS,)):
        self.bufs = {"positions": torch.full(positions_shape, -5, dtype=torch.int64)}
        self.buffers_requested = []
        self.copied = []
        self.slots_seen = []
        self.positions_seen = []

    def label(self, scheduled_bs, running_bs):
        return f"bs={scheduled_bs}/{running_bs}"

    def buffer(self, role, bs):
        self.buffers_requested.append(role)
        return self.bufs[role][..., :bs]

    def stage(self, running_bs, srcs):
        out = {}
        for role, src in srcs.items():
            if role not in self.bufs:
                out[role] = src
                continue
            dst = self.bufs[role][..., :running_bs]
            if src.data_ptr() != dst.data_ptr():
                self.copied.append(role)
                dst[..., : src.shape[-1]].copy_(src)
            out[role] = dst
        return out

    def run(self, running_bs, *, input_ids, positions, hidden_states):
        attn_metadata = _FORWARD.attn_metadata
        self.slots_seen.append(attn_metadata.slot_mapping.clone())
        self.positions_seen.append(positions.clone())
        return (
            torch.zeros(running_bs, _HIDDEN),
            torch.full((running_bs,), 6, dtype=torch.int64),
        )


class _Draft:
    """Step 0's forward: the hidden states it was given; ids all 5."""

    def __call__(self, *, input_ids, positions, hidden_states):
        return hidden_states

    def compute_draft_ids(self, hidden, out):
        return out.fill_(5)


_FORWARD = SimpleNamespace()


def _mla_prepare_mtp_decode(builder, var):
    """`AiterMLAMetadataBuilder.prepare_mtp_decode` without its kernels: the
    fused position / length bump and `kv_indptr += cu_seqlens_q`, then the
    real `_draft_kv_write_slots` (the DCP rule included)."""

    def prepare(bs, max_seqlen_q, max_seqlen_k, positions, **kwargs):
        running_bs = positions.shape[-1]
        kv_indptr = var["kv_indptr"].gpu
        if running_bs > bs:
            kv_indptr[bs + 1 : running_bs + 1] = kv_indptr[bs]
        kv_indptr[1 : running_bs + 1] += torch.arange(
            1, running_bs + 1, dtype=torch.int32
        )
        if kwargs.get("update_context_lens"):
            var["context_lens"].gpu[:running_bs] += 1
        if kwargs.get("positions_out") is not None:
            kwargs["positions_out"] += 1
        slots = builder._draft_kv_write_slots(
            bs, running_bs, kv_indptr[: running_bs + 1]
        )
        return {"slot_mapping": slots}

    return prepare


def _drafter(m, monkeypatch, *, dcp_world_size, dcp_rank, context_lens, kv):
    """An `EagleProposer` over a page-size-1 MLA target (flat KV), MTP-2, with
    a declared mid-step pass; the real `_enter_decode_metadata`,
    `_advance_decode_metadata` and the MLA builder's slot write."""
    kv_indices, kv_indptr = kv
    rows = _MAX_ROWS
    var = _buffers(
        batch_info=torch.zeros(2, dtype=torch.int32),
        slot_mapping=torch.full((4 * rows,), UNTOUCHED, dtype=torch.int64),
        cu_seqlens_q=torch.zeros(rows + 1, dtype=torch.int32),
        kv_indptr=torch.cat(
            [kv_indptr, kv_indptr.new_zeros(rows - len(kv_indptr) + 1)]
        ),
        kv_indices=kv_indices,
        kv_last_page_lens=torch.zeros(rows, dtype=torch.int32),
        block_tables=torch.zeros(rows, 4, dtype=torch.int32),
        context_lens=torch.tensor(
            context_lens + [0] * (rows - len(context_lens)), dtype=torch.int32
        ),
    )
    builder = _mla_builder(m, var, dcp_world_size=dcp_world_size, dcp_rank=dcp_rank)
    builder.num_attention_heads = 16
    builder.row_ids = torch.arange(rows + 1, dtype=torch.int32)
    builder._build_token_block_tables = lambda *args: None
    builder.prepare_mtp_decode = _mla_prepare_mtp_decode(builder, var)

    p = object.__new__(m.eagle_proposer.EagleProposer)
    p.share_mtp_indices = False
    p.model = _Draft()
    p.mtp_k = 2
    p.step = _Step()
    p._reuse_step_buffers = False
    p._draft_returns_head_input = False
    p.runner = SimpleNamespace(
        forward_vars=var,
        attn_metadata_builder=builder,
        attn_family=SimpleNamespace(is_mla=True),
    )
    p.aux_for = lambda hidden: None
    p._publish_draft_shape = lambda *args, **kwargs: None
    monkeypatch.setattr(
        m.eagle_proposer, "_pcp_active_for_draft_model", lambda _: False
    )
    return p, var


def _forward_context(monkeypatch, m, *, scheduled_bs, running_bs, num_tokens):
    _FORWARD.context = SimpleNamespace(
        scheduled_bs=scheduled_bs,
        scheduled_tokens=num_tokens,
        running_bs=running_bs,
        is_prefill=False,
        is_dummy_run=False,
    )
    _FORWARD.attn_metadata = SimpleNamespace(
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
        max_seqlen_q=2,
        max_seqlen_k=16,
    )
    for module in (m.eagle_proposer, m.aiter_mla):
        monkeypatch.setattr(module, "get_forward_context", lambda: _FORWARD)


@pytest.mark.parametrize("dcp_world_size, dcp_rank", [(1, 0), (2, 0), (2, 1)])
def test_a_mid_step_writes_each_draft_token_where_its_rank_holds_it(
    m, monkeypatch, slot_launch, dcp_world_size, dcp_rank
):
    """Three sequences on four rows (one pad row), verify width 2, the second
    rejecting one token. Each row writes the last slot of its rebased KV range
    (the builder's slots, installed as they are); under DCP only on the rank
    owning the token at `context_lens - 1`, the others -1, and a pad row
    writes nowhere on any rank. Only DCP launches the DCP entry."""
    scheduled_bs, running_bs, width = 3, 4, 2
    num_tokens = scheduled_bs * width
    context_lens = [5, 7, 4]
    kv = _flat_kv(context_lens, running_bs)
    kv_indices, kv_indptr0 = kv[0], kv[1].clone()
    p, _ = _drafter(
        m,
        monkeypatch,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
        context_lens=context_lens,
        kv=kv,
    )
    _forward_context(
        monkeypatch,
        m,
        scheduled_bs=scheduled_bs,
        running_bs=running_bs,
        num_tokens=num_tokens,
    )
    num_reject_tokens = torch.tensor([0, 1, 0], dtype=torch.int32)
    last_token_indices = torch.tensor([1, 2, 5])
    target_positions = torch.arange(100, 100 + num_tokens, dtype=torch.int64)

    draft = p._propose(
        torch.arange(num_tokens),
        target_positions,
        torch.randn(num_tokens, _HIDDEN),
        num_reject_tokens,
        torch.tensor([7, 8, 9]),
        last_token_indices,
    )

    assert draft.tolist() == [[5, 6]] * scheduled_bs
    (slots,) = p.step.slots_seen
    # Each real row's range: rebased by its rejects, then one token longer.
    ends = kv_indptr0[1 : scheduled_bs + 1] - num_reject_tokens.cumsum(0)
    ends = ends + torch.arange(1, scheduled_bs + 1, dtype=torch.int32)
    last = kv_indices[(ends - 1).long()].tolist()
    ctx = [n + 1 for n in context_lens]
    expected = [
        s if dcp_world_size == 1 or (c - 1) % dcp_world_size == dcp_rank else -1
        for s, c in zip(last, ctx)
    ]
    assert slots.tolist() == expected + [-1]
    assert [entry for entry, _ in slot_launch] == [
        "dcp" if dcp_world_size > 1 else "default"
    ]
    # Step 0 selected straight into the pass's positions buffer.
    assert p.step.buffers_requested == ["positions"]
    assert "positions" not in p.step.copied
    (positions,) = p.step.positions_seen
    assert positions.tolist() == [103, 104, 107, 1]


def test_step_0_asks_no_positions_buffer_for_mrope_positions(m, monkeypatch):
    """MRoPE's `(3, num_tokens)` positions keep their own layout through step
    0's selection, so the loop asks the pass for no positions buffer to
    select into (each ask costs a `DraftGraph.buffer` call); the stage then
    copies them into the pass's batch-last buffer, and the mid-step reads
    each axis's position of every sequence's last token, plus two."""
    scheduled_bs, running_bs, width = 3, 4, 2
    num_tokens = scheduled_bs * width
    context_lens = [5, 7, 4]
    p, _ = _drafter(
        m,
        monkeypatch,
        dcp_world_size=1,
        dcp_rank=0,
        context_lens=context_lens,
        kv=_flat_kv(context_lens, running_bs),
    )
    p.step = _Step(positions_shape=(3, _MAX_ROWS))
    _forward_context(
        monkeypatch,
        m,
        scheduled_bs=scheduled_bs,
        running_bs=running_bs,
        num_tokens=num_tokens,
    )
    axis_offsets = torch.tensor([[0], [1000], [2000]])
    target_positions = torch.arange(100, 100 + num_tokens) + axis_offsets

    draft = p._propose(
        torch.arange(num_tokens),
        target_positions,
        torch.randn(num_tokens, _HIDDEN),
        torch.tensor([0, 1, 0], dtype=torch.int32),
        torch.tensor([7, 8, 9]),
        torch.tensor([1, 2, 5]),
    )

    assert draft.tolist() == [[5, 6]] * scheduled_bs
    assert p.step.buffers_requested == []
    assert p.step.copied == ["positions"]
    (positions,) = p.step.positions_seen
    assert positions.tolist() == [
        [103 + offset, 104 + offset, 107 + offset, 1] for offset in (0, 1000, 2000)
    ]


def test_step_0_selects_serving_positions_into_the_given_buffer(m, monkeypatch):
    """Serving: the last token's position of each sequence, plus one, lands in
    the buffer handed in, which comes back as the positions; a pad row sits at
    position 0."""
    p, _ = _drafter(
        m,
        monkeypatch,
        dcp_world_size=1,
        dcp_rank=0,
        context_lens=[5, 7],
        kv=_flat_kv([5, 7], 3),
    )
    _forward_context(monkeypatch, m, scheduled_bs=2, running_bs=3, num_tokens=4)
    staged = p.step.buffer("positions", 3)

    _, positions = p._enter_decode_metadata(
        2,
        3,
        torch.tensor([11, 12, 13, 14]),
        torch.tensor([1, 3, 0]),
        torch.zeros(2, dtype=torch.int32),
        positions_out=staged,
    )

    assert positions.data_ptr() == staged.data_ptr()
    assert staged.tolist() == [12, 14, 0]


def test_the_draft_warmup_replays_step_0_on_its_own_positions_buffer(m, monkeypatch):
    """Warmup hands the pass's positions buffer itself in as the positions:
    step 0's rewrite selects out of it into new storage (selecting into it
    would read what it overwrites, which `index_select` refuses) and leaves
    the buffer holding each sequence's position."""
    p, var = _drafter(
        m,
        monkeypatch,
        dcp_world_size=1,
        dcp_rank=0,
        context_lens=[5, 7, 4],
        kv=_flat_kv([5, 7, 4], 3),
    )
    _forward_context(monkeypatch, m, scheduled_bs=3, running_bs=3, num_tokens=3)
    _FORWARD.attn_metadata.context_lens = var["context_lens"].gpu
    p.device = torch.device("cpu")
    entered = []
    real_enter = p._enter_decode_metadata

    def enter(*args, **kwargs):
        entered.append(real_enter(*args, **kwargs))
        return entered[-1]

    p._enter_decode_metadata = enter
    p._advance_decode_metadata = lambda *args, **kwargs: {}
    staged = p.step.buffer("positions", 3)

    p._step_warmup_inputs(3, positions=staged)

    ((_, positions),) = entered
    assert positions.data_ptr() != staged.data_ptr()
    assert positions.tolist() == [5, 5, 5]
    assert staged.tolist() == [5, 7, 4]


@pytest.mark.parametrize("running_bs", [3, 5])
def test_qwen4_exp_blanks_its_pad_rows_before_its_pools_exist(m, running_bs):
    """Allocation profiling runs the draft steps before the QSA pools exist
    (no `qsa_arena`): the builder hands back the step's `slot_mapping` rows,
    -1 on a pad row, the real rows and the buffer past them as they were."""
    bs = 3
    slot_mapping = torch.arange(10, 18, dtype=torch.int64)
    builder = object.__new__(m.qwen4_exp_attn.Qwen4ExpMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars=_buffers(slot_mapping=slot_mapping)
    )
    builder._refreshed_flydsl_plan = lambda var, running_bs: "plan"

    out = builder.prepare_mtp_decode(
        bs, 1, 16, torch.zeros(running_bs, dtype=torch.int64)
    )

    assert out["slot_mapping"].data_ptr() == slot_mapping.data_ptr()
    assert out["slot_mapping"].shape == (running_bs,)
    assert out["qsa_metadata"] is None
    assert slot_mapping.tolist() == (
        list(range(10, 10 + bs))
        + [-1] * (running_bs - bs)
        + list(range(10 + running_bs, 18))
    )
