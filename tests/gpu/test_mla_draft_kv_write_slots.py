# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An MLA mid-step's draft KV write slots in one launch
(`mla_draft_kv_write_slots`) against the eager derivation it replaced in
`EagleProposer._propose`: each real row's slot is the last entry of its flat
`kv_indices` range, a pad row's -1, and under DCP -1 on a rank that does not
own the row's newest token. Without DCP the default launch entry runs, under
DCP an entry of its own."""

import pytest
import torch
from aiter.ops.triton.utils import fast_launch

from atom.utils import block_convert
from atom.utils.block_convert import (
    _mla_dcp_draft_kv_write_slots_kernel,
    _mla_draft_kv_write_slots_kernel,
    mla_draft_kv_write_slots,
)

UNTOUCHED = 12345


def _batch(num_real_rows: int, num_rows: int, seed: int):
    """Flat-KV metadata of a padded batch: real rows with 1-9 tokens each,
    pad rows with none. Slots are far from any index, so an index read as a
    slot is never right."""
    gen = torch.Generator().manual_seed(seed)
    num_tokens = torch.zeros(num_rows, dtype=torch.int32)
    num_tokens[:num_real_rows] = torch.randint(1, 10, (num_real_rows,), generator=gen)
    kv_indptr = torch.zeros(num_rows + 1, dtype=torch.int32)
    kv_indptr[1:] = num_tokens.cumsum(0)
    total = int(kv_indptr[-1])
    kv_indices = (torch.randperm(total + 8, generator=gen) + 1_000_000).to(torch.int32)
    return kv_indices.cuda(), kv_indptr.cuda()


def _torch_slots(kv_indices, kv_indptr, slot_mapping, num_real_rows, num_rows):
    """The eager derivation and the pad-row blanking the launch stands for."""
    slot_mapping[:num_rows] = kv_indices[kv_indptr[1 : num_rows + 1] - 1]
    if num_rows > num_real_rows:
        slot_mapping[num_real_rows:num_rows] = -1


def _compiled(kernel) -> int:
    return sum(len(c[0]) for c in kernel.device_caches.values())


@pytest.mark.parametrize(
    "num_real_rows, num_rows",
    [(1, 1), (3, 4), (16, 16), (250, 256), (255, 257), (290, 300), (513, 600)],
)
def test_slots_match_the_torch_derivation(num_real_rows, num_rows):
    """Padded and unpadded batches, across one or several 256-row programs;
    the slots are int64, so a pad row's -1 must be sign-extended."""
    kv_indices, kv_indptr = _batch(num_real_rows, num_rows, num_rows)
    # Longer than the batch: rows past `num_rows` stay as they are.
    buffer = torch.full((num_rows + 7,), UNTOUCHED, dtype=torch.int64, device="cuda")
    expected = buffer.clone()
    _torch_slots(kv_indices, kv_indptr, expected, num_real_rows, num_rows)

    out = mla_draft_kv_write_slots(
        kv_indices, kv_indptr, buffer[:num_rows], num_real_rows
    )

    assert out.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(buffer, expected, atol=0, rtol=0)
    assert (buffer[num_real_rows:num_rows] == -1).all()
    assert (buffer[num_rows:] == UNTOUCHED).all()


def _clear_slot_launches():
    block_convert._mla_draft_kv_write_slots_launch.clear()
    block_convert._mla_dcp_draft_kv_write_slots_launch.clear()


@pytest.mark.parametrize("dcp_world_size", [1, 2])
def test_slots_launch_through_fast_launch_and_compile_once(dcp_world_size):
    """Neither row count is specialized and the grid is an integer: a serving
    step that brings a new batch size compiles nothing, and a launch whose
    key it has seen skips Triton's dispatch. DCP world size 1 launches the
    default entry, even handed `context_lens`; 2 the DCP entry."""
    kv_indices, kv_indptr = _batch(300, 320, 0)
    slot_mapping = torch.empty(320, dtype=torch.int64, device="cuda")
    dcp = {
        "context_lens": torch.arange(1, 321, dtype=torch.int32, device="cuda"),
        "dcp_world_size": dcp_world_size,
        "dcp_rank": 0,
        "cp_kv_cache_interleave_size": 1,
    }
    kernel = (
        _mla_dcp_draft_kv_write_slots_kernel
        if dcp_world_size > 1
        else _mla_draft_kv_write_slots_kernel
    )
    _clear_slot_launches()
    with fast_launch.recording() as first:
        mla_draft_kv_write_slots(kv_indices, kv_indptr, slot_mapping[:3], 2, **dcp)
    assert [name for name, _ in first] == [kernel.__name__]
    compiled = _compiled(kernel)
    # 1, multiples of 16 and the rest: each a key of its own.
    for num_real_rows, num_rows in ((1, 1), (15, 16), (16, 17), (32, 32), (300, 320)):
        mla_draft_kv_write_slots(
            kv_indices, kv_indptr, slot_mapping[:num_rows], num_real_rows, **dcp
        )
    with fast_launch.recording() as again:
        for num_real_rows, num_rows in ((2, 3), (7, 19), (31, 33), (250, 301)):
            mla_draft_kv_write_slots(
                kv_indices, kv_indptr, slot_mapping[:num_rows], num_real_rows, **dcp
            )
    torch.cuda.synchronize()
    assert again == []
    assert _compiled(kernel) == compiled


def _dcp_batch(num_rows: int, dcp_world_size: int, dcp_rank: int, interleave_size: int):
    """One DCP rank's flat-KV metadata: each row's global context length and,
    off it, the rank's local tokens (those at `t` with
    `(t // interleave_size) % dcp_world_size == dcp_rank`), laid out as the
    rank's `kv_indptr`. A row may hold no local token at all."""
    gen = torch.Generator().manual_seed(num_rows * 31 + dcp_rank)
    context_lens = torch.randint(1, 70, (num_rows,), generator=gen, dtype=torch.int32)
    tokens = torch.arange(int(context_lens.max()))
    on_rank = (tokens // interleave_size) % dcp_world_size == dcp_rank
    num_local = torch.stack([on_rank[: int(n)].sum() for n in context_lens])
    kv_indptr = torch.zeros(num_rows + 1, dtype=torch.int32)
    kv_indptr[1:] = num_local.cumsum(0)
    total = int(kv_indptr[-1])
    kv_indices = (torch.randperm(total + 8, generator=gen) + 1_000_000).to(torch.int32)
    return kv_indices.cuda(), kv_indptr.cuda(), context_lens.cuda()


@pytest.mark.parametrize("interleave_size", [1, 16])
@pytest.mark.parametrize("dcp_rank", [0, 1])
@pytest.mark.parametrize(
    "num_real_rows, num_rows", [(0, 4), (1, 1), (3, 4), (250, 256), (290, 300)]
)
def test_dcp2_slots_are_written_on_the_owner_rank_only(
    num_real_rows, num_rows, dcp_rank, interleave_size
):
    """DCP2: a real row writes its slot on the rank owning the token at
    `context_lens - 1` and -1 on the other; a pad row -1 on both, as the
    drafter's eager derivation did. `num_real_rows` 0 is a dummy run. The
    DCP entry is the one launched."""
    dcp_world_size = 2
    kv_indices, kv_indptr, context_lens = _dcp_batch(
        num_rows, dcp_world_size, dcp_rank, interleave_size
    )
    buffer = torch.full((num_rows + 5,), UNTOUCHED, dtype=torch.int64, device="cuda")
    expected = buffer.clone()
    owned = ((context_lens - 1) // interleave_size) % dcp_world_size == dcp_rank
    raw_slots = kv_indices[(kv_indptr[1:] - 1).long()].to(torch.int64)
    expected[:num_rows] = torch.where(owned, raw_slots, -1)
    expected[num_real_rows:num_rows] = -1

    _clear_slot_launches()
    with fast_launch.recording() as launched:
        out = mla_draft_kv_write_slots(
            kv_indices,
            kv_indptr,
            buffer[:num_rows],
            num_real_rows,
            context_lens=context_lens,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=interleave_size,
        )

    assert [name for name, _ in launched] == ["_mla_dcp_draft_kv_write_slots_kernel"]
    assert out.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(buffer, expected, atol=0, rtol=0)
    assert (buffer[num_rows:] == UNTOUCHED).all()
    # This rank writes exactly the real rows it owns.
    if num_real_rows:
        assert (buffer[:num_real_rows] != -1).sum() == owned[:num_real_rows].sum()
