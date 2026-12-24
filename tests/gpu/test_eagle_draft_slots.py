# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An EAGLE/MTP mid-step's KV write slots in one launch (`draft_slots`) against
the eager derivation it replaces in `EagleProposer._propose`: each real row's
slot is the last entry of its flat `kv_indices` range, a pad row's -1."""

import pytest
import torch

from atom.spec_decode.eagle_proposer import _draft_slots_kernel, draft_slots

UNTOUCHED = 12345


def _batch(scheduled_bs: int, running_bs: int, seed: int):
    """Flat-KV metadata of a padded batch: real rows with 1-9 pages each,
    pad rows with none. Slots are far from any index, so an index read as a
    slot is never right."""
    gen = torch.Generator().manual_seed(seed)
    num_pages = torch.zeros(running_bs, dtype=torch.int32)
    num_pages[:scheduled_bs] = torch.randint(1, 10, (scheduled_bs,), generator=gen)
    kv_indptr = torch.zeros(running_bs + 1, dtype=torch.int32)
    kv_indptr[1:] = num_pages.cumsum(0)
    total = int(kv_indptr[-1])
    kv_indices = (torch.randperm(total + 8, generator=gen) + 1_000_000).to(torch.int32)
    return kv_indices.cuda(), kv_indptr.cuda()


def _torch_slots(kv_indices, kv_indptr, slot_mapping, scheduled_bs, running_bs):
    """The eager branch and the pad-row blanking `draft_slots` stands for."""
    slot_mapping[:running_bs] = kv_indices[kv_indptr[1 : running_bs + 1] - 1]
    if running_bs > scheduled_bs:
        slot_mapping[scheduled_bs:running_bs] = -1


def _compiled(kernel) -> int:
    return sum(len(c[0]) for c in kernel.device_caches.values())


@pytest.mark.parametrize(
    "scheduled_bs, running_bs",
    [(1, 1), (3, 4), (16, 16), (250, 256), (255, 257), (290, 300), (513, 600)],
)
def test_draft_slots_match_the_torch_derivation(scheduled_bs, running_bs):
    """Padded and unpadded batches, across one or several 256-row blocks;
    the slots are int64, so a pad row's -1 must be sign-extended."""
    kv_indices, kv_indptr = _batch(scheduled_bs, running_bs, running_bs)
    # Longer than the batch: rows past `running_bs` stay as they are.
    expected = torch.full(
        (running_bs + 7,), UNTOUCHED, dtype=torch.int64, device="cuda"
    )
    _torch_slots(kv_indices, kv_indptr, expected, scheduled_bs, running_bs)
    slot_mapping = torch.full_like(expected, UNTOUCHED)

    draft_slots(kv_indices, kv_indptr, slot_mapping, scheduled_bs, running_bs)

    torch.testing.assert_close(slot_mapping, expected, atol=0, rtol=0)
    assert (slot_mapping[scheduled_bs:running_bs] == -1).all()
    assert (slot_mapping[running_bs:] == UNTOUCHED).all()


def test_draft_slots_compile_once_for_every_batch_size():
    """Neither batch size is specialized: a serving step that brings a new
    one compiles nothing (the draft warmup does not reach this launch)."""
    kv_indices, kv_indptr = _batch(300, 320, 0)
    slot_mapping = torch.empty(320, dtype=torch.int64, device="cuda")
    draft_slots(kv_indices, kv_indptr, slot_mapping, 2, 3)
    compiled = _compiled(_draft_slots_kernel)
    for scheduled_bs, running_bs in ((1, 1), (15, 16), (16, 17), (32, 32), (300, 320)):
        draft_slots(kv_indices, kv_indptr, slot_mapping, scheduled_bs, running_bs)
    torch.cuda.synchronize()
    assert _compiled(_draft_slots_kernel) == compiled
