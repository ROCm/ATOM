# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Point a native DCP sparse MLA work plan at the current layer's keys.

The metadata builder plans the forward's query rows once, one whole row a work
item. Decode templates also reserve an item for every empty row. Only each row's
rank-owned key range changes from one DSA layer to the next, so a layer rewrites
the items' KV start and end instead of planning again.
"""

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def _patch_work_kv_ranges(
    work_info, items, kv_indptr, GROUPS: tl.constexpr, BLOCK: tl.constexpr
):
    # aiter's MlaWorkInfo (csrc/include/mla.h) is eight int32: batch_idx (the
    # row) at 0, kv_start and kv_end at 4, 5.
    item = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = item < tl.load(items)
    info = work_info + item * 8
    row = tl.load(info, mask=live, other=0) // GROUPS
    # The planner counts KV from the indptr's first entry.
    first = tl.load(kv_indptr)
    tl.store(info + 4, tl.load(kv_indptr + row, mask=live) - first, mask=live)
    tl.store(info + 5, tl.load(kv_indptr + row + 1, mask=live) - first, mask=live)


# Set on the step's metadata by a DSA indexer launch that already wrote this
# layer's template item ranges (`mark_written`); the layer's decode takes it
# back (`take_written`) and skips its own patch.
WRITTEN = "sparse_dcp_work_ranges_written"
# Whether any launch in this process has marked a step: until one does, a
# layer's decode patches without looking for the mark.
WRITER_ACTIVE = False


def decode_template_target(attn_metadata, rows: int):
    """``(work_info_set, items, groups)`` of the whole-row sparse DCP decode
    template a ``rows``-row decode step's layer patches
    (`MLAAttention._sparse_dcp_decode_work_buffers`): ``items`` work items,
    ``groups`` consecutive ones a query row: ``rows`` and 1, under the decode
    head split (the plan's ``DecodeHeadSplit``) ``rows * split.groups`` and
    ``split.groups``, what the layer's own patch covers. None without a
    template over exactly ``rows`` rows (the layer then rebuilds, or patches a
    template over fewer rows). For a kernel that writes the same ranges in
    place of `patch_work_kv_ranges`, then `mark_written`."""
    plan = attn_metadata.sparse_dcp_decode_plan
    if plan is None or plan[0] != rows:
        return None
    prefix = "sparse_mtp_" if attn_metadata.max_seqlen_q > 1 else ""
    split = plan[5]
    groups = 1 if split is None else split.groups
    return getattr(attn_metadata, f"{prefix}work_info_set"), rows * groups, groups


def mark_written(attn_metadata) -> None:
    """For a kernel that wrote the ranges `decode_template_target` named for
    this step's layer: that layer's decode skips its `patch_work_kv_ranges`.
    Called once per layer and step, after the launch, and only where
    `decode_template_target` gave a target for the step's rows."""
    global WRITER_ACTIVE
    WRITER_ACTIVE = True
    attn_metadata.__dict__[WRITTEN] = True


def take_written(attn_metadata) -> bool:
    """Whether the layer's indexer wrote its template ranges; clears it."""
    return attn_metadata.__dict__.pop(WRITTEN, False)


def patch_work_kv_ranges(
    work_info_set: torch.Tensor,
    work_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    rows: int,
    head_groups: int = 1,
) -> None:
    """Give each work item of a whole-row plan over ``rows`` query rows its
    row's range in ``kv_indptr``.

    A plan over head groups (a decode template's head split) has
    ``head_groups`` consecutive rows a ``kv_indptr`` row; they share its keys.

    The plan must hold at most one unsplit work item a row, as a plan at a KV
    granularity no row exceeds does. A row with no keys can get no item, so
    the plan's own item count (``work_indptr[-1]``) bounds the patch. aiter's
    persistent MLA kernel takes a row's keys from its work item alone, not
    from the indptr it is passed.
    """
    assert work_info_set.dtype == torch.int32 and work_info_set.shape[-1] == 8, (
        "aiter's MlaWorkInfo layout changed: work_info_set is "
        f"{tuple(work_info_set.shape)} {work_info_set.dtype}, the patch writes [*, 8] int32"
    )
    _patch_work_kv_ranges[(-(-rows // BLOCK),)](
        work_info_set, work_indptr[-1:], kv_indptr, GROUPS=head_groups, BLOCK=BLOCK
    )
