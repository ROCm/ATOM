# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU test of the window checkpoint's copy (`SwaWindowCopier`): the real planner, descriptor builder and copy kernel over real device memory
shaped like the two pools (regions of different strides, an image that does not fill its last unit), and over Muse Spark's FP8 pools
at block 64 and block 256 (46 sliding layers x K,V regions of one scheduler block each; 16 full layers x K,V; an image of exactly 92 / 23 units).
"""

import pytest
import torch

from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.swa_window_checkpoint import WindowRestoreOp, WindowStoreOp
from atom.model_ops.attentions.swa_window_copy import SwaWindowCopier

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU for the copy kernel"
)

SWA_STRIDES = (4096, 2048, 4096, 2048)  # two sliding layers' K and V
UNIT_STRIDES = (
    3000,
    1000,
    2500,
    1500,
)  # three full layers' regions, not a divisor of anything
BACK = 5
SWA_PAGES = 48
UNITS_TOTAL = 100


class FakePool:
    """What `layer_major_page_unit_regions` reads of a pool: its region tensors, entry major."""

    def __init__(self, strides, entries, device):
        self.tensors = [
            (f"r{i}", torch.zeros(entries, s, dtype=torch.uint8, device=device))
            for i, s in enumerate(strides)
        ]

    def region_tensors(self):
        return self.tensors


def make():
    device = torch.device("cuda")
    swa = FakePool(SWA_STRIDES, SWA_PAGES, device)
    page = FakePool(UNIT_STRIDES, UNITS_TOTAL, device)
    image = BACK * sum(SWA_STRIDES)
    spec = PagedStateCheckpointSpec(
        page_unit_bytes=sum(UNIT_STRIDES),
        slot_bytes=image,
        image_bytes=image,
        layout_id="swa-window-gpu-test",
    )
    copier = SwaWindowCopier(
        [swa],
        [page],
        spec,
        BACK,
        max_ops=3,
        device=device,
        num_window_pages=SWA_PAGES,
        num_units=UNITS_TOTAL,
    )
    return swa, page, spec, copier


def fill(swa, pages, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    for page in pages:
        for _, t in swa.tensors:
            t[page] = torch.randint(
                0, 256, (t.shape[1],), dtype=torch.uint8, generator=g
            ).to(t.device)


def image_of(swa, pages):
    return torch.cat([t[p] for p in pages for _, t in swa.tensors])


def op_kwargs(spec):
    return {"total_bytes": spec.op_bytes, "layout_id": spec.layout_id}


def test_store_then_restore_is_byte_exact_across_the_pools():
    swa, _, spec, copier = make()
    units = spec.units_per_checkpoint
    assert units * sum(UNIT_STRIDES) > spec.image_bytes  # the last unit is not full
    windows = [(3, 4, 5, 6, 7), (9, 10, 11, 12, 13)]
    unit_ids = [tuple(range(1, 1 + units)), tuple(range(20, 20 + units))]
    for i, w in enumerate(windows):
        fill(swa, w, seed=i)
    want = [image_of(swa, w).clone() for w in windows]
    stores = [WindowStoreOp(w, u, **op_kwargs(spec)) for w, u in zip(windows, unit_ids)]
    copier.execute(stores, [])
    # clobber the source pages, then restore into other pages
    for _, t in swa.tensors:
        t[3:14] = 0
    targets = [(15, 16, 17, 18, 19), (20, 21, 22, 23, 1)]
    restores = [
        WindowRestoreOp(t, u, **op_kwargs(spec)) for t, u in zip(targets, unit_ids)
    ]
    copier.execute([], restores)
    torch.cuda.synchronize()
    for t, w in zip(targets, want):
        assert torch.equal(image_of(swa, t), w)


def test_the_null_page_entries_go_to_the_scratch_page():
    swa, _, spec, copier = make()
    units = spec.units_per_checkpoint
    fill(swa, (2, 3, 4, 5, 6), seed=7)
    want = image_of(swa, (4, 5, 6)).clone()
    ids = tuple(range(2, 2 + units))
    copier.execute([WindowStoreOp((2, 3, 4, 5, 6), ids, **op_kwargs(spec))], [])
    fill(swa, (8, 9), seed=8)
    keep = image_of(swa, (8, 9)).clone()
    # the window's first two blocks are in the pool already (pages 8 and 9): their entries of the copy go to the scratch page
    copier.execute([], [WindowRestoreOp((0, 0, 14, 15, 16), ids, **op_kwargs(spec))])
    torch.cuda.synchronize()
    assert torch.equal(image_of(swa, (14, 15, 16)), want)
    assert torch.equal(image_of(swa, (8, 9)), keep)


def test_a_restore_may_write_the_page_a_store_of_the_same_batch_reads():
    swa, _, spec, copier = make()
    units = spec.units_per_checkpoint
    old = (3, 4, 5, 6, 7)
    fill(swa, old, seed=3)
    want = image_of(swa, old).clone()
    a, b = tuple(range(1, 1 + units)), tuple(range(20, 20 + units))
    # image `b` is already in its units: a restore from it overwrites `old`, the pages the store of the same batch reads
    other = (10, 11, 12, 13, 14)
    fill(swa, other, seed=4)
    copier.execute([WindowStoreOp(other, b, **op_kwargs(spec))], [])
    other_image = image_of(swa, other).clone()
    copier.execute(
        [WindowStoreOp(old, a, **op_kwargs(spec))],
        [WindowRestoreOp(old, b, **op_kwargs(spec))],
    )
    torch.cuda.synchronize()
    # the store saw the page before the restore wrote it, and the restore put the other image there
    assert torch.equal(image_of(swa, old), other_image)
    copier.execute([], [WindowRestoreOp((15, 16, 17, 18, 19), a, **op_kwargs(spec))])
    torch.cuda.synchronize()
    assert torch.equal(image_of(swa, (15, 16, 17, 18, 19)), want)


def test_more_ops_than_a_descriptor_holds_go_in_several_launches():
    swa, _, spec, copier = make()
    units = spec.units_per_checkpoint
    windows = [tuple(range(1 + 5 * i, 6 + 5 * i)) for i in range(3)]
    for i, w in enumerate(windows):
        fill(swa, w, seed=20 + i)
    want = [image_of(swa, w).clone() for w in windows]
    ids = [tuple(range(1 + units * i, 1 + units * i + units)) for i in range(7)]
    stores = [
        WindowStoreOp(windows[i % 3], ids[i], **op_kwargs(spec)) for i in range(7)
    ]
    assert len(stores) > copier.max_ops
    copier.execute(stores, [])
    targets = [tuple(range(16 + 5 * j, 21 + 5 * j)) for j in range(5)]
    picked = [6, 4, 5, 0, 1]
    assert len(picked) > copier.max_ops
    copier.execute(
        [],
        [
            WindowRestoreOp(t, ids[i], **op_kwargs(spec))
            for t, i in zip(targets, picked)
        ],
    )
    torch.cuda.synchronize()
    for t, i in zip(targets, picked):
        assert torch.equal(image_of(swa, t), want[i % 3])


def test_an_op_of_another_shape_is_refused():
    _, _, spec, copier = make()
    units = spec.units_per_checkpoint
    good = tuple(range(1, 1 + units))
    with pytest.raises(RuntimeError, match="layout"):
        copier.execute([WindowStoreOp((1,) * BACK, good, spec.op_bytes, "other")], [])
    with pytest.raises(RuntimeError, match="pages"):
        copier.execute([WindowStoreOp((1,) * (BACK - 1), good, **op_kwargs(spec))], [])
    with pytest.raises(RuntimeError, match="PAGE units"):
        copier.execute([WindowStoreOp((1,) * BACK, good[:-1], **op_kwargs(spec))], [])
    with pytest.raises(RuntimeError, match="out of range"):
        copier.execute(
            [WindowStoreOp((SWA_PAGES,) * BACK, good, **op_kwargs(spec))], []
        )
    with pytest.raises(RuntimeError, match="out of range"):
        copier.execute(
            [WindowStoreOp((1,) * BACK, (UNITS_TOTAL,) * units, **op_kwargs(spec))], []
        )


@pytest.mark.parametrize("block", [64, 256])
def test_muse_shaped_pools_round_trip_byte_exact(block):
    """46 sliding layers (K, V) and 16 full layers (K, V), one region per layer and field, a region's stride one scheduler block (`block` tokens x 256 B
    of fp8 K or V a layer): a SWA page is 1,507,328 B at block 64 (6,029,312 at 256), a PAGE unit 524,288 B (2,097,152); a window of 2048 tokens is 32
    (8) pages = 92 (23) units exactly."""
    device = torch.device("cuda")
    per_region = block * 256
    swa_strides = (per_region,) * (46 * 2)
    unit_strides = (per_region,) * (16 * 2)
    back = -(-2047 // block)
    assert sum(swa_strides) == (1_507_328 if block == 64 else 6_029_312)
    assert sum(unit_strides) == (524_288 if block == 64 else 2_097_152)
    swa_pages, unit_blocks = back * 3 + 4, 92 * 3 + 8
    swa = FakePool(swa_strides, swa_pages, device)
    page = FakePool(unit_strides, unit_blocks, device)
    image = back * sum(swa_strides)
    spec = PagedStateCheckpointSpec(
        page_unit_bytes=sum(unit_strides),
        slot_bytes=image,
        image_bytes=image,
        layout_id=f"swa-window-muse-b{block}",
    )
    assert spec.units_per_checkpoint == (92 if block == 64 else 23)
    assert spec.units_per_checkpoint * sum(unit_strides) == image  # exactly full
    units = spec.units_per_checkpoint
    copier = SwaWindowCopier(
        [swa],
        [page],
        spec,
        back,
        max_ops=4,
        device=device,
        num_window_pages=swa_pages,
        num_units=unit_blocks,
    )
    windows = [tuple(range(1, 1 + back)), tuple(range(1 + back, 1 + 2 * back))]
    for i, w in enumerate(windows):
        fill(swa, w, seed=40 + i)
    want = [image_of(swa, w).clone() for w in windows]
    ids = [tuple(range(1, 1 + units)), tuple(range(1 + units, 1 + 2 * units))]
    copier.execute(
        [WindowStoreOp(w, u, **op_kwargs(spec)) for w, u in zip(windows, ids)], []
    )
    for _, t in swa.tensors:
        t[1 : 1 + 2 * back] = 0
    target = tuple(range(1 + 2 * back, 1 + 3 * back))
    # one image restored whole, one with the window's first block already in the pool (its entry goes to the scratch page)
    copier.execute([], [WindowRestoreOp(target, ids[0], **op_kwargs(spec))])
    torch.cuda.synchronize()
    assert torch.equal(image_of(swa, target), want[0])
    held = target[1]
    keep = image_of(swa, (held,)).clone()
    copier.execute(
        [],
        [WindowRestoreOp((0, *tuple(range(1, back))), ids[1], **op_kwargs(spec))],
    )
    torch.cuda.synchronize()
    assert torch.equal(
        image_of(swa, tuple(range(1, back))), want[1][len(want[1]) // back :]
    )
    assert torch.equal(image_of(swa, (held,)), keep)
