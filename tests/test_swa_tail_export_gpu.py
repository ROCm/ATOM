# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU test of the Store tail read out of the window image: the real copy kernel stores a window of the SWA pool into PAGE units, `SwaWindowExport.gather` reads
the image back out as tail objects with the same kernel, and the objects must equal, byte for byte, what the offload codec's `fused_pack_chunk_major` packs from the
window pages (the held-window path).  The pools are small real device tensors in the shapes the runner publishes (`region_tensors`), the codec's segments in an order
that is not the pool's region order.  Skipped without a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from atom.model_engine.swa_window_checkpoint import WindowStoreOp
from atom.model_ops.attentions.swa_window_copy import SwaWindowCopier

SWA_STRIDES = (
    9216,
    3072,
    9216,
    3072,
    6144,
)  # a layer's K, its scale, V, scale, an extra plane (bytes a page), several layers' worth of regions
UNIT_STRIDES = (6000, 4000, 2000)
WINDOW = 7
PAGES = 24
UNITS_POOL = 80


class FakePool:
    """What `layer_major_page_unit_regions` reads of a pool: one contiguous tensor per region, one block (page) per row."""

    def __init__(self, tensors):
        self._tensors = tensors

    def region_tensors(self):
        return [(f"r{i}", t) for i, t in enumerate(self._tensors)]


def _fill(t, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, generator=g).to(t.device))


@pytest.mark.parametrize("ppo", [1, 2, 3])
@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4), (3, 0, 4, 2, 1)])
def test_the_gathered_objects_are_the_packed_objects(ppo, order):
    from atom.kv_transfer.offload.dense import triton_kv_staging
    from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec

    dev = torch.device("cuda")
    swa = [torch.zeros((PAGES, s), dtype=torch.uint8, device=dev) for s in SWA_STRIDES]
    for i, t in enumerate(swa):
        _fill(t, 10 + i)
        t[0].zero_()  # the scratch page
    units = [
        torch.zeros((UNITS_POOL, s), dtype=torch.uint8, device=dev)
        for s in UNIT_STRIDES
    ]
    image = WINDOW * sum(SWA_STRIDES)
    unit_bytes = sum(UNIT_STRIDES)
    n_units = -(-image // unit_bytes)
    spec = PagedStateCheckpointSpec(
        page_unit_bytes=unit_bytes,
        slot_bytes=image,
        image_bytes=image,
        layout_id="gpu-test",
    )
    copier = SwaWindowCopier(
        [FakePool(swa)], [FakePool(units)], spec, WINDOW, 4, dev, PAGES, UNITS_POOL
    )
    pages = [5, 9, 3, 17, 11, 20, 2]
    unit_ids = list(np.random.default_rng(1).permutation(UNITS_POOL)[:n_units])
    copier.execute(
        [
            WindowStoreOp(
                tuple(pages), tuple(int(u) for u in unit_ids), image, spec.layout_id
            )
        ],
        [],
    )
    torch.cuda.synchronize()

    segs = [swa[r] for r in order]
    seg_bytes = [int(SWA_STRIDES[r]) for r in order]
    export = copier.export()
    export.bind([int(t.data_ptr()) for t in segs], seg_bytes, ppo)
    nobj = export.objects
    objects = [
        pages[i : i + ppo] + [0] * (ppo - len(pages[i : i + ppo]))
        for i in range(0, WINDOW, ppo)
    ]
    flat = [p for obj in objects for p in obj]
    want = torch.zeros(nobj * export.object_bytes, dtype=torch.uint8, device=dev)
    triton_kv_staging.fused_pack_chunk_major(
        segs, seg_bytes, [len(o) for o in objects], flat, want
    )
    # the whole window, and a cut of it
    got = torch.full_like(want, 0xEE)
    export.gather(unit_ids, 0, nobj, got)
    torch.cuda.synchronize()
    assert torch.equal(got.cpu(), want.cpu())
    if nobj > 1:
        part = torch.full(
            (export.object_bytes * (nobj - 1),), 0xEE, dtype=torch.uint8, device=dev
        )
        export.gather(unit_ids, 1, nobj, part)
        torch.cuda.synchronize()
        assert torch.equal(part.cpu(), want[export.object_bytes :].cpu())


def test_a_codec_that_is_not_the_pool_is_refused():
    from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
    from atom.model_ops.attentions.swa_window_copy import SwaWindowExportMismatch

    dev = torch.device("cuda")
    swa = [torch.zeros((PAGES, s), dtype=torch.uint8, device=dev) for s in SWA_STRIDES]
    units = [
        torch.zeros((UNITS_POOL, s), dtype=torch.uint8, device=dev)
        for s in UNIT_STRIDES
    ]
    image = WINDOW * sum(SWA_STRIDES)
    spec = PagedStateCheckpointSpec(
        page_unit_bytes=sum(UNIT_STRIDES),
        slot_bytes=image,
        image_bytes=image,
        layout_id="gpu-test",
    )
    copier = SwaWindowCopier(
        [FakePool(swa)], [FakePool(units)], spec, WINDOW, 4, dev, PAGES, UNITS_POOL
    )
    other = [
        torch.zeros((PAGES, s), dtype=torch.uint8, device=dev) for s in SWA_STRIDES
    ]  # the same shapes, another allocation
    with pytest.raises(SwaWindowExportMismatch):
        copier.export().bind([int(t.data_ptr()) for t in other], list(SWA_STRIDES), 2)
