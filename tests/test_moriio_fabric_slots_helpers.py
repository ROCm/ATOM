# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the pure parts of full per-request SLOT regions over MoRIIO
fabric: the `moriio/fabric.py` helpers (loaded by path, since the `moriio`
package imports the connector, which needs the P/D stack), DeepSeek-V4's
transfer gates and the producer's deferred output. Also the DeepSeek-V4-Pro
sized layout fixtures `test_moriio_fabric_slots` builds on.
"""

# Pytest discovers the imported fixture by its original name.
# ruff: noqa: F811

from __future__ import annotations

import importlib.util
import os
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import msgpack
import pytest
from test_deepseek_v4_transfer_regions import v4_builder_cls  # noqa: F401

from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)
from atom.model_engine.scheduler import defers_output
from atom.utils.selector import Family


def _load_fabric():
    path = (
        Path(__file__).resolve().parents[1]
        / "atom/kv_transfer/disaggregation/moriio/fabric.py"
    )
    spec = importlib.util.spec_from_file_location("_atom_test_moriio_fabric", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fabric = _load_fabric()

# ---------------------------------------------------------------- geometry --
NUM_SLOTS = 512
NUM_BLOCKS = 4096
N_CSA = 30
ROW_NOPE, ROW_ROPE = 512, 128  # plane row bytes (fp8 NoPE + scales, bf16 RoPE)
ENVELOPE_ROWS = 1982  # plane rows per 256-token block over 61 layers
SLOT_ROWS = 39680  # plane rows of one full SLOT
IDX_DATA_UNIT, IDX_SCALE_UNIT = 4096, 256  # fp4 indexer bytes per block per layer
PLANE_ROWS = NUM_BLOCKS * ENVELOPE_ROWS + 1000 + NUM_SLOTS * SLOT_ROWS
UNIT_NOPE, UNIT_ROPE = SLOT_ROWS * ROW_NOPE, SLOT_ROWS * ROW_ROPE
PAGE_UNIT = ENVELOPE_ROWS * (ROW_NOPE + ROW_ROPE) + N_CSA * (
    IDX_DATA_UNIT + IDX_SCALE_UNIT
)

LAYOUT_ID = (
    "dsv4-paged-state-v3:block=256:ring=128:dims=512,64,128:main=fp8-2buff:"
    "index=fp4-natural"
)


class FakeStorage:
    def __init__(self, base: int, nbytes: int):
        self._base, self._nbytes = base, nbytes

    def data_ptr(self) -> int:
        return self._base

    def nbytes(self) -> int:
        return self._nbytes


class FakeView:
    """What registration reads off a PAGE view: its storage and device."""

    def __init__(self, storage: FakeStorage, device: int = 0):
        self._storage = storage
        self.device = types.SimpleNamespace(index=device)

    def untyped_storage(self) -> FakeStorage:
        return self._storage


def dsv4_tensors(
    base: int = 0x7F00_0000_0000,
    num_slots: int = NUM_SLOTS,
    unit_rope: int = UNIT_ROPE,
    roles=("dsv4.kv_nope", "dsv4.kv_rope"),
    layout_id: str | None = LAYOUT_ID,
) -> tuple[KVTransferTensors, list[tuple[int, int]]]:
    """62 PAGE regions and 2 full SLOT regions at fake addresses.

    Allocation 0 holds both planes (PAGE blocks at the start of each plane,
    the SLOTs at its end), allocation 1 the FP4 indexer data, allocation 2 its
    scales.
    """
    plane_rows = NUM_BLOCKS * ENVELOPE_ROWS + 1000 + num_slots * SLOT_ROWS
    nope, rope = base, base + plane_rows * ROW_NOPE
    per_req = FakeStorage(base, plane_rows * (ROW_NOPE + ROW_ROPE))
    idx_data = FakeStorage(base + (1 << 40), N_CSA * NUM_BLOCKS * IDX_DATA_UNIT)
    idx_scale = FakeStorage(base + (2 << 40), N_CSA * NUM_BLOCKS * IDX_SCALE_UNIT)
    pages = []
    for plane, row, role in ((nope, ROW_NOPE, roles[0]), (rope, ROW_ROPE, roles[1])):
        unit = ENVELOPE_ROWS * row
        pages.append(
            PageRegion(
                KVTransferRegion(plane, NUM_BLOCKS * unit, unit, semantic_role=role),
                view=FakeView(per_req),
            )
        )
    for storage, unit, prefix in (
        (idx_data, IDX_DATA_UNIT, "dsv4.csa_indexer.fp4_data"),
        (idx_scale, IDX_SCALE_UNIT, "dsv4.csa_indexer.fp4_scale"),
    ):
        for pos in range(N_CSA):
            pages.append(
                PageRegion(
                    KVTransferRegion(
                        storage.data_ptr() + pos * NUM_BLOCKS * unit,
                        NUM_BLOCKS * unit,
                        unit,
                        semantic_role=f"{prefix}.layer_{2 + 2 * pos}",
                    ),
                    view=FakeView(storage),
                )
            )
    slots = []
    for plane, row, role, unit in (
        (nope, ROW_NOPE, roles[0], UNIT_NOPE),
        (rope, ROW_ROPE, roles[1], unit_rope),
    ):
        end = plane + plane_rows * row
        slots.append(
            KVTransferRegion(
                end - num_slots * unit,
                num_slots * unit,
                unit,
                reverse_indexed=True,
                semantic_role=role,
            )
        )
    tt = KVTransferTensors(
        pages=pages,
        swa_block_regions=slots,
        num_slots=num_slots,
        expected_full_slot_region_count=2,
        tp_replication_factor=1,
        paged_state_checkpoint_spec=(
            None if layout_id is None else types.SimpleNamespace(layout_id=layout_id)
        ),
    )
    tt.num_blocks = NUM_BLOCKS
    storages = [
        (per_req.data_ptr(), per_req.nbytes()),
        (idx_data.data_ptr(), idx_data.nbytes()),
        (idx_scale.data_ptr(), idx_scale.nbytes()),
    ]
    return tt, storages


def packed_desc(key: bytes, base: int, size: int, handle: bool = True) -> bytes:
    """A packed MemoryDesc: field 4 is the address, field 5 the size, field 10
    the fabric handle and field 11 the vPOD."""
    fields = [key, base & 0xFFFF, 0, b"bus", base, size, 1, b"\0" * 64, 0, 0]
    fields += [b"\x01" * 64 if handle else b"\0" * 64, 16 if handle else -1]
    fields += [b"p", 0, size, {}]
    return msgpack.packb(fields)


# ------------------------------------------------------------------ tests --
class HelperTest(unittest.TestCase):
    def test_assign_buffers_groups_by_allocation_in_first_seen_order(self):
        tt, storages = dsv4_tensors()
        buffers, page_buf, slot_buf = fabric.assign_buffers(
            [
                (p.view.untyped_storage().data_ptr(), p.view.untyped_storage().nbytes())
                for p in tt.pages
            ],
            [(p.region.base_addr, p.region.total_bytes) for p in tt.pages],
            [(r.base_addr, r.total_bytes) for r in tt.swa_block_regions],
        )
        self.assertEqual(buffers, storages)
        self.assertEqual(page_buf, [0, 0] + [1] * N_CSA + [2] * N_CSA)
        self.assertEqual(slot_buf, [0, 0])

    def test_a_slot_outside_every_page_allocation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lies in no allocation"):
            fabric.assign_buffers([(0, 100)], [(0, 50)], [(200, 10)])

    def test_a_slot_overlapping_a_page_region_is_refused(self):
        with self.assertRaisesRegex(ValueError, "overlaps PAGE region 0"):
            fabric.assign_buffers([(0, 100)], [(0, 50)], [(40, 20)])

    def test_a_page_region_outside_its_allocation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not inside its allocation"):
            fabric.assign_buffers([(0, 100)], [(90, 20)], [])

    def test_overlaps_within_a_kind_are_refused_and_abutting_is_fine(self):
        with self.assertRaisesRegex(ValueError, "PAGE regions 0 and 1 overlap"):
            fabric.assign_buffers([(0, 1000)] * 2, [(0, 100), (50, 100)], [])
        with self.assertRaisesRegex(ValueError, "SLOT regions 1 and 0 overlap"):
            fabric.assign_buffers([(0, 1000)], [(0, 100)], [(300, 100), (200, 150)])
        fabric.assign_buffers(
            [(0, 1000)] * 2, [(0, 100), (100, 100)], [(500, 100), (600, 100)]
        )

    def test_slot_segments_place_each_end_with_its_own_total(self):
        u = UNIT_NOPE
        local = [(0, 1000, u, 512 * u, True)]
        remote = [(0, 5000, u, 480 * u, True)]
        # Reverse-indexed: unit i at total - (i + 1) * unit, per end.
        self.assertEqual(
            fabric.slot_segments(local, remote, 3, 479),
            [(0, 1000 + (512 - 4) * u, 5000 + 0, u)],
        )
        fwd = [(1, 0, 64, 640, False)]
        self.assertEqual(fabric.slot_segments(fwd, fwd, 2, 9), [(1, 128, 576, 64)])

    def test_slot_segments_refuse_out_of_range_slots(self):
        r = [(0, 0, 10, 100, True)]
        with self.assertRaisesRegex(ValueError, "source slot 10"):
            fabric.slot_segments(r, r, 10, 0)
        with self.assertRaisesRegex(ValueError, "destination slot -1"):
            fabric.slot_segments(r, r, 0, -1)

    def test_slot_geometry_check(self):
        ours = [(UNIT_NOPE, "a", True), (UNIT_ROPE, "b", True)]
        fabric.check_slot_geometry(ours, list(ours), "peer")
        with self.assertRaisesRegex(ValueError, "1 SLOT regions to our 2"):
            fabric.check_slot_geometry(ours, ours[:1], "peer")
        with self.assertRaisesRegex(ValueError, "SLOT region 1 differs"):
            fabric.check_slot_geometry(
                ours, [ours[0], (UNIT_ROPE + 128, "b", True)], "p"
            )
        with self.assertRaisesRegex(ValueError, "SLOT region 0 differs"):
            fabric.check_slot_geometry(ours, [(UNIT_NOPE, "a", False), ours[1]], "p")

    def test_check_batch_bounds(self):
        batch = {0: ([0, 90], [90, 0], [10, 10])}  # both ends reach exactly 100
        fabric.check_batch_bounds(batch, [100], [100], "p")
        with self.assertRaisesRegex(ValueError, "past the 99 bytes"):
            fabric.check_batch_bounds(batch, [100], [99], "p")
        with self.assertRaisesRegex(ValueError, "local segment"):
            fabric.check_batch_bounds({0: ([95], [0], [10])}, [100], [100], "p")
        with self.assertRaisesRegex(ValueError, "bad segment"):
            fabric.check_batch_bounds({0: ([0], [0], [0])}, [100], [100], "p")

    def test_check_peer_layout(self):
        ok_pages, ok_slots = [(0, 0, 10)], [(0, 500, 10, 80, True)]
        fabric.check_peer_layout(ok_pages, ok_slots, [1000], 40, 8, "p")
        cases = [
            (ok_pages, [(0, 500, 10, 85, True)], 40, "not 8 whole slots"),
            (ok_pages, [(0, 500, 10, 90, True)], 40, "not 8 whole slots"),
            (ok_pages, [(0, 950, 10, 80, True)], 40, "past its 1000-byte"),
            ([(0, 0, 10)], ok_slots, 120, "PAGE region 0 .* past"),
            ([(1, 0, 10)], ok_slots, 40, "malformed"),
            (ok_pages, [(0, 500, 0, 80, True)], 40, "malformed"),
            ([(0, 0, 10)], ok_slots, 51, "PAGE region 0 .* overlaps SLOT region 0"),
        ]
        for pages, slots, blocks, msg in cases:
            with (
                self.subTest(msg=msg, pages=pages, slots=slots, blocks=blocks),
                self.assertRaisesRegex(ValueError, msg),
            ):
                fabric.check_peer_layout(pages, slots, [1000], blocks, 8, "p")

    def test_desc_size_is_the_registered_size(self):
        self.assertEqual(fabric.desc_size(packed_desc(b"k", 0x1000, 4096)), 4096)


FABRIC = {
    "kv_connector": "moriio",
    "moriio_backend": "fabric",
    "kv_role": "kv_producer",
}
RDMA = {"kv_connector": "moriio", "kv_role": "kv_producer"}
MOONCAKE = {"kv_connector": "mooncake", "kv_role": "kv_producer"}


CASES = [
    {**FABRIC, "kv_connector": "MoRIIO"},
    {**FABRIC, "kv_connector": " moriio "},
    {"kv_connector": "Multi", "connectors": [{**FABRIC, "kv_connector": "MORIIO"}]},
    {**FABRIC, "moriio_backend": " Fabric "},
]


def test_the_connectors_own_backend_test_agrees():
    """`is_fabric_backend` picks the connector's backend; a spelling every
    gate calls fabric must not run RDMA."""
    for cfg in [FABRIC, *CASES]:
        leaf = cfg["connectors"][0] if "connectors" in cfg else cfg
        assert fabric.is_fabric_backend(leaf), cfg
    assert not fabric.is_fabric_backend(RDMA)


def test_one_fabric_detector_for_every_spelling():
    from atom.kv_transfer.disaggregation.factory import moriio_fabric_config

    for cfg in [FABRIC, *CASES]:
        assert moriio_fabric_config(cfg) is not None, cfg
    for cfg in (RDMA, MOONCAKE, {}, None, {"kv_connector": "nonsense"}):
        assert moriio_fabric_config(cfg) is None, cfg


def _gates(builder_cls):
    """The DeepSeek-V4 backend module's transfer gates."""
    module = builder_cls.allocate_kv_cache_tensors.__globals__
    return (
        module["_moriio_fabric"],
        module["_uses_pd_staging"],
        module["_validate_fp4_indexer_transfer"],
    )


def test_fabric_needs_no_staging_and_takes_the_fp4_indexer(v4_builder_cls):
    moriio_fabric, uses_pd_staging, validate_fp4 = _gates(v4_builder_cls)
    assert moriio_fabric(FABRIC)
    assert not moriio_fabric(RDMA)
    assert not moriio_fabric({})
    assert not moriio_fabric(None)
    assert not uses_pd_staging(FABRIC)
    assert uses_pd_staging(RDMA)
    assert uses_pd_staging(MOONCAKE)
    assert not uses_pd_staging({})
    validate_fp4(FABRIC)
    validate_fp4(MOONCAKE)
    with pytest.raises(NotImplementedError, match="requires Mooncake"):
        validate_fp4(RDMA)
    for cfg in CASES:
        assert moriio_fabric(cfg) and not uses_pd_staging(cfg), cfg


@pytest.mark.parametrize(
    ("family", "kv_config", "defers"),
    [
        (Family.V4, FABRIC, False),
        (Family.V4, {"kv_connector": "multi", "connectors": [FABRIC]}, False),
        (Family.V4, RDMA, True),
        (Family.V4, MOONCAKE, True),
        (Family.V4, {**FABRIC, "kv_role": "kv_consumer"}, True),
        (Family.MLA, FABRIC, True),
        *[(Family.V4, cfg, False) for cfg in CASES],
    ],
)
def test_a_deepseek_v4_fabric_producer_surfaces_its_token_itself(
    family, kv_config, defers
):
    """Its push reads the live state slot, which a deferred decode would
    write; other producers and every consumer keep deferring."""
    config = SimpleNamespace(
        pipeline_parallel_size=1, kv_transfer_config=kv_config, hf_config=object()
    )
    with (
        mock.patch("atom.model_engine.scheduler.get_hf_text_config"),
        mock.patch("atom.model_engine.scheduler.attn_family", return_value=family),
    ):
        assert defers_output(config) is defers


@pytest.mark.parametrize(
    ("kv_config", "drawn"),
    [
        (FABRIC, True),
        ({**FABRIC, "kv_role": "kv_consumer"}, True),
        ({"kv_connector": "multi", "connectors": [FABRIC]}, True),
        *[(cfg, True) for cfg in CASES],
        (RDMA, False),
        (MOONCAKE, False),
        ({}, False),
        (None, False),
    ],
)
def test_an_instance_id_only_for_a_moriio_fabric_connector(kv_config, drawn):
    from atom.config import kv_transfer_instance_nonce

    first = kv_transfer_instance_nonce(kv_config)
    assert bool(first) is drawn
    if drawn:
        assert first != kv_transfer_instance_nonce(kv_config)  # random each time
        assert str(os.getpid()) not in first


def test_the_instance_id_travels_with_the_pickled_config():
    """Engine cores, their workers and TP ranks on another node get the
    config by pickle, not by inheriting the environment."""
    import dataclasses
    import pickle

    from atom.config import Config

    config = object.__new__(Config)
    config.__dict__.update(kv_transfer_instance_nonce="a1", pp_layer_partition=None)
    assert pickle.loads(pickle.dumps(config)).kv_transfer_instance_nonce == "a1"
    field = {f.name: f for f in dataclasses.fields(Config)}[
        "kv_transfer_instance_nonce"
    ]
    assert not field.init and not field.compare
