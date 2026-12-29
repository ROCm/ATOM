# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The transfer plan's GPU side: the Triton gather kernel against the host
reference, and the shared staging / landing buffers within their reserve. The
plans themselves are tests/test_kv_transfer_plan.py."""

from types import SimpleNamespace

import pytest
import torch
from test_kv_transfer_plan import CUTS, cut_layouts, reference_gather_units

from atom.kv_transfer.disaggregation.gather import gather_units
from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
    MooncakeConnector,
)
from atom.kv_transfer.disaggregation.staging_config import LandingSpec
from atom.kv_transfer.disaggregation.transfer_plan import PAGE_UNITS, TOKEN_UNITS
from atom.kv_transfer.disaggregation.types import MLA_KV_ROLE, KVTransferRegion


@pytest.mark.parametrize("name", CUTS)
def test_gather_kernel_matches_the_host_reference(name):
    # Every TP2 and TP4 rank's cut: up to 96 segments, or one spanning 40 blocks.
    for layout in cut_layouts(name):
        generator = torch.Generator().manual_seed(layout.source_bytes)
        source = torch.randint(
            0, 256, (6 * layout.source_bytes,), dtype=torch.uint8, generator=generator
        )
        indices = torch.tensor([4, 0, 5, 2])
        want = torch.empty(indices.numel() * layout.unit_bytes, dtype=torch.uint8)
        reference_gather_units(source, indices, want, layout)
        out = torch.full_like(want, 0xA5, device="cuda")
        gather_units(source.cuda(), indices.cuda(), out, layout)
        assert torch.equal(out.cpu(), want), layout


@pytest.mark.parametrize("page_units", [False, True])
def test_shared_buffer_builders_respect_reserved_memory(page_units):
    source = torch.empty((4, 128), dtype=torch.uint8, device="cuda")
    role = "target.kv" if page_units else MLA_KV_ROLE
    c = object.__new__(MooncakeConnector)
    c._kv_staging_reserve = 8 << 20
    c._num_send_workers = 4  # Must share the single reserved source slot.
    c._page_staging_enabled = page_units
    c._has_slot_regions = False
    region = KVTransferRegion(
        source.data_ptr(), source.numel(), 128, semantic_role=role
    )
    staging = c._build_kv_staging(
        SimpleNamespace(block_regions=[region], block_tensor_views=[source])
    )
    assert staging.total_bytes == c._kv_staging_reserve
    assert c._kv_staging_slots.size == 1
    assert staging.base_addr == c._kv_staging.data_ptr()
    c._landing_spec = LandingSpec(
        1 if page_units else 8,
        16,
        PAGE_UNITS if page_units else TOKEN_UNITS,
        page_units,
    )
    c._block_region_roles = [role]
    c._per_block_bytes_list = [128]
    c.kv_caches_base_addr = [source.data_ptr()]
    c._cuda_device = torch.cuda.current_device()
    c.local_ip, c.rpc_port = "test", 1
    c._send_on_socket = lambda *args: None
    c._complete_recv = lambda *args: None
    receiver = c._build_landing()
    assert receiver.units_per_page == c._landing_spec.units_per_page
    assert receiver.region().total_bytes == 256 << 20
    assert receiver._table_dev.numel() * 8 == 16 * 24
