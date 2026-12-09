# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native-MoriIO-free checks of staging MR selection and relative addressing."""

from unittest.mock import Mock

import pytest
import torch

from atom.kv_transfer.disaggregation.moriio.landing_transport import (
    MAX_POOL_BYTES,
    RegisteredLanding,
    RegisteredStaging,
)


def wrapper():
    engine = Mock()
    engine.register_local_tensor.return_value = b"staging-descriptor"
    engine.get_unpack_memory_metadata.side_effect = lambda value: ("unpacked", value)
    return engine


def test_packed_slot_uses_staging_to_landing_mrs_and_returns_native_status():
    engine = wrapper()
    source = torch.arange(256, dtype=torch.uint8)
    staging = RegisteredStaging(engine, source)
    session = staging.landing_session(b"landing-descriptor")
    engine.register_local_tensor.assert_called_once_with(source)
    engine.build_session.assert_called_once_with(
        ("unpacked", b"staging-descriptor"), ("unpacked", b"landing-descriptor")
    )
    native_status = staging.post(
        session, source_offset=64, target_slot=3, slot_bytes=128, used_bytes=80
    )
    engine.write_remote_data_status.assert_called_once_with([80], [64], [384], session)
    assert native_status is engine.write_remote_data_status.return_value
    engine.write_remote_data.assert_not_called()
    engine.waiting_for_transfer_complete.assert_not_called()
    # Source storage is retained; the connector decides when its slot is reusable.
    assert staging.tensor is source


@pytest.mark.parametrize(
    "offset,slot,slot_bytes,used",
    [
        (240, 0, 128, 32),
        (-1, 0, 128, 32),
        (0, -1, 128, 32),
        (0, 0, 128, 129),
        (0, 0, 128, 0),
    ],
)
def test_invalid_ranges_are_rejected_before_any_fabric_post(
    offset, slot, slot_bytes, used
):
    engine = wrapper()
    staging = RegisteredStaging(engine, torch.empty(256, dtype=torch.uint8))
    with pytest.raises(ValueError):
        staging.post(
            object(),
            source_offset=offset,
            target_slot=slot,
            slot_bytes=slot_bytes,
            used_bytes=used,
        )
    engine.write_remote_data_status.assert_not_called()


@pytest.mark.parametrize(
    "source", [torch.empty(256), torch.empty(256, dtype=torch.uint8)[::2]]
)
def test_registration_rejects_non_byte_or_noncontiguous_storage(source):
    engine = wrapper()
    with pytest.raises(ValueError, match="contiguous byte"):
        RegisteredStaging(engine, source)
    engine.register_local_tensor.assert_not_called()


@pytest.mark.parametrize("size", [0, MAX_POOL_BYTES + 1])
def test_pool_mr_size_bound_without_allocating_large_storage(size):
    engine = wrapper()
    with pytest.raises(ValueError, match="1 GiB"):
        RegisteredStaging(engine, torch.empty(size, dtype=torch.uint8, device="meta"))
    engine.register_local_tensor.assert_not_called()


def test_receiver_offer_binds_its_pool_descriptor_and_epoch_without_absolute_base():
    engine = wrapper()
    receiver = Mock()
    receiver.pool = torch.empty((4, 64), dtype=torch.uint8)
    receiver.slot_bytes = 64
    receiver.advertise.return_value = {
        "base": receiver.pool.data_ptr(),
        "epoch": 19,
        "slot_bytes": 64,
        "slots": [2, 3],
    }
    registered = RegisteredLanding(engine, receiver)
    offer = registered.offer("producer:9001", 2)
    assert offer == {
        "descriptor": b"staging-descriptor",
        "epoch": 19,
        "slot_bytes": 64,
        "pool_slots": 4,
        "slots": [2, 3],
    }
    engine.register_local_tensor.assert_called_once_with(receiver.pool)
    assert registered.receiver is receiver
    receiver.advertise.return_value = None
    assert registered.offer("producer:9002", 2) is None


def test_failed_session_build_is_rejected_before_native_post():
    engine = wrapper()
    engine.build_session.return_value = None
    staging = RegisteredStaging(engine, torch.empty(64, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="staging-to-landing session"):
        staging.landing_session(b"unreachable-landing")
    engine.write_remote_data_status.assert_not_called()
