# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host policy boundaries; public-entry launch and numerical coverage is on GPU."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qsa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


@pytest.fixture(autouse=True)
def physical_device_cache(qsa, monkeypatch):
    qsa._is_mi308x_device.cache_clear()
    monkeypatch.setattr(qsa.torch.cuda, "current_device", lambda: 0)
    yield
    qsa._is_mi308x_device.cache_clear()


@pytest.mark.parametrize(
    "is_decode, kv_fp8, num_cu, gfx, expected",
    [
        (True, False, 80, "gfx942", True),
        (True, False, 80, "gfx942:sramecc+:xnack-", True),
        (False, False, 80, "gfx942", False),
        (True, True, 80, "gfx942", False),
        (False, True, 80, "gfx942", False),
        (True, False, 79, "gfx942", False),
        (True, False, 81, "gfx942", False),
        (True, False, 304, "gfx942", False),
        (True, False, 80, "gfx950", False),
        (True, False, 80, "gfx1250", False),
    ],
)
def test_l1_kv_physical_policy(
    qsa, monkeypatch, is_decode, kv_fp8, num_cu, gfx, expected
):
    properties = SimpleNamespace(multi_processor_count=num_cu, gcnArchName=gfx)
    monkeypatch.setattr(qsa, "get_device_properties", lambda device: properties)
    # A CU_NUM override must not change device identity in either direction.
    monkeypatch.setattr(qsa, "get_cu_num", lambda: 80 if num_cu != 80 else 304)
    assert qsa._use_l1_kv(is_decode=is_decode, kv_fp8=kv_fp8) is expected


@pytest.mark.parametrize(
    "T, kv_heads, topk, num_cu, gfx, is_decode, kv_fp8, expected",
    [
        (64, 1, 2051, 80, "gfx942", True, False, 4),
        (128, 1, 2051, 80, "gfx942", True, False, 8),
        (128, 2, 2051, 80, "gfx942", True, False, 8),
        (256, 2, 2051, 80, "gfx942", True, False, 8),
        (512, 2, 2051, 80, "gfx942", True, False, 4),
        (16, 2, 2051, 80, "gfx942", True, False, 8),
        (17, 2, 2051, 80, "gfx942", True, False, 8),
        (32, 2, 2051, 80, "gfx942", True, False, 4),
        (33, 2, 2051, 80, "gfx942", True, False, 8),
        (257, 2, 2051, 80, "gfx942", True, False, 4),
        (4, 2, 2051, 80, "gfx942", True, False, 32),
        (128, 2, 512, 80, "gfx942", True, False, 1),
        (128, 2, 511, 80, "gfx942", True, False, 1),
        (128, 2, 1023, 80, "gfx942", True, False, 1),
        (128, 2, 1024, 80, "gfx942", True, False, 8),
        (16384, 2, 2051, 80, "gfx942", False, False, 1),
        (128, 2, 2051, 80, "gfx942", False, False, 1),
        (128, 2, 2051, 80, "gfx942", True, True, 1),
        (128, 2, 2051, 304, "gfx942", True, False, 4),
        (128, 2, 2051, 80, "gfx950", True, False, 1),
        (128, 2, 2051, 80, "gfx1250", True, False, 1),
    ],
)
def test_kv_splits_heuristic_mi308x_and_others(
    qsa, monkeypatch, T, kv_heads, topk, num_cu, gfx, is_decode, kv_fp8, expected
):
    properties = SimpleNamespace(multi_processor_count=num_cu, gcnArchName=gfx)
    monkeypatch.setattr(qsa, "get_device_properties", lambda device: properties)
    assert (
        qsa._kv_splits_heuristic(
            T,
            kv_heads,
            topk,
            num_cu=num_cu,
            is_decode=is_decode,
            kv_fp8=kv_fp8,
        )
        == expected
    )


@pytest.mark.parametrize(
    "physical_cu, occupancy_cu, expected", [(304, 80, 1), (80, 304, 8)]
)
def test_occupancy_override_does_not_impersonate_hardware(
    qsa, monkeypatch, physical_cu, occupancy_cu, expected
):
    properties = SimpleNamespace(
        multi_processor_count=physical_cu, gcnArchName="gfx942"
    )
    monkeypatch.setattr(qsa, "get_device_properties", lambda device: properties)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: occupancy_cu)
    assert qsa._kv_splits_heuristic(128, 2, 2051, is_decode=True) == expected
    # Outside the specialization the same override still sizes the generic grid.
    assert qsa._kv_splits_heuristic(32, 2, 2051) == (4 if occupancy_cu == 80 else 16)


def test_physical_eligibility_cache_tracks_resolved_device(qsa, monkeypatch):
    current_device = 0
    queries = []

    def properties(device_index):
        queries.append(device_index)
        return SimpleNamespace(
            multi_processor_count=80 if device_index == 0 else 304,
            gcnArchName="gfx942",
        )

    monkeypatch.setattr(qsa, "get_device_properties", properties)
    monkeypatch.setattr(qsa.torch.cuda, "current_device", lambda: current_device)
    for device in (None, qsa.torch.device("cuda"), qsa.torch.device("cuda", 0)):
        assert qsa._use_l1_kv(is_decode=True, kv_fp8=False, device=device)
    assert queries == [0]

    current_device = 1
    for device in (None, qsa.torch.device("cuda"), qsa.torch.device("cuda", 1)):
        assert not qsa._use_l1_kv(is_decode=True, kv_fp8=False, device=device)
    assert queries == [0, 1]

    # Explicit indices do not follow the current device; None resolves it anew.
    assert qsa._use_l1_kv(
        is_decode=True, kv_fp8=False, device=qsa.torch.device("cuda", 0)
    )
    current_device = 0
    assert qsa._use_l1_kv(is_decode=True, kv_fp8=False)
    assert queries == [0, 1]


def test_cached_physical_identity_does_not_cache_occupancy(qsa, monkeypatch):
    queries = []
    occupancy = 80

    def properties(device_index):
        queries.append(device_index)
        return SimpleNamespace(multi_processor_count=304, gcnArchName="gfx942")

    monkeypatch.setattr(qsa, "get_device_properties", properties)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: occupancy)
    assert qsa._kv_splits_heuristic(32, 2, 2051, is_decode=True) == 4
    occupancy = 304
    assert qsa._kv_splits_heuristic(32, 2, 2051, is_decode=True) == 16
    assert queries == [0]
