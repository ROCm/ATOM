# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.utils.hip_copy`: which copies are one plain memcpy, and the call it
makes (CPU: the HIP runtime and the CUDA stream are stood in for)."""

from types import SimpleNamespace

import torch

from atom.utils import hip_copy


class _T:
    """A tensor stand-in with the properties `plain_copy` reads."""

    def __init__(self, cuda, pinned=False, dtype=torch.int32, n=8, contiguous=True):
        self.is_cuda = cuda
        self._pinned = pinned
        self.dtype = dtype
        self._n = n
        self._contiguous = contiguous

    def numel(self):
        return self._n

    def is_contiguous(self):
        return self._contiguous

    def is_pinned(self):
        return self._pinned

    def element_size(self):
        return 4

    def data_ptr(self):
        return 0x1000 if self.is_cuda else 0x2000


def test_a_pinned_host_and_a_device_tensor_alike_are_one_memcpy():
    assert hip_copy.plain_copy(_T(False, pinned=True), _T(True))  # D2H
    assert hip_copy.plain_copy(_T(True), _T(False, pinned=True))  # H2D


def test_anything_else_keeps_tensor_copy():
    dev, host = _T(True), _T(False, pinned=True)
    assert not hip_copy.plain_copy(_T(False), dev)  # pageable host memory
    assert not hip_copy.plain_copy(host, _T(True, dtype=torch.int64))
    assert not hip_copy.plain_copy(host, _T(True, n=4))
    assert not hip_copy.plain_copy(host, _T(True, contiguous=False))
    assert not hip_copy.plain_copy(_T(True), _T(True))  # device to device
    assert not hip_copy.plain_copy(host, _T(False, pinned=True))  # host to host
    # real CPU tensors: never one
    a = torch.zeros(4, dtype=torch.int32)
    assert not hip_copy.plain_copy(a, a.clone())


def test_copy_async_is_one_hip_memcpy_on_the_given_stream(monkeypatch):
    calls = []
    monkeypatch.setattr(hip_copy, "_memcpy_async", lambda *a: calls.append(a) or 0)
    stream = SimpleNamespace(cuda_stream=77)
    hip_copy.copy_async(_T(False, pinned=True), _T(True), hip_copy.D2H, stream)
    assert calls == [(0x2000, 0x1000, 32, hip_copy.D2H, 77)]


def test_copy_async_of_nothing_makes_no_call(monkeypatch):
    calls = []
    monkeypatch.setattr(hip_copy, "_memcpy_async", lambda *a: calls.append(a) or 0)
    stream = SimpleNamespace(cuda_stream=77)
    hip_copy.copy_async(_T(False, n=0), _T(True, n=0), hip_copy.D2H, stream)
    assert calls == []


def test_a_failed_memcpy_raises(monkeypatch):
    monkeypatch.setattr(hip_copy, "_memcpy_async", lambda *a: 1)
    stream = SimpleNamespace(cuda_stream=77)
    try:
        hip_copy.copy_async(_T(True), _T(False, pinned=True), hip_copy.H2D, stream)
    except RuntimeError as e:
        assert "hipMemcpyAsync returned 1" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
