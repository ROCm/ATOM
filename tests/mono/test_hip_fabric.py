# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU checks of ``atom.mono.runtime.hip_fabric`` with a fake HIP library (no GPU, no torch)."""

import ctypes
import importlib.util
import os
import sys

import pytest

_P = os.path.join(
    os.path.dirname(__file__), "..", "..", "atom", "mono", "runtime", "hip_fabric.py"
)
_spec = importlib.util.spec_from_file_location("hip_fabric_under_test", _P)
hf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hf
_spec.loader.exec_module(hf)


class FakeHip:
    """Records calls, hands out increasing handles / addresses, can fail one named call."""

    def __init__(self, gran=2 << 20, fail=None):
        self.calls, self.gran, self.fail, self._h, self._va = (
            [],
            gran,
            fail,
            0x1000,
            0x7000_0000_0000,
        )
        self.exported = {}

    def _rec(self, name, *a):
        self.calls.append((name, a))
        return 1 if self.fail == name else 0

    def hipMemGetAllocationGranularity(self, gran, prop, opt):
        gran._obj.value = self.gran
        p = prop._obj
        assert (
            p.requestedHandleType == hf.HANDLE_TYPE_FABRIC
            and p.location.type == hf.LOCATION_DEVICE
        )
        return self._rec("gran", opt)

    def hipMemCreate(self, handle, size, prop, flags):
        self._h += 0x10
        handle._obj.value = self._h
        assert (
            size % self.gran == 0
            and prop._obj.requestedHandleType == hf.HANDLE_TYPE_FABRIC
        )
        return self._rec("create", size)

    def hipMemExportToShareableHandle(self, out, mh, htype, flags):
        assert htype == hf.HANDLE_TYPE_FABRIC
        ctypes.memmove(ctypes.addressof(out._obj), bytes(range(64)), 64)
        return self._rec("export", mh.value)

    def hipMemImportFromShareableHandle(self, handle, osh, htype):
        assert htype == hf.HANDLE_TYPE_FABRIC and bytes(
            bytearray(osh._obj.data)
        ) == bytes(range(64))
        self._h += 0x10
        handle._obj.value = self._h
        return self._rec("import")

    def hipMemAddressReserve(self, va, size, align, addr, flags):
        self._va += 0x100_0000
        va._obj.value = self._va
        assert align == self.gran
        return self._rec("reserve", size)

    def hipMemMap(self, va, size, off, mh, flags):
        return self._rec("map", size, mh.value)

    def hipMemSetAccess(self, va, size, desc, count):
        assert desc._obj.flags == hf.ACCESS_READ_WRITE and count == 1
        return self._rec("access", size)

    def hipMemUnmap(self, va, size):
        return self._rec("unmap", size)

    def hipMemAddressFree(self, va, size):
        return self._rec("free", size)

    def hipMemRelease(self, mh):
        return self._rec("release", getattr(mh, "value", mh))

    def hipMemset(self, va, v, size):
        return self._rec("memset", size)


def _rt(**kw):
    lib = FakeHip(**kw)
    rt = hf.FabricRuntime(library=lib, device=0)
    rt._configured = lib  # the fake takes plain arguments: skip ctypes argtypes
    return rt, lib


def _group(hosts):
    """Fake group: every rank's gathered host id is the matching entry of ``hosts``."""

    def gather(out, obj, group=None):
        out[:] = hosts

    return gather


def test_one_host_many_visible_devices_is_ipc():
    assert hf.probe_transport(4, "g", gather=_group(["h0"] * 4)) == "ipc"


def test_one_host_one_visible_device_per_rank_is_ipc():
    # per-rank CUDA_VISIBLE_DEVICES: device_count()==1 on every rank, same host (the old heuristic chose fabric)
    assert hf.probe_transport(8, "g", gather=_group(["h0"] * 8)) == "ipc"


def test_two_hosts_is_fabric():
    assert (
        hf.probe_transport(8, "g", gather=_group(["h0"] * 4 + ["h1"] * 4)) == "fabric"
    )


def test_explicit_overrides_and_skips_gather():
    def boom(*a, **k):
        raise AssertionError("no collective with an explicit transport")

    assert hf.probe_transport(8, "g", "ipc", gather=boom) == "ipc"
    assert hf.probe_transport(2, "g", "fabric", gather=boom) == "fabric"
    assert hf.probe_transport(1, None, gather=boom) == "ipc"
    with pytest.raises(ValueError):
        hf.choose_transport(["h0"], "rdma")


def test_host_id_is_stable_and_names_the_host():
    assert hf.host_id() == hf.host_id() and hf.host_id().strip("/")


def test_allocate_rounds_to_granule_and_orders_calls():
    rt, lib = _rt()
    m = rt.allocate(3 << 20)
    assert m.size == 4 << 20 and m.va and m.mem_handle
    assert [c[0] for c in lib.calls] == [
        "gran",
        "create",
        "reserve",
        "map",
        "access",
        "memset",
    ]


def test_export_import_close_roundtrip():
    rt, lib = _rt()
    m = rt.allocate(1)
    assert m.size == 2 << 20
    h = rt.export_handle(m)
    assert h == bytes(range(64))
    pm = rt.open_handle(h, m.size)
    assert pm.va != m.va and pm.size == m.size
    rt.close_mapping(pm)
    assert [c[0] for c in lib.calls][-3:] == ["unmap", "free", "release"]


@pytest.mark.parametrize("fail", ["create", "map", "access", "reserve"])
def test_allocate_errors_raise_and_unwind(fail):
    rt, lib = _rt(fail=fail)
    with pytest.raises(RuntimeError, match="failed"):
        rt.allocate(1 << 20)
    if fail in ("map", "access"):
        names = [c[0] for c in lib.calls]
        assert "unmap" in names and "free" in names  # the reserved range is not leaked


def test_open_handle_rejects_wrong_size_handle():
    rt, _ = _rt()
    with pytest.raises(ValueError):
        rt.open_handle(b"x" * 8, 1 << 20)
    with pytest.raises(ValueError):
        rt.allocate(0)


def _fake_hip_ipc(monkeypatch, lib):
    import types

    mod = types.ModuleType("atom.mono.runtime.hip_ipc")

    class HipRuntime:
        def library(self):
            if isinstance(lib, Exception):
                raise lib
            return lib

    mod.HipRuntime = HipRuntime
    monkeypatch.setitem(sys.modules, "atom.mono.runtime.hip_ipc", mod)


class _Lib:
    pass


_FABRIC_SYMS = (
    "hipMemCreate",
    "hipMemExportToShareableHandle",
    "hipMemImportFromShareableHandle",
    "hipMemAddressReserve",
    "hipMemMap",
    "hipMemSetAccess",
)


def test_fabric_supported_all_symbols(monkeypatch):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        setattr(lib, n, lambda *a: 0)
    _fake_hip_ipc(monkeypatch, lib)
    assert hf.fabric_supported() is True


@pytest.mark.parametrize("missing", _FABRIC_SYMS)
def test_fabric_supported_missing_symbol(monkeypatch, missing):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        if n != missing:
            setattr(lib, n, lambda *a: 0)
    _fake_hip_ipc(monkeypatch, lib)
    assert hf.fabric_supported() is False


def test_fabric_supported_no_library_is_not_an_error(monkeypatch):
    _fake_hip_ipc(monkeypatch, OSError("libamdhip64.so not found"))
    assert hf.fabric_supported() is False
