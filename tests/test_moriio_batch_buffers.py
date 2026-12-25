# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests for ATOM_MORIIO_PUSH_BUFFERS (`moriio/batch_buffers.py`).

mori's binding is stood in for by a pybind11 module compiled here: the classes
``mori::io::IOEngineSession`` / ``TransferStatus`` and the ``BatchWrite``
signature of ``include/mori/io/engine.hpp``, bound as ``pybind_io.cpp`` binds
them. Its ``BatchWrite`` copies the segments between two host buffers.
"""

import importlib.util
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from aiter_stub import atom_under_stubs

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("g++")

SOURCE = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <chrono>
#include <cstring>
#include <thread>
namespace py = pybind11;
namespace mori::io {
using SizeVec = std::vector<size_t>;
struct TransferStatus {
  int code = 1;
  bool Succeeded() const { return code == 0; }
  bool Failed() const { return code > 1; }
};
struct IOEngineSession {
  void BatchWrite(const SizeVec& l, const SizeVec& r, const SizeVec& s,
                  TransferStatus* status, uint64_t id);
  char* local; char* remote; bool broken = false; int sleep_ms = 0;
  std::vector<std::array<uint64_t, 3>> seen; std::vector<uint64_t> ids;
};
__attribute__((noinline)) void IOEngineSession::BatchWrite(
    const SizeVec& l, const SizeVec& r, const SizeVec& s,
    TransferStatus* status, uint64_t id) {
  ids.push_back(id);
  std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
  for (size_t i = 0; i < s.size(); ++i) {
    std::memcpy(remote + r[i], local + l[i], s[i]);
    seen.push_back({l[i], r[i], s[i]});
  }
  status->code = broken ? 2 : 0;
}
}  // namespace mori::io
using namespace mori::io;
PYBIND11_MODULE(libmori_pybinds, m) {
  py::class_<TransferStatus>(m, "TransferStatus").def(py::init<>())
      .def("Succeeded", &TransferStatus::Succeeded)
      .def("Failed", &TransferStatus::Failed);
  py::class_<IOEngineSession>(m, "IOEngineSession")
      .def(py::init([](uintptr_t l, uintptr_t r) {
        return IOEngineSession{(char*)l, (char*)r}; }))
      .def("BatchWrite", &IOEngineSession::BatchWrite,
           py::call_guard<py::gil_scoped_release>())
      .def_readwrite("broken", &IOEngineSession::broken)
      .def_readwrite("sleep_ms", &IOEngineSession::sleep_ms)
      .def_readonly("ids", &IOEngineSession::ids)
      .def("seen", [](IOEngineSession& s) {
        py::list out;
        for (auto& x : s.seen) out.append(py::make_tuple(x[0], x[1], x[2]));
        return out; });
}
"""


@pytest.fixture(scope="module")
def binding(tmp_path_factory):
    pybind11 = pytest.importorskip("pybind11")
    if CXX is None:
        pytest.skip("no C++ compiler")
    folder = tmp_path_factory.mktemp("mori")
    (folder / "m.cpp").write_text(SOURCE)
    lib = folder / "libmori_pybinds.so"
    subprocess.run(
        [CXX, "-std=c++17", "-O1", "-shared", "-fPIC", "-include", "array"]
        + [f"-I{pybind11.get_include()}", f"-I{sysconfig.get_paths()['include']}"]
        + [str(folder / "m.cpp"), "-o", str(lib)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("libmori_pybinds", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def push(monkeypatch):
    """(`batch_buffers`, a wrapper on stand-in engine), nothing probed yet."""
    with atom_under_stubs():
        from atom.kv_transfer.disaggregation.moriio import batch_buffers, moriio_engine
    monkeypatch.setattr(batch_buffers, "_batch_write", None)
    monkeypatch.setattr(batch_buffers, "_unusable", False)
    monkeypatch.setitem(moriio_engine.__dict__, "batch_buffers", batch_buffers)
    uids = iter(range(1000, 2000))
    wrapper = moriio_engine.MoRIIOWrapper(
        types.SimpleNamespace(allocate_transfer_uid=lambda: next(uids))
    )
    wrapper.local_memory_registered = True
    return batch_buffers, wrapper


def python_session(raw, module):
    """`mori.io.IOEngineSession`: the pybind11 object, called with lists."""

    def batch_write(local, remote, sizes, uid):
        assert all(type(column) is list for column in (local, remote, sizes))
        status = module.TransferStatus()
        raw.BatchWrite(local, remote, sizes, status, uid)
        return status

    return types.SimpleNamespace(_sess=raw, batch_write=batch_write)


def segments(rng, count=5000, pool=1 << 22):
    sizes = rng.integers(1, pool // count, count)
    remote = np.cumsum(sizes) - sizes
    return sizes, rng.integers(0, pool - sizes), remote


@pytest.mark.parametrize("flag", ["0", "1"])
def test_same_bytes_and_segments_as_lists(binding, push, monkeypatch, flag):
    monkeypatch.setitem(sys.modules, "libmori_pybinds", binding)
    monkeypatch.setenv("ATOM_MORIIO_PUSH_BUFFERS", flag)
    buffers, wrapper = push
    rng = np.random.default_rng(1)
    src = rng.integers(0, 256, 1 << 22, dtype=np.uint8)
    dst = np.zeros_like(src)
    raw = binding.IOEngineSession(src.ctypes.data, dst.ctypes.data)
    sizes, local, remote = segments(rng)
    for lo, hi in ((0, 3000), (3000, 5000)):  # slices, as a push's batches are
        status = wrapper.write_remote_data_status(
            sizes[lo:hi], local[lo:hi], remote[lo:hi], python_session(raw, binding)
        )
        assert status.Succeeded() and type(status) is binding.TransferStatus
    assert (buffers._batch_write is not None) == (flag == "1")
    # The first call is preceded by the empty probe, with an id of its own.
    assert raw.ids == ([1000, 1001, 1002] if flag == "1" else [1000, 1001])
    assert raw.seen() == list(zip(local.tolist(), remote.tolist(), sizes.tolist()))
    want = np.zeros_like(dst)
    for l, r, n in zip(local, remote, sizes):
        want[r : r + n] = src[l : l + n]
    assert np.array_equal(dst, want)


def test_offsets_past_4_gib_are_whole(binding, push, monkeypatch):
    monkeypatch.setitem(sys.modules, "libmori_pybinds", binding)
    buffers, _ = push
    raw = binding.IOEngineSession(0, 0)
    big = np.array([228 << 30, (1 << 40) + 13824], dtype=np.int64)
    none = np.zeros(2, dtype=np.int64)
    session = types.SimpleNamespace(_sess=raw)
    assert buffers.batch_write(session, big, big[::-1], none, lambda: 7).Succeeded()
    assert raw.seen() == [(big[0], big[1], 0), (big[1], big[0], 0)]


def test_other_threads_run_during_the_call(binding, push, monkeypatch):
    monkeypatch.setitem(sys.modules, "libmori_pybinds", binding)
    buffers, _ = push
    raw = binding.IOEngineSession(0, 0)
    raw.sleep_ms = 200
    empty = np.empty(0, dtype=np.int64)
    session = types.SimpleNamespace(_sess=raw)
    thread = threading.Thread(
        target=buffers.batch_write, args=(session, empty, empty, empty, lambda: 7)
    )
    thread.start()
    start = time.perf_counter()
    turns = 0
    while time.perf_counter() - start < 0.1:
        turns += 1
    assert thread.is_alive() and turns > 1000
    thread.join()


@pytest.mark.parametrize("why", ["no module", "probe fails", "other object"])
def test_lists_when_mori_cannot_be_called_so(binding, push, monkeypatch, why):
    monkeypatch.setenv("ATOM_MORIIO_PUSH_BUFFERS", "1")
    buffers, wrapper = push
    raw = binding.IOEngineSession(0, 0)
    session = python_session(raw, binding)
    if why == "no module":
        monkeypatch.delitem(sys.modules, "libmori_pybinds", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "libmori_pybinds", binding)
    if why == "probe fails":
        raw.broken = True
    if why == "other object":  # a C++ object of another type is never passed on
        session._sess = binding.TransferStatus()
    column = np.array([0], dtype=np.int64)
    for _ in range(2):
        wrapper.write_remote_data_status(column, column, column, session)
    assert buffers._unusable and buffers._batch_write is None
    assert raw.seen() == [(0, 0, 0)] * 2


def test_the_signature_is_moris():
    """The mangled name spells BatchWrite(const vector<size_t>& x3, TransferStatus*,
    uint64_t); c++filt agrees where it is installed."""
    if shutil.which("c++filt") is None:
        pytest.skip("no c++filt")
    source = (
        ROOT / "atom/kv_transfer/disaggregation/moriio/batch_buffers.py"
    ).read_text()
    scope: dict = {}
    start = source.index("_BATCH_WRITE = (")
    exec(source[start : source.index("\n)\n", start) + 3], scope)  # noqa: S102
    name = subprocess.run(
        ["c++filt", scope["_BATCH_WRITE"]], capture_output=True, text=True, check=True
    ).stdout.strip()
    vector = "std::vector<unsigned long, std::allocator<unsigned long> > const&"
    assert name == (
        f"mori::io::IOEngineSession::BatchWrite({vector}, {vector}, {vector}, "
        "mori::io::TransferStatus*, unsigned long)"
    )
