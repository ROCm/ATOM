# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the 8-slot pinned-host H2D staging ring.

Pure-Python `unittest` tests (also runnable under pytest) that verify slot
rotation, wrap-around, non-aliasing, event gating, cross-stream ordering,
direct bounce-buffer alignment, and packed multi-slot staging without
requiring a GPU.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys
import types
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


class _FakeDevice:
    def __init__(self, spec, index=None):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index
        elif isinstance(spec, str):
            if ":" in spec:
                t, idx = spec.split(":", 1)
                self.type = t
                self.index = int(idx)
            else:
                self.type = spec
                self.index = index
        else:
            raise TypeError(f"Unsupported device spec: {spec!r}")

    def __eq__(self, other):
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )


class _FakeEvent:
    def __init__(self):
        self.pending = False
        self.record_calls = []
        self.query_calls = 0
        self.sync_calls = 0

    def record(self, stream=None):
        self.pending = True
        self.record_calls.append(stream)

    def query(self):
        self.query_calls += 1
        return not self.pending

    def synchronize(self):
        self.sync_calls += 1
        self.pending = False


class _FakeStream:
    def __init__(self, stream_id: int = 1):
        self.stream_id = stream_id
        self.waited_events = []
        self.sync_calls = 0

    def wait_event(self, event):
        self.waited_events.append(event)

    def synchronize(self):
        self.sync_calls += 1


class _FakeDType:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize


_UINT8 = _FakeDType("uint8", 1)
_INT32 = _FakeDType("int32", 4)
_INT64 = _FakeDType("int64", 8)


class _ByteSlice2D:
    """Minimal 2D bytearray wrapper supporting `[slot, start:end] = ...`."""

    def __init__(self, buf: bytearray, rows: int, cols: int):
        self._buf = buf
        self._rows = rows
        self._cols = cols

    def __getitem__(self, key):
        slot, sl = key
        base = slot * self._cols
        start, stop, _ = sl.indices(self._cols)
        return self._buf[base + start : base + stop]

    def __setitem__(self, key, value):
        slot, sl = key
        base = slot * self._cols
        start, stop, _ = sl.indices(self._cols)
        self._buf[base + start : base + stop] = value


class _FakeTensor:
    _next_ptr = 0x10000

    def __init__(
        self,
        shape,
        *,
        dtype=_INT32,
        device="cpu",
        pin_memory=False,
        buf=None,
        offset=0,
        contiguous=True,
        ptr=None,
        copy_sources=None,
    ):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = _FakeDevice(device)
        self._pinned = pin_memory
        self._contiguous = contiguous
        self._offset = offset
        n = 1
        for d in self.shape:
            n *= d
        self._numel = n
        self._nbytes = n * dtype.itemsize
        if buf is None:
            self._buf = bytearray(self._nbytes)
            self._ptr = _FakeTensor._next_ptr
            _FakeTensor._next_ptr += max(self._nbytes, 64) + 64
        else:
            self._buf = buf
            self._ptr = (ptr if ptr is not None else 0) + offset
        self.copy_sources = [] if copy_sources is None else copy_sources

    def numel(self):
        return self._numel

    def element_size(self):
        return self.dtype.itemsize

    def stride(self):
        strides = []
        acc = 1
        for d in reversed(self.shape):
            strides.append(acc)
            acc *= max(d, 1)
        return tuple(reversed(strides))

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return self._contiguous

    def is_pinned(self):
        return self._pinned

    def reshape(self, *shape):
        if shape == (-1,):
            return _FakeTensor(
                (self._numel,),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self._pinned,
                buf=self._buf,
                offset=self._offset,
                contiguous=self._contiguous,
                ptr=self._ptr - self._offset,
                copy_sources=self.copy_sources,
            )
        return self

    def view(self, dtype):
        new_numel = self._nbytes // dtype.itemsize
        return _FakeTensor(
            (new_numel,),
            dtype=dtype,
            device=self.device,
            pin_memory=self._pinned,
            buf=self._buf,
            offset=self._offset,
            contiguous=self._contiguous,
            ptr=self._ptr - self._offset,
            copy_sources=self.copy_sources,
        )

    def numpy(self):
        if self.ndim == 2 and self.dtype is _UINT8:
            return _ByteSlice2D(self._buf, self.shape[0], self.shape[1])
        return memoryview(self._buf)[self._offset : self._offset + self._nbytes]

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and self.ndim == 2:
            slot, sl = key
            row_bytes = self.shape[1] * self.dtype.itemsize
            start, stop, _ = sl.indices(self.shape[1])
            off = self._offset + slot * row_bytes + start * self.dtype.itemsize
            return _FakeTensor(
                (stop - start,),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self._pinned,
                buf=self._buf,
                offset=off,
                contiguous=True,
                ptr=self._ptr - self._offset,
                copy_sources=self.copy_sources,
            )
        if isinstance(key, slice):
            start, stop, _ = key.indices(self.shape[0])
            row_elems = 1
            for d in self.shape[1:]:
                row_elems *= d
            row_bytes = row_elems * self.dtype.itemsize
            off = self._offset + start * row_bytes
            return _FakeTensor(
                (stop - start,) + self.shape[1:],
                dtype=self.dtype,
                device=self.device,
                pin_memory=self._pinned,
                buf=self._buf,
                offset=off,
                contiguous=self._contiguous,
                ptr=self._ptr - self._offset,
                copy_sources=self.copy_sources,
            )
        raise TypeError(f"Unsupported slice key: {key!r}")

    def copy_(self, src, non_blocking=False):
        self.copy_sources.append((src, src.data_ptr(), non_blocking))
        s_off = src._offset
        s_end = s_off + src._nbytes
        d_off = self._offset
        d_end = d_off + self._nbytes
        self._buf[d_off:d_end] = src._buf[s_off:s_end]
        return self


class _FakeBuffer:
    def __init__(self, shape, *, dtype=_INT32, contiguous=True):
        self.cpu = _FakeTensor(
            shape, dtype=dtype, device="cpu", pin_memory=True, contiguous=contiguous
        )
        self.gpu = _FakeTensor(
            shape, dtype=dtype, device="cuda:0", contiguous=contiguous
        )


def _load_h2d_with_fake_cuda():
    """Load `atom/utils/envs.py` and `atom/utils/h2d.py` wired to fake CUDA
    primitives so slot ring state transitions can be tested deterministically
    without a GPU."""
    fake_stream_holder = {"stream": _FakeStream(101), "capturing": False}

    fake_cuda = types.SimpleNamespace(
        Event=_FakeEvent,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: fake_stream_holder["capturing"],
        current_stream=lambda device=None: fake_stream_holder["stream"],
    )
    fake_torch = types.SimpleNamespace(
        device=_FakeDevice,
        cuda=fake_cuda,
        uint8=_UINT8,
        int32=_INT32,
        int64=_INT64,
        empty=lambda shape, dtype=_UINT8, device="cpu", pin_memory=False: _FakeTensor(
            shape, dtype=dtype, device=device, pin_memory=pin_memory
        ),
        _C=types.SimpleNamespace(),
    )

    saved = {}
    for name in ("torch", "atom", "atom.utils", "atom.utils.envs", "atom.utils.h2d"):
        saved[name] = sys.modules.get(name)

    sys.modules["torch"] = fake_torch
    for pkg_name, pkg_path in (
        ("atom", ROOT / "atom"),
        ("atom.utils", ROOT / "atom" / "utils"),
    ):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_path)]
        sys.modules[pkg_name] = pkg

    envs_spec = importlib.util.spec_from_file_location(
        "atom.utils.envs", ROOT / "atom" / "utils" / "envs.py"
    )
    envs_mod = importlib.util.module_from_spec(envs_spec)
    sys.modules["atom.utils.envs"] = envs_mod
    envs_spec.loader.exec_module(envs_mod)
    sys.modules["atom.utils"].envs = envs_mod

    h2d_spec = importlib.util.spec_from_file_location(
        "atom.utils.h2d", ROOT / "atom" / "utils" / "h2d.py"
    )
    h2d_mod = importlib.util.module_from_spec(h2d_spec)
    sys.modules["atom.utils.h2d"] = h2d_mod
    h2d_spec.loader.exec_module(h2d_mod)
    sys.modules["atom.utils"].h2d = h2d_mod

    def restore():
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod

    return envs_mod, h2d_mod, fake_stream_holder, restore


class TestH2DStagingRing(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in ("ATOM_H2D_ASYNC_RING", "ATOM_H2D_STAGING_RING_SLOTS")
        }
        os.environ["ATOM_H2D_ASYNC_RING"] = "1"
        os.environ["ATOM_H2D_STAGING_RING_SLOTS"] = "8"
        (
            self.envs,
            self.h2d,
            self.stream_holder,
            self._restore_modules,
        ) = _load_h2d_with_fake_cuda()

    def tearDown(self) -> None:
        self._restore_modules()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_unset_env_defaults_to_enabled_8_slots(self) -> None:
        os.environ.pop("ATOM_H2D_ASYNC_RING", None)
        os.environ.pop("ATOM_H2D_STAGING_RING_SLOTS", None)
        self.assertTrue(self.envs.ATOM_H2D_ASYNC_RING)
        self.assertEqual(self.envs.ATOM_H2D_STAGING_RING_SLOTS, 8)
        owner = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        self.assertTrue(owner._async_ring)
        self.assertEqual(owner._ring_depth, 8)

    def test_default_8_slot_ring_and_env_disable(self) -> None:
        owner = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        self.assertTrue(owner._async_ring)
        self.assertEqual(owner._ring_depth, 8)
        self.assertEqual(len(owner._slot_h2d_done), 8)
        self.assertTrue(owner._direct_host.is_pinned())

        # Explicit ring_slots=1 override (used by ModelRunner when pp > 1).
        owner_pp = self.h2d.PublicationOwner("cuda:0", _FakeEvent(), ring_slots=1)
        self.assertFalse(owner_pp._async_ring)
        self.assertEqual(owner_pp._ring_depth, 1)
        self.assertIsNone(owner_pp._slot_h2d_done)
        self.assertIsNone(owner_pp._direct_host)

        os.environ["ATOM_H2D_ASYNC_RING"] = "0"
        owner_off = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        self.assertFalse(owner_off._async_ring)
        self.assertEqual(owner_off._ring_depth, 1)
        self.assertIsNone(owner_off._slot_h2d_done)

        os.environ["ATOM_H2D_ASYNC_RING"] = "1"
        os.environ["ATOM_H2D_STAGING_RING_SLOTS"] = "4"
        owner_4 = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        self.assertTrue(owner_4._async_ring)
        self.assertEqual(owner_4._ring_depth, 4)

    def test_ring_wrap_around_and_non_aliasing_event_gating(self) -> None:
        """Across 24 epochs, consecutive epochs cycle through distinct slots
        (no aliasing), never synchronize `completion` after first begin, and
        synchronize a slot's event ONLY when that slot wraps back around while
        still pending."""
        completion = _FakeEvent()
        owner = self.h2d.PublicationOwner("cuda:0", completion)
        buf = _FakeBuffer((16,), dtype=_INT32)
        binding = owner.bind(buf, "input_ids")

        seen_slots = []
        seen_host_ptrs = []
        for step in range(24):
            # Steps 0..7 fill all 8 slots for the first time (0 syncs).
            # Before step 8, simulate GPU completing steps 0..7 so steps 8..15
            # reuse all 8 slots with 0 syncs, leaving all 8 slots pending.
            # Steps 16..23 wrap back onto pending slots -> each must sync once!
            if step == 8:
                for ev in owner._slot_h2d_done:
                    ev.pending = False
            owner.begin()
            seen_slots.append(owner._ring_idx)

            payload = bytes([(step + 1) & 0xFF] * 64)
            buf.cpu._buf[:] = payload
            binding.copy_to_gpu(16)
            owner.finish()

            # Verify destination got exact bytes and fixed GPU destination pointer.
            self.assertEqual(bytes(buf.gpu._buf), payload)
            last_src, src_ptr, non_blocking = buf.gpu.copy_sources[-1]
            self.assertTrue(non_blocking)
            self.assertTrue(last_src.is_pinned())
            seen_host_ptrs.append(src_ptr)

        # Exact modulo-8 rotation across all 24 epochs.
        self.assertEqual(seen_slots, [(i + 1) % 8 for i in range(24)])
        # Any 8 consecutive epochs use 8 completely distinct pinned host buffers.
        for start in range(0, 24, 8):
            self.assertEqual(len(set(seen_host_ptrs[start : start + 8])), 8)
        # Steps 0..15 had 0 syncs; steps 16..23 wrapped onto pending slots -> 8 syncs.
        self.assertEqual(sum(ev.sync_calls for ev in owner._slot_h2d_done), 8)
        # Steady-state begin() never stalled on `completion` (only recorded in finish).
        self.assertEqual(completion.sync_calls, 0)
        self.assertEqual(len(completion.record_calls), 24)

    def test_direct_bounce_alignment_and_oversize_fallback(self) -> None:
        owner = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        owner._direct_cap = 64  # small cap to exercise alignment & overflow
        a = _FakeBuffer((3,), dtype=_INT32)  # 12 bytes -> padded to 16
        b = _FakeBuffer((4,), dtype=_INT32)  # 16 bytes -> starts at offset 16
        big = _FakeBuffer((32,), dtype=_INT32)  # 128 bytes -> exceeds cap
        ba = owner.bind(a, "a")
        bb = owner.bind(b, "b")
        bbig = owner.bind(big, "big")

        owner.begin()
        a.cpu._buf[:] = b"\x11" * 12
        b.cpu._buf[:] = b"\x22" * 16
        big.cpu._buf[:] = b"\x33" * 128

        ba.copy_to_gpu(3)
        self.assertEqual(owner._direct_off, 12)
        bb.copy_to_gpu(4)
        # Second copy was 16-byte aligned: offset 16 + 16 = 32.
        self.assertEqual(owner._direct_off, 32)
        self.assertEqual(self.stream_holder["stream"].sync_calls, 0)

        # Oversized direct copy falls back to direct DMA + stream sync,
        # increments direct_fallback_count, and logs a one-time warning.
        with self.assertLogs("atom", level=logging.WARNING) as cm:
            bbig.copy_to_gpu(32)
            # Second fallback increments the counter without repeating the warning.
            bbig.acquire_write(republish_reason="second oversize")
            bbig.copy_to_gpu(32, republish_reason="second oversize")
        self.assertEqual(owner.direct_fallback_count, 2)
        self.assertEqual(len(cm.output), 1)
        self.assertIn("oversize", cm.output[0])
        self.assertEqual(self.stream_holder["stream"].sync_calls, 2)
        self.assertEqual(bytes(big.gpu._buf), b"\x33" * 128)
        owner.finish()

        # Non-contiguous direct copy also falls back and increments the counter.
        nc = _FakeBuffer((4,), dtype=_INT32, contiguous=False)
        owner_nc = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        bnc = owner_nc.bind(nc, "strided")
        owner_nc.begin()
        nc.cpu._buf[:] = b"\x44" * 16
        with self.assertLogs("atom", level=logging.WARNING) as cm_nc:
            bnc.copy_to_gpu(4)
        self.assertEqual(owner_nc.direct_fallback_count, 1)
        self.assertEqual(len(cm_nc.output), 1)
        self.assertIn("non-contiguous", cm_nc.output[0])
        owner_nc.finish()

    def test_wait_sources_advances_slot_without_aliasing(self) -> None:
        owner = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
        buf = _FakeBuffer((8,), dtype=_INT32)
        binding = owner.bind(buf, "x")

        owner.begin()
        first_slot = owner._ring_idx
        buf.cpu._buf[:] = b"\xaa" * 32
        binding.copy_to_gpu(8)
        self.assertTrue(owner._slot_used_h2d)

        # Mid-epoch re-acquire records the old slot and rotates to the next slot.
        binding.acquire_write(republish_reason="postprocess update")
        second_slot = owner._ring_idx
        self.assertEqual(second_slot, (first_slot + 1) % 8)
        self.assertTrue(owner._slot_h2d_done[first_slot].pending)
        buf.cpu._buf[:] = b"\xbb" * 32
        binding.copy_to_gpu(8, republish_reason="postprocess update")
        owner.finish()
        self.assertTrue(owner._slot_h2d_done[second_slot].pending)
        self.assertEqual(bytes(buf.gpu._buf), b"\xbb" * 32)

    def test_cross_stream_ordering_waits_for_completion_event(self) -> None:
        completion = _FakeEvent()
        owner = self.h2d.PublicationOwner("cuda:0", completion)
        buf = _FakeBuffer((4,), dtype=_INT32)
        binding = owner.bind(buf, "x")

        stream_a = _FakeStream(101)
        stream_b = _FakeStream(202)
        self.stream_holder["stream"] = stream_a

        owner.begin()
        binding.copy_to_gpu(4)
        owner.finish()

        # Same stream next epoch: zero cross-stream wait_event calls.
        owner.begin()
        binding.copy_to_gpu(4)
        owner.finish()
        self.assertEqual(stream_a.waited_events, [])

        # Switching to a different stream waits on `completion` on GPU.
        self.stream_holder["stream"] = stream_b
        owner.begin()
        self.assertEqual(stream_b.waited_events, [completion])
        binding.copy_to_gpu(4)
        owner.finish()

    def test_unbound_copy_forces_drain_before_next_epoch_reuse(self) -> None:
        """An unbound GPU CpuGpuBuffer copy during or after an epoch must force
        the next begin() to drain before host writes can race its DMA."""
        completion = _FakeEvent()
        owner = self.h2d.PublicationOwner("cuda:0", completion)
        buf = _FakeBuffer((4,), dtype=_INT32)
        binding = owner.bind(buf, "bound")

        # Epoch 0: all bound -> next begin() does NOT synchronize completion.
        owner.begin()
        binding.copy_to_gpu(4)
        owner.finish()
        self.assertEqual(completion.sync_calls, 0)

        # Epoch 1: an unbound GPU copy happens on the compute stream mid-epoch.
        owner.begin()
        self.assertEqual(completion.sync_calls, 0)
        binding.copy_to_gpu(4)
        self.h2d.notify_unbound_h2d(owner.device)
        owner.finish()

        # Epoch 2 begin() MUST synchronize completion before host writes.
        owner.begin()
        self.assertEqual(completion.sync_calls, 1)
        binding.copy_to_gpu(4)
        owner.finish()

        # Post-finish unbound copy (e.g. commit_tentative) records an extra event
        # that epoch 3 begin() must synchronize.
        self.h2d.notify_unbound_h2d(owner.device)
        self.assertEqual(len(owner._unbound_h2d_events), 1)
        extra_ev = owner._unbound_h2d_events[0]
        self.assertTrue(extra_ev.pending)

        owner.begin()
        self.assertEqual(extra_ev.sync_calls, 1)
        self.assertEqual(owner._unbound_h2d_events, [])
        binding.copy_to_gpu(4)
        owner.finish()

        # Epoch 4: back to all-bound -> zero extra syncs.
        owner.begin()
        self.assertEqual(completion.sync_calls, 2)
        owner.finish()
        owner.begin()
        self.assertEqual(completion.sync_calls, 2)
        owner.finish()

    def test_packed_copy_multi_slot_rotation_uses_distinct_host_arenas(self) -> None:
        """PackedCopy allocates one pinned host arena per ring slot and one
        fixed GPU staging buffer, rotating host slots with owner._ring_idx."""
        saved_triton = {
            k: sys.modules.get(k)
            for k in (
                "triton",
                "triton.language",
                "atom.utils.packed_h2d",
                "atom.utils.block_tables",
            )
        }
        try:
            launched = []

            class _FakeKernel:
                def __getitem__(self, grid):
                    def _run(*args, **kwargs):
                        launched.append((grid, args))
                        return self

                    return _run

            fake_triton = types.ModuleType("triton")
            fake_triton.jit = lambda fn: _FakeKernel()
            fake_tl = types.ModuleType("triton.language")
            fake_tl.constexpr = int
            sys.modules["triton"] = fake_triton
            sys.modules["triton.language"] = fake_tl
            bt_stub = types.ModuleType("atom.utils.block_tables")
            bt_stub.WHOLE_PREFIX_BYTES = 1 << 30
            sys.modules["atom.utils.block_tables"] = bt_stub

            # Equip fake torch with tensor() for PackedCopy.create.
            fake_torch = sys.modules["torch"]
            fake_torch.tensor = lambda data, dtype=_INT64, device="cpu": _FakeTensor(
                (len(data),), dtype=dtype, device=device
            )

            spec = importlib.util.spec_from_file_location(
                "atom.utils.packed_h2d", ROOT / "atom" / "utils" / "packed_h2d.py"
            )
            packed_mod = importlib.util.module_from_spec(spec)
            sys.modules["atom.utils.packed_h2d"] = packed_mod
            spec.loader.exec_module(packed_mod)

            # Use real numpy-backed buffers wrapped with _FakeTensor-like attrs
            # so memoryview / int64 header indexing runs against real bytes.
            class _NpTensor:
                def __init__(self, shape, dtype=np.uint8, device="cpu", pin=False):
                    self._arr = np.zeros(shape, dtype=dtype)
                    self.device = _FakeDevice(device)
                    self._pin = pin
                    self.copy_sources = []

                @property
                def shape(self):
                    return self._arr.shape

                @property
                def ndim(self):
                    return self._arr.ndim

                @property
                def dtype(self):
                    return self._arr.dtype

                def stride(self):
                    return tuple(s // self._arr.itemsize for s in self._arr.strides)

                def element_size(self):
                    return self._arr.itemsize

                def numel(self):
                    return self._arr.size

                def is_contiguous(self):
                    return self._arr.flags.c_contiguous

                def is_pinned(self):
                    return self._pin

                def data_ptr(self):
                    return self._arr.ctypes.data

                def reshape(self, *s):
                    t = _NpTensor.__new__(_NpTensor)
                    t._arr = self._arr.reshape(*s)
                    t.device = self.device
                    t._pin = self._pin
                    t.copy_sources = self.copy_sources
                    return t

                def view(self, dt):
                    np_dt = np.int64 if dt is _INT64 else np.uint8
                    t = _NpTensor.__new__(_NpTensor)
                    t._arr = self._arr.view(np_dt)
                    t.device = self.device
                    t._pin = self._pin
                    t.copy_sources = self.copy_sources
                    return t

                def numpy(self):
                    return self._arr

                def __getitem__(self, key):
                    t = _NpTensor.__new__(_NpTensor)
                    t._arr = self._arr[key]
                    t.device = self.device
                    t._pin = self._pin
                    t.copy_sources = self.copy_sources
                    return t

                def copy_(self, src, non_blocking=False):
                    self.copy_sources.append((src.data_ptr(), non_blocking))
                    self._arr[:] = src._arr
                    return self

            fake_torch.empty = (
                lambda shape, dtype=_UINT8, device="cpu", pin_memory=False: _NpTensor(
                    shape if isinstance(shape, tuple) else (shape,),
                    dtype=np.uint8,
                    device=device,
                    pin=pin_memory,
                )
            )

            class _NpBuffer:
                def __init__(self, n):
                    self.cpu = _NpTensor((n,), dtype=np.int32, device="cpu", pin=True)
                    self.gpu = _NpTensor((n,), dtype=np.int32, device="cuda:0")

            owner = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
            b0 = owner.bind(_NpBuffer(8), "b0")
            b1 = owner.bind(_NpBuffer(8), "b1")
            packed, reason = packed_mod.PackedCopy.create(
                (b0, b1), owner.device, owner=owner
            )
            self.assertIsNone(reason)
            self.assertEqual(packed.ring_depth, 8)
            self.assertEqual(len(packed.hosts), 8)
            self.assertEqual(len({h.data_ptr() for h in packed.hosts}), 8)

            fixed_device_ptr = packed.device.data_ptr()
            dma_src_ptrs = []
            for step in range(16):
                if step == 8:
                    for ev in owner._slot_h2d_done:
                        ev.pending = False
                owner.begin()
                b0.source.numpy()[:4] = step + 1
                b1.source.numpy()[:4] = step + 100
                packed.submit([4, 4])
                owner.finish()
                self.assertEqual(packed.device.data_ptr(), fixed_device_ptr)
                src_ptr, non_blocking = packed.device.copy_sources[-1]
                self.assertTrue(non_blocking)
                dma_src_ptrs.append(src_ptr)

            # First 8 steps hit 8 distinct host arenas; next 8 wrap cleanly.
            self.assertEqual(len(set(dma_src_ptrs[:8])), 8)
            self.assertEqual(dma_src_ptrs[8:16], dma_src_ptrs[:8])

            # Large-capacity group: slot 0 keeps full capacity, secondary slots
            # 1..7 are capped at _RING_SECONDARY_SLOT_BYTES so pinned RAM stays
            # bounded; small steps rotate all 8 slots, oversized steps fall back
            # to slot 0 gated by _slot0_done.
            orig_cap = packed_mod._RING_SECONDARY_SLOT_BYTES
            try:
                packed_mod._RING_SECONDARY_SLOT_BYTES = 128
                owner_big = self.h2d.PublicationOwner("cuda:0", _FakeEvent())
                bb0 = owner_big.bind(_NpBuffer(64), "bb0")
                bb1 = owner_big.bind(_NpBuffer(64), "bb1")
                packed_big, reason_big = packed_mod.PackedCopy.create(
                    (bb0, bb1), owner_big.device, owner=owner_big
                )
                self.assertIsNone(reason_big)
                self.assertTrue(packed_big._capped_ring)
                self.assertEqual(packed_big.slot_capacities[0], packed_big.capacity)
                self.assertEqual(packed_big.slot_capacities[1:], (128,) * 7)
                self.assertIsNotNone(packed_big._slot0_done)

                # Small submits (<= 128 bytes) rotate across all 8 distinct slots.
                small_ptrs = []
                for step in range(8):
                    owner_big.begin()
                    bb0.source.numpy()[:4] = step + 1
                    bb1.source.numpy()[:4] = step + 20
                    packed_big.submit([4, 4])
                    owner_big.finish()
                    src_ptr, _ = packed_big.device.copy_sources[-1]
                    small_ptrs.append(src_ptr)
                self.assertEqual(len(set(small_ptrs)), 8)
                self.assertEqual(packed_big._slot0_done.sync_calls, 0)
                self.assertTrue(packed_big._slot0_done.pending)

                # Next step is slot 1 (owner_big._ring_idx == 1), but [64, 64]
                # needs > 128 bytes -> must borrow slot 0 and sync _slot0_done!
                owner_big.begin()
                self.assertEqual(owner_big._ring_idx, 1)
                bb0.source.numpy()[:64] = 77
                bb1.source.numpy()[:64] = 88
                packed_big.submit([64, 64])
                owner_big.finish()
                self.assertEqual(packed_big._slot0_done.sync_calls, 1)
                self.assertTrue(packed_big._slot0_done.pending)
                oversize_ptr, _ = packed_big.device.copy_sources[-1]
                self.assertEqual(oversize_ptr, packed_big.hosts[0].data_ptr())
            finally:
                packed_mod._RING_SECONDARY_SLOT_BYTES = orig_cap
        finally:
            for k, mod in saved_triton.items():
                if mod is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = mod

    def test_unbound_copy_on_side_stream_records_own_event(self) -> None:
        """An unbound GPU copy issued on a non-owner stream mid-epoch records
        its own event so the next begin() drains it even on a different stream."""
        completion = _FakeEvent()
        owner = self.h2d.PublicationOwner("cuda:0", completion)
        buf = _FakeBuffer((4,), dtype=_INT32)
        binding = owner.bind(buf, "bound")

        owner.begin()
        binding.copy_to_gpu(4)
        side = _FakeStream(999)
        orig = self.stream_holder["stream"]
        self.stream_holder["stream"] = side
        self.h2d.notify_unbound_h2d(owner.device)
        self.stream_holder["stream"] = orig
        self.assertEqual(len(owner._unbound_h2d_events), 1)
        ev = owner._unbound_h2d_events[0]
        self.assertEqual(ev.record_calls, [side])
        owner.finish()

        owner.begin()
        self.assertEqual(ev.sync_calls, 1)
        self.assertEqual(owner._unbound_h2d_events, [])
        owner.finish()


if __name__ == "__main__":
    unittest.main()
