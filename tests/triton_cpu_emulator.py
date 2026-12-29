# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Run the Python body of simple ``@triton.jit`` kernels on the CPU with torch.

A CPU host has no Triton compiler, so the kernels of a module cannot be launched
there.  This interpreter stands in for ``triton`` / ``triton.language`` for the
small set of operations the kernels it is used on call, so a test can launch the
production kernel source -- address arithmetic, scales, masks, rounding, loop
bounds -- and compare what it writes with an independent reference.

What it is not: it does not compile anything, so it knows nothing of register
allocation, vector width, instruction selection or the hardware's rounding of a
transcendental; every program of a launch runs one after another, so races are
not modelled.  It follows Triton's integer semantics where they differ from
Python's: ``//`` and ``%`` on integer tensors truncate toward zero like C.
Anything it does not implement raises, rather than guessing.

    emulate(module, "_kernel_a", "_kernel_b")   # in a test, via monkeypatch

rebinds ``tl`` and ``triton`` in the module and makes the named kernels
launchable as ``kernel[grid](*args)``.  Tensors passed to a launch become
pointers into their whole storage (so strided views address the rows around
them as on a GPU), and a load or store outside the storage raises ``IndexError``.
"""

import inspect
import itertools
from types import SimpleNamespace

import torch

_LAUNCH_OPTIONS = frozenset(
    {
        "num_warps",
        "num_stages",
        "num_ctas",
        "waves_per_eu",
        "enable_fp_fusion",
        "maxnreg",
        "matrix_instr_nonkdim",
        "kpack",
    }
)

_program_id = [0, 0, 0]
# Tensors whose raw addresses a kernel may turn into pointers (`addressable`).
_addressable = []


class Dtype:
    """A ``tl`` dtype: wraps the torch dtype that holds its values."""

    def __init__(self, name, torch_dtype, fp8=False):
        self.name = name
        self.torch = torch_dtype
        self._fp8 = fp8

    def is_fp8(self):
        return self._fp8

    def __repr__(self):
        return f"tl.{self.name}"


float32 = Dtype("float32", torch.float32)
bfloat16 = Dtype("bfloat16", torch.bfloat16)
float16 = Dtype("float16", torch.float16)
int1 = Dtype("int1", torch.bool)
int8 = Dtype("int8", torch.int8)
int32 = Dtype("int32", torch.int32)
int64 = Dtype("int64", torch.int64)
uint8 = Dtype("uint8", torch.uint8)
uint16 = Dtype("uint16", torch.uint16)
float8e4nv = Dtype("float8e4nv", torch.float8_e4m3fn, fp8=True)

_BY_TORCH = {
    d.torch: d
    for d in (
        float32,
        bfloat16,
        float16,
        int1,
        int8,
        int32,
        int64,
        uint8,
        uint16,
        float8e4nv,
    )
}


class Tensor(torch.Tensor):
    """A value of a kernel: ``.to(tl_dtype, bitcast=...)`` and C integer division."""

    def to(self, dtype=None, *args, bitcast=False, **kwargs):
        if isinstance(dtype, Dtype):
            if bitcast:
                return self.view(dtype.torch)
            if dtype.is_fp8():
                return _wrap(_fp8_codes(self).view(dtype.torch))
            return super().to(dtype.torch)
        if bitcast:
            raise TypeError("bitcast needs a tl dtype")
        if isinstance(dtype, PointerType):
            return Pointer.at(self, dtype.element_ty)
        return super().to(dtype, *args, **kwargs)

    @staticmethod
    def _integer_division(a, b):
        return not (
            torch.as_tensor(a).is_floating_point()
            or torch.as_tensor(b).is_floating_point()
        )

    def __floordiv__(self, other):
        if self._integer_division(self, other):
            return _wrap(torch.div(self, other, rounding_mode="trunc"))
        return super().__floordiv__(other)

    def __rfloordiv__(self, other):
        if self._integer_division(other, self):
            return _wrap(torch.div(torch.as_tensor(other), self, rounding_mode="trunc"))
        return super().__rfloordiv__(other)

    def __mod__(self, other):
        if self._integer_division(self, other):
            return _wrap(torch.fmod(self, other))
        return super().__mod__(other)

    def __rmod__(self, other):
        if self._integer_division(other, self):
            return _wrap(torch.fmod(torch.as_tensor(other), self))
        return super().__rmod__(other)


def _fp8_codes(value):
    """E4M3FN byte codes of ``value`` as the GPU's convert gives them: nearest, ties to
    even, and past the rounding limit of 464 (and for an infinity) the NaN code.  torch's
    CPU cast saturates at 448 instead, which would hide a missing clamp."""
    x = torch.as_tensor(value).to(torch.float32)
    codes = x.to(torch.float8_e4m3fn).view(torch.uint8)
    nan = torch.where(torch.signbit(x), 0xFF, 0x7F).to(torch.uint8)
    return torch.where(x.abs() > 464.0, nan, codes)


def _wrap(value):
    return torch.as_tensor(value).as_subclass(Tensor)


def _tensor(value):
    return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)


class PointerType:
    def __init__(self, element_ty):
        self.element_ty = element_ty


class Pointer:
    """``base + offsets`` into the flat storage ``raw`` (elements of ``element_ty``)."""

    def __init__(self, raw, element_ty, offsets=0):
        self.raw = raw  # 1-D, uint8 for fp8 and bytes, else the element dtype
        self.element_ty = element_ty
        self.offsets = offsets

    @classmethod
    def of(cls, tensor):
        """A pointer at element 0 of ``tensor`` that can reach its whole storage."""
        storage = tensor.untyped_storage()
        count = storage.nbytes() // tensor.element_size()
        raw = torch.empty(0, dtype=tensor.dtype).set_(storage, 0, (count,), (1,))
        element_ty = _BY_TORCH[tensor.dtype]
        if element_ty.is_fp8():
            raw = raw.view(torch.uint8)
        return cls(raw, element_ty, tensor.storage_offset())

    @classmethod
    def at(cls, addresses, element_ty):
        """A pointer from integer byte addresses into an `addressable` tensor."""
        first = int(addresses.flatten()[0])
        for tensor in _addressable:
            raw = tensor.view(torch.uint8)
            offsets = addresses - raw.data_ptr()
            if 0 <= first - raw.data_ptr() < raw.numel():
                return cls(raw, uint8, offsets).to(PointerType(element_ty))
        raise IndexError(f"address {first:#x} is in no addressable tensor")

    @property
    def type(self):
        return PointerType(self.element_ty)

    def __add__(self, offsets):
        if isinstance(offsets, Pointer):
            raise TypeError("pointer + pointer")
        return Pointer(self.raw, self.element_ty, self.offsets + offsets)

    __radd__ = __add__

    def to(self, ptype):
        """Reinterpret the pointee (``ptr.to(tl.pointer_type(tl.float32))``)."""
        new = ptype.element_ty
        old_size = self.raw.element_size()
        new_size = new.torch.itemsize
        raw = (
            self.raw.view(torch.uint8).view(new.torch) if old_size != new_size else None
        )
        if raw is None:
            raw = self.raw
        byte_offsets = _tensor(self.offsets) * old_size
        if bool((byte_offsets % new_size != 0).any()):
            raise ValueError("misaligned pointer reinterpretation")
        return Pointer(raw, new, byte_offsets // new_size)


def _broadcast_access(ptr, mask, value=None):
    offsets = _tensor(ptr.offsets).to(torch.int64)
    parts = [offsets] + ([] if mask is None else [_tensor(mask)])
    if value is not None:
        parts.append(value)
    parts = torch.broadcast_tensors(*parts)
    return parts


def _check_bounds(ptr, offsets):
    if offsets.numel() and bool(((offsets < 0) | (offsets >= ptr.raw.numel())).any()):
        bad = offsets[(offsets < 0) | (offsets >= ptr.raw.numel())]
        raise IndexError(
            f"access outside the storage: offset {int(bad.flatten()[0])}, "
            f"storage holds {ptr.raw.numel()} elements"
        )


def load(ptr, mask=None, other=None):
    offsets, *rest = _broadcast_access(ptr, mask)
    if mask is None:
        _check_bounds(ptr, offsets)
        out = ptr.raw[offsets]
    else:
        live = rest[0].to(torch.bool)
        _check_bounds(ptr, offsets[live])
        out = ptr.raw[torch.where(live, offsets, torch.zeros_like(offsets))]
        fill = torch.zeros((), dtype=out.dtype) if other is None else _tensor(other)
        if ptr.element_ty.is_fp8():
            fill = _fp8_codes(fill)
        out = torch.where(live, out, fill.to(out.dtype))
    if ptr.element_ty.is_fp8():
        out = out.view(torch.float8_e4m3fn)
    return _wrap(out)


def store(ptr, value, mask=None):
    value = _tensor(value)
    if ptr.element_ty.is_fp8():
        if value.dtype != torch.uint8:
            value = _fp8_codes(value)
    elif value.dtype != ptr.raw.dtype:
        value = value.to(ptr.raw.dtype)
    offsets, *rest = _broadcast_access(ptr, mask, value)
    value = rest[-1]
    if mask is not None:
        live = rest[0].to(torch.bool)
        offsets, value = offsets[live], value[live]
    _check_bounds(ptr, offsets)
    ptr.raw[offsets.reshape(-1)] = value.reshape(-1)


def program_id(axis):
    return _wrap(torch.tensor(_program_id[axis], dtype=torch.int32))


def arange(start, end):
    return _wrap(torch.arange(start, end, dtype=torch.int32))


def zeros(shape, dtype):
    return _wrap(torch.zeros(tuple(shape), dtype=dtype.torch))


def zeros_like(x):
    return _wrap(torch.zeros_like(x))


def full(shape, value, dtype):
    return _wrap(torch.full(tuple(shape), _tensor(value).item(), dtype=dtype.torch))


def reshape(x, shape):
    return _wrap(torch.reshape(x, tuple(shape)))


def where(condition, a, b):
    # a condition from a Python scalar (a loop that never ran leaves its carried value
    # one) selects between whole operands, which torch.where takes as tensors only
    return _wrap(torch.where(_tensor(condition), a, b))


def maximum(a, b):
    return _wrap(torch.maximum(_tensor(a), _tensor(b)))


def minimum(a, b):
    return _wrap(torch.minimum(_tensor(a), _tensor(b)))


def _abs(x):
    return _wrap(torch.abs(x))


def clamp(x, lo, hi):
    return _wrap(torch.clamp(x, lo, hi))


def div_rn(a, b):
    """Division rounded to nearest even: torch's float32 ``/`` is IEEE."""
    return _wrap(torch.div(_tensor(a), _tensor(b)))


def _sum(x, axis=None):
    x = _tensor(x)
    if axis is None:
        return _wrap(torch.sum(x, dtype=x.dtype))
    return _wrap(torch.sum(x, dim=axis, dtype=x.dtype))


def _max(x, axis=None):
    x = _tensor(x)
    return _wrap(torch.amax(x) if axis is None else torch.amax(x, dim=axis))


def sigmoid(x):
    return _wrap(torch.sigmoid(_tensor(x)))


def exp(x):
    return _wrap(torch.exp(_tensor(x)))


math = SimpleNamespace(
    rsqrt=lambda x: _wrap(torch.rsqrt(_tensor(x))),
    exp2=lambda x: _wrap(torch.exp2(_tensor(x))),
    exp=exp,
)


class constexpr:  # annotation only
    def __init__(self, value=None):
        self.value = value


def pointer_type(element_ty):
    return PointerType(element_ty)


static_range = range

tl = SimpleNamespace(
    **{
        name: value
        for name, value in dict(globals()).items()
        if name
        in [
            "float32",
            "bfloat16",
            "float16",
            "int1",
            "int8",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "float8e4nv",
            "program_id",
            "arange",
            "zeros",
            "zeros_like",
            "full",
            "reshape",
            "where",
            "maximum",
            "minimum",
            "clamp",
            "div_rn",
            "sigmoid",
            "exp",
            "math",
            "constexpr",
            "pointer_type",
            "static_range",
            "load",
            "store",
        ]
    },
    abs=_abs,  # the tl names that shadow builtins
    sum=_sum,
    max=_max,
)


def _cdiv(a, b):
    return -(-a // b)


def _next_power_of_2(n):
    return 1 << (int(n) - 1).bit_length() if n > 1 else 1


triton = SimpleNamespace(
    next_power_of_2=_next_power_of_2,
    cdiv=_cdiv,
)


class Kernel:
    """A kernel function: callable from another kernel, launched as ``kernel[grid](...)``."""

    def __init__(self, fn):
        self.fn = getattr(fn, "fn", fn)  # unwrap a real triton JITFunction
        self._signature = inspect.signature(self.fn)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs = {
                k: v
                for k, v in kwargs.items()
                if not (k in _LAUNCH_OPTIONS and k not in self._signature.parameters)
            }
            args = [Pointer.of(a) if isinstance(a, torch.Tensor) else a for a in args]
            kwargs = {
                k: Pointer.of(v) if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            }
            self._signature.bind(*args, **kwargs)  # the call a real launch would make
            grid_dims = tuple(int(g) for g in grid) + (1,) * (3 - len(grid))
            try:
                for pid in itertools.product(*(range(g) for g in grid_dims)):
                    _program_id[:] = pid
                    self.fn(*args, **kwargs)
            finally:
                _program_id[:] = [0, 0, 0]

        return launch


def addressable(monkeypatch, *tensors):
    """Let kernels build pointers from the raw addresses of 1-D ``tensors``."""
    monkeypatch.setitem(globals(), "_addressable", list(tensors))


def emulate(monkeypatch, module, *kernels):
    """Run ``module``'s kernels on the interpreter for the length of the test.

    ``kernels`` names the functions a test launches as ``kernel[grid](...)``; the
    helpers they call stay plain functions (a real ``triton.jit`` object is
    unwrapped to its Python function)."""
    monkeypatch.setattr(module, "tl", tl, raising=False)
    monkeypatch.setattr(module, "triton", triton, raising=False)
    for name, value in list(vars(module).items()):
        if type(value).__name__ == "JITFunction":
            monkeypatch.setattr(module, name, value.fn)
    for name in kernels:
        monkeypatch.setattr(module, name, Kernel(getattr(module, name)))
