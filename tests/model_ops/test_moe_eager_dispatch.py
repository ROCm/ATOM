# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The caller returned by `direct_register_custom_op` runs the op's Python
implementation directly in eager mode, and goes through torch.ops wherever a
tracer or a dispatch mode handles the op as an opaque call. FusedMoE.forward
calls moe_forward through such a caller, and the FP8 MoE methods call
rocm_aiter_fused_moe, nested inside it, through another.

Which path ran is read off the profiler: a dispatched op is recorded as an op,
a direct call as a user annotation of the same name. The profiler is not a
dispatch mode, so it does not change the path.

Here the caller runs a CPU op; the MoE ops, registered for CUDA and running
AITER kernels, are checked in tests/gpu/model_ops/test_moe_eager_dispatch.py.
"""

import inspect

import pytest
import torch
from torch.library import Library
from torch.utils._python_dispatch import TorchDispatchMode

from atom.utils.custom_register import direct_register_custom_op, eager_direct_call

_LIB = Library("atom_moe_eager_test", "FRAGMENT")
_PY_CALLS = []


def _scale(x: torch.Tensor, factor: float = 2.0) -> torch.Tensor:
    _PY_CALLS.append(factor)
    return x * factor


def _scale_fake(x: torch.Tensor, factor: float = 2.0) -> torch.Tensor:
    return torch.empty_like(x)


# Without a fake impl, Dynamo traces into the op's Python kernel.
_scale_op = direct_register_custom_op(
    "scale", _scale, [], fake_impl=_scale_fake, target_lib=_LIB, dispatch_key="CPU"
)


class Passthrough(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def _paths(fn, name):
    """`fn()`'s result and how `name` ran: "op" (dispatched through torch.ops)
    and/or "direct" (the user annotation of a direct call)."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        out = fn()
    return out, {
        "direct" if e.is_user_annotation else "op" for e in p.events() if e.name == name
    }


def test_caller_keeps_the_signature_and_registers_once():
    assert inspect.signature(_scale_op) == inspect.signature(_scale)
    again = direct_register_custom_op(
        "scale", _scale, [], target_lib=_LIB, dispatch_key="CPU"
    )
    x = torch.ones(2)
    assert torch.equal(again(x, 3.0), torch.full((2,), 3.0))
    assert torch.equal(torch.ops.atom_moe_eager_test.scale(x), torch.full((2,), 2.0))
    with pytest.raises(TypeError):
        _scale_op(x, 2.0, 1)


def test_caller_runs_directly_in_eager_and_dispatches_otherwise():
    x = torch.arange(4.0)
    name = "atom_moe_eager_test::scale"
    _PY_CALLS.clear()
    out, ran = _paths(lambda: _scale_op(x, factor=3.0), name)
    assert ran == {"direct"} and _PY_CALLS == [3.0]
    assert torch.equal(out, x * 3)

    _PY_CALLS.clear()
    assert torch.equal(_scale_op(x, 3.0), x * 3) and _PY_CALLS == [3.0]

    with Passthrough():
        ref, ran = _paths(lambda: _scale_op(x, factor=3.0), name)
    assert ran == {"op"} and torch.equal(ref, out)


def test_caller_dispatches_for_a_non_tensor_first_argument():
    def first(xs: list[torch.Tensor]) -> torch.Tensor:
        return xs[0].clone()

    caller = direct_register_custom_op(
        "first", first, [], target_lib=_LIB, dispatch_key="CPU"
    )
    out, ran = _paths(lambda: caller([torch.ones(2)]), "atom_moe_eager_test::first")
    assert ran == {"op"} and torch.equal(out, torch.ones(2))


def test_caller_stays_an_op_under_torch_compile():
    targets = []

    def recording_backend(gm, example_inputs):
        targets.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    x = torch.arange(4.0)
    compiled = torch.compile(lambda t: _scale_op(t, 3.0), backend=recording_backend)
    try:
        out = compiled(x)
    finally:
        torch._dynamo.reset()
    assert any("atom_moe_eager_test.scale" in t for t in targets), targets
    assert torch.equal(out, x * 3)


def test_eager_direct_call_only_for_real_eager_tensors():
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.zeros(2)
    assert eager_direct_call(x)
    with Passthrough():
        assert not eager_direct_call(x)
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(x)
        assert not eager_direct_call(fake)
    assert not eager_direct_call(fake)  # a fake tensor outside its mode
