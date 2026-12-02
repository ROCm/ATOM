# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

import sys
import types
from pathlib import Path
from unittest.mock import NonCallableMock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aiter_stub import stubbed_aiter
from conftest import _stand_in_state, _stand_ins_left

from atom import quant_spec


def test_a_stand_in_another_module_left_serves_what_it_lacks(monkeypatch):
    """A test's own stand-in for aiter's parallel_state holds only the
    functions it needs. The stub kept it as it was, so importing any other
    name from it under the stub raised ImportError at collection."""
    stand_in = types.ModuleType("aiter.dist.parallel_state")
    stand_in.get_tp_group = lambda: "tp"
    monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)

    with stubbed_aiter():
        from aiter.dist.parallel_state import get_tp_group, get_world_group

    assert get_tp_group() == "tp" and callable(get_world_group)
    assert sys.modules[stand_in.__name__] is stand_in
    assert not hasattr(stand_in, "get_world_group")


def test_a_lazy_aiter_name_first_read_under_the_stub_is_put_back():
    """`quant_spec.QuantType` keeps what its first read resolved; read under
    the stand-ins, it would serve a mock to every later test."""
    before = quant_spec.QuantType._value
    with stubbed_aiter():
        quant_spec.QuantType._value = None
        quant_spec.QuantType.No  # noqa: B018 - resolves the lazy name
        assert isinstance(quant_spec.QuantType._value, NonCallableMock)
    assert quant_spec.QuantType._value is before


def test_the_leftover_check_sees_a_stand_in_and_an_atom_module_bound_to_one(
    monkeypatch,
):
    """Positive control for conftest's `kernel_stand_ins_stay_in_their_module`:
    what a leaking file would leave is reported, and nothing else is."""
    before = _stand_in_state()
    assert _stand_ins_left(before) == []

    stand_in = types.ModuleType("triton.language")
    bound = types.ModuleType("atom.bound_to_a_stand_in")
    bound.tl = stand_in
    monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)
    monkeypatch.setitem(sys.modules, bound.__name__, bound)
    assert _stand_ins_left(before) == [
        "atom.bound_to_a_stand_in, bound to a stand-in",
        "stand-in triton.language",
    ]
