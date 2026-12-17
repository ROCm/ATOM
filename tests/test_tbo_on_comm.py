# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""`tbo_on_comm`: by default a collective a TBO ubatch runs on the comm stream
holds what it returns for the compute stream that reads it (why:
test_tbo_mark_used_on_compute.py); the DP gather / scatter opt out, and the TP
all-reduce, which reduces into compute-stream memory, has nothing to hold.
CPU only: the TBO hooks and `record_stream` are monkeypatched. The compressor
tests import `atom.models.deepseek_v4`, whose AITER kernels probe the GPU arch
at import: `gpu.test_tbo_on_comm`."""

from types import SimpleNamespace

import pytest
import torch
from tbo_on_comm_helpers import logged_tbo

import atom.model_ops.module_dispatch_ops as mdo
import atom.utils.tbo.ubatching as ub


@pytest.fixture
def tbo(monkeypatch):
    """A TBO ubatch whose stream switches and `record_stream` calls are logged."""
    return logged_tbo(monkeypatch)


def test_outside_tbo_it_only_calls(monkeypatch):
    monkeypatch.setattr(ub, "tbo_active", lambda: False)
    t = torch.zeros(2)
    assert ub.tbo_on_comm(lambda x: x, t) is t


def test_every_tensor_returned_is_held_for_the_compute_stream(tbo):
    a, b = torch.zeros(2), torch.ones(3)

    def collective(x):
        tbo.append("collective")
        return a, None, b, x

    out = ub.tbo_on_comm(collective, 7)
    assert out[0] is a and out[2] is b and out[3] == 7
    held = [(id(a), "compute stream"), (id(b), "compute stream")]
    assert tbo == ["comm", "collective", "compute", *held]
    tbo.clear()
    assert ub.tbo_on_comm(lambda: a) is a
    assert tbo == ["comm", "compute", (id(a), "compute stream")]
    # Nested: rows returned with their counts.
    tbo.clear()
    ub.tbo_on_comm(lambda: ((a, b), 3, [3, 5]))
    assert tbo == ["comm", "compute", *held]


def test_without_hold_nothing_is_held(tbo):
    a = torch.zeros(2)
    assert ub.tbo_on_comm(lambda x: x, a, hold=False) is a
    assert tbo == ["comm", "compute"]


@pytest.fixture
def tp_all_reduce(tbo, monkeypatch):
    """`tbo_all_reduce` in an overlapping ubatch, its communicator's calls and
    every `torch.empty_like` logged into `tbo`."""
    monkeypatch.setenv("ATOM_TBO_TP_AR_MODE", "overlap")
    monkeypatch.setattr(ub, "tbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(ub, "tbo_get_comm_stream", lambda: "comm stream")
    empty_like = torch.empty_like

    def logged_empty_like(t, **kwargs):
        out = empty_like(t, **kwargs)
        tbo.append(("alloc", id(out)))
        return out

    def all_reduce(x, out_tensor, stream):
        tbo.append(("all_reduce", id(out_tensor), stream))
        out_tensor.copy_(4 * x)

    comm = SimpleNamespace(all_reduce=all_reduce, disabled=False)
    monkeypatch.setattr(ub, "tbo_get_ubatch_tp_comm", lambda i: comm)
    monkeypatch.setattr(torch, "empty_like", logged_empty_like)
    return SimpleNamespace(op=mdo.tbo_all_reduce, comm=comm)


def test_tp_all_reduce_reduces_into_compute_stream_memory(tbo, tp_all_reduce):
    """Allocated on the comm stream and not held, the output could be given to
    the partner's next hand-off while this ubatch still reads it; held, it
    faulted V4-Pro TBO (HSA_STATUS_ERROR_OUT_OF_RESOURCES). Allocated on the
    compute stream before the hand-off instead, it needs no hold."""
    out = tp_all_reduce.op(torch.ones(3))
    assert out.tolist() == [4.0, 4.0, 4.0]
    assert tbo == [
        ("alloc", id(out)),
        "comm",
        ("all_reduce", id(out), "comm stream"),
        "compute",
    ]


def test_tp_all_reduce_refuses_a_disabled_communicator(tbo, tp_all_reduce):
    # A disabled pynccl communicator returns without writing `out_tensor`.
    tp_all_reduce.comm.disabled = True
    with pytest.raises(RuntimeError, match="ATOM_TBO_TP_AR_MODE=inline"):
        tp_all_reduce.op(torch.ones(3))
    assert tbo == []


def test_only_tp_and_dp_collectives_opt_out_of_the_hold():
    """The PCP gathers (MoE split pass, V4 compressor inputs, extend K) keep
    the hold: without it the PCP+TBO extend K was overwritten."""
    import pathlib

    import atom

    root = pathlib.Path(atom.__file__).parent
    opt_outs = {
        str(p.relative_to(root)): p.read_text().count("hold=False")
        for p in root.rglob("*.py")
        if "hold=False" in p.read_text()
    }
    assert opt_outs == {
        "model_ops/module_dispatch_ops.py": 1,  # TP all-reduce: nothing to hold
        "model_ops/moe.py": 3,  # DP gather, reduce_scatterv, unpadded RS
        "utils/tbo/ubatching.py": 1,  # the docstring
    }, opt_outs


def test_comm_phase_primitives_are_private():
    """A comm phase written out by hand -- yield, collective, switch back --
    skips the hold: the PCP+TBO extend K was overwritten that way. So the
    switch into a comm phase and the hold are not exported, and only MoRI
    reaches the switch: its dispatch / combine return views of its own
    buffers, which the caching allocator never hands out."""
    import pathlib

    import atom
    import atom.utils.tbo as tbo_pkg

    for name in ("yield_and_switch_from_compute_to_comm", "mark_used_on_compute"):
        assert not hasattr(tbo_pkg, f"tbo_{name}"), name
        assert not hasattr(tbo_pkg, f"_tbo_{name}"), name
        assert not hasattr(ub, f"tbo_{name}"), name
    root = pathlib.Path(atom.__file__).parent
    users = {
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if "_tbo_yield_and_switch_from_compute_to_comm" in p.read_text()
    }
    assert users == {
        "utils/tbo/ubatching.py",
        "model_ops/fused_moe/mori_prepare_finalize.py",
    }, users
