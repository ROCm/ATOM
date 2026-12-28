# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi hook's host-side glue (``ATOM_DSV41_MONO_HI``) that loads a module with Triton kernels, without a
GPU: the device-side advance in the Triton interpreter, the device round's predicate, and the flag's guard (no ``hi``
import without it, the hook's Triton modules included). The device round in forward order and the post-verify are in
tests/gpu/test_deepseek_v41_mono_hi_host.py, which also holds the batch stand-in both halves use; the rest of the hook's host glue is in tests/test_deepseek_v41_mono_hi_host.py.
"""

import ast
import re
import sys
from types import SimpleNamespace

import pytest
import torch
from gpu.test_deepseek_v41_mono_hi_host import _batch
from test_deepseek_v41_mono_hi_host import MONO, _load, _src


@pytest.fixture(scope="module")
def dr():
    return _load("device_round")


# ---------------------------------------------------------------- the device round


@pytest.mark.parametrize("dt", [torch.int64, torch.int32])
def test_advance_kernel(dr, dt):
    """start + 1 + accepted + i for every accepted count 0..5, nothing past the rows, accepted read off the verdict's
    anchor row (request b's: b x rows + accepted); at B requests each request from its own start and anchor.
    """
    for acc in range(6):
        pos = torch.full((8,), -7, dtype=dt)
        start = torch.tensor([1234], dtype=torch.int32)
        verdict = torch.tensor([[acc], [5 - acc], [acc]], dtype=torch.int32)
        dr.advance(pos, start, verdict[2], 6)
        assert pos.tolist() == [1235 + acc + i for i in range(6)] + [-7, -7]
    for nb in (2, 3, 4):
        pos = torch.full((nb * 6 + 2,), -7, dtype=dt)
        start = torch.tensor([100 * (b + 1) for b in range(4)], dtype=torch.int32)
        acc = [(b * 2 + 1) % 6 for b in range(nb)]
        anchors = [b * 6 + a for b, a in enumerate(acc)]
        verdict = torch.tensor([acc, [5 - a for a in acc], anchors], dtype=torch.int32)
        dr.advance(pos, start, verdict[2], 6, nb)
        want = [100 * (b + 1) + 1 + acc[b] + i for b in range(nb) for i in range(6)]
        assert pos.tolist() == want + [-7, -7]


def test_device_round_predicate(dr):
    hook = SimpleNamespace(
        lean_host=True, runs_every_layer=True, served_widths={6}, split={6: (1, 6)}
    )
    st = SimpleNamespace(
        ready=(7,)
    )  # the requests (in order) whose served step left the verdict
    assert dr.device_round_step(st, _batch(), 6, hook)
    cases = {
        "no verdict": (SimpleNamespace(ready=None), _batch(), 6, hook),
        "other request": (st, _batch(req=8), 6, hook),
        "two requests": (st, _batch(total_seqs_num=2, req_ids=[7, 8]), 6, hook),
        "prefill in it": (st, _batch(total_seqs_num_prefill=1), 6, hook),
        "dummy": (st, _batch(is_dummy_run=True), 6, hook),
        "shrunk bucket": (st, _batch(num_spec_step=2), 3, hook),
        "width not served": (
            st,
            _batch(),
            6,
            SimpleNamespace(**{**vars(hook), "served_widths": {4}}),
        ),
        "lean off": (
            st,
            _batch(),
            6,
            SimpleNamespace(**{**vars(hook), "lean_host": False}),
        ),
        "image rows": (st, _batch(multimodal_data={7: {}}), 6, hook),
        "no hook": (st, _batch(), 6, None),
    }
    assert [k for k, args in cases.items() if dr.device_round_step(*args)] == []
    # B requests: the same requests, in the same order, after their served verdict
    hook = SimpleNamespace(
        lean_host=True,
        runs_every_layer=True,
        served_widths={6, 12, 24},
        split={6: (1, 6), 12: (2, 6), 24: (4, 6)},
    )

    def batch(reqs=(7, 8), **over):
        return _batch(**{"total_seqs_num": len(reqs), "req_ids": list(reqs), **over})

    st = SimpleNamespace(ready=(7, 8))
    assert dr.device_round_step(st, batch(), 6, hook)
    assert dr.device_round_step(
        SimpleNamespace(ready=(7, 8, 9, 10)), batch((7, 8, 9, 10)), 6, hook
    )
    cases = {
        "reordered": (st, batch((8, 7)), 6, hook),
        "one left": (st, batch((7,)), 6, hook),
        "one joined": (st, batch((7, 8, 9)), 6, hook),
        "other requests": (st, batch((7, 9)), 6, hook),
        "width not served": (
            st,
            batch(),
            6,
            SimpleNamespace(**{**vars(hook), "served_widths": {6}}),
        ),
        "not the batch split": (
            st,
            batch(),
            6,
            SimpleNamespace(**{**vars(hook), "split": {12: (1, 12)}}),
        ),
        "shrunk bucket": (st, batch(num_spec_step=2), 3, hook),
    }
    assert [k for k, args in cases.items() if dr.device_round_step(*args)] == []


@pytest.mark.parametrize("launch_advances", [True, False, None])
def test_laid_out_skips_the_advance_the_launch_does(dr, monkeypatch, launch_advances):
    """A device-round step's ``laid_out`` counts the step either way, but runs the Triton advance only when the model's
    own launch does not (``in_launch`` True: it advances the positions itself; False or not given: the old path).
    """
    calls, asked = [], []
    monkeypatch.setattr(dr, "advance", lambda *a: calls.append(a))
    anchors = object()
    drnd = dr.DeviceRound(SimpleNamespace(pos="pos"))
    drnd.state.on, drnd.state.advance_from = True, anchors
    drnd.state.cur_req = (7,)
    step = SimpleNamespace(
        slots=torch.zeros(1, dtype=torch.int32), running_tokens=6, positions="positions"
    )
    metadata = SimpleNamespace(step=step, served_by_round=dr.RoundService.DEVICE)

    def in_launch(got, requests):
        asked.append((got, requests))
        return launch_advances

    drnd.laid_out(metadata, None if launch_advances is None else in_launch)
    assert drnd.state.steps == 1
    assert not drnd.state.on
    if launch_advances is None:
        assert asked == []
    else:
        assert asked == [(anchors, 1)]
    if launch_advances:
        assert calls == []
    else:
        assert calls == [("positions", "pos", anchors, 6, 1)]


# ---------------------------------------------------------------- the flag's guard


def test_the_gate_decides_before_any_hi_import():
    """``dispatch`` imports the gate (``hi_gate``: configuration, environment and device properties only) and reaches
    the hook only through the gate's yes (a lazy import of ``hi_dispatch``); the hook's modules import nothing of the
    hi runtime (``mono.hi``) at module level, and importing them loads none of it."""
    hi = re.compile(r"(^|[.:])hi(_|\.|$)")
    tree = ast.parse((MONO / "dispatch.py").read_text())
    top = {
        (n.module or "") + ":" + a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
    assert [t for t in top if hi.search(t)] == ["atom.models.deepseek_v41.mono:hi_gate"]
    lazy = [
        n.module
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.col_offset and hi.search(n.module or "")
    ]
    assert lazy == ["atom.models.deepseek_v41.mono.hi_dispatch"]
    gate = ast.parse((MONO / "hi_gate.py").read_text())
    mods = {
        (n.module if isinstance(n, ast.ImportFrom) else a.name)
        for n in gate.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }
    assert mods <= {
        "__future__",
        "importlib.util",
        "logging",
        "torch",
        "atom.utils",
    }, mods
    for name in (
        "hi_runner",
        "hi_bridge",
        "hi_dispatch",
        "device_round",
        "post_verify",
        "lean_host",
        "hi_weights",
        "round/__init__",
        "hi_plan",
        "hi_compose",
        "hi_bands",
    ):
        tree = ast.parse(_src(name).read_text())
        for n in tree.body:
            if isinstance(n, ast.ImportFrom):
                assert ".mono.hi." not in (n.module or "") + ".", (name, n.module)
    before = set(sys.modules)
    from atom.models.deepseek_v41.mono import hi_compose, hi_gate  # noqa: F401
    from atom.models.deepseek_v41.mono.round import HiRound  # noqa: F401

    assert not [m for m in set(sys.modules) - before if ".mono.hi." in m + "."]
    from atom.models.deepseek_v41.mono import hi_bridge, hi_runner  # noqa: F401

    assert not [m for m in set(sys.modules) - before if ".mono.hi." in m + "."]
