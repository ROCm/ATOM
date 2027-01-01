# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi hook's host-side glue (``ATOM_DSV41_MONO_HI``), on stand-ins for ATOM's runner, token processor,
sampler, metadata builder, cache and proposer: no GPU, no hi, no aiter, no Triton. The parts that load a module with
Triton kernels (the device round, the post-verify, the flag's guard) are in
tests/compile_only/test_deepseek_v41_mono_hi_host.py where they launch nothing and
tests/gpu/test_deepseek_v41_mono_hi_host.py where they do; both import ``MONO``, ``_src``, ``_load`` and
``_ServingHook`` from here.

- the step's routing decision (``HiRound.service``: ``AttentionMetaData.served_by_round``), a served step's sampling
  rows for the verify head, and the lean host prep's predicate (``lean_host``);
- ATOM's Engram staging on served steps (``EngramStep.served_by_round``).
"""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from aiter_stub import atom_without_aiter

MONO = Path(__file__).resolve().parents[1] / "atom/models/deepseek_v41/mono"


def _src(name: str) -> Path:
    """``mono/<name>.py`` or, the round's host work, ``mono/round/<name>.py``."""
    return (
        MONO / f"{name}.py"
        if (MONO / f"{name}.py").exists()
        else MONO / "round" / f"{name}.py"
    )


def _load(name: str):
    """``mono/<name>.py`` loaded by path, its Triton kernels in the interpreter (no GPU)."""
    old = os.environ.get("TRITON_INTERPRET")
    os.environ["TRITON_INTERPRET"] = "1"
    try:
        spec = importlib.util.spec_from_file_location(f"_hi_host_{name}", _src(name))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if old is None:
            os.environ.pop("TRITON_INTERPRET")
        else:
            os.environ["TRITON_INTERPRET"] = old
    return module


@pytest.fixture(scope="module")
def lh():
    return _load("lean_host")


# ---------------------------------------------------------------- lean host prep


def _lean_world():
    span = SimpleNamespace(request_id=7, length=6)
    hook = SimpleNamespace(
        runs_every_layer=True,
        served_widths={6},
        lean_host=False,
        lean_steps=0,
        plan={},
    )
    batch = SimpleNamespace(is_dummy_run=False, multimodal_data={})
    base = {
        "hook": hook,
        "batch": batch,
        "spans": (span,),
        "running_bs": 1,
        "running_tokens": 6,
        "max_q_len": 6,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
    }
    return span, hook, base


def test_lean_predicate_takes_a_served_one_request_verify_only(lh):
    span, hook, base = _lean_world()
    assert lh.lean_step(**base)
    cases = {
        "no hook": {"hook": None},
        "not every layer": {
            "hook": SimpleNamespace(**{**vars(hook), "runs_every_layer": False})
        },
        "width never served": {
            "hook": SimpleNamespace(**{**vars(hook), "served_widths": {4}})
        },
        "dummy": {"batch": SimpleNamespace(is_dummy_run=True, multimodal_data={})},
        "prefill": {"is_prefill": True},
        "not a verify": {"tentative": False},
        "recomputed rows": {"resumes": [3]},
        "two requests": {
            "running_bs": 2,
            "running_tokens": 12,
            "spans": (span, SimpleNamespace(request_id=8, length=6)),
        },
        "padded bs": {"running_bs": 2},
        "no q bucket": {"max_q_len": None},
        "width != bucket": {"running_tokens": 8},
        "other bucket": {"max_q_len": 3, "running_tokens": 3},
        "span longer than bucket": {
            "spans": (SimpleNamespace(request_id=7, length=7),)
        },
        "image rows": {
            "batch": SimpleNamespace(
                is_dummy_run=False, multimodal_data={7: {"embedding_spans": [(0, 4)]}}
            )
        },
    }
    assert [k for k, over in cases.items() if lh.lean_step(**{**base, **over})] == []
    # a shorter verify of the same request in the served bucket stays lean (the bucket is the graph that replays)
    assert lh.lean_step(**{**base, "spans": (SimpleNamespace(request_id=7, length=3),)})


def test_lean_predicate_at_batch_widths_and_the_ragged_guard(lh):
    sp = [SimpleNamespace(request_id=i, length=6) for i in range(4)]
    hook = SimpleNamespace(
        runs_every_layer=True,
        served_widths={6, 12, 24},
        lean_host=False,
        lean_steps=0,
        plan={},
        split={6: (1, 6), 12: (2, 6), 24: (4, 6)},
        bmax=4,
    )
    batch = SimpleNamespace(is_dummy_run=False, multimodal_data={})
    base = {
        "hook": hook,
        "batch": batch,
        "spans": tuple(sp[:2]),
        "running_bs": 2,
        "running_tokens": 12,
        "max_q_len": 6,
        "tentative": True,
        "is_prefill": False,
        "resumes": None,
    }
    assert lh.lean_step(**base)
    assert lh.lean_step(
        **{**base, "spans": tuple(sp), "running_bs": 4, "running_tokens": 24}
    )
    assert lh.lean_step(
        **{**base, "spans": sp[:1], "running_bs": 1, "running_tokens": 6}
    )
    cases = {
        "three requests (width not served)": {
            "spans": tuple(sp[:3]),
            "running_bs": 3,
            "running_tokens": 18,
        },
        "ragged": {"spans": (sp[0], SimpleNamespace(request_id=1, length=3))},
        "padded batch": {"spans": tuple(sp[:1])},
        "other bucket": {"max_q_len": 3, "running_tokens": 6},
        "batch width never served": {
            "hook": SimpleNamespace(**{**vars(hook), "served_widths": {6}})
        },
        "prefill": {"is_prefill": True},
        "image rows": {
            "batch": SimpleNamespace(is_dummy_run=False, multimodal_data={1: {"x": 1}})
        },
    }
    assert [k for k, over in cases.items() if lh.lean_step(**{**base, **over})] == []
    wrong = []
    for spans, width, q, want in (
        ((6, 6), 12, 6, False),
        ((6, 3), 12, 6, False),
        ((3, 6), 12, 6, True),
        ((6, 7), 12, 6, True),
        ((3,), 6, 6, False),
        ((6, 6), 12, 12, False),
    ):
        try:
            lh.check_batch_layout(
                hook, [SimpleNamespace(length=x) for x in spans], width, q
            )
            raised = False
        except RuntimeError:
            raised = True
        if raised != want:
            wrong.append((spans, width, q))
    assert wrong == []


class _ServingHook(SimpleNamespace):
    """The hook's surface ``HiRound.service`` reads (``HiLayers.serves_width``: a width of ``split`` at its bucket)."""

    def serves_width(self, rows, max_q_len):
        split = self.split.get(rows)
        return split is not None and int(max_q_len or 0) == split[1]


def test_service_is_the_steps_one_routing_decision():
    """``HiRound.service``: the step's routing decision (``AttentionMetaData.served_by_round``), which the builder,
    its cache, Engram staging, the DSpark proposer and the hook's forward all read. A decode at a served width and
    bucket is served (``FORWARD``), lean when the lean predicate holds (``LEAN``), ``DEVICE`` on a device-round step;
    a prefill, an image row or another shape is not. Pure Python (no Triton)."""
    from atom.models.deepseek_v41.mono.round import HiRound, lean_host
    from atom.utils.forward_context import RoundService as S

    span = SimpleNamespace(request_id=7, length=6)
    hook = _ServingHook(runs_every_layer=True, lean_host=False, served_widths={6}, lean_steps=0, plan={},
                        split={6: (1, 6), 12: (2, 6)})  # fmt: skip
    assert lean_host.install(hook) and hook.lean_host
    rnd = HiRound(hook)
    batch = SimpleNamespace(is_dummy_run=False, multimodal_data={})
    base = {"batch": batch, "spans": (span,), "running_bs": 1, "running_tokens": 6, "max_q_len": 6, "decode": True,
                "tentative": True, "is_prefill": False, "resumes": None, "image_rows": False}  # fmt: skip

    def service(**over):
        a = {**base, **over}
        return rnd.service(
            a.pop("batch"),
            a.pop("spans"),
            a.pop("running_bs"),
            a.pop("running_tokens"),
            **a,
        )

    assert service() is S.LEAN
    cases = {
        # the DSpark draft's context write: a prefill of the served shape (6 new tokens) is ATOM's
        "6-token prefill": (
            {"is_prefill": True, "tentative": False, "decode": False},
            S.NONE,
        ),
        # Engram staging and the forward: an image row keeps both on ATOM's path
        "image rows": ({"image_rows": True}, S.NONE),
        "not a decode": ({"decode": False}, S.NONE),
        "other bucket": ({"max_q_len": 3}, S.NONE),
        "other width": ({"running_tokens": 8, "max_q_len": 8}, S.NONE),
        # a capture's dummy step, and a width no served forward recorded yet: served, laid out in full
        "dummy (capture)": (
            {"batch": SimpleNamespace(is_dummy_run=True, multimodal_data={})},
            S.FORWARD,
        ),
        "width not recorded": (
            {"running_tokens": 12, "running_bs": 2, "spans": (span, span)},
            S.FORWARD,
        ),
    }
    assert {k: service(**over) for k, (over, _) in cases.items()} == {
        k: want for k, (_, want) in cases.items()
    }
    off = _ServingHook(**{**vars(hook), "runs_every_layer": False, "lean_host": False})
    assert not lean_host.install(off) and HiRound(off).service(
        batch, (span,), 1, 6, max_q_len=6, decode=True, tentative=True, is_prefill=False, resumes=None,
        image_rows=False) is S.FORWARD  # fmt: skip
    # a device-round step: DEVICE; one whose builder would not lay it out lean raises
    rnd.device = SimpleNamespace(
        state=SimpleNamespace(on=True), laid_out=lambda md: None
    )
    assert service() is S.DEVICE
    with pytest.raises(RuntimeError, match="device-round"):
        service(max_q_len=3)
    md = SimpleNamespace(served_by_round=S.DEVICE)
    rnd.laid_out(md)
    assert hook.lean_steps == 1


def test_a_served_step_publishes_its_sampling_rows():
    """``HiRound.service`` publishes a served step's rows' (T, top_p), request by request on its rows, for the verify
    head (``HiLayers.set_head_sampling``, with the step's metadata); a greedy step after a sampled one sets the rows
    back to greedy once; a greedy step, a capture's (no sampling rows) and a step the hook does not serve stage
    nothing. Pure Python (no Triton)."""
    from atom.models.deepseek_v41.mono.round import HiRound

    staged = []

    def set_head_sampling(temps=None, top_ps=None, rows=None):
        staged.append(
            None if temps is None else (temps.tolist(), top_ps.tolist(), rows.tolist())
        )
        return True

    hook = _ServingHook(runs_every_layer=True, lean_host=False, served_widths={6}, lean_steps=0, plan={},
                        split={6: (1, 6), 12: (2, 6)}, set_head_sampling=set_head_sampling)  # fmt: skip
    rnd = HiRound(hook)
    span = SimpleNamespace(request_id=7, length=6)

    def step(temps=None, prefill=False, bs=1):
        batch = SimpleNamespace(is_dummy_run=False, multimodal_data={})
        if temps is not None:
            batch.temperatures = np.asarray(temps, dtype=np.float32)
            batch.top_ps = np.full(len(temps), 0.9, dtype=np.float32)
            batch.num_scheduled_tokens = np.full(len(temps), 6, dtype=np.int32)
        return rnd.service(batch, (span,) * bs, bs, 6 * bs, max_q_len=6, decode=not prefill, tentative=not prefill,
                           is_prefill=prefill, resumes=None, image_rows=False)  # fmt: skip

    assert step([0.0]) and staged == []
    assert step() and staged == []  # (a capture's step: no sampling rows)
    assert step([0.7, 0.5], bs=2)
    ((temps, top_ps, rows),) = staged
    assert temps == pytest.approx([0.7, 0.5]) and top_ps == pytest.approx([0.9, 0.9])
    assert rows == [6, 6]
    assert not step([0.7], prefill=True) and len(staged) == 1
    assert step([0.0]) and staged[-1] is None
    assert step([0.0]) and len(staged) == 2


def test_lean_attributes_keep_one_meaning_each():
    """The hook's lean attributes through the code that writes them after ``HiLayers.__init__``: ``lean_host.install``
    turns ``lean_host`` on, ``HiRound.laid_out`` counts a lean or device-round step in ``lean_steps``; neither touches
    the other's nor the served widths (a name shared with another counter would turn the width set into an int).
    Pure Python (no Triton)."""
    from atom.models.deepseek_v41.mono.round import HiRound, lean_host
    from atom.utils.forward_context import RoundService as S

    hook = _ServingHook(runs_every_layer=True, lean_host=False, served_widths={6, 12}, lean_steps=0, plan={},
                        split={6: (1, 6), 12: (2, 6)})  # fmt: skip
    assert lean_host.install(hook)
    rnd = HiRound(hook)
    for service in (S.NONE, S.FORWARD, S.LEAN, S.DEVICE, S.LEAN):
        rnd.laid_out(SimpleNamespace(served_by_round=service))
    assert hook.lean_host is True and hook.lean_steps == 3
    assert hook.served_widths == {6, 12} and hook.runs_every_layer is True


# ---------------------------------------------------------------- ATOM's Engram staging on served steps


def test_engram_staging_skips_its_lookup_on_a_served_step():
    """ATOM's ``EngramStaging`` on a step its builder routed to the hook (``EngramStep.served_by_round``, from
    ``AttentionMetaData.served_by_round``): it only advances the cursor (no snapshot, no side stream) and its join waits
    on nothing; on any other step (an image row's, at a served width) the full lookup, as the forward's ATOM path
    reads it."""
    with (
        atom_without_aiter() as load
    ):  # (its hashing kernels' Triton stubbed with AITER where it is not installed)
        EngramStaging = load("atom.model_ops.engram.device.staging").EngramStaging

    calls = []

    class Lookup(Exception):
        """The full lookup started (its side stream needs a GPU: stopped here)."""

    def snapshot(w):
        calls.append(("snapshot", w))
        raise Lookup

    staging = object.__new__(EngramStaging)
    staging.host = SimpleNamespace()
    staging.collective = None
    staging._snapshot = snapshot
    staging._advance_cursor = lambda w: calls.append(("cursor", w))
    staging.step = SimpleNamespace(served_by_round=True)
    staging.start(6)
    staging.join()
    assert calls == [("cursor", 6)]
    calls.clear()
    staging.step = SimpleNamespace(served_by_round=False)
    with pytest.raises(Lookup):
        staging.start(6)
    assert calls == [("snapshot", 6)] and not staging._served
