# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi hook's host-side glue (``ATOM_DSV41_MONO_HI``) that loads a module with Triton kernels, on
stand-ins for ATOM's runner, token processor, sampler, metadata builder and cache. The post-verify runs in the Triton
interpreter. The advance kernel, the device round's predicate and the flag's guard, which need no GPU, are in
tests/compile_only/test_deepseek_v41_mono_hi_host.py (it imports ``_batch`` from here); the rest of the hook's host
glue is in tests/test_deepseek_v41_mono_hi_host.py.

- the device round (``device_round``): the builder's points (``hi_round``) in forward order around ATOM's token
  processor (its deferred status wait), the first step after a prefill;
- the post-verify as the forward's head output and the commit it makes (``post_verify``).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_deepseek_v41_mono_hi_host import _load, _ServingHook

from atom.utils.forward_context import RoundService


@pytest.fixture(scope="module")
def dr():
    return _load("device_round")


# ---------------------------------------------------------------- the device round in forward order


def _batch(req=7, **over):
    b = {
        "is_dummy_run": False,
        "total_seqs_num_prefill": 0,
        "total_seqs_num": 1,
        "total_tokens_num": 6,
        "num_spec_step": 5,
        "req_ids": [req],
        "multimodal_data": {},
        "replaying": {},
        "context_lens": [112],
        "num_rejected": [0],
        "out": True,
    }
    b.update(over)
    b = SimpleNamespace(**b)
    b.produces_output = lambda: b.out
    return b


def _round_world(dr, monkeypatch):
    """ATOM's token processor (``tokenIDProcessor.prepare_input_ids`` / ``take_deferred_spec_status``, its staging
    stubbed) and stand-ins for the sampler, builder and cache around the decode round (``hi_round.HiRound``) at the
    points ATOM's call it, and ``forward``: one forward as ``ModelRunner.forward`` runs them (prepare_model: the
    builder's ``consumes_device_verdict`` -> prepare_input_ids -> the builder's layout (+ the model inputs' probe) ->
    run_model -> the deferred status wait -> postprocess's verdict -> the builder's commit at its anchors).
    """
    from atom.model_engine.model_runner import tokenIDProcessor as tip
    from atom.models.deepseek_v41.mono.round import HiRound

    log, queue, served_now = [], [], [True]
    hook = _ServingHook(
        lean_host=True,
        runs_every_layer=True,
        served_widths={6, 12},
        split={6: (1, 6), 12: (2, 6)},
        bmax=2,
        pos=torch.tensor([100], dtype=torch.int32),
        lean_steps=0,
    )

    rnd = HiRound(hook, device=dr.DeviceRound(hook))
    processor = object.__new__(tip)
    processor.runner = SimpleNamespace(h2d_groups=None)
    processor.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    processor.draft_tokens_per_seq = 0
    processor.draft_query_rows_per_seq = 0
    processor._stage_input_ids = lambda b, q, group: ("ids", None)
    processor.prev_batch, processor.spec_status_owed = None, False

    def recv_spec_status():
        log.append("recv")
        return queue.pop(0)

    processor.recv_spec_status = recv_spec_status

    class Cache:  # ``PagedAttentionCache``: a device-round step takes no probe
        cursor = pending = None

        def prepare_state(self, step, *, histories=True):
            log.append("probe")

        def prepare_device_round_state(self, step, *, histories=True):
            pass

    cache = Cache()

    def build(b, running_bs, running_tokens):
        """``_prepare_step``: the routing decision, the layout, then ``laid_out``."""
        span = SimpleNamespace(request_id=b.req_ids[0], length=6)
        service = (
            rnd.service(b, (span,), running_bs, running_tokens, max_q_len=6, decode=True, tentative=True,
                        is_prefill=False, resumes=None, image_rows=False)
            if served_now[0]
            else RoundService.NONE
        )  # fmt: skip
        step = SimpleNamespace(
            positions=torch.zeros(6, dtype=torch.int64),
            tentative=True,
            slots=torch.zeros(1, dtype=torch.int32),
            running_tokens=6,
        )
        log.append(("build", running_bs, running_tokens))
        md = SimpleNamespace(step=step, cache=cache, served_by_round=service)
        rnd.laid_out(md)
        return md

    def forward(b, served=True, accepted=3):
        log.clear()
        served_now[0] = served and not b.total_seqs_num_prefill
        # ``prepare_model``: the builder's answer, then the input ids
        defer = rnd.consumes_device_verdict(b, 6)
        tip.prepare_input_ids(processor, b, 6, None, defer_spec_status=defer)
        r = processor.prev_rejected_num
        zeros = isinstance(r, np.ndarray) and not r.any()
        log.append(("ids", f"zeros{len(r)}" if zeros else r))
        md = build(b, 1, 6)
        if md.served_by_round is RoundService.DEVICE:
            cache.prepare_device_round_state(md.step, histories=False)
        else:
            cache.prepare_state(md.step, histories=False)
        log.append("replay")
        if defer:
            tip.take_deferred_spec_status(processor)
        verdict = torch.tensor(
            [[accepted], [5 - accepted], [accepted]], dtype=torch.int32
        )
        log.append("verdict")
        # ``commit_speculative_state`` at the verdict's anchors, on a served step
        if md.served_by_round:
            rnd.committed(md, verdict[2])
        if b.produces_output():
            processor.prev_batch = b
        return list(log), md

    return forward, queue, processor, hook


def test_device_round_wrappers_in_forward_order(dr, monkeypatch):
    """A device-round step skips the verdict wait (its host status zeros: built as if no draft had been rejected),
    advances, skips the probe and takes the owed wait after the launch, in queue order; a stale verdict never carries
    across a forward that left none; every other step runs as without the hooks."""
    forward, queue, processor, hook = _round_world(dr, monkeypatch)
    queue[:] = [("r0", "b0"), ("r1", "b1"), ("r2", "b2"), ("r3", "b3"), ("r4", "b4")]
    # the first decode: no verdict yet -> host path
    l1, s1 = forward(_batch())
    assert l1 == ["recv", ("ids", "r0"), ("build", 1, 6), "probe", "replay", "verdict"]
    assert s1.served_by_round is not RoundService.DEVICE
    hook.pos.fill_(100)
    # after a served verdict (accepted 3 in forward 1)
    l2, s2 = forward(_batch(), accepted=3)
    assert l2 == [("ids", "zeros1"), ("build", 1, 6), "replay", "recv", "verdict"]
    assert s2.served_by_round is RoundService.DEVICE
    assert s2.step.positions.tolist() == [104 + i for i in range(6)]
    assert processor.prev_rejected_num == "r1"
    # another request: host path, and the verdict of 7 is gone
    l3, s3 = forward(_batch(req=8))
    assert l3[:2] == ["recv", ("ids", "r2")] and "probe" in l3
    assert s3.served_by_round is not RoundService.DEVICE
    # 7 again, but forward 3 was request 8's: host path; not served -> no verdict kept
    l4, _ = forward(_batch(), served=False)
    # after an unserved forward of 7: host path
    l5, s5 = forward(_batch())
    assert l4[:2] == ["recv", ("ids", "r3")] and l5[:2] == ["recv", ("ids", "r4")]
    assert s5.served_by_round is not RoundService.DEVICE and not queue


def test_first_step_after_a_prefill(dr, monkeypatch):
    """The decode step right after its request's output-producing prefill builds from zero rejected / bonus without
    waiting and takes the owed wait after the launch (the queue stays in order); its positions are the host's; the
    step after it is a device-round step; a batch with one prefilled request gets the prefill's zeros; after a middle
    prefill chunk or a prefill of a request not in the step, the first step waits as before.
    """
    z = np.zeros(1, dtype=np.int32)
    forward, queue, processor, _ = _round_world(dr, monkeypatch)
    queue[:] = [("p", "p"), (z, z), ("r1", "b1")]
    forward(
        _batch(total_seqs_num_prefill=1)
    )  # the prefill: host path (its own status wait)
    l1, s1 = forward(_batch())  # the first step: no wait, the owed one after the launch
    assert l1 == [
        ("ids", "zeros1"),
        ("build", 1, 6),
        "probe",
        "replay",
        "recv",
        "verdict",
    ]
    assert s1.served_by_round is not RoundService.DEVICE
    assert processor.prev_rejected_num is z
    l2, s2 = forward(_batch())  # then a device-round step, as before
    assert l2 == [("ids", "zeros1"), ("build", 1, 6), "replay", "recv", "verdict"]
    assert s2.served_by_round is RoundService.DEVICE and not queue

    # a batch: request 8 prefilled alone, then a decode of 7 and 8 at the batch width
    forward, queue, processor, _ = _round_world(dr, monkeypatch)
    queue[:] = [("p", "p"), (z, z)]
    forward(_batch(req=8, total_seqs_num_prefill=1))
    lm, sm = forward(_batch(total_seqs_num=2, req_ids=[7, 8]))
    assert lm[0] == ("ids", "zeros1") and lm[-2:] == ["recv", "verdict"]
    assert sm.served_by_round is not RoundService.DEVICE and not queue

    for steps in (
        [_batch(total_seqs_num_prefill=1), _batch(total_seqs_num_prefill=1, out=False)],
        [_batch(req=8, total_seqs_num_prefill=1)],
        [
            _batch(req=8, total_seqs_num_prefill=1),
            _batch(req=9, total_seqs_num_prefill=1),
        ],
    ):
        forward, queue, _, _ = _round_world(dr, monkeypatch)
        queue[:] = [("p", "p")] * 4 + [(z, z)]
        for b in steps:
            forward(b)
        lf, _ = forward(_batch())
        assert lf[0] == "recv"  # waits as before


# ---------------------------------------------------------------- the post-verify: head output and commit


def test_the_post_verify_is_the_steps_token_ids():
    """A width's fixed outputs, laid out as the served step lays its rows out (B requests of ``rq`` rows: ``rq - 1``
    drafts and a bonus row each), are the step's token ids (``HiLayers.token_ids``: output ids [B, rq], spec status
    [3, B]) exactly when the round served the step, a verify of every request's full span at a width the post-verify
    launched at; else None (the logits).
    """
    from atom.models.deepseek_v41.mono import hi_runner
    from atom.models.deepseek_v41.mono.round import post_verify

    split = {6: (1, 6), 12: (2, 6)}
    pv = post_verify.PostVerify((6, 12), split, torch.device("cpu"))
    assert pv.bufs[12].target.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    assert pv.bufs[12].bonus.tolist() == [5, 11]
    assert pv.bufs[12].cu.tolist() == [5, 10]
    verified = pv.output(12)
    assert verified.token_ids is pv.bufs[12].out and verified.token_ids.shape == (2, 6)
    assert verified.spec_status is pv.bufs[12].spec_status
    assert verified.spec_status.shape == (3, 2)
    hook = object.__new__(hi_runner.HiLayers)
    hook.pv, hook.split = pv, split

    def step(served=True, max_q_len=6):
        return SimpleNamespace(
            served_by_round=served, step=SimpleNamespace(max_q_len=max_q_len)
        )

    assert hook.token_ids(step(), 12) is None  # (the post-verify never launched)
    pv.launched.add(12)
    assert hook.token_ids(step(), 12) == verified
    assert hook.token_ids(step(), 6) is None
    assert hook.token_ids(step(served=False), 12) is None
    assert hook.token_ids(step(max_q_len=4), 12) is None
    hook.pv = None
    assert hook.token_ids(step(), 12) is None


def test_post_verify_skips_the_commit_at_its_own_anchors():
    """The builder's commit skips its launch (``committed``: the bookkeeping kept) exactly when the anchors it commits
    are a launched width's in-graph verdict's (the runner took the head output, a padded bucket's first requests
    included); at any other anchors (the logits path's verdict), or with nothing staged on the device, it runs as
    before."""
    from atom.models.deepseek_v41.mono.round import post_verify

    pv = post_verify.PostVerify((6, 12), {6: (1, 6), 12: (2, 6)}, torch.device("cpu"))
    step = object()

    def md():
        pending = SimpleNamespace(staged_on_device=True, step=step)
        return SimpleNamespace(cache=SimpleNamespace(pending=pending), step=step)

    verdict = pv.bufs[12].spec_status
    m = md()
    # a width the forward never ran the kernel at
    assert not pv.committed(m, verdict[2]) and m.cache.pending is not None
    pv.launched.add(12)
    assert pv.committed(m, verdict[2]) and m.cache.pending is None
    m = md()
    assert pv.committed(m, verdict[:, :1][2])  # (one request in the bs-2 bucket)
    for anchors in (verdict[2].clone(), torch.zeros(2, dtype=torch.int32), None):
        m = md()
        assert not pv.committed(m, anchors) and m.cache.pending is not None
    m = md()
    m.cache.pending.staged_on_device = False
    assert not pv.committed(m, verdict[2]) and m.cache.pending is not None
    m = md()
    m.cache.pending.step = object()
    with pytest.raises(RuntimeError, match="not prepared for this step"):
        pv.committed(m, verdict[2])
