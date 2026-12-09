# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DP LM head's collectives on a step whose ranks run different batches.

12-09, DEP4 under 16 requests a rank (prefill mixed with decode): every rank
timed out in two collectives at once, the head's ALLTOALL_BASE on the DP
device group and the next step's _ALLGATHER_BASE on the DP sync group. The
head runs after the forward (`ModelRunner.run_lm_head`), the next step's DP
sync waits only for `mark_dp_sync_point`'s event, and that was recorded after
the forward alone: the two communicators' kernels could be in flight together
and ran in different orders on different GPUs.

Two checks, CPU only:
  * `ModelRunner.forward` records the DP sync point after the LM head (and
    still after the forward, for the steps that skip the head);
  * simulated DP ranks with different batches (greedy / sampled decode, an
    idle rank's dummy, mixed prefill + decode, prefill) issue the same LM-head
    collectives on every step, in the same order, with and without the picks
    of ATOM_DP_LM_HEAD_PICKS.
"""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter

DP, HIDDEN, ROWS, VSHARD = 4, 16, 8, 4
VOCAB = DP * VSHARD  # a vocab small enough to materialise


@pytest.fixture
def mods(monkeypatch):
    import os

    if not hasattr(os, "getuid"):  # an import on the way reads it
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            runner=load("atom.model_engine.model_runner"),
            embed_head=load("atom.model_ops.embed_head"),
            dp_head_picks=load("atom.model_ops.dp_head_picks"),
            verify_head=load("atom.model_ops.verify_head"),
        )


# ---- 1. the DP sync point follows the head ---------------------------------


def _forward_runner(runner_module, events, *, middle_chunk):
    r = object.__new__(runner_module.ModelRunner)
    rec = events.append
    r._advance_forward_vars = lambda: None
    r._gate_staging_reuse = lambda: None
    r.prepare_model = lambda batch: (
        rec("prepare") or (None, None, None, None, True, False)
    )
    r._mark_staging_h2d_enqueued = lambda: None
    r.run_model = lambda input_ids, batch: rec("forward") or torch.zeros(2, HIDDEN)
    r.spec_status_deferred = False
    r._settle_target_pcp_split = lambda: None
    r._finish_pp_aux = lambda: None
    r._dp_draft_lockstep_active = lambda: False
    r._is_pure_middle_chunk = lambda batch: middle_chunk
    r._kv_after_forward = lambda: None
    r.run_lm_head = lambda batch, hidden, greedy: rec("head collectives") or "out"
    r.postprocess = lambda *a, **k: rec("postprocess + propose") or "done"
    r._record_forward_vars_event = lambda: None
    r._record_kv_cache_ready = lambda batch: None
    return r


@pytest.mark.parametrize("middle_chunk", [False, True])
def test_the_next_steps_dp_sync_waits_for_the_head(monkeypatch, mods, middle_chunk):
    rm = mods.runner
    events = []
    monkeypatch.setattr(rm, "mark_dp_sync_point", lambda: events.append("sync point"))
    monkeypatch.setattr(rm, "prepare_token_constraints", lambda *a: None)
    ctx = types.SimpleNamespace(
        spec_decode_metadata=None, context=types.SimpleNamespace(positions=None)
    )
    monkeypatch.setattr(rm, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(rm, "reset_forward_context", lambda: None)
    monkeypatch.setattr(rm, "get_pp_group", lambda: types.SimpleNamespace(world_size=1))
    batch = types.SimpleNamespace(is_dummy_run=False, req_ids=[])
    runner = _forward_runner(rm, events, middle_chunk=middle_chunk)
    rm.ModelRunner.forward(runner, batch)
    # the forward's point, for every step
    assert events.index("sync point") == events.index("forward") + 1
    if middle_chunk:  # no head: the forward's point stands
        assert "head collectives" not in events
        return
    # the last point recorded follows the head's collectives, and precedes the
    # drafter tail it is meant to overlap
    last = len(events) - 1 - events[::-1].index("sync point")
    assert (
        events.index("head collectives") < last < events.index("postprocess + propose")
    )


# ---- 2. every simulated rank issues the same head collectives --------------

# A rank's batch: (prefill?, decode rows?, every request greedy?)
GREEDY = ("greedy decode", False, True, True)
SAMPLED = ("sampled decode", False, True, False)
IDLE = ("idle dummy", False, False, True)
MIXED = ("mixed prefill + decode", True, True, True)
PREFILL = ("prefill", True, False, True)

STEPS = [
    (GREEDY, GREEDY, GREEDY, GREEDY),
    (GREEDY, SAMPLED, GREEDY, IDLE),
    (GREEDY, MIXED, GREEDY, GREEDY),  # the 12-09 burst: 16 a rank, some prefilling
    (PREFILL, GREEDY, IDLE, SAMPLED),
    (MIXED, MIXED, MIXED, MIXED),
    (IDLE, IDLE, IDLE, IDLE),
    (SAMPLED, SAMPLED, GREEDY, GREEDY),
]


class _Group:
    world_size = DP

    def __init__(self, rank, log):
        self.rank_in_group = rank
        self.log = log
        self.device_group = "dp"

    def all_gather(self, t, dim=0, use_custom=False):
        self.log.append(("all_gather", tuple(t.shape)))
        return torch.cat([t] * DP, dim=dim)


def _head(eh, group, log):
    head = object.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.num_embeddings = VOCAB
    head.tp_size = 1
    head.dp_shards_vocab = True
    head.register_parameter("bias", None)

    def gathered(x, dp_group, **kw):
        log.append(("all_gather", (x.shape[0], HIDDEN)))
        return torch.zeros(DP * x.shape[0], VSHARD), None

    head._dp_gathered_shard_logits = gathered
    head.local_logits = lambda x, out=None: torch.zeros(x.shape[0], VOCAB)
    return head


def _rank_step(mods, monkeypatch, rank, batch_kind, *, step_prefill, picks_on):
    """Run one rank's `run_lm_head` for its batch; return the collectives it
    issued (`("all_gather" | "all_to_all", shape)`, in order)."""
    rm, eh, picks = mods.runner, mods.embed_head, mods.dp_head_picks
    _, prefill, decode, greedy = batch_kind
    log = []
    group = _Group(rank, log)
    unified = not step_prefill
    # an idle rank runs the group's phase; the running rows are the group's
    # when unified, else the rank's own
    is_prefill = prefill or (not decode and not prefill and step_prefill)
    rows = ROWS if decode or unified else 1
    context = types.SimpleNamespace(
        is_draft=False,
        is_prefill=is_prefill,
        running_tokens_are_unified=unified,
        running_tokens=ROWS if unified else rows,
        scheduled_bs=1 if (decode or prefill) else 0,
    )
    attn = types.SimpleNamespace(
        is_mixed=prefill and decode,
        sampled_token_indices=torch.arange(rows),
        cu_seqlens_q=torch.tensor([0, rows]),
    )
    spec = object() if decode else None
    fwd = types.SimpleNamespace(
        context=context,
        attn_metadata=attn,
        spec_decode_metadata=spec,
        dp_metadata=object(),
    )
    for mod in (rm, eh):
        monkeypatch.setattr(mod, "get_forward_context", lambda: fwd)
    monkeypatch.setattr(eh, "get_dp_group", lambda: group)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(eh, "sp_gather_rows", lambda x, idx: x[idx])
    monkeypatch.setattr(eh.envs, "ATOM_DP_LM_HEAD_MODE", "all2all", raising=False)

    def a2a(shard, dp_group):
        log.append(("all_to_all", tuple(shard.shape)))
        return torch.zeros_like(shard)

    monkeypatch.setattr(eh.ParallelLMHead, "_a2a_exchange", staticmethod(a2a))
    monkeypatch.setattr(
        picks, "row_ids", lambda recv, dp, mr, r: torch.zeros(r, dtype=torch.int32)
    )
    batch = types.SimpleNamespace(any_logprobs=False)
    # `dp_greedy_verify` on this batch kind: a verify (spec) and every request
    # greedy (no logprobs, constraints, relaxed acceptance or PCP here)
    monkeypatch.setattr(rm, "dp_greedy_verify", lambda b, s, g: s is not None and g)
    runner = object.__new__(rm.ModelRunner)
    runner._served = None
    runner.verify_head = None
    runner.step_dp_sync = None
    head = _head(eh, group, log)
    runner._dp_picks_head = head if picks_on else None
    runner.compute_logits = head
    runner.run_lm_head(batch, torch.zeros(rows, HIDDEN), greedy)
    return log


@pytest.mark.parametrize("picks_on", [False, True])
@pytest.mark.parametrize("step", range(len(STEPS)))
def test_ranks_with_different_batches_issue_the_same_head_collectives(
    monkeypatch, mods, step, picks_on
):
    kinds = STEPS[step]
    step_prefill = any(k[1] for k in kinds)
    logs = []
    for rank, kind in enumerate(kinds):
        with monkeypatch.context() as m:
            logs.append(
                _rank_step(
                    mods, m, rank, kind, step_prefill=step_prefill, picks_on=picks_on
                )
            )
    names = [k[0] for k in kinds]
    assert all(log == logs[0] for log in logs), dict(zip(names, logs))
    if step_prefill:
        assert logs[0] == [], "no rank shards the head on a step one prefills"
    else:
        assert [op for op, _ in logs[0]] == ["all_gather", "all_to_all"]
