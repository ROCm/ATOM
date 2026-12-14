# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The rccl DP sync's collective order on simulated DP ranks, CPU only.

Two communicators meet on every DP-attention GPU: the DP group's (the
DP-sharded LM head's all-gather and all_to_all; the MoE's dispatch / combine in
the forward, a third) and the DP sync group's (the next step's metadata
gather, `_device_all_gather`). Their kernels spin until every rank joins; two
of them in flight on one GPU, in different orders on different GPUs, is the
12-09 DEP4 deadlock.

The steps simulated are what the real code queues: `ModelRunner.forward` (its
stages stubbed to queue their kernels), the DP-sharded head's collectives and
sync point (`ParallelLMHead._dp_sharded_logits`), and the gather with its
point and host wait (`sync_dp_metadata` -> `_device_all_gather`), recorded by a
stand-in CUDA runtime as one rank's program of stream operations and host
waits. A simulator runs that program on DP ranks whose hosts and GPUs run at
different speeds, on GPUs that hold at most one collective kernel resident at
a time (a spinning DDA kernel takes every CU): the strictest residency, so an
order safe here is safe on any GPU.

Checked:
  * every rank enters the collectives in the same order, the next step's
    gather right after the head's last collective, and none is left stuck,
    whichever rank lags where, its host or its GPU;
  * with the point at the forward alone (the base, before this fix), a host
    that lags behind its GPU deadlocks the group: the check has teeth; so
    does an EAGLE context pass's collective without the runner's point after
    the head;
  * the host queues the gather before it waits and waits once, so it has the
    metadata a gather and a download after the GPU ran the head's last
    collective, whatever its own launch and wake-up latency; the upload from
    pageable memory before (a host wait until the point, then the launch)
    put both on that path.
"""

import importlib
import itertools
import random
import types
from collections import Counter, defaultdict, deque

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

DP, HIDDEN, ROWS, VSHARD = 4, 16, 8, 4
STEPS = 4
# GPU time (simulator ticks) of each kernel a step queues
DURATION = {
    "forward": 300,
    "experts": 200,
    "context K/V": 70,
    "draft forward": 70,
    "head GEMM": 45,
    "local head": 120,
    "shard picks": 5,
    "picks": 5,
    "sampler": 50,
    "drafter": 600,
}
COPY = 3  # an upload or download
COLL = 10  # a collective, once every rank holds it resident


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
            ub=load("atom.utils.tbo.ubatching"),
        )


# ---- recording one rank's program from the real code ----------------------


class _Stream:
    def __init__(self, rec, name):
        self.rec, self.name = rec, name

    def wait_event(self, event):
        self.rec.emit("wait", self.name, event.latest)

    def wait_stream(self, other):
        token = next(self.rec.tokens)
        self.rec.emit("record", other.name, token)
        self.rec.emit("wait", self.name, token)

    def synchronize(self):
        self.rec.emit("host_wait", self.name)

    def __enter__(self):
        self.previous, self.rec.current = self.rec.current, self
        return self

    def __exit__(self, *args):
        self.rec.current = self.previous


class _Event:
    def __init__(self, rec):
        self.rec, self.latest = rec, None

    def record(self, stream=None):
        stream = stream or self.rec.current
        self.latest = next(self.rec.tokens)
        self.rec.emit("record", stream.name, self.latest)


class _Buffer:
    """Device or pinned host memory: copies into or out of the device are
    queued on the current stream; one not ``non_blocking`` is also a host
    wait (`memcpy_and_sync`)."""

    def __init__(self, rec, n, where):
        self.rec, self.where = rec, where
        self.data = torch.zeros(n, dtype=torch.int32)

    def copy_(self, source, non_blocking=False):
        src_where = source.where if isinstance(source, _Buffer) else "pageable"
        self.data.copy_(source.data if isinstance(source, _Buffer) else source)
        if "device" in (self.where, src_where):
            stream = self.rec.current.name
            self.rec.emit("op", stream, "copy", f"{src_where}->{self.where}")
            if not non_blocking:
                self.rec.emit("host_wait", stream)

    def view(self, *shape):
        return self.data.view(*shape)


class _Recorder:
    def __init__(self):
        self.program = []
        self.tokens = itertools.count()
        self.main = self.current = _Stream(self, "main")
        self.sides = itertools.count()

    def emit(self, *action):
        self.program.append(action)

    def compute(self, name):
        self.emit("op", self.current.name, "compute", name)

    def coll(self, comm, name):
        self.emit("coll", self.current.name, comm, name)


class _DPGroup:
    world_size = DP
    rank_in_group = 0

    def __init__(self, rec):
        self.rec = rec
        self.device_group = types.SimpleNamespace(name="dp")

    def all_gather(self, t, dim=0, use_custom=False):
        self.rec.coll("dp", "all_gather")
        return torch.cat([t] * DP, dim=dim)


def _record(
    mods, monkeypatch, *, head="logits", drafter="dspark", head_point=True, vote=None
):
    """`STEPS` engine steps of one DP rank, as the code queues them:
    [("step", k), then ("op" | "coll" | "record" | "wait", stream, ...) and
    ("host_wait", stream), in program order].

    ``vote``: ATOM_DP_STATE_VOTE_PIGGYBACK on, the engine's flags on every
    step's batch; each forward's output must hand the gathered flags back."""
    rm, eh, picks, ub = mods.runner, mods.embed_head, mods.dp_head_picks, mods.ub
    rec = _Recorder()
    group = _DPGroup(rec)
    sync_group = types.SimpleNamespace(name="sync")
    dp = types.SimpleNamespace(
        cpu_group=object(), device_group=group.device_group, world_size=DP
    )
    # the stand-in CUDA runtime and the collectives
    real_empty = torch.empty

    def empty(*size, dtype=None, device=None, pin_memory=False, **kw):
        if device is not None and torch.device(device).type == "cuda":
            return _Buffer(rec, size[0], "device")
        if pin_memory:
            return _Buffer(rec, size[0], "pinned")
        return real_empty(*size, dtype=dtype, device=device, **kw)

    def all_gather_into_tensor(dst, src, group):
        rec.coll(group.name, "metadata gather")
        dst.data.copy_(src.data.repeat(DP))

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: rec.current)
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda device=None: _Stream(rec, f"side{next(rec.sides)}")
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Event(rec))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.distributed, "all_gather_into_tensor", all_gather_into_tensor
    )
    # on the module object, not in `sys.modules`: the stand-ins' loader takes
    # its modules back before monkeypatch undoes anything
    monkeypatch.setattr(
        importlib.import_module("aiter.dist.parallel_state"),
        "get_dp_group",
        lambda: dp,
    )
    # the rccl DP sync on its own group, as `initialize_dp_metadata_sync` sets it
    monkeypatch.setattr(ub, "_DP_SYNC_CONFIG", ("rccl", 0))
    monkeypatch.setattr(ub, "_DP_SYNC_GROUP", [sync_group])
    monkeypatch.setattr(ub, "_DP_SYNC_POINT", [None])
    monkeypatch.setattr(ub, "_DEVICE_SYNC_STATE", {})
    monkeypatch.setattr(ub, "_DEVICE_SYNC_CALLS", [0])
    monkeypatch.setattr(ub, "_DP_VOTE_ON", [vote is not None])
    monkeypatch.setattr(ub, "_LAST_DP_VOTE", [None])
    if not head_point:  # the forward's point alone: the base, before this fix
        monkeypatch.setattr(eh, "mark_dp_sync_point", lambda: None)

    # the DP-sharded head, its collectives queued on the forward's stream
    def shard_logits(x, rank, world):
        rec.compute("head GEMM")
        return torch.zeros(x.shape[0], VSHARD)

    def a2a(shard, dp_group):
        rec.coll("dp", "all_to_all")
        return torch.zeros_like(shard)

    def picked(name):
        def pick(*a):
            rec.compute(name)
            return torch.zeros(ROWS, 2)

        return pick

    monkeypatch.setattr(eh, "get_dp_group", lambda: group)
    fwd_ctx = types.SimpleNamespace(context=types.SimpleNamespace(running_tokens=ROWS))
    monkeypatch.setattr(eh, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(eh.ParallelLMHead, "_a2a_exchange", staticmethod(a2a))
    monkeypatch.setattr(picks, "row_ids", picked("picks"))
    # "exchange": ATOM_DP_LM_HEAD_PICKS_EXCHANGE, each shard's row picks
    # all-gathered in place of the logits all_to_all
    monkeypatch.setattr(picks, "shard_best", picked("shard picks"))
    monkeypatch.setattr(picks, "source_winner", picked("picks"))
    lm_head = object.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(lm_head)
    lm_head.num_embeddings = DP * VSHARD
    lm_head.tp_size = 1
    lm_head._vocab_shard_logits = shard_logits

    def run_lm_head(batch, hidden, greedy):
        if head == "local":  # a replicated head: no collective
            rec.compute("local head")
            return "out"
        # "picks": ATOM_DP_LM_HEAD_PICKS, each row's pick off the receive
        mode, row_ids = {
            "logits": ("all2all", False),
            "picks": ("all2all", True),
            "exchange": ("picks", False),
        }[head]
        return lm_head._dp_sharded_logits(hidden, mode, row_ids=row_ids)

    # the runner: its own order, each stage queuing its kernels
    def prepare_model(batch):
        ub.sync_dp_metadata(
            dp_group=dp.cpu_group,
            dp_size=DP,
            scheduled_tokens=ROWS,
            scheduled_bs=2,
            is_prefill=False,
            tbo_on=False,
            running_tokens_per_dp_rank=np.zeros(DP, dtype=np.int32),
            vote=getattr(batch, "dp_vote", None),
            # every rank votes for the picks exchange where the head takes it
            greedy_verify=True if head == "exchange" else None,
        )
        return None, None, None, None, True, False

    def run_model(input_ids, batch):
        rec.compute("forward")
        rec.coll("moe", "dispatch")
        rec.compute("experts")
        rec.coll("moe", "combine")
        return torch.zeros(ROWS, HIDDEN)

    def compute_draft_kv(*a):
        if drafter == "eagle":  # a draft forward, its MoE over the DP ranks
            rec.compute("draft forward")
            rec.coll("dp", "draft MoE all_to_all")
        else:  # DSpark: a storage write
            rec.compute("context K/V")

    def postprocess(*a, **k):
        rec.compute("sampler")
        rec.compute("drafter")
        return "done" if vote is None else types.SimpleNamespace(dp_vote=None)

    r = object.__new__(rm.ModelRunner)
    for name in (
        "_advance_forward_vars",
        "_gate_staging_reuse",
        "_mark_staging_h2d_enqueued",
        "_settle_target_pcp_split",
        "_finish_pp_aux",
        "_kv_after_forward",
        "_record_forward_vars_event",
    ):
        setattr(r, name, lambda *a: None)
    r._record_kv_cache_ready = lambda batch: None
    r.prepare_model = prepare_model
    r.run_model = run_model
    r.spec_status_deferred = False
    r._dp_draft_lockstep_active = lambda: False
    r._is_pure_middle_chunk = lambda batch: False
    r.drafter = types.SimpleNamespace(
        compute_draft_kv=compute_draft_kv,
        draft_kv_duplicates_propose=drafter == "eagle",
    )
    r.run_lm_head = run_lm_head
    r.postprocess = postprocess
    monkeypatch.setattr(rm, "prepare_token_constraints", lambda *a: None)
    ctx = types.SimpleNamespace(
        spec_decode_metadata=None, context=types.SimpleNamespace(positions=None)
    )
    monkeypatch.setattr(rm, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(rm, "reset_forward_context", lambda: None)
    monkeypatch.setattr(rm, "get_pp_group", lambda: types.SimpleNamespace(world_size=1))
    batch = types.SimpleNamespace(
        is_dummy_run=False, req_ids=[], next_token_ids=None, dp_vote=vote
    )
    for step in range(STEPS):
        rec.emit("step", step)
        out = rm.ModelRunner.forward(r, batch)
        if vote is None:
            assert out == "done"
        else:
            # Every rank sent `vote` (the stand-in gather repeats this rank's
            # row), so the group's MAX is `vote`; and it is taken.
            assert out.dp_vote == tuple(vote)
            assert ub.take_last_dp_vote() is None
    return rec.program


# ---- the simulator ---------------------------------------------------------


class Deadlock(AssertionError):
    pass


class _Rank:
    def __init__(self, r, program, slow, host_delay, launch, wake):
        self.r, self.program = r, program
        self.slow, self.host_delay = slow, host_delay
        self.launch, self.wake = launch, wake
        self.pc, self.ready, self.paid = 0, 0, False
        self.queues = defaultdict(deque)
        self.queued, self.ran = Counter(), Counter()
        self.running = {}
        self.fired = set()
        self.resident = None  # (comm, seq) of the collective kernel it holds
        self.resident_stream = None
        self.seq = Counter()
        self.entered = []  # collectives in the order this GPU took them up
        self.returns = {}  # program index of a host wait -> tick the host resumed

    # host: runs its program until a host wait blocks it
    def host(self, t):
        progressed = False
        while self.pc < len(self.program) and self.ready <= t:
            action = self.program[self.pc]
            kind = action[0]
            if kind == "step":
                self.pc += 1
                progressed = True
                if self.host_delay:  # a slow host: the scheduler, say
                    self.ready = t + self.host_delay
                    break
            elif kind == "host_wait":
                stream = action[1]
                if self.ran[stream] < self.queued[stream]:
                    break
                self.returns[self.pc] = t + self.wake
                self.pc += 1
                progressed = True
                if self.wake:
                    self.ready = t + self.wake
                    break
            elif kind == "coll" and self.launch and not self.paid:
                # the launch (c10d, the NCCL enqueue) before the GPU sees it
                self.paid = True
                self.ready = t + self.launch
                progressed = True
                break
            else:
                stream = action[1]
                if kind == "coll":
                    comm = action[2]
                    action = ("coll", stream, (comm, self.seq[comm]), action[3])
                    self.seq[comm] += 1
                self.queues[stream].append(action)
                self.queued[stream] += 1
                self.paid = False
                self.pc += 1
                progressed = True
        return progressed

    def duration(self, action):
        _, _, kind, name = action
        if kind == "copy":
            return COPY
        return DURATION[name] * self.slow.get(name, 1)

    # GPU: each stream in order; a collective waits for every rank's
    def gpu(self, t):
        progressed = False
        for stream, queue in self.queues.items():
            while queue:
                action = queue[0]
                kind = action[0]
                if kind == "record":
                    self.fired.add(action[2])
                elif kind == "wait":
                    if action[2] is not None and action[2] not in self.fired:
                        break
                elif kind == "op":
                    done = self.running.get(stream)
                    if done is None:
                        done = self.running[stream] = t + self.duration(action)
                    if done > t:
                        break
                    del self.running[stream]
                else:  # a collective: resident if the GPU holds none
                    if self.resident is None:
                        self.resident, self.resident_stream = action[2], stream
                        self.entered.append(action[2])
                        progressed = True
                    break
                queue.popleft()
                self.ran[stream] += 1
                progressed = True
        return progressed

    def finish(self, key):
        queue = self.queues[self.resident_stream]
        assert self.resident == key and queue[0][2] == key
        queue.popleft()
        self.ran[self.resident_stream] += 1
        self.resident = self.resident_stream = None

    def finished(self):
        return self.pc == len(self.program) and not any(self.queues.values())


def _simulate(program, *, slow=None, host_delay=None, launch=0, wake=0):
    """Run `program` on `DP` ranks: ``slow`` {rank: {kernel: factor}},
    ``host_delay`` {rank: ticks before each step}. -> (ranks, the tick each
    collective finished); raises `Deadlock`."""
    slow, host_delay = slow or {}, host_delay or {}
    ranks = [
        _Rank(r, program, slow.get(r, {}), host_delay.get(r, 0), launch, wake)
        for r in range(DP)
    ]
    finishing, finished = {}, {}
    t = 0
    while True:
        progressed = True
        while progressed:
            progressed = False
            for rank in ranks:
                progressed |= rank.host(t)
                progressed |= rank.gpu(t)
            held = {rank.resident for rank in ranks}
            if len(held) == 1 and None not in held:
                finishing.setdefault(held.pop(), t + COLL)
            for key, at in list(finishing.items()):
                if at <= t:
                    for rank in ranks:
                        rank.finish(key)
                    finished[key] = at
                    del finishing[key]
                    progressed = True
        if all(rank.finished() for rank in ranks):
            return ranks, finished
        future = [at for at in finishing.values() if at > t]
        for rank in ranks:
            future += [done for done in rank.running.values() if done > t]
            if rank.ready > t:
                future.append(rank.ready)
        if not future:
            raise Deadlock(
                {
                    rank.r: (
                        rank.resident,
                        rank.program[rank.pc] if rank.pc < len(rank.program) else None,
                        {s: q[0] for s, q in rank.queues.items() if q},
                    )
                    for rank in ranks
                }
            )
        t = min(future)


def _scenarios():
    """(name, slow, host_delay): one rank lagging at each place, then mixes."""
    out = [("even", {}, {})]
    for r in range(DP):
        for kernel in ("forward", "context K/V", "head GEMM", "sampler", "drafter"):
            out.append((f"rank {r} GPU slow in {kernel}", {r: {kernel: 10}}, {}))
        out.append((f"rank {r} host slow", {}, {r: 2000}))
        out.append((f"rank {r} host slow, GPU fast", {}, {r: 500}))
    rng = random.Random(1210)
    for i in range(24):
        slow = {
            r: {k: rng.choice([1, 1, 2, 5, 20]) for k in DURATION} for r in range(DP)
        }
        host_delay = {r: rng.choice([0, 0, 100, 1000, 3000]) for r in range(DP)}
        out.append((f"mix {i}", slow, host_delay))
    return out


SCENARIOS = _scenarios()


def _expected_order(head, drafter):
    """The collectives every GPU takes up, a step after another: the step's
    metadata gather, the forward's MoE, the context pass's, the head's."""
    head_colls = {"logits": 2, "picks": 2, "exchange": 2, "local": 0}[head]
    draft_colls = 1 if drafter == "eagle" else 0
    order, seq = [], Counter()
    for _ in range(STEPS):
        for comm, n in (("sync", 1), ("moe", 2), ("dp", draft_colls + head_colls)):
            for _ in range(n):
                order.append((comm, seq[comm]))
                seq[comm] += 1
    return order


# ---- the checks ------------------------------------------------------------


@pytest.mark.parametrize(
    "head,drafter",
    [
        ("logits", "dspark"),
        ("picks", "dspark"),
        ("exchange", "dspark"),
        ("local", "dspark"),
        ("local", "eagle"),
        ("logits", "eagle"),
    ],
)
def test_every_rank_takes_the_collectives_in_one_order(
    monkeypatch, mods, head, drafter
):
    program = _record(mods, monkeypatch, head=head, drafter=drafter)
    expected = _expected_order(head, drafter)
    for name, slow, host_delay in SCENARIOS:
        ranks, _ = _simulate(program, slow=slow, host_delay=host_delay)
        for rank in ranks:
            assert rank.entered == expected, (name, rank.r, rank.entered)


@pytest.mark.parametrize("head", ["logits", "picks", "exchange"])
def test_the_head_records_the_point_its_next_gather_waits_for(monkeypatch, mods, head):
    """In the recorded program: the step's last DP collective, then the point,
    then the head's copies and picks, the sampler and the drafter; the next
    step's gather waits for that point on its side stream, with its upload
    queued before the wait and no host wait before the collective."""
    program = _record(mods, monkeypatch, head=head)
    steps = [i for i, a in enumerate(program) if a[0] == "step"] + [len(program)]
    for k in range(1, STEPS):
        block = program[steps[k] : steps[k + 1]]
        previous = program[steps[k - 1] : steps[k]]
        last_dp = max(
            i for i, a in enumerate(previous) if a[:3] == ("coll", "main", "dp")
        )
        point = previous[last_dp + 1]
        assert point[:2] == ("record", "main"), previous[last_dp:]
        assert not any(a[0] == "record" for a in previous[last_dp + 2 :])
        gather = next(i for i, a in enumerate(block) if a[0] == "coll")
        side = block[gather][1]
        assert block[: gather + 1] == [
            ("step", k),
            ("op", side, "copy", "pinned->device"),
            ("wait", side, point[2]),
            ("coll", side, "sync", "metadata gather"),
        ]
        assert block[gather + 1 : gather + 3] == [
            ("op", side, "copy", "device->pinned"),
            ("host_wait", side),
        ]
        assert sum(a[0] == "host_wait" for a in block) == 1


@pytest.mark.parametrize(
    "head,drafter", [("logits", "dspark"), ("picks", "dspark"), ("local", "eagle")]
)
def test_without_the_points_after_the_forward_a_lagging_host_deadlocks(
    monkeypatch, mods, head, drafter
):
    """The teeth: the sync point at the forward alone (the head's and the
    EAGLE context pass's taken away). A rank whose host comes late to the next
    step's gather has its GPU in the head's (or the draft MoE's) collective
    while its peers hold the gather."""
    if drafter == "eagle":
        # the runner marks twice a step here, after the forward and after the
        # head: keep the first
        mark, calls = mods.ub.mark_dp_sync_point, itertools.count()
        monkeypatch.setattr(
            mods.runner,
            "mark_dp_sync_point",
            lambda: mark() if next(calls) % 2 == 0 else None,
        )
    program = _record(mods, monkeypatch, head=head, drafter=drafter, head_point=False)
    with pytest.raises(Deadlock):
        _simulate(program, host_delay={0: 2000})
    # and an even group does not trip on it: the race needs the lag
    _simulate(program)


@pytest.mark.parametrize("launch", [0, 60])
@pytest.mark.parametrize("wake", [0, 20])
def test_the_host_has_the_metadata_a_gather_after_the_heads_last_collective(
    monkeypatch, mods, launch, wake
):
    """Each step's host resumes from the gather a collective, a download and a
    wake-up after the last rank's head all_to_all of the step before: its
    launch latency stays off that path. Emulating the upload from pageable
    memory the gather took before (queued behind the point, a host wait)
    puts an upload, a wake-up and the launch back on it."""
    program = _record(mods, monkeypatch, head="logits")
    waits = _sync_waits(program)
    ranks, finished = _simulate(program, launch=launch, wake=wake)
    blocking = _with_blocking_upload(program)
    old_ranks, old_finished = _simulate(blocking, launch=launch, wake=wake)
    old_waits = _sync_waits(blocking)
    for k in range(1, STEPS):
        head_done = finished[("dp", 2 * k - 1)]
        assert old_finished[("dp", 2 * k - 1)] >= head_done
        for rank, old in zip(ranks, old_ranks):
            resumed = rank.returns[waits[k]] - head_done
            assert resumed == COLL + COPY + wake
            old_resumed = old.returns[old_waits[k]] - old_finished[("dp", 2 * k - 1)]
            assert old_resumed == COPY + wake + launch + COLL + COPY + wake


def _sync_waits(program):
    """Each step's host wait for its gather's download, by program index."""
    waits = []
    for i, action in enumerate(program):
        if action[0] == "coll" and action[2] == "sync":
            waits.append(
                next(j for j in range(i, len(program)) if program[j][0] == "host_wait")
            )
    return waits


def _with_blocking_upload(program):
    """The gather as it was queued before: the wait for the point, then an
    upload from pageable memory the host waits for, then the collective."""
    out = []
    i = 0
    while i < len(program):
        action = program[i]
        if (
            action[0] == "op"
            and action[3] == "pinned->device"
            and program[i + 1][0] == "wait"
        ):
            wait = program[i + 1]
            side = action[1]
            out += [wait, ("op", side, "copy", "pageable->device"), ("host_wait", side)]
            i += 2
            continue
        out.append(action)
        i += 1
    return out


# ---- ATOM_DP_STATE_VOTE_PIGGYBACK -------------------------------------------

VOTES = [(1, 0, 0, 0, 1, 0), (0, 1, 1, 1, 0, 1)]


@pytest.mark.parametrize("vote", VOTES)
@pytest.mark.parametrize(
    "head,drafter",
    [
        ("logits", "dspark"),
        ("picks", "dspark"),
        ("exchange", "dspark"),
        ("local", "dspark"),
        ("local", "eagle"),
        ("logits", "eagle"),
    ],
)
def test_the_state_vote_rides_the_gather_without_changing_the_program(
    monkeypatch, mods, head, drafter, vote
):
    """The vote rows widen the gather's payload and nothing else: the same
    stream operations, collectives and host waits, in the same order, as with
    the piggyback off, so every scenario's order holds unchanged."""
    off = _record(mods, monkeypatch, head=head, drafter=drafter)
    on = _record(mods, monkeypatch, head=head, drafter=drafter, vote=vote)
    assert on == off
    expected = _expected_order(head, drafter)
    for name, slow, host_delay in SCENARIOS:
        ranks, _ = _simulate(on, slow=slow, host_delay=host_delay)
        for rank in ranks:
            assert rank.entered == expected, (name, rank.r, rank.entered)


def test_a_forward_hands_back_only_its_own_steps_vote(monkeypatch, mods):
    """A vote left over from an earlier gather (a runner-internal forward,
    say) never rides a later output: the forward drops it first, and takes
    its own."""
    ub, rm = mods.ub, mods.runner
    monkeypatch.setattr(ub, "_LAST_DP_VOTE", [(9,) * 6])

    def no_gather(self, batch):
        return types.SimpleNamespace(dp_vote=None)

    assert rm._hands_back_dp_vote(no_gather)(None, None).dp_vote is None

    def gathers(self, batch):
        ub._LAST_DP_VOTE[0] = (1, 0, 0, 0, 0, 0)
        return types.SimpleNamespace(dp_vote=None)

    ub._LAST_DP_VOTE[0] = (9,) * 6
    out = rm._hands_back_dp_vote(gathers)(None, None)
    assert out.dp_vote == (1, 0, 0, 0, 0, 0) and ub._LAST_DP_VOTE[0] is None
