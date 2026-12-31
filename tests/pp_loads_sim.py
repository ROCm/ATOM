# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A virtual-time pipeline head for the tier-load switches
(ATOM_PP_HEAD_LOADS_BETWEEN, ATOM_STORE_LOAD_SIDE_STREAM).

What runs is the real code: `Scheduler` with the shortest-first order,
`PPEngineCoreProc._pp_head_step` (and with the switch `LoadsBetween.step`),
`_collect_pp_completions`, `_poll_kv_transfer_progress` with the PP aggregator,
`_dispatch_idle_offload_work`. Doubles stand in for what needs a GPU or a network:

- `SimTier`, the scheduler side of an early-loading tier: lookups answer after a
  set latency, a parked request's load leaves in the connector metadata.
- `SimPipeline`, the runner and the stage transport: `stages` stages run batches
  first in, first out, a pass costing `pass_s(tokens)` on each; with `lead` the
  forward RPC waits until the forward `lead` before it has begun on stage 0
  (ATOM_PP_LAUNCH_LEAD), and `forward_would_wait` answers as the runner does.
  A load reaches stage 0 by RPC and the other stages behind the batches sent
  before it; its fetch takes `load_s`, then its unpack waits for every pass
  launched on that stage before (the forward's stream) or only for those whose
  `ScheduledBatch.used_kv_blocks()` meet its blocks (side stream), and its
  terminal reaches the head from every stage.

Time is virtual: the patched modules' `time` reads `SimClock`, which only an RPC,
a poll or an arrival moves.
"""

from __future__ import annotations

import queue
import time as _real_time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from aiter_stub import stubbed_aiter
from conftest import MockConfig

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload._offload_common import OffloadSchedulerMixin
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.model_engine import early_load, pp_loads_between, prefill_order, scheduler
from atom.model_engine.pp_loads_between import LoadsBetween
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine import engine_core, pp_engine_core
    from atom.model_engine.pp_engine_core import PPEngineCoreProc, pipeline_has_room


class SimClock:
    def __init__(self, base: float = 1.7e9):
        self.base = base
        self.t = 0.0

    def time(self):
        return self.base + self.t

    def monotonic(self):
        return self.t

    def perf_counter(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)

    def to(self, t):
        self.t = max(self.t, t)


class _Time:
    """A `time` module whose clock is `SimClock`."""

    def __init__(self, clock: SimClock):
        self._c = clock

    def time(self):
        return self._c.time()

    def monotonic(self):
        return self._c.monotonic()

    def perf_counter(self):
        return self._c.perf_counter()

    def sleep(self, s):
        self._c.sleep(s)

    def __getattr__(self, name):
        return getattr(_real_time, name)


PATCHED_MODULES = (
    scheduler,
    prefill_order,
    pp_loads_between,
    engine_core,
    pp_engine_core,
    early_load,
)


def patch_time(monkeypatch, clock: SimClock) -> None:
    fake = _Time(clock)
    for mod in PATCHED_MODULES:
        if hasattr(mod, "time"):
            monkeypatch.setattr(mod, "time", fake)


@dataclass
class ReqSpec:
    """A request of a trace: arrival (s), prompt length, tokens the tier holds,
    lookup and load latency (s), whether its load fails, when it is aborted."""

    t: float
    prompt: int
    hit: int = 0
    lookup_s: float = 0.002
    load_s: float = 0.02
    fail: bool = False
    abort_at: float | None = None
    first_token: int = 0  # prompts with the same first token share a prefix


@dataclass
class SimMeta:
    loads: list = field(default_factory=list)
    saves: list = field(default_factory=list)

    def has_work(self):
        return bool(self.loads or self.saves)


class SimTier(OffloadSchedulerMixin, KVConnectorSchedulerBase):
    is_producer = False
    is_offload = True
    supports_early_load = True
    lowers_hbm_hit_to_chunk = False

    def __init__(self, clock: SimClock, chunk: int):
        self.clock = clock
        self.chunk_size = chunk
        self.spec: dict[int, ReqSpec] = {}
        self.asked: dict[int, float] = {}
        self._pending_loads: list = []
        self._pending_saves: list = []
        self.sent_loads: dict[int, int] = {}  # seq id -> loads sent
        self.cancelled_pre: list = []
        self.cancelled_pending: list = []
        self.finished: list = []

    # lookups
    def prefetch_lookups(self, seqs):
        for seq in seqs:
            self.asked.setdefault(seq.id, self.clock.t)

    def _answered(self, seq):
        at = self.asked.get(seq.id)
        return at is not None and self.clock.t >= at + self.spec[seq.id].lookup_s

    def lookup_pending(self, seq):
        return not self._answered(seq)

    def lookup_would_defer(self, seq):
        return not self._answered(seq)

    def lookup_ready(self, seq):
        return self._answered(seq)

    def ask_tier_again(self, seq):
        self.asked[seq.id] = self.clock.t
        return True

    def held_tier_hit(self, seq):
        return self._hit(seq)

    def _hit(self, seq):
        hit = self.spec[seq.id].hit
        return min(hit - hit % self.chunk_size, seq.num_prompt_tokens - 1)

    def get_num_new_matched_tokens(self, seq):
        ext = max(0, self._hit(seq) - seq.num_cached_tokens)
        return ext, ext > 0

    def should_park_partial_prefill_for_load(self, seq):
        return False

    def update_state_after_alloc(self, seq): ...

    def should_park_for_load_after_alloc(self, seq):
        hit = self._hit(seq)
        if hit <= seq.num_cached_tokens:
            return False
        seq.offload_loaded_tokens = hit
        first = seq.num_cached_tokens // seq.block_size
        last = -(-hit // seq.block_size)
        blocks = tuple(int(b) for b in seq.block_table[first:last])
        self._pending_loads = [op for op in self._pending_loads if op[0] != seq.id]
        self._pending_loads.append((seq.id, blocks, self.spec[seq.id]))
        return True

    def cancel_preadmission(self, seq):
        self.cancelled_pre.append(seq.id)
        self._pending_loads = [op for op in self._pending_loads if op[0] != seq.id]

    def cancel_pending_load(self, seq):
        self.cancelled_pending.append(seq.id)
        self._pending_loads = [op for op in self._pending_loads if op[0] != seq.id]

    def build_connector_meta(self):
        meta = SimMeta(self._pending_loads, self._pending_saves)
        for op in meta.loads:
            self.sent_loads[op[0]] = self.sent_loads.get(op[0], 0) + 1
        self._pending_loads, self._pending_saves = [], []
        return meta if meta.has_work() else None

    def request_finished(self, seq):
        self.finished.append(seq.id)
        self._pending_saves.append((seq.id, self.clock.t))

    def should_defer_free(self, seq):
        return False

    def load_failed(self, req_id):
        return False

    def load_finished(self, req_id):
        return True

    def close(self): ...
    def send_finished(self, req_id): ...
    def save_finished(self, req_id): ...
    def abandon_save(self, req_id): ...
    def release_stalled_save(self, seq): ...
    def source_blocks_released(self, seq): ...


@dataclass
class _Pass:
    batch: object
    seqs: dict
    launch: float
    begin: list
    end: list
    blocks: np.ndarray
    final_ids: list


class SimPipeline:
    """Runner manager and stage transport of the head, one object."""

    def __init__(
        self,
        clock,
        tier,
        *,
        stages=8,
        lead=1,
        side_stream=False,
        pass_fixed_s=0.03,
        pass_token_s=2e-5,
        rpc_s=2e-4,
        unpack_s=0.002,
    ):
        self.clock, self.tier = clock, tier
        self.stages, self.lead, self.side_stream = stages, lead, side_stream
        self.pass_fixed_s, self.pass_token_s = pass_fixed_s, pass_token_s
        self.rpc_s, self.unpack_s = rpc_s, unpack_s
        self.passes: list[_Pass] = []
        self._done = 0  # passes completed back to the head
        # (stage, deliver_at, kind, payload)
        self._terminals: list[tuple[int, float, str, int]] = []
        self.loads: list[dict] = []  # every load a stage ran
        self.saves: list[tuple[int, float, int]] = []  # (seq id, sent at, after pass #)
        self.made_up: list[tuple[float, float]] = []  # (made up, launched) per pass
        self.forward_waits = 0.0
        self.while_forward = None
        self.side_kv_sockets = ()

    # -- pass model
    def _pass_s(self, tokens):
        return self.pass_fixed_s + self.pass_token_s * tokens

    def _begin0(self, n):
        return self.passes[n].begin[0]

    def would_wait(self):
        n = len(self.passes)
        return (
            self.lead > 0
            and n - self.lead >= 0
            and self._begin0(n - self.lead) > self.clock.t
        )

    def _launch(self, batch):
        n = len(self.passes)
        made_up = self.clock.t
        if self.lead > 0 and n - self.lead >= 0:
            wait_to = self._begin0(n - self.lead)
            if wait_to > self.clock.t:
                self.forward_waits += wait_to - self.clock.t
                self.clock.to(wait_to)
        self.clock.sleep(self.rpc_s)
        launch = self.clock.t
        cost = self._pass_s(int(batch.total_tokens_num))
        begin, end = [], []
        prev = self.passes[-1] if self.passes else None
        for s in range(self.stages):
            ready = launch if s == 0 else end[s - 1]
            b = max(ready, prev.end[s] if prev else 0.0)
            begin.append(b)
            end.append(b + cost)
        seqs = {int(r): None for r in batch.req_ids}
        final = (
            [int(r) for r, f in zip(batch.req_ids, batch.is_final_chunk) if f]
            if hasattr(batch, "is_final_chunk")
            else []
        )
        self.passes.append(
            _Pass(
                batch,
                seqs,
                launch,
                begin,
                end,
                np.asarray(batch.used_kv_blocks()),
                final,
            )
        )
        self.made_up.append((made_up, launch))

    # -- loads
    def _stage_sees_meta(self, s, sent_at, before):
        """When stage `s` takes metadata sent at `sent_at` behind `before` passes."""
        if s == 0 or before == 0:
            return sent_at
        return max(sent_at, self.passes[before - 1].begin[s])

    def _run_meta(self, meta):
        sent_at, before = self.clock.t, len(self.passes)
        for seq_id, _ in meta.saves:
            self.saves.append((seq_id, sent_at, before))
        for seq_id, blocks, spec in meta.loads:
            record = {
                "seq": seq_id,
                "blocks": np.asarray(blocks, dtype=np.int64),
                "sent": sent_at,
                "before": before,
                "stages": [],
            }
            for s in range(self.stages):
                seen = self._stage_sees_meta(s, sent_at, before)
                fetched = seen + spec.load_s
                waits = 0.0
                for p in reversed(self.passes):  # stage FIFO: ends rise with index
                    if p.end[s] <= fetched:
                        break  # done before the fetch: nothing to wait for
                    if p.begin[s] > fetched:
                        continue  # launched after the unpack was enqueued
                    if (
                        self.side_stream
                        and not np.isin(record["blocks"], p.blocks).any()
                    ):
                        continue
                    waits = max(waits, p.end[s])
                start = max(fetched, waits)
                done = start + self.unpack_s
                record["stages"].append((start, done))
                kind = "failed" if spec.fail else "finished"
                self._terminals.append((s, done, kind, seq_id))
            self.loads.append(record)

    def _take_terminals(self, stages):
        now = self.clock.t
        out, keep = {}, []
        for item in self._terminals:
            s, at, kind, seq_id = item
            if s in stages and at <= now:
                out.setdefault(s, []).append((kind, seq_id))
            else:
                keep.append(item)
        self._terminals = keep
        return out

    @staticmethod
    def _output(items):
        return KVConnectorOutput(
            finished_loading={i for k, i in items if k == "finished"},
            failed_loading={i for k, i in items if k == "failed"},
        )

    # -- runner manager
    def call_func(self, name, *args, wait_out=False):
        if name == "forward":
            self._launch(args[0])
            return None
        self.clock.sleep(self.rpc_s)
        if name == "forward_would_wait":
            return self.would_wait()
        if name == "process_kvconnector_output":
            self._run_meta(args[0])
        return None

    def call_func_with_aggregation(self, name, *args, **kw):
        items = self._take_terminals({0}).get(0, [])
        return self._output(items) if items else None

    # -- transport
    def send_metadata(self, batch):
        if not batch.req_ids and batch.connector_meta_output is not None:
            # stage 0 ran it through `process_kvconnector_output` already
            pass

    def recv_kv_status(self, timeout_ms=0):
        found = self._take_terminals(set(range(1, self.stages)))
        return [(s, self._output(items)) for s, items in sorted(found.items())]

    def recv_completion(self, timeout_ms=0):
        if self._done >= len(self.passes):
            self.clock.sleep(timeout_ms / 1000)
            return None
        p = self.passes[self._done]
        at = p.end[-1]
        if at > self.clock.t:
            if at > self.clock.t + timeout_ms / 1000:
                self.clock.sleep(timeout_ms / 1000)
                return None
            self.clock.to(at)
        self._done += 1
        batch = p.batch
        if not batch.produces_output():
            return list(batch.req_ids), None
        ids = list(batch.req_ids)
        return ids, ScheduledBatchOutput(
            req_ids=ids,
            token_ids=[(7,) for _ in ids],
            num_rejected=None,
            num_bonus=None,
            draft_token_ids=None,
        )

    def pending(self):
        return self._done < len(self.passes) or bool(self._terminals)


# -- the head -------------------------------------------------------------------


@dataclass
class SimResult:
    sched: object
    tier: SimTier
    pipe: SimPipeline
    seqs: dict
    specs: dict
    arrived_at: dict
    errors: list
    end_t: float

    def passes_of(self, seq_id):
        return [i for i, p in enumerate(self.pipe.passes) if seq_id in p.seqs]

    def first_pass_delay(self):
        out = {}
        for i, p in enumerate(self.pipe.passes):
            for sid in p.seqs:
                if sid not in out:
                    out[sid] = p.launch - self.arrived_at[sid]
        return out


def build_head(
    monkeypatch,
    *,
    between,
    side_stream=False,
    lead=1,
    stages=8,
    credit="250",
    prefix_caching=False,
    max_wait=None,
    chunk=16,
    max_num_seqs=64,
    blocks=20000,
    block_size=16,
    budget=8192,
    max_model_len=131072,
    pass_fixed_s=0.03,
    pass_token_s=2e-5,
    env=None,
):
    clock = SimClock()
    patch_time(monkeypatch, clock)
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    monkeypatch.setenv("ATOM_PREFILL_SHORTEST_FIRST_CREDIT", credit)
    if max_wait is not None:
        monkeypatch.setenv("ATOM_PREFILL_SHORTEST_FIRST_MAX_WAIT_S", str(max_wait))
    monkeypatch.setenv("ATOM_PP_LAUNCH_LEAD", str(lead))
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, str(v))
    sched = Scheduler(
        MockConfig(
            max_num_seqs=max_num_seqs,
            num_kvcache_blocks=blocks,
            kv_cache_block_size=block_size,
            max_model_len=max_model_len,
            max_num_batched_tokens=budget,
            pipeline_parallel_size=stages,
            enable_rapidserve=False,
            enable_prefix_caching=prefix_caching,
        )
    )
    tier = SimTier(clock, chunk)
    sched.kv_connector = tier
    pipe = SimPipeline(
        clock,
        tier,
        stages=stages,
        lead=lead,
        side_stream=side_stream,
        pass_fixed_s=pass_fixed_s,
        pass_token_s=pass_token_s,
    )
    eng = PPEngineCoreProc.__new__(PPEngineCoreProc)
    eng.scheduler = sched
    eng.runner_mgr = pipe
    eng.pp_transport = pipe
    eng.output_queue = queue.Queue()
    eng.stream_output_queue = engine_core.StreamOutputs(eng.output_queue)
    eng.kv_transfer_enabled = True
    eng.pp_size, eng.pp_rank, eng.is_head, eng.is_last = stages, 0, True, False
    eng.pp_max_inflight, eng.pp_inflight_tokens = stages, 0
    eng._in_flight = deque()
    eng._stages_push_load_terminals = False
    eng._pp_kv_aggregator = None
    eng._defer_prefix_hash = False
    eng._pending_prefix_hash = deque()
    eng._next_idle_kv_drain = 0.0
    eng._dynamic_chunking_enabled = False
    eng._ingested_seqs = 0
    eng.label = "sim-head"
    step = eng._pp_head_step
    if between:
        monkeypatch.setattr(async_lookup, "on_answer", async_lookup.on_answer)
        step = LoadsBetween(eng, pipeline_has_room).step
        monkeypatch.setattr(progress_doorbell, "_send", None)
    return clock, sched, tier, pipe, eng, step


def run_trace(monkeypatch, specs, *, between, horizon=None, max_steps=300_000, **kw):
    clock, sched, tier, pipe, eng, step = build_head(monkeypatch, between=between, **kw)
    order = sorted(range(len(specs)), key=lambda i: specs[i].t)
    nxt = 0
    seqs, by_id, arrived_at, errors = {}, {}, {}, []
    aborts = sorted(
        (s.abort_at, i) for i, s in enumerate(specs) if s.abort_at is not None
    )
    steps = 0
    horizon = horizon if horizon is not None else (max(s.t for s in specs) + 60.0)
    while steps < max_steps and clock.t < horizon:
        steps += 1
        while nxt < len(order) and specs[order[nxt]].t <= clock.t:
            i = order[nxt]
            spec = specs[i]
            base = ((spec.first_token or i) % 2000 + 1) * 1_000_000  # int32 token ids
            seq = Sequence(
                list(range(base, base + spec.prompt)),
                sched.block_manager.block_size,
                sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            )
            seq.arrive_time = clock.time()
            tier.spec[seq.id] = spec
            sched.add(seq)
            eng._ingested_seqs += 1
            seqs[i], by_id[seq.id], arrived_at[seq.id] = seq, i, clock.t
            nxt += 1
        while aborts and aborts[0][0] <= clock.t:
            _, i = aborts.pop(0)
            if i in seqs:
                sched.abort_request(seqs[i].id)
        before = clock.t
        if eng._in_flight or not sched.is_finished():
            step()
        elif pipe.pending() or tier._pending_saves or tier._pending_loads:
            eng._advance_idle_kv_transfer()
            eng._poll_kv_transfer_progress()
        elif nxt < len(order):
            clock.to(specs[order[nxt]].t)
            continue
        else:
            break
        if clock.t == before:
            clock.sleep(0.0005)
    if steps >= max_steps:
        errors.append(f"no progress after {steps} steps at t={clock.t:.3f}")
    return SimResult(
        sched,
        tier,
        pipe,
        {by_id[k]: v for k, v in []} or seqs,
        specs,
        arrived_at,
        errors,
        clock.t,
    )


def check_invariants(res: SimResult, *, side_stream: bool) -> list[str]:
    """Every violation found, as text."""
    errs = list(res.errors)
    sched, tier, pipe = res.sched, res.tier, res.pipe
    aborted = {
        seq.id for i, seq in res.seqs.items() if res.specs[i].abort_at is not None
    }
    finals: dict[int, int] = {}
    for p in pipe.passes:
        b = p.batch
        for rid, final in zip(b.req_ids, b.is_final_chunk):
            if final:
                finals[int(rid)] = finals.get(int(rid), 0) + 1
    for i, seq in res.seqs.items():
        n = finals.get(seq.id, 0)
        if seq.id in aborted:
            if n > 1:
                errs.append(f"aborted request {i} prefilled {n} times")
            continue
        if n != 1:
            errs.append(
                f"request {i} (prompt {res.specs[i].prompt}) prefilled {n} times, status {seq.status}"
            )
    # loads: one per admission, a terminal from every stage
    for rec in pipe.loads:
        if len(rec["stages"]) != pipe.stages:
            errs.append(f"load of {rec['seq']} ran on {len(rec['stages'])} stages")
    sent = {}
    for rec in pipe.loads:
        sent[rec["seq"]] = sent.get(rec["seq"], 0) + 1
    for sid, n in sent.items():
        spec = res.specs[next(k for k, s in res.seqs.items() if s.id == sid)]
        if n > 1 and not spec.fail:
            errs.append(f"request id {sid}: {n} loads sent")
    if pipe._terminals:
        errs.append(f"{len(pipe._terminals)} load terminals never delivered")
    if sched._num_parked_remote_kv != 0:
        errs.append(f"{sched._num_parked_remote_kv} requests still counted as loading")
    if sched.waiting or sched.running:
        errs.append(f"left: waiting={len(sched.waiting)} running={len(sched.running)}")
    used = sched.block_manager.kv.num_used
    if used:
        errs.append(f"{used} KV blocks still used at the end (leak)")
    # side stream: no pass overlaps an unpack on a block both use
    if side_stream:
        import bisect

        begins = [[p.begin[s] for p in pipe.passes] for s in range(pipe.stages)]
        ends = [[p.end[s] for p in pipe.passes] for s in range(pipe.stages)]
        for rec in pipe.loads:
            for s, (start, done) in enumerate(rec["stages"]):
                lo = bisect.bisect_right(ends[s], start)
                hi = bisect.bisect_left(begins[s], done)
                for k in range(lo, hi):
                    p = pipe.passes[k]
                    if (
                        p.begin[s] < done
                        and p.end[s] > start
                        and np.isin(rec["blocks"], p.blocks).any()
                    ):
                        errs.append(
                            f"stage {s}: pass {k} [{p.begin[s]:.4f},{p.end[s]:.4f}] uses blocks "
                            f"that the unpack of {rec['seq']} writes [{start:.4f},{done:.4f}]"
                        )
    # saves: each finished request once, after its final pass
    saved = {}
    for sid, at, before in pipe.saves:
        saved.setdefault(sid, []).append((at, before))
    for sid in tier.finished:
        got = saved.get(sid, [])
        if len(got) != 1:
            errs.append(f"request id {sid}: {len(got)} saves sent")
            continue
        last = max((k for k, p in enumerate(pipe.passes) if sid in p.seqs), default=-1)
        if got[0][1] <= last:
            errs.append(f"save of {sid} sent before its last pass {last} was launched")
    return errs
