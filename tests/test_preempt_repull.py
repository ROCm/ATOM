# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`--preemption-mode repull`: a preempted P/D request is received again.

The decode side runs the real `Scheduler` against the MoRIIO consumer's own
scheduler-side methods, lifted out of its source (the module needs aiter to
import), and a stand-in producer that answers re-pulls the way `/v1/completions`
does. The token stream is checked against a toy greedy model: whatever path a
request takes, the client must see exactly the tokens that model generates.
"""

from __future__ import annotations

import ast
import http.server
import json
import logging
import queue
import threading
from concurrent.futures import wait
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgpack
import pytest
from conftest import MockConfig

from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
from atom.kv_transfer.disaggregation.port_offset import side_channel_port_offset
from atom.kv_transfer.disaggregation.preempt_repull import (
    PreemptRepull,
    RepullError,
    _Call,
    merge_handoff,
    post_completion,
    producer_stage0_host,
)
from atom.kv_transfer.disaggregation.types import (
    ConnectorMetadata,
    KVConnectorOutput,
    produced_no_handoff,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from atom.utils import make_zmq_path

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"
COMMON = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_common.py"
CONSUMER = "MoRIIOConnectorScheduler"
P_URL = "http://10.0.0.9:18010"
BLOCK = 4


# ── the MoRIIO consumer's scheduler side, from its source ──────────────────


def _moriio_constants():
    """`MoRIIOConstants`, read from its source like the methods below."""
    body = ast.parse(COMMON.read_text()).body
    cls = next(
        n for n in body if isinstance(n, ast.ClassDef) and n.name == "MoRIIOConstants"
    )
    values = {
        target.id: ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    return SimpleNamespace(**values)


class SideChannel:
    """The ZMQ DEALER sockets `release_handoff` opens: what each one sent."""

    DEALER = "DEALER"
    Context = SimpleNamespace(instance=lambda: None)

    def __init__(self):
        self.sent: list[tuple[str, list[bytes]]] = []

    def socket(self, ctx, path, socket_type, bind):
        assert socket_type == self.DEALER and bind is False
        return SimpleNamespace(
            send_multipart=lambda frames: self.sent.append((path, list(frames)))
        )


def _consumer_class(side_channel):
    """`MoRIIOConnectorScheduler`'s scheduler-side methods on a plain class.

    The module imports aiter, so the methods are compiled from its source;
    the class flag `supports_preempt_repull` is read from it too, so a test
    cannot pass on a flag the connector no longer declares. Its side-channel
    sockets are `side_channel`'s.
    """
    body = ast.parse(CONNECTOR.read_text()).body
    cls = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == CONSUMER)
    namespace = {
        "logger": logging.getLogger("atom"),
        "ConnectorMetadata": ConnectorMetadata,
        "produced_no_handoff": produced_no_handoff,
        "Sequence": Sequence,
        "Any": Any,
        "MoRIIOConstants": _moriio_constants(),
        "msgpack": msgpack,
        "side_channel_port_offset": side_channel_port_offset,
        "make_zmq_path": make_zmq_path,
        "make_zmq_socket": side_channel.socket,
        "zmq": side_channel,
    }
    wanted = {
        "get_num_new_matched_tokens",
        "build_connector_meta",
        "update_state_after_alloc",
        "request_finished",
        "forget_transfer",
        "release_handoff",
        "should_defer_free",
        "send_finished",
        "source_blocks_released",
    }
    members: dict[str, Any] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            scope = dict(namespace)
            exec(  # noqa: S102 - our own source, lifted for the CPU lane
                compile(ast.Module([node], []), str(CONNECTOR), "exec"), scope
            )
            members[node.name] = scope[node.name]
        elif isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "supports_preempt_repull" for t in node.targets
        ):
            members["supports_preempt_repull"] = ast.literal_eval(node.value)
    assert wanted <= set(members), sorted(wanted - set(members))
    assert members.get("supports_preempt_repull") is True
    return type("LiftedMoriioConsumer", (KVConnectorSchedulerBase,), members)


def _consumer(side_channel=None):
    conn = _consumer_class(side_channel or SideChannel())()
    conn.is_producer = False
    conn.receives_suffix_and_state = True
    conn.engine_id = "d"
    conn.host_ip = "10.0.0.1"
    conn.handshake_port = 7300
    conn.base_handshake_port = 7300
    conn.tp_size = 1
    conn.dp_rank = 0
    conn.dcp_size = 1
    conn.pp_size = 1
    conn.pp_stage_hosts = []
    conn.hash_block_size = BLOCK
    conn._reqs_need_recv = {}
    conn._awaiting_send = set()
    conn._state_stages = {}
    conn.request_id_to_transfer_id = {}
    conn.transfer_id_to_request_id = {}
    return conn


# ── a toy greedy model, a stand-in producer, the decode side ───────────────


def next_token(tokens) -> int:
    """The toy model: deterministic, never EOS (2) or BOS (1)."""
    tokens = [int(t) for t in tokens]
    return (sum(tokens) * 31 + len(tokens) * 7) % 89 + 10


def reference(prompt, n):
    tokens = list(prompt)
    for _ in range(n):
        tokens.append(next_token(tokens))
    return tokens[len(prompt) :]


class Producer:
    """Answers `/v1/completions` re-pulls like a P instance: a new transfer id
    per request, a hand-off at the end of what it was sent, its T0."""

    def __init__(self):
        self.bodies: list[dict] = []
        self.next_transfer_id = 1000
        self.fail: Exception | None = None
        self.gate: threading.Event | None = None
        self.lock = threading.Lock()

    def post(self, url, body, timeout_s, call, headers=None):
        if self.gate is not None:
            self.gate.wait(10)
        with self.lock:
            self.bodies.append({"url": url, "body": body, "headers": headers})
            if self.fail is not None:
                raise self.fail
            self.next_transfer_id += 1
            transfer_id = self.next_transfer_id
        prompt = body["prompt"]
        return {
            "id": f"cmpl-{transfer_id}",
            "choices": [{"index": 0, "text": "x", "finish_reason": "length"}],
            "kv_transfer_params": {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_block_ids": list(range(-(-len(prompt) // BLOCK))),
                "remote_slot_index": -1,
                "remote_engine_id": "p",
                "remote_host": "10.0.0.9",
                "remote_port": 7400,
                "remote_handshake_port": 6301,
                "tp_size": 1,
                "dp_rank": 0,
                "transfer_id": transfer_id,
                "first_token_id": next_token(prompt),
                "draft_token_ids": [],
                "prefix_cache_hit_tokens": len(prompt) - 3,
                "dcp_size": 1,
            },
        }


def handoff(prompt, transfer_id="p-1", **extra):
    """The router's decode leg for a request P prefilled: P's answer, enriched."""
    params = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_block_ids": list(range(-(-len(prompt) // BLOCK))),
        "remote_slot_index": -1,
        "remote_engine_id": "p",
        "remote_host": "10.0.0.9",
        "remote_port": 7400,
        "remote_handshake_port": 6301,
        "tp_size": 1,
        "dp_rank": 0,
        "transfer_id": transfer_id,
        "first_token_id": next_token(prompt),
        "draft_token_ids": [],
        "remote_dp_size": 1,
        "remote_tp_size": 1,
        "remote_dp_rank": 0,
    }
    params.update(extra)
    return params


class Decode:
    """A decode scheduler with `--preemption-mode repull`, its stream, and
    helpers to drive receives and decode steps."""

    def __init__(self, monkeypatch, *, mode="repull", blocks=64, **overrides):
        monkeypatch.setenv("ATOM_PD_REPULL_PREFILL_URL", P_URL)
        self.side_channel = SideChannel()
        self.connector = _consumer(self.side_channel)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector",
            lambda *args: self.connector,
        )
        config = MockConfig(
            num_kvcache_blocks=blocks,
            kv_cache_block_size=BLOCK,
            enable_prefix_caching=True,
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=256,
            kv_transfer_config={"kv_connector": "moriio", "kv_role": "kv_consumer"},
            preemption_mode=mode,
            **overrides,
        )
        self.sched = Scheduler(config)
        self.producer = Producer()
        if self.sched.preempt_repull is not None:
            self.sched.preempt_repull._post = self.producer.post
        self.stream: dict[int, list[int]] = {}
        self.finished: dict[int, str] = {}

    def close(self):
        self.sched.close_kv_connector()

    def arrive(self, prompt, *, max_tokens=64, **params):
        seq = Sequence(
            list(prompt),
            BLOCK,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=max_tokens, ignore_eos=True
            ),
            kv_transfer_params=handoff(prompt, **params),
        )
        self.sched.add(seq)
        return seq

    def wait_repulls(self):
        calls = list(self.sched.preempt_repull._calls.values())
        wait([c.future for c in calls], timeout=10)

    def receive(self, *seqs, failed=False):
        ids = {s.id for s in seqs}
        self.sched._update_from_kv_xfer_finished(
            KVConnectorOutput(
                finished_recving=set() if failed else ids,
                failed_recving=ids if failed else set(),
            )
        )

    def step(self):
        """One scheduling pass and, for its decode rows, one toy-model token
        each (the real forward's output for a greedy model)."""
        out = self.sched.schedule()
        if out is None:
            return None
        batch, seqs = out
        rows = [s for s in seqs.values() if s.status == SequenceStatus.RUNNING]
        if rows:
            produced = []
            for s in rows:
                # A finished prefill samples too; a partial one discards it.
                produced.append((next_token(s.token_ids[: s.num_tokens]),))
            q: queue.Queue = queue.Queue()
            self.sched.postprocess(
                rows,
                ScheduledBatchOutput(
                    req_ids=[s.id for s in rows],
                    token_ids=produced,
                    num_rejected=None,
                    num_bonus=None,
                    draft_token_ids=None,
                ),
                stream_output_queue=q,
            )
            while not q.empty():
                for seq_id, output in q.get_nowait():
                    self.stream.setdefault(seq_id, []).extend(output.output_tokens)
                    if output.finished:
                        self.finished[seq_id] = output.finish_reason
        return batch


@pytest.fixture
def decode(monkeypatch):
    made = []

    def make(**kwargs):
        d = Decode(monkeypatch, **kwargs)
        made.append(d)
        return d

    yield make
    for d in made:
        d.close()


def run_to_first_decode(d, seq):
    """Admit `seq`, complete its receive and run its first decode."""
    batch = d.step()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert seq.id in batch.connector_meta_output.reqs_to_recv
    d.receive(seq)
    d.step()
    assert seq.status == SequenceStatus.RUNNING


def preempt(d, seq):
    """Preempt running `seq` as `_preempt_one_running` does."""
    d.sched.running.remove(seq)
    assert d.sched.preempt(seq) is True


# ── the scheduler state machine ───────────────────────────────────────────


def test_a_preempted_pd_request_is_repulled_not_recomputed(decode):
    d = decode()
    prompt = list(range(3, 15))
    seq = d.arrive(prompt)
    run_to_first_decode(d, seq)
    for _ in range(3):
        d.step()
    generated = list(seq.output_tokens)
    assert generated == reference(prompt, len(generated))

    preempt(d, seq)
    # Parked for the producer, holding nothing, still unfinished.
    assert seq not in d.sched.waiting and seq not in d.sched.running
    assert seq.id in d.sched.preempt_repull
    assert not seq.block_table
    assert not d.sched.is_finished()
    assert d.sched.get_num_unfinished_requests() == 1
    assert d.sched.get_request_counts() == (0, 1)
    assert d.sched.total_preemptions == 1

    d.wait_repulls()
    (sent,) = d.producer.bodies
    # The router's prefill leg, over the prompt plus what was generated.
    assert sent["url"] == P_URL
    assert sent["body"]["prompt"] == prompt + generated
    assert sent["body"]["max_tokens"] == 1
    assert sent["body"]["stream"] is False
    assert sent["body"]["temperature"] == 0.0
    assert sent["body"]["kv_transfer_params"] == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
    }

    batch = d.step()
    # Re-admitted as a remote-prefill receive: no prefill token runs here.
    assert batch.total_tokens_num_prefill == 0
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    meta = batch.connector_meta_output.reqs_to_recv[seq.id]
    assert meta.transfer_id == 1001
    assert meta.remote_block_ids == list(range(-(-len(prompt + generated) // BLOCK)))
    assert d.connector.request_id_to_transfer_id == {seq.id: 1001}

    d.receive(seq)
    batch = d.step()
    assert seq.status == SequenceStatus.RUNNING
    assert batch.total_tokens_num_prefill == 0
    assert d.sched.preempt_repull.stats["received"] == 1


def test_the_stream_stays_continuous_across_a_repull(decode):
    d = decode()
    prompt = list(range(20, 33))
    seq = d.arrive(prompt)
    run_to_first_decode(d, seq)
    for _ in range(4):
        d.step()
    preempt(d, seq)
    d.wait_repulls()
    d.step()
    d.receive(seq)
    for _ in range(5):
        d.step()
    # No token lost or repeated: the producer's T0 is the next token.
    assert d.stream[seq.id] == reference(prompt, len(d.stream[seq.id]))
    assert list(seq.output_tokens) == d.stream[seq.id]


def test_a_request_preempted_before_its_first_decode_resamples_t0(decode):
    """Its T0 was appended but never streamed: the re-pull leaves it out, and
    the producer's answer is the one T0 the client sees."""
    d = decode()
    prompt = list(range(40, 51))
    seq = d.arrive(prompt)
    d.step()
    d.receive(seq)
    # Resolve the receive without running the first decode.
    d.sched._resolve_waiting_remote_kv(d.sched.waiting.popleft(), [])
    d.sched._schedule_first_decode_after_remote_kv(seq)
    assert seq._injected_t0 is not None

    preempt(d, seq)
    d.wait_repulls()
    assert d.producer.bodies[0]["body"]["prompt"] == prompt
    d.step()
    d.receive(seq)
    for _ in range(4):
        d.step()
    assert d.stream[seq.id] == reference(prompt, len(d.stream[seq.id]))
    assert d.stream[seq.id].count(next_token(prompt)) == 1


def test_kv_pressure_preempts_the_newest_and_repulls_it(decode):
    """The decode's own `can_append` failure picks the victim (LIFO)."""
    d = decode(blocks=12)
    a_prompt, b_prompt = list(range(3, 16)), list(range(50, 63))
    a = d.arrive(a_prompt, transfer_id="p-a")
    b = d.arrive(b_prompt, transfer_id="p-b")
    d.step()
    d.receive(a, b)
    d.step()
    assert a.status == b.status == SequenceStatus.RUNNING
    for _ in range(12):
        d.step()
        if d.sched.preempt_repull.stats["started"]:
            break
    assert d.sched.preempt_repull.stats["started"] == 1
    assert b.id in d.sched.preempt_repull and a in d.sched.running
    d.wait_repulls()
    assert d.producer.bodies[0]["body"]["prompt"] == list(b.token_ids)
    # Finish A so B fits again; B comes back through a receive.
    a.max_tokens = a.num_completion_tokens
    for _ in range(3):
        d.step()
    d.receive(b)
    for _ in range(4):
        d.step()
    assert d.stream[a.id] == reference(a_prompt, len(d.stream[a.id]))
    assert d.stream[b.id] == reference(b_prompt, len(d.stream[b.id]))
    assert d.sched.preempt_repull.stats["recompute_error"] == 0


# ── only P/D-received requests ────────────────────────────────────────────


def test_a_local_request_is_recomputed(decode):
    d = decode()
    seq = Sequence(list(range(3, 12)), BLOCK, sampling_params=SamplingParams())
    d.sched.add(seq)
    d.step()
    d.step()
    preempt(d, seq)
    assert seq in d.sched.waiting
    assert d.producer.bodies == []
    assert d.sched.preempt_repull.stats["recompute_not_received"] == 1


@pytest.mark.parametrize(
    "attr,value,reason",
    [
        ("return_logprobs", True, "logprobs"),
        ("json_schema", {"type": "object"}, "constrained"),
        ("cache_seed", 7, "multimodal"),
        ("_repull_attempts", 4, "max_per_seq"),
    ],
)
def test_requests_a_repull_cannot_serve_are_recomputed(decode, attr, value, reason):
    d = decode()
    seq = d.arrive(list(range(3, 14)))
    run_to_first_decode(d, seq)
    setattr(seq, attr, value)
    preempt(d, seq)
    assert seq in d.sched.waiting
    assert d.sched.preempt_repull.stats[f"recompute_{reason}"] == 1
    assert d.producer.bodies == []


def test_recompute_mode_never_asks_the_producer(decode):
    d = decode(mode="recompute")
    assert d.sched.preempt_repull is None
    seq = d.arrive(list(range(3, 14)))
    run_to_first_decode(d, seq)
    preempt(d, seq)
    assert seq in d.sched.waiting


def test_a_kv_pool_change_recomputes_even_in_repull_mode(decode):
    d = decode()
    seq = d.arrive(list(range(3, 14)))
    run_to_first_decode(d, seq)
    assert d.sched.preempt_running() == 1
    assert seq in d.sched.waiting
    assert not len(d.sched.preempt_repull)


# ── fallback ──────────────────────────────────────────────────────────────


def test_an_unreachable_producer_falls_back_to_recompute(decode):
    d = decode()
    prompt = list(range(3, 17))
    seq = d.arrive(prompt)
    run_to_first_decode(d, seq)
    d.step()
    d.producer.fail = ConnectionRefusedError("connection refused")
    preempt(d, seq)
    d.wait_repulls()
    batch = d.step()
    # Recomputed locally: its prompt and outputs prefill here.
    assert batch.total_tokens_num_prefill > 0
    assert not seq.kv_transfer_params["do_remote_prefill"]
    assert d.sched.preempt_repull.stats["recompute_error"] == 1
    for _ in range(4):
        d.step()
    assert d.stream[seq.id] == reference(prompt, len(d.stream[seq.id]))


def test_an_answer_without_a_handoff_falls_back(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    d.sched.preempt_repull._post = lambda *a, **k: {"choices": []}
    preempt(d, seq)
    d.wait_repulls()
    d.step()
    assert d.sched.preempt_repull.stats["recompute_error"] == 1
    assert seq.status == SequenceStatus.RUNNING


def test_a_slow_producer_times_out_to_recompute(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    now = [100.0]
    repull = d.sched.preempt_repull
    repull._clock = lambda: now[0]
    d.producer.gate = threading.Event()
    try:
        preempt(d, seq)
        d.step()
        assert seq.id in repull
        now[0] += repull.timeout_s + 1
        d.step()
        assert seq.id not in repull
        assert repull.stats["recompute_timeout"] == 1
        assert seq.status == SequenceStatus.RUNNING
    finally:
        d.producer.gate.set()


def test_a_failed_repulled_receive_recomputes_instead_of_aborting(decode):
    d = decode()
    prompt = list(range(3, 17))
    seq = d.arrive(prompt)
    run_to_first_decode(d, seq)
    d.step()
    preempt(d, seq)
    d.wait_repulls()
    d.step()
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    d.receive(seq, failed=True)
    assert seq in d.sched.waiting
    assert seq.status == SequenceStatus.WAITING
    assert not seq.block_table
    assert d.sched._num_parked_remote_kv == 0
    assert d.sched.preempt_repull.stats["recompute_receive_failed"] == 1
    for _ in range(4):
        d.step()
    assert d.stream[seq.id] == reference(prompt, len(d.stream[seq.id]))


def test_a_failed_first_receive_still_aborts(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    d.step()
    d.receive(seq, failed=True)
    assert seq.status == SequenceStatus.FINISHED
    assert [s.id for s in d.sched.take_rejected()] == [seq.id]


# ── abort ─────────────────────────────────────────────────────────────────


P_RELEASE_PATH = "tcp://10.0.0.9:6301"


def released(d):
    """The transfer ids the decode released on the producer, in order."""
    assert all(path == P_RELEASE_PATH for path, _ in d.side_channel.sent)
    return [int(frames[1]) for _, frames in d.side_channel.sent]


def test_abort_while_the_producer_computes(decode):
    """Abort shuts the call's socket. A real producer then aborts its request
    and makes no hand-off; one that still answers gets it released."""
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    d.producer.gate = threading.Event()
    try:
        preempt(d, seq)
        assert d.sched.abort_request(seq.id) is True
    finally:
        d.producer.gate.set()
    assert seq.id not in d.sched.preempt_repull
    assert seq.status == SequenceStatus.FINISHED
    assert seq.leave_reason == "aborted"
    assert [s.id for s in d.sched.take_rejected()] == [seq.id]
    # Not idle until the call it gave up on has ended.
    assert d.sched._repulls_busy()
    for call in list(d.sched.preempt_repull._given_up):
        call.future.result(timeout=10)
    d.step()
    assert d.sched.is_finished()
    assert released(d) == [1001]
    stats = d.sched.preempt_repull.stats
    assert (stats["aborted"], stats["released"], stats["unclaimed"]) == (1, 1, 0)


def test_abort_after_the_producer_answered_releases_its_handoff(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    preempt(d, seq)
    d.wait_repulls()
    assert d.sched.abort_request(seq.id) is True
    assert released(d) == [1001]
    assert seq.status == SequenceStatus.FINISHED
    assert [s.id for s in d.sched.take_rejected()] == [seq.id]
    d.step()
    assert seq not in d.sched.waiting
    assert d.sched.is_finished()


def test_abort_before_the_rearmed_receive_is_asked_for_releases_it(decode):
    """Answered and re-armed, but still waiting for admission (the decode is
    full): nothing has asked the producer for the push yet."""
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    preempt(d, seq)
    d.wait_repulls()
    d.sched._settle_repulls()
    assert seq in d.sched.waiting and seq.kv_transfer_params["do_remote_prefill"]
    assert d.sched.abort_request(seq.id) is True
    assert released(d) == [1001]
    assert d.sched.preempt_repull.stats["released"] == 1


def test_a_late_answer_after_a_timeout_is_released(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    now = [100.0]
    repull = d.sched.preempt_repull
    repull._clock = lambda: now[0]
    d.producer.gate = threading.Event()
    try:
        preempt(d, seq)
        now[0] += repull.timeout_s + 1
        d.step()
        assert repull.stats["recompute_timeout"] == 1
    finally:
        d.producer.gate.set()
    for call in list(repull._given_up):
        call.future.result(timeout=10)
    d.step()
    assert released(d) == [1001]


def test_a_release_that_cannot_be_sent_is_counted_unclaimed(decode):
    d = decode()
    seq = d.arrive(list(range(3, 17)))
    run_to_first_decode(d, seq)
    preempt(d, seq)
    d.wait_repulls()

    def refuse(params):
        raise OSError("no route to the producer")

    d.connector.release_handoff = refuse
    assert d.sched.abort_request(seq.id) is True
    stats = d.sched.preempt_repull.stats
    assert (stats["released"], stats["unclaimed"]) == (0, 1)
    assert "unclaimed 1" in d.sched.preempt_repull.summary()


@pytest.mark.parametrize(
    "decode_tp,params,expected",
    [
        # PP1 producer: a POP_DONE_RECV to the rank each consumer rank reads.
        (1, {}, [("tcp://10.0.0.9:6301", "pop", None)]),
        (
            2,
            {"tp_size": 2, "remote_tp_size": 2, "remote_dp_rank": 1},
            [
                ("tcp://10.0.0.9:6303", "pop", None),
                ("tcp://10.0.0.9:6304", "pop", None),
            ],
        ),
        # PP8 x TP1 producer (K3): one RELEASE per consumer rank to stage 0,
        # on its node (remote_pp_hosts[0]), which counts them.
        (
            1,
            {"remote_pp_size": 8, "remote_pp_hosts": ["p0"] * 4 + ["p1"] * 4},
            [("tcp://p0:6301", "release", {"consumers": 1, "decode_tp_rank": 0})],
        ),
        (
            2,
            {"remote_pp_size": 8, "remote_pp_hosts": ["p0"] * 8},
            [
                ("tcp://p0:6301", "release", {"consumers": 2, "decode_tp_rank": 0}),
                ("tcp://p0:6301", "release", {"consumers": 2, "decode_tp_rank": 1}),
            ],
        ),
    ],
)
def test_release_handoff_speaks_the_side_channel(decode_tp, params, expected):
    """`release_handoff` sends what a consumer rank sends once a receive ends
    (`MoRIIOConnector._notify_producer`), for every rank of the instance."""
    side_channel = SideChannel()
    conn = _consumer(side_channel)
    conn.tp_size = decode_tp
    constants = _moriio_constants()
    conn.release_handoff({**handoff([1, 2, 3], transfer_id=77), **params})
    got = []
    for path, frames in side_channel.sent:
        if frames[0] == constants.POP_DONE_RECV:
            assert frames[1] == b"77"
            got.append((path, "pop", None))
        else:
            assert frames[0] == constants.RELEASE
            release = msgpack.loads(frames[1])
            assert release.pop("transfer_id") == 77
            got.append((path, "release", release))
    assert got == expected


def test_abort_shuts_the_socket_of_a_call_in_flight():
    shut = []

    class Sock:
        def shutdown(self, how):
            shut.append(how)

    call = _Call(seq=None, url=P_URL, sent_tokens=1, started=0.0)
    call.attach(Sock())
    call.abort()
    assert len(shut) == 1
    # A socket the thread attaches after the abort is shut at once.
    late = _Call(seq=None, url=P_URL, sent_tokens=1, started=0.0)
    late.abort()
    late.attach(Sock())
    assert len(shut) == 2


# ── request ids ───────────────────────────────────────────────────────────


def test_each_repull_is_a_new_producer_request(decode):
    """The producer names every re-pull's transfer itself, and the decode
    keeps one mapping per request: the previous transfer id is forgotten."""
    d = decode()
    seq = d.arrive(list(range(3, 17)), transfer_id="p-first")
    run_to_first_decode(d, seq)
    seen = []
    for _ in range(2):
        d.step()
        preempt(d, seq)
        d.wait_repulls()
        d.step()
        seen.append(d.connector.request_id_to_transfer_id[seq.id])
        d.receive(seq)
        d.step()
    assert seen == [1001, 1002]
    assert set(d.connector.transfer_id_to_request_id) == {1002}
    for sent in d.producer.bodies:
        assert "request_id" not in sent["body"]
    # The decode keeps its own request: one stream, under one id.
    assert list(d.stream) == [seq.id]


# ── configuration ─────────────────────────────────────────────────────────


def test_from_config_refuses_an_unusable_repull(monkeypatch):
    config = SimpleNamespace(preemption_mode="repull")
    consumer = SimpleNamespace(is_producer=False, supports_preempt_repull=True)
    monkeypatch.delenv("ATOM_PD_REPULL_PREFILL_URL", raising=False)
    monkeypatch.delenv("ATOM_PD_REPULL_PREFILL_PORT", raising=False)
    with pytest.raises(ValueError, match="ATOM_PD_REPULL_PREFILL_URL"):
        PreemptRepull.from_config(config, consumer)
    monkeypatch.setenv("ATOM_PD_REPULL_PREFILL_URL", "10.0.0.9:8000")
    with pytest.raises(ValueError, match="not an http"):
        PreemptRepull.from_config(config, consumer)
    monkeypatch.setenv("ATOM_PD_REPULL_PREFILL_URL", P_URL)
    for connector in (
        None,
        SimpleNamespace(is_producer=True, supports_preempt_repull=True),
        SimpleNamespace(is_producer=False),
    ):
        with pytest.raises(ValueError, match="P/D consumer"):
            PreemptRepull.from_config(config, connector)
    assert PreemptRepull.from_config(SimpleNamespace(), consumer) is None
    repull = PreemptRepull.from_config(config, consumer)
    try:
        assert repull.producer_url({"remote_host": "x"}) == P_URL
    finally:
        repull.close()


def test_the_port_form_reaches_each_producers_stage0_host(monkeypatch):
    monkeypatch.delenv("ATOM_PD_REPULL_PREFILL_URL", raising=False)
    monkeypatch.setenv("ATOM_PD_REPULL_PREFILL_PORT", "8000")
    consumer = SimpleNamespace(is_producer=False, supports_preempt_repull=True)
    repull = PreemptRepull.from_config(
        SimpleNamespace(preemption_mode="repull"), consumer
    )
    try:
        pp = {
            "remote_host": "mgmt",
            "remote_pp_size": 8,
            "remote_pp_hosts": ["p0"] * 4 + ["p1"] * 4,
        }
        assert repull.producer_url(pp) == "http://p0:8000"
        assert (
            repull.producer_url({"remote_host": "10.1.1.1"}) == "http://10.1.1.1:8000"
        )
        assert (
            repull.producer_url({"remote_host": "fd00::1"}) == "http://[fd00::1]:8000"
        )
        assert repull.producer_url({}) is None
    finally:
        repull.close()
    assert producer_stage0_host({"remote_pp_size": 1, "remote_host": "h"}) == "h"


def test_merge_handoff_keeps_the_router_fields_and_replaces_the_transfer():
    old = handoff([1, 2, 3], transfer_id="p-old", chunked_transfer=True)
    old.update(local_slot_index=5, num_computed_blocks=1, do_remote_prefill=False)
    old["remote_dp_size"] = 2
    new = {
        "do_remote_prefill": True,
        "transfer_id": 9,
        "remote_block_ids": [7],
        "first_token_id": 11,
        "tp_size": 1,
        "dp_rank": 1,
    }
    merged = merge_handoff(old, new)
    assert merged["transfer_id"] == 9
    assert merged["remote_block_ids"] == [7]
    assert merged["first_token_id"] == 11
    assert merged["remote_dp_size"] == 2
    assert merged["remote_dp_rank"] == 1
    assert merged["do_remote_prefill"] is True
    for gone in ("local_slot_index", "num_computed_blocks", "chunked_transfer"):
        assert gone not in merged
    assert "draft_token_ids" not in merged


# ── the HTTP leg ──────────────────────────────────────────────────────────


@pytest.fixture
def p_server():
    hold = threading.Event()
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            seen.append((self.path, dict(self.headers), body))
            if body.get("hold"):
                hold.wait(10)
            status = 200 if body["prompt"] else 400
            data = json.dumps({"kv_transfer_params": {"seen": len(body["prompt"])}})
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", seen, hold
    hold.set()
    server.shutdown()
    server.server_close()


def test_post_completion_round_trip(p_server):
    url, seen, _ = p_server
    call = _Call(seq=None, url=url, sent_tokens=3, started=0.0)
    answer = post_completion(
        url, {"prompt": [1, 2, 3]}, 5.0, call, {"X-Session-ID": "s"}
    )
    assert answer == {"kv_transfer_params": {"seen": 3}}
    path, headers, body = seen[0]
    assert path == "/v1/completions"
    assert headers["X-Session-ID"] == "s"
    assert body == {"prompt": [1, 2, 3]}
    with pytest.raises(RepullError, match="HTTP 400"):
        post_completion(url, {"prompt": []}, 5.0, call)


def test_an_aborted_call_stops_waiting_for_the_producer(p_server):
    url, _, _ = p_server
    call = _Call(seq=None, url=url, sent_tokens=1, started=0.0)
    errors = []

    def run():
        try:
            post_completion(url, {"prompt": [1], "hold": True}, 30.0, call)
        except Exception as error:  # noqa: BLE001 - recorded for the assert
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    for _ in range(100):
        if call._sock is not None:
            break
        threading.Event().wait(0.02)
    call.abort()
    thread.join(5)
    assert not thread.is_alive()
    assert errors
