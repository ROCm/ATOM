# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``--max-num-decode-seqs``: a P/D decode rank holds more requests
(``--max-num-seqs``) than it decodes at once.

The others wait for their KV or, with it here, for a decode to end, in the order
their KV landed. The batch stays that of the smaller number, and so do its graphs,
its buffers and an expert kernel's rows; the per-request state grows."""

import argparse
import itertools
import json
import pickle
import random
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter
from conftest import MockConfig
from test_dp_remote_admission import MooncakeLike, make_rank
from test_kimi_k3_dep16_decode import _decide_group, _decoding
from test_mixed_kv_reserve import _budgeted_runner
from test_pd_chunked_transfer import decode_worker, idle_producer
from test_pd_early_handoff import (
    _d_scheduler,
    _drive,
    _p_scheduler,
    _pair,
    _relay,
    _wire,
)

from atom.config import Config
from atom.kv_transfer.disaggregation.pd_admission import PdAdmissionController
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.model_engine.arg_utils import EngineArgs
from atom.model_engine.capabilities import resident_seqs_of
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

MOONCAKE = {"kv_connector": "mooncake"}
CONSUMER = {**MOONCAKE, "kv_role": "kv_consumer"}
STORE = {"kv_connector": "mooncake_store", "kv_role": "kv_both"}


# --------------------------------------------------------------- the config


def _server(**fields):
    return SimpleNamespace(
        **{
            "max_num_seqs": 16,
            "max_num_decode_seqs": 13,
            "max_num_resident_seqs": None,
            "kv_transfer_config": CONSUMER,
            "pipeline_parallel_size": 1,
            "enable_mixed_prefill_decode": False,
            "enable_rapidserve": False,
            **fields,
        }
    )


@pytest.mark.parametrize(
    "decoding, batch, resident",
    [(13, 13, 16), (1, 1, 16), (16, 16, 16), (None, 16, 16)],
)
def test_the_batch_is_what_decodes_and_the_rest_is_held(decoding, batch, resident):
    config = _server(max_num_decode_seqs=decoding)
    Config._split_decode_seqs(config)
    assert (config.max_num_seqs, resident_seqs_of(config)) == (batch, resident)
    # Not split: nothing reads other than before.
    assert (config.max_num_resident_seqs is None) is (batch == resident)


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"max_num_decode_seqs": 17}, "between 1 and --max-num-seqs=16, got 17"),
        ({"max_num_decode_seqs": 0}, "between 1 and"),
        ({"max_num_decode_seqs": True}, "between 1 and"),
        ({"kv_transfer_config": {}}, "only a P/D decode"),
        (
            {"kv_transfer_config": {**MOONCAKE, "kv_role": "kv_producer"}},
            "only a P/D decode",
        ),
        ({"kv_transfer_config": STORE}, "only a P/D decode"),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "multi",
                    "connectors": [CONSUMER, STORE],
                }
            },
            "a connector beside the P/D one",
        ),
        ({"pipeline_parallel_size": 2}, "pipeline_parallel_size 1"),
        ({"enable_mixed_prefill_decode": True}, "--enable-mixed-prefill-decode"),
        ({"enable_rapidserve": True}, "--enable-rapidserve"),
    ],
)
def test_refused_where_it_is_not_for_the_server(fields, reason):
    config = _server(**fields)
    with pytest.raises(ValueError, match=f"--max-num-decode-seqs.*{reason}"):
        Config._split_decode_seqs(config)


@pytest.fixture
def server_config(monkeypatch, tmp_path):
    """A real `Config` from a decode server's command line."""
    monkeypatch.setattr(  # AITER's quantization types are not here
        "atom.config.QuantizationConfig",
        lambda *_, **__: SimpleNamespace(exclude_layers=[], compute_hash=str),
    )
    model = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 8,
        "vocab_size": 100,
    }
    (tmp_path / "config.json").write_text(json.dumps(model))

    def build(*flags):
        line = ["--model", str(tmp_path), "--kv-transfer-config", json.dumps(CONSUMER)]
        parser = EngineArgs.add_cli_args(argparse.ArgumentParser())
        args = EngineArgs.from_cli_args(parser.parse_args([*line, *flags]))
        kwargs = args._get_engine_kwargs()
        names = {field for field in Config.__dataclass_fields__}
        return Config(str(tmp_path), **{k: v for k, v in kwargs.items() if k in names})

    return build


def test_the_command_line_reaches_every_process(server_config):
    config = server_config("--max-num-seqs", "16", "--max-num-decode-seqs", "13")
    assert (config.max_num_seqs, resident_seqs_of(config)) == (13, 16)
    # The engine and its workers get the config pickled.
    copy = pickle.loads(pickle.dumps(config))
    assert (copy.max_num_seqs, resident_seqs_of(copy)) == (13, 16)
    # What was compiled for a batch of 13 serves this one.
    plain = server_config("--max-num-seqs", "13")
    assert resident_seqs_of(plain) == plain.max_num_seqs == 13
    assert config.compute_hash() == plain.compute_hash()


# ---------------------------------------------------------------- the runner


def test_a_state_slot_for_every_request_held(monkeypatch, caplog):
    with atom_without_aiter() as load:
        runner, _ = _budgeted_runner(
            monkeypatch,
            load("atom.model_engine.model_runner"),
            paged_state=True,
            daemon_extra_gib=0,
            keeps_request_state=False,
        )
        runner.config.max_num_resident_seqs = 7
        with caplog.at_level("INFO", logger="atom"):
            runner.get_num_blocks()
    assert runner.config.max_num_seqs == 4  # what a batch and its buffers take
    assert runner.config.pool_entries["state"] == 7
    assert any("max_slots=7" in record.message for record in caplog.records)


# ------------------------------------------------------------- the scheduler


def _request(first, *, remote=True, max_tokens=3, has_state=False):
    return Sequence(
        list(range(first, first + 8)),
        4,
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        kv_transfer_params=(
            {"do_remote_prefill": True, "first_token_id": 42} if remote else None
        ),
        has_per_req_cache=has_state,
    )


def _receiving(sched):
    """The receives whose KV is still on its way."""
    return [seq for seq in sched.waiting if sched._still_loading(seq)]


class Decode:
    """A decode rank's scheduler, `seats` of its `places` in the batch."""

    def __init__(self, seats, places, **config):
        self.sched = Scheduler(
            MockConfig(
                num_kvcache_blocks=config.pop("num_kvcache_blocks", 80),
                max_num_seqs=seats,
                max_num_resident_seqs=places,
                **config,
            )
        )
        self.sched.kv_connector = MooncakeLike()
        self.seats, self.places = seats, places

    def step(self):
        """One pass and its forward: the ids it decoded. `held` is what the pass left:
        (requests in the batch, requests held)."""
        sched = self.sched
        out = sched.schedule()
        self.held = (len(sched.running), self.resident)
        assert len(sched.running) <= self.seats
        if out is None or not out[1]:
            return []
        batch, seqs = out
        assert batch.total_seqs_num <= self.seats
        ids = list(seqs)
        result = ScheduledBatchOutput(ids, [(7,)] * len(ids), None, None, None)
        sched.postprocess(list(seqs.values()), result, batch=batch)
        return ids

    def land(self, *seqs):
        for seq in seqs:
            self.sched._update_from_kv_xfer_finished(
                KVConnectorOutput(finished_recving={seq.id})
            )

    @property
    def resident(self):
        return len(self.sched.running) + self.sched._num_parked_remote_kv


def test_receives_beyond_the_batch_wait_with_their_kv_in_the_order_it_landed():
    rank = Decode(seats=2, places=5)
    a, b, c, d, e, late = seqs = [_request(10 * i) for i in range(1, 7)]
    rank.sched.extend(seqs)
    assert rank.step() == []
    # Five parked, each with its blocks; the sixth finds no place.
    assert [bool(seq.block_table) for seq in seqs] == [True] * 5 + [False]
    assert rank.resident == 5

    # A request ends with its second step here: its first token came with its KV.
    rank.land(d, b)
    assert rank.step() == [d.id, b.id]
    rank.land(e)
    rank.land(a)
    # The batch is full: they keep their blocks and their places, and wait.
    assert rank.step() == [d.id, b.id] and rank.held == (2, 5)
    assert e.status == a.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not late.block_table
    # d and b have ended. e's KV landed before a's, though a was admitted first; c,
    # still receiving, holds nobody up; a place is free for the sixth.
    assert rank.step() == [e.id, a.id] and rank.held == (2, 4)
    assert late.block_table
    rank.land(c)
    assert rank.step() == [e.id, a.id]
    assert rank.step() == [c.id]
    rank.land(late)
    assert rank.step() == [c.id, late.id]
    assert rank.step() == [late.id]
    assert rank.step() == []
    kv = rank.sched.block_manager.kv
    assert kv.num_free == kv.num_usable_blocks and rank.resident == 0


def test_every_request_held_has_a_seat_without_the_setting():
    """The same arrivals at one number: nothing is held beside a full batch."""
    rank = Decode(seats=2, places=None)
    seqs = [_request(10 * i) for i in range(1, 5)]
    rank.sched.extend(seqs)
    rank.step()
    assert [bool(seq.block_table) for seq in seqs] == [True, True, False, False]
    rank.land(*seqs[:2])
    assert rank.step() == [seq.id for seq in seqs[:2]]
    assert rank.resident == rank.sched.max_num_resident_seqs == 2


def test_a_request_that_prefills_here_gets_a_seat_while_receives_keep_coming():
    """A preempted decode recomputes its prompt here. Receives that arrive behind it
    are not admitted past it, or a landed one would take each seat that frees."""
    rank = Decode(seats=1, places=3)
    rank.sched.extend([_request(10), _request(20), _request(30)])
    rank.step()
    local = _request(100, remote=False)
    rank.sched.add(local)
    decoded = []
    for turn in range(40):
        rank.sched.add(_request(200 + 10 * turn))
        rank.land(*_receiving(rank.sched))
        decoded += [i for i in rank.step() if i not in decoded]
        if local.id in decoded:
            break
    # Behind the three held when it came, and nobody else.
    assert decoded.index(local.id) == 3


def test_an_abort_gives_the_place_back_once_no_write_can_come():
    rank = Decode(seats=1, places=3)
    running, landed, receiving = seqs = [
        _request(10 * i, max_tokens=99) for i in range(1, 4)
    ]
    waiting = [_request(100), _request(110)]
    rank.sched.extend([*seqs, *waiting])
    rank.step()
    rank.land(running, landed)
    assert rank.step() == [running.id] and rank.held == (1, 3)

    # Its KV is here and no seat was free: nothing writes its blocks any more.
    assert rank.sched.abort_request(landed.id)
    assert not landed.block_table and rank.resident == 2
    assert rank.step() == [running.id] and rank.held == (1, 3)
    assert waiting[0].block_table and not waiting[1].block_table

    # Its KV is on its way: blocks and place stay until the connector reports.
    assert rank.sched.abort_request(receiving.id)
    assert rank.step() == [running.id] and rank.held == (1, 3)
    assert receiving.block_table and not waiting[1].block_table
    rank.land(receiving)
    assert not receiving.block_table and rank.resident == 2
    assert rank.step() == [running.id] and waiting[1].block_table


def test_a_failed_receive_frees_its_place_beside_a_full_batch():
    rank = Decode(seats=1, places=2)
    running, failing, waiting = seqs = [
        _request(10 * i, max_tokens=9) for i in (1, 2, 3)
    ]
    rank.sched.extend(seqs)
    rank.step()
    rank.land(running)
    assert rank.step() == [running.id] and not waiting.block_table
    rank.sched._update_from_kv_xfer_finished(
        KVConnectorOutput(failed_recving={failing.id})
    )
    assert rank.sched.take_rejected() == [failing]
    assert rank.step() == [running.id] and waiting.block_table


def test_admission_credits_cover_a_receive_that_waits_for_a_seat():
    """`pd_admission` counts it as growing until its first step, so its first decode
    finds the blocks that the receives behind it would have taken."""
    rank = Decode(seats=1, places=4, num_kvcache_blocks=15)
    sched = rank.sched
    sched.kv_connector.supports_pd_admission = True
    sched.kv_connector.pd_receive_block_offset = lambda seq, blocks, cached: (
        0 if (seq.kv_transfer_params or {}).get("do_remote_prefill") else None
    )
    sched.pd_admission = PdAdmissionController(
        None,
        4,
        sched.kv_connector,
        sched.block_manager,
        reserve_tokens=8,
        first_decode_tokens=4,
    )
    seqs = [_request(10 * i, max_tokens=9) for i in range(1, 5)]
    sched.extend(seqs)
    rank.step()
    # A request holds 2 blocks and may grow by 2: the fourth would leave too few.
    assert [bool(seq.block_table) for seq in seqs] == [True, True, True, False]
    rank.land(*seqs[:3])
    rank.step()
    assert sched.pd_admission.pending_states == {
        "receiving": 0,
        "ready": 2,
        "cancel_draining": 0,
    }
    assert not seqs[3].block_table
    while not sched.is_finished():
        rank.land(*_receiving(sched))
        rank.step()
    assert sched.total_preemptions == 0
    assert sched.block_manager.kv.num_free == 15


@pytest.mark.parametrize("has_state", [False, True], ids=["kv", "kv+state"])
@pytest.mark.parametrize("extra", [1, 3])
def test_random_traffic_keeps_the_bounds_and_leaks_nothing(extra, has_state):
    for seed in range(12):
        rng = random.Random(seed)
        seats = rng.choice([1, 2, 5])
        places = seats + extra
        state = (
            {"pool_entries": {"state": places}, "pool_entries_per_req": {"state": 1}}
            if has_state
            else {}
        )
        rank = Decode(seats, places, num_kvcache_blocks=60, **state)
        sched, live, landed, decoded = rank.sched, {}, [], []
        firsts = itertools.count(1000, 10)
        for step in itertools.count():
            assert step < 5000, (seed, [seq.status for seq in sched.waiting])
            for _ in range(rng.choice([0, 0, 1, 2]) if step < 120 else 0):
                seq = _request(
                    next(firsts), max_tokens=rng.randrange(1, 9), has_state=has_state
                )
                live[seq.id] = seq
                sched.add(seq)
            for seq in _receiving(sched):
                if rng.random() < 0.3:
                    landed.append(seq.id)
                    rank.land(seq)
            if live and rng.random() < 0.05:
                gone = live[rng.choice(sorted(live))]
                if gone.id in landed and gone.id not in decoded:
                    landed.remove(gone.id)
                sched.abort_request(gone.id)
            decoded += [i for i in rank.step() if i not in decoded]
            seated, held = rank.held
            assert held <= places
            # No seat is empty while a request with its KV here waits.
            assert seated == seats or not set(landed) - set(decoded), (seed, step)
            for seq in [*sched.take_rejected(), *live.values()]:
                if seq.status == SequenceStatus.FINISHED:
                    live.pop(seq.id, None)
            if step > 120 and not live and not sched.deferred_free_blocks:
                break
            # An aborted receive ends with the connector's report.
            for seq in list(sched.deferred_free_blocks.values()):
                rank.land(seq)
        assert decoded == landed, seed  # first decode in the order of landing
        assert sched.block_manager.kv.num_free == 60 and rank.resident == 0
        if has_state:
            assert sched.block_manager.state.num_free() == places


# ------------------------------------------------- sixteen ranks in lockstep


def test_sixteen_ranks_replay_one_recorded_graph_at_most_thirteen_wide(monkeypatch):
    """Graphs are recorded for 1 to 13 requests and an expert tile takes 96 rows.
    Ranks that hold up to 16 requests, each with another number landed, never ask
    for a wider step, and all run the same one."""
    seats, places, rows = 13, 16, 7
    rng = random.Random(0)
    ranks = []
    for index in range(16):
        monkeypatch.setenv("ATOM_DP_ROBUST", "1")
        config = MockConfig(
            num_kvcache_blocks=400, max_num_seqs=seats, max_num_resident_seqs=places
        )
        ranks.append(make_rank(monkeypatch, 16, config, MooncakeLike()).sched)
        held = places if index % 3 == 0 else rng.randrange(places)
        ranks[-1].extend(
            [_request(1000 * index + 10 * i, max_tokens=99) for i in range(held)]
        )
        ranks[-1].schedule()
    monkeypatch.setattr("test_kimi_k3_dep16_decode.SEATS", seats)  # its ladder's end
    widest = 0
    for _ in range(12):
        batches = []
        for sched in ranks:
            for seq in _receiving(sched):
                if rng.random() < 0.4:
                    sched._update_from_kv_xfer_finished(
                        KVConnectorOutput(finished_recving={seq.id})
                    )
            out = sched.schedule()
            batches.append(0 if out is None else out[0].total_seqs_num_decode)
        modes, _ = _decide_group(monkeypatch, _decoding(batches))
        ((running_bs, running_tokens, replays),) = {
            (mode.running_bs, mode.running_tokens, mode.use_cudagraph) for mode in modes
        }
        assert replays and running_bs == max(1, *batches) <= seats
        assert running_tokens == running_bs * rows <= 96
        widest = max(widest, running_bs)
    assert widest == seats
    assert max(len(s.running) + s._num_parked_remote_kv for s in ranks) == places


# --------------------------------------------- the real connector, chunked KV


def test_kv_arrives_chunk_by_chunk_for_a_request_that_has_no_seat(
    monkeypatch, seq_factory
):
    """Early handoff on both sides, one seat and three places. While the first
    decodes, prefill computes the other two and their pages go straight into the
    blocks they hold; they decode as their KV was complete."""
    p = _p_scheduler(monkeypatch, num_blocks=9)
    d = _d_scheduler(monkeypatch, num_blocks=12)
    d.max_num_seqs, d.extra_resident_seqs = 1, 2
    pairs = [
        _pair(seq_factory, f"early-{name}", list(range(start, start + 10)))
        for name, start in (("a", 0), ("b", 20), ("c", 40))
    ]
    pairs[0][1].max_tokens = 12
    p.extend([ps for ps, _ in pairs])
    pw, _, _src, destinations = idle_producer()
    dw = decode_worker(destinations[0])
    _wire(pw, dw)
    held, relay = [], _relay(p, d, pairs)

    def watch():
        relay()
        held.append((len(d.running), d._num_parked_remote_kv))

    finished, _ = _drive(
        p, d, pw, dw, monkeypatch, lambda done: len(done) == 3, watch=watch
    )
    assert [seq.id for seq in finished] == [ds.id for _, ds in pairs]
    # Both others were received beside the one that decoded.
    assert (1, 2) in held and max(running for running, _ in held) == 1
    assert pw._notify_transfer_result.call_count == 3  # `_wire` asserts success
    assert d.block_manager.kv.num_free == 12 and p.block_manager.kv.num_free == 9
    assert not d.deferred_free_blocks and not p.deferred_free_blocks
