# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSV4's SLOT saves driven by the real `Scheduler`: what the live row holds
when it is copied.

The connector's own tests hand it a request in the state a save needs. Here
the request goes through `allocate`, the forwards and `postprocess` with
deferred output, and a stand-in runner writes the window rows a forward
writes, at the addresses V4 writes them.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig, with_min_load

from atom.kv_transfer.disaggregation import ConnectorCompletion, KVConnectorOutput
from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.hybrid.dsv4.connector import (
    DSV4_CHECKPOINT_SAVE_CHANNEL,
    DSV4_PAGE_SAVE_CHANNEL,
    DSV4OffloadScheduler,
)
from atom.model_engine.page_unit_checkpoint import PagedStateCheckpointSpec
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.model_engine.state_runtime import StateRuntime, StateTransfer
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
from atom.sampling_params import SamplingParams

BLOCK, INTERVAL, WINDOW = 16, 64, 32
SPEC = PagedStateCheckpointSpec(10, 25, "test-layout-v1", image_bytes=25)
RUNTIME = StateRuntime(
    transfer=StateTransfer.copy(SPEC.layout_id), checkpoint_spec=SPEC
)
# The scheduler knows one stored SLOT: the next one stored evicts it.
ONE_SLOT_INDEX = {
    "kv_role": "offload",
    "kv_connector_extra_config": {"committed_sidecar_index_capacity": 1},
}


class _Engine:
    """`Scheduler` and connector, with a runner that writes the window rows."""

    def __init__(
        self,
        monkeypatch,
        *,
        budget,
        prefix_caching=False,
        drafts=0,
        kv_transfer_config=None,
        interval=INTERVAL,
    ):
        monkeypatch.setattr(
            offcfg, "build_lmcache_config", lambda _: SimpleNamespace(chunk_size=BLOCK)
        )
        monkeypatch.setattr(offcfg, "build_lmcache_metadata", lambda *_: object())
        spec = SimpleNamespace(num_speculative_tokens=drafts, use_dspark=lambda: False)
        config = with_min_load(
            MockConfig(
                kv_cache_block_size=BLOCK,
                num_kvcache_blocks=200,
                max_num_batched_tokens=budget,
                max_model_len=1024,
                enable_prefix_caching=prefix_caching,
                pool_entries={"state": 4},
                state_checkpoint_interval_tokens=interval,
                kv_transfer_config=kv_transfer_config or {"kv_role": "offload"},
                tensor_parallel_size=1,
                speculative_config=spec if drafts else None,
            )
        )
        self.connector = DSV4OffloadScheduler(config)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_kvconnector",
            lambda *_: self.connector,
        )
        self.scheduler = Scheduler(config, state_runtime=RUNTIME)
        self.drafts = drafts
        # One layer's window: `win_with_spec` rows of the slot.
        slots = WINDOW + drafts
        self.ring = WindowParams(
            ring_start=0,
            slot_rows=slots,
            ring_slots=slots,
            ring_stride=slots,
            run_rows=slots,
        )
        self.rows: dict[int, int] = {}
        self.prefilled: dict[int, int] = {}
        # (request, boundary) -> the rows its SLOT was saved with
        self.copies: dict[tuple[int, int], dict[int, int]] = {}
        self.saving: list = []
        self.sampled: dict[int, int] = {}

    def add(self, num_tokens: int, max_tokens: int, first: int = 1000) -> Sequence:
        """A request whose prompt is the tokens from `first` on."""
        seq = Sequence(
            list(range(first, first + num_tokens)),
            BLOCK,
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            has_per_req_cache=True,
        )
        self.scheduler.add(seq)
        return seq

    def copy_rows(self, meta) -> None:
        """What the worker does before the step's forward."""
        for req in meta.requests:
            self.saving.append(req.save_operation)
            if (spec := req.slot_save_spec) is not None:
                self.copies[req.req_id, spec.boundary_tokens] = {
                    i: self.rows.get(self.ring.index(spec.source_group, i))
                    for i in range(self.ring.ring_slots)
                }

    def step(self) -> None:
        scheduled = self.scheduler.schedule()
        if scheduled is None:  # idle: the engine still dispatches saves
            self.copy_rows(self.connector.build_connector_meta())
            return
        batch, seqs = scheduled
        self.copy_rows(batch.connector_meta_output)
        sampled = {}
        for i, seq in enumerate(seqs.values()):
            count, end = int(batch.num_scheduled_tokens[i]), int(batch.context_lens[i])
            if i < batch.total_seqs_num_prefill:
                self.prefilled[seq.id] = end
                if batch.is_final_chunk[i]:
                    sampled[seq.id] = 1
            else:
                sampled[seq.id] = count
            for pos in range(end - count, end):
                self.rows[self.ring.index(seq.state_slot, pos)] = pos
        # Deferred output: the tokens of the step before, every draft accepted.
        landed, self.sampled = self.sampled, sampled
        n = len(landed)
        self.scheduler.postprocess(
            list(seqs.values()),
            ScheduledBatchOutput(
                req_ids=list(landed),
                token_ids=[(7,) * count for count in landed.values()],
                num_rejected=np.zeros(n, dtype=np.int32),
                num_bonus=np.zeros(n, dtype=np.int32),
                draft_token_ids=(
                    np.full((n, self.drafts), 8, dtype=np.int32)
                    if self.drafts
                    else None
                ),
                is_deferred_out=True,
            ),
            batch=batch,
        )

    def prefill(self, seq: Sequence) -> None:
        while self.prefilled.get(seq.id, 0) < seq.num_prompt_tokens:
            self.step()

    def finish_saves(self) -> None:
        done, self.saving = self.saving, []
        self.scheduler._update_from_kv_xfer_finished(
            KVConnectorOutput(
                finished_saving=set(done),
                connector_completions={
                    ConnectorCompletion(channel, operation, True)
                    for operation in done
                    for channel in (
                        DSV4_PAGE_SAVE_CHANNEL,
                        DSV4_CHECKPOINT_SAVE_CHANNEL,
                    )
                },
            )
        )

    def saved(self, seq: Sequence) -> list[int]:
        """The boundaries `seq` saved a SLOT at. Every one holds what a request
        that resumes there reads: the window of its first token, less that
        token."""
        boundaries = [boundary for req, boundary in self.copies if req == seq.id]
        for boundary in boundaries:
            rows = self.copies[seq.id, boundary]
            reads = range(boundary - WINDOW + 1, boundary)
            assert [rows[p % self.ring.ring_slots] for p in reads] == list(reads)
        return boundaries


@pytest.mark.parametrize("drafts", [0, 3])
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("decode_steps", [0, 2, 5])
def test_a_prompt_end_slot_is_copied_before_decode_or_not_at_all(
    monkeypatch, caplog, decode_steps, prefix_caching, drafts
):
    """The SLOT before the prompt's end is still being saved when the prefill
    ends, and decode goes on writing the row for `decode_steps` steps."""
    engine = _Engine(
        monkeypatch, budget=INTERVAL, prefix_caching=prefix_caching, drafts=drafts
    )
    end = 2 * INTERVAL
    seq = engine.add(end, max_tokens=80)
    engine.prefill(seq)
    assert engine.saved(seq) == [INTERVAL]

    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(decode_steps):
            engine.step()
        engine.finish_saves()
        engine.step()
        engine.step()

    assert engine.saved(seq) == ([INTERVAL] if decode_steps else [INTERVAL, end])
    said = [r.getMessage() for r in caplog.records if "save skipped" in r.getMessage()]
    assert len(said) == bool(decode_steps)
    assert all(f"boundary={end} reason=earlier_save_in_flight" in s for s in said)


@pytest.mark.parametrize(
    "chunks_late, saved", [(0, [1, 2, 3, 4, 5]), (1, [1, 2, 4]), (2, [1, 3])]
)
def test_a_slot_inside_the_prompt_is_never_copied_late(monkeypatch, chunks_late, saved):
    """The next chunk moves the cursor off the boundary, so a SLOT whose turn
    has not come by then is given up, not copied from a row that moved on."""
    engine = _Engine(monkeypatch, budget=INTERVAL)
    seq = engine.add(5 * INTERVAL + 10, max_tokens=8)
    engine.step()
    for _ in range(5):
        for _ in range(chunks_late):
            engine.step()
        engine.finish_saves()
        engine.step()

    assert engine.saved(seq) == [INTERVAL * n for n in saved]


def test_a_request_that_never_decodes_keeps_its_prompt_end_slot(monkeypatch):
    """`max_tokens=1`: nothing writes the row after the prefill, so its SLOT
    can wait for the earlier save."""
    engine = _Engine(monkeypatch, budget=INTERVAL)
    seq = engine.add(2 * INTERVAL, max_tokens=1)
    engine.prefill(seq)
    for _ in range(3):
        engine.step()
    engine.finish_saves()
    engine.step()

    assert engine.saved(seq) == [INTERVAL, 2 * INTERVAL]


def test_a_forgotten_slot_is_not_copied_again_from_a_decoding_request(monkeypatch):
    """Another request's SLOT evicts it from those known to be stored, while the
    request that saved it still decodes."""
    engine = _Engine(monkeypatch, budget=256, kv_transfer_config=ONE_SLOT_INDEX)
    seq = engine.add(INTERVAL, max_tokens=80)
    engine.step()
    engine.step()
    engine.finish_saves()
    assert engine.saved(seq) == [INTERVAL]
    engine.copies.clear()

    other = engine.add(INTERVAL, max_tokens=80, first=5000)
    engine.prefill(other)
    engine.step()
    engine.finish_saves()
    engine.step()

    assert engine.saved(other) == [INTERVAL]
    assert engine.saved(seq) == []


@pytest.mark.parametrize("budget, saved", [(256, []), (INTERVAL, [INTERVAL])])
def test_a_preempted_request_saves_its_prompt_end_only_where_a_chunk_ends_there(
    monkeypatch, budget, saved
):
    """Its second prefill also covers what it had generated, so a chunk can run
    past the prompt's end. Its SLOT was evicted from the index meanwhile."""
    engine = _Engine(monkeypatch, budget=budget, kv_transfer_config=ONE_SLOT_INDEX)
    seq = engine.add(INTERVAL, max_tokens=80)
    for _ in range(5):
        engine.step()
    engine.finish_saves()
    other = engine.add(INTERVAL, max_tokens=80, first=5000)
    engine.prefill(other)
    engine.step()
    assert engine.saved(other) == [INTERVAL]
    # `other` is pinned by its running save, so this takes `seq`.
    assert engine.scheduler._preempt_one_running(other)
    assert seq in engine.scheduler.waiting
    engine.sampled.pop(seq.id)
    engine.finish_saves()
    engine.copies.clear()

    for _ in range(6):
        engine.step()

    assert engine.saved(seq) == saved


def test_no_skip_is_reported_for_a_slot_already_stored(monkeypatch, caplog):
    """Another request stored the prompt's end, and that evicted the SLOT before
    it: only that one is saved again."""
    engine = _Engine(monkeypatch, budget=INTERVAL, kv_transfer_config=ONE_SLOT_INDEX)
    first = engine.add(2 * INTERVAL, max_tokens=1)
    for _ in range(4):
        engine.step()
        engine.finish_saves()
    assert engine.saved(first) == [INTERVAL, 2 * INTERVAL]

    seq = engine.add(2 * INTERVAL, max_tokens=80)
    with caplog.at_level(logging.WARNING, logger="atom"):
        engine.prefill(seq)
        for _ in range(3):
            engine.step()

    assert engine.saved(seq) == [INTERVAL]
    assert "save skipped" not in caplog.text


@pytest.mark.parametrize(
    "num_tokens, kv_role, interval, marks",
    [
        (INTERVAL, "offload", INTERVAL, 1),
        (INTERVAL + 1, "offload", INTERVAL, 0),
        (INTERVAL, "kv_consumer", INTERVAL, 0),  # loads only, so it tracks no save
        (INTERVAL, "offload", 0, 0),  # no SLOT saves
    ],
)
def test_only_a_tracked_prompt_that_ends_on_a_boundary_is_marked(
    monkeypatch, num_tokens, kv_role, interval, marks
):
    engine = _Engine(
        monkeypatch,
        budget=256,
        kv_transfer_config={"kv_role": kv_role},
        interval=interval,
    )
    engine.add(num_tokens, max_tokens=80)
    for _ in range(3):
        engine.step()
    assert len(engine.connector._rows_past_prompt) == marks


@pytest.mark.parametrize("abandoned", [False, True])
def test_the_mark_goes_with_the_request(monkeypatch, abandoned):
    engine = _Engine(monkeypatch, budget=256)
    seq = engine.add(INTERVAL, max_tokens=4)
    for _ in range(3):
        engine.step()
    assert engine.connector._rows_past_prompt == {str(seq.id)}
    if abandoned:
        engine.connector.abandon_save(seq.id)
    else:
        for _ in range(6):
            engine.finish_saves()
            engine.step()
        assert not engine.scheduler.running

    assert not engine.connector._rows_past_prompt
