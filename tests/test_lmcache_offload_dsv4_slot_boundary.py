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


class _Engine:
    """`Scheduler` and connector, with a runner that writes the window rows."""

    def __init__(self, monkeypatch, *, budget, prefix_caching=False, drafts=0):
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
                state_checkpoint_interval_tokens=INTERVAL,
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
        self.chunks: list[tuple[int, int]] = []
        self.copies: dict[int, dict[int, int]] = {}
        self.saving: list = []
        self.sampled: dict[int, int] = {}

    def add(self, num_tokens: int, max_tokens: int) -> Sequence:
        seq = Sequence(
            list(range(1000, 1000 + num_tokens)),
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
                self.copies[spec.boundary_tokens] = {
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
                self.chunks.append((end - count, count))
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

    def prefill(self, num_tokens: int) -> None:
        while sum(count for _, count in self.chunks) < num_tokens:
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

    def assert_copies_are_whole(self) -> None:
        """Every saved SLOT holds what a request that resumes there reads: the
        window of its first token, less that token."""
        for boundary, rows in self.copies.items():
            reads = range(boundary - WINDOW + 1, boundary)
            assert [rows[p % self.ring.ring_slots] for p in reads] == list(reads)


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
    engine.add(end, max_tokens=80)
    engine.prefill(end)
    assert list(engine.copies) == [INTERVAL]

    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(decode_steps):
            engine.step()
        engine.finish_saves()
        engine.step()
        engine.step()

    engine.assert_copies_are_whole()
    assert list(engine.copies) == ([INTERVAL] if decode_steps else [INTERVAL, end])
    said = [r.getMessage() for r in caplog.records if "save skipped" in r.getMessage()]
    assert len(said) == bool(decode_steps)
    assert all(f"boundary={end} reason=earlier_save_in_flight" in s for s in said)


@pytest.mark.parametrize(
    "chunks_late, saved", [(0, [1, 2, 3, 4, 5]), (1, [1, 2, 4]), (2, [1, 3])]
)
def test_a_slot_inside_the_prompt_is_never_copied_late(monkeypatch, chunks_late, saved):
    """The next chunk moves the cursor off the boundary, so a SLOT that had to
    wait is given up rather than copied from a row that moved on."""
    engine = _Engine(monkeypatch, budget=INTERVAL)
    engine.add(5 * INTERVAL + 10, max_tokens=8)
    engine.step()
    for _ in range(5):
        for _ in range(chunks_late):
            engine.step()
        engine.finish_saves()
        engine.step()

    engine.assert_copies_are_whole()
    assert list(engine.copies) == [INTERVAL * n for n in saved]


def test_a_request_that_never_decodes_keeps_its_prompt_end_slot(monkeypatch):
    """`max_tokens=1`: nothing writes the row after the prefill, so its SLOT
    can wait for the earlier save."""
    engine = _Engine(monkeypatch, budget=INTERVAL)
    engine.add(2 * INTERVAL, max_tokens=1)
    engine.prefill(2 * INTERVAL)
    for _ in range(3):
        engine.step()
    engine.finish_saves()
    engine.step()

    engine.assert_copies_are_whole()
    assert list(engine.copies) == [INTERVAL, 2 * INTERVAL]


def test_a_forgotten_slot_is_not_copied_again_from_a_decoding_request(monkeypatch):
    """A failed load of another request, or eviction, drops the SLOT from those
    known to be stored while the request that saved it still decodes."""
    engine = _Engine(monkeypatch, budget=256)
    engine.add(INTERVAL, max_tokens=80)
    engine.step()
    engine.step()
    engine.finish_saves()
    engine.assert_copies_are_whole()
    assert list(engine.copies) == [INTERVAL]
    engine.copies.clear()

    engine.step()
    engine.connector._committed_sidecar_hashes.clear()
    engine.step()

    engine.assert_copies_are_whole()
    assert not engine.copies


def test_a_preempted_request_saves_its_prompt_end_only_where_a_chunk_ends_there(
    monkeypatch,
):
    """Its second prefill also covers what it had generated, so a chunk can run
    past the prompt's end."""
    for budget, saved in ((256, []), (INTERVAL, [INTERVAL])):
        engine = _Engine(monkeypatch, budget=budget)
        seq = engine.add(INTERVAL, max_tokens=80)
        for _ in range(5):
            engine.step()
        engine.finish_saves()
        assert engine.scheduler._preempt_one_running(seq)
        engine.sampled.clear()
        engine.copies.clear()
        engine.connector._committed_sidecar_hashes.clear()

        for _ in range(4):
            engine.step()

        engine.assert_copies_are_whole()
        assert list(engine.copies) == saved


def test_no_skip_is_reported_for_a_slot_already_stored(monkeypatch, caplog):
    """Another request stored the prompt's end; only the SLOT before it is
    saved again."""
    engine = _Engine(monkeypatch, budget=INTERVAL)
    seq = engine.add(2 * INTERVAL, max_tokens=80)
    hashes, _ = engine.connector._sidecar_hash_data(seq)
    engine.connector._committed_sidecar_hashes.add(hashes[2 * INTERVAL])

    with caplog.at_level(logging.WARNING, logger="atom"):
        for _ in range(5):
            engine.step()

    assert list(engine.copies) == [INTERVAL]
    assert "save skipped" not in caplog.text


def test_only_a_tracked_prompt_that_ends_on_a_boundary_is_marked(monkeypatch):
    for num_tokens, saves, interval, marks in (
        (INTERVAL, True, INTERVAL, 1),
        (INTERVAL + 1, True, INTERVAL, 0),
        (INTERVAL, False, INTERVAL, 0),
        (INTERVAL, True, 0, 0),
    ):
        engine = _Engine(monkeypatch, budget=256)
        engine.connector._do_save = saves
        engine.connector.sidecar_interval = interval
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
