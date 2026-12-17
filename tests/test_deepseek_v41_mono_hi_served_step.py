# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The DSpark proposer on the builder's routing decision (``AttentionMetaData.served_by_round``): a step the model's
decode round served wrote the draft's context KV inside the target forward; every other step (a 6-token prefill of
the served shape included) is ATOM's write. The anchors are staged by the proposer on every step, from the next ids
the runner gathered from the TP-broadcast ids. CPU, the proposer's own code.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils.forward_context import RoundService


@pytest.fixture(scope="module")
def proposer_module():
    with atom_without_aiter() as load:
        yield load("atom.spec_decode.dspark_proposer")


def _context(monkeypatch, module, service, slot_mapping=None):
    fwd = SimpleNamespace(
        attn_metadata=SimpleNamespace(
            served_by_round=service, slot_mapping=slot_mapping
        ),
        context=SimpleNamespace(scheduled_bs=1),
    )
    monkeypatch.setattr(module, "get_forward_context", lambda: fwd)


def _proposer(module, writes):
    p = module.DSparkProposer.__new__(module.DSparkProposer)
    p._fused_meta = False  # the generic block metadata path
    p.model = SimpleNamespace(
        # Each tap's shape, so a proposer that joined the taps first fails.
        write_context_kv=lambda taps, positions, slots: writes.append(
            [tap.shape for tap in taps]
        ),
        kv_pool_spec=None,
        vocab_size=100,
    )
    p.aux_for = lambda hidden: [hidden, hidden]
    # No draft window kept as state: no ring slots among the forward vars.
    p.runner = SimpleNamespace(forward_vars={})
    bufs = {
        "anchor_ids": torch.full((4,), -1, dtype=torch.int64),
        "anchor_positions": torch.full((4,), -1, dtype=torch.int64),
    }
    p.block = SimpleNamespace(
        buffer=lambda name, bs: bufs[name][:bs],
        stage=lambda bs, inputs: {k: v.clone() for k, v in inputs.items()},
    )
    return p


@pytest.mark.parametrize(
    "service, written",
    [
        (
            RoundService.NONE,
            True,
        ),  # ATOM's forward, a 6-token prefill of the served shape among them
        (RoundService.FORWARD, False),
        (RoundService.LEAN, False),
    ],
)
def test_the_context_write_follows_the_routing_decision(
    monkeypatch, proposer_module, service, written
):
    writes = []
    _context(monkeypatch, proposer_module, service)
    p = _proposer(proposer_module, writes)
    p.compute_draft_kv(torch.arange(6), torch.zeros(6, 4), None)
    assert writes == ([[torch.Size([6, 4])] * 2] if written else [])


def test_a_draft_window_kept_as_state_writes_the_context_at_its_ring_slots(
    monkeypatch, proposer_module
):
    """Each row's ring slot (`draft_ring_slots`), not the target's slot, which
    would address the ring pool with the target's page ids."""
    slots = []
    _context(monkeypatch, proposer_module, RoundService.NONE, torch.arange(6))
    p = _proposer(proposer_module, [])
    p.model.write_context_kv = lambda taps, positions, slot_mapping: slots.append(
        slot_mapping
    )
    ring = SimpleNamespace(gpu=torch.arange(100, 108))
    p.runner = SimpleNamespace(forward_vars={"draft_ring_slots": ring})
    # What `_build_draft_model` binds for a `DraftWindowStateBuilder`.
    p._write_context = p._write_window_state_context
    p.compute_draft_kv(torch.arange(6), torch.zeros(6, 4), None)
    [written] = slots
    assert written.tolist() == list(range(100, 106))


@pytest.mark.parametrize(
    "service", [RoundService.NONE, RoundService.FORWARD, RoundService.DEVICE]
)
def test_the_anchors_are_the_next_ids_on_every_step(
    monkeypatch, proposer_module, service
):
    """Served or not, the proposer stages the anchors from the next ids it is handed (the runner's gather from the
    TP-broadcast ids): the forward stages none."""
    ids = torch.tensor([7, 9])
    positions = torch.arange(12)
    rows = torch.tensor([5, 11])
    _context(monkeypatch, proposer_module, service)
    proposer = _proposer(proposer_module, [])
    staged = proposer._stage_anchors(proposer.block, 2, ids, positions, rows)
    assert staged["anchor_ids"].tolist() == [7, 9]
    assert staged["anchor_positions"].tolist() == [5, 11]


def test_the_context_writer_and_block_tail_are_bound_once_by_the_kv_builder(
    proposer_module,
):
    """`_bind_kv_writers`: a pool's slots by default, the window state ring's
    slots for a `DraftWindowStateBuilder`, the KDA-slot ring's own writer and
    block tail for a `DraftRingKvBuilder`; nothing chosen per step."""
    from atom.spec_decode.draft_kv import DraftKvBuilder, DraftRingKvBuilder
    from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

    cls = proposer_module.DSparkProposer
    model = SimpleNamespace()
    for builder in (None, DraftKvBuilder.__new__(DraftKvBuilder)):
        p = cls.__new__(cls)
        p._bind_kv_writers(builder, model)
        assert p._write_context.__func__ is cls._write_pooled_context
        assert p._block_tables.__func__ is cls._pooled_block_tables
        assert p._block_tail.__func__ is cls._pooled_block_tail
    p = cls.__new__(cls)
    p._bind_kv_writers(DraftWindowStateBuilder.__new__(DraftWindowStateBuilder), model)
    assert p._write_context.__func__ is cls._write_window_state_context
    assert p._block_tables.__func__ is cls._window_state_block_tables
    assert p._block_tail.__func__ is cls._pooled_block_tail
    ring = DraftRingKvBuilder.__new__(DraftRingKvBuilder)
    p = cls.__new__(cls)
    p._bind_kv_writers(ring, model)
    assert p._write_context.func.__func__ is DraftRingKvBuilder.write_context
    assert p._write_context.args == (model,) and p._ring_kv is ring
    assert p._block_tail.__func__ is cls._ring_block_tail


def test_only_the_window_ring_keeps_the_capture_from_warming_its_write(
    proposer_module,
):
    """`draft_kv_warmable`: the decode-graph capture may warm a pool's or a
    window state ring's context write, not the KDA-slot ring's, whose write
    takes a plan the capture's dummy rows never stage."""
    from atom.spec_decode.draft_kv import DraftKvBuilder, DraftRingKvBuilder
    from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

    cls = proposer_module.DSparkProposer
    model = SimpleNamespace()
    for builder in (
        None,
        DraftKvBuilder.__new__(DraftKvBuilder),
        DraftWindowStateBuilder.__new__(DraftWindowStateBuilder),
    ):
        p = cls.__new__(cls)
        p._bind_kv_writers(builder, model)
        assert p.draft_kv_warmable
    p = cls.__new__(cls)
    p._bind_kv_writers(DraftRingKvBuilder.__new__(DraftRingKvBuilder), model)
    assert not p.draft_kv_warmable


def test_building_the_draft_binds_its_kv_writers(monkeypatch, proposer_module):
    """`_build_draft_model` hands the draft KV builder it gets to
    `_bind_kv_writers`: a draft window kept as per-request state gets the
    ring's context writer and block table, chosen once."""
    from atom.config import CompilationConfig
    from atom.spec_decode import draft_kv
    from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

    cls = proposer_module.DSparkProposer
    builder = DraftWindowStateBuilder.__new__(DraftWindowStateBuilder)
    monkeypatch.setattr(draft_kv, "draft_kv_builder", lambda runner, hf, model: builder)
    p = cls.__new__(cls)
    p.speculative_config = SimpleNamespace(
        draft_model_hf_config=SimpleNamespace(),
        draft_kv_dtype="bf16",
        use_dspark_with_draft=lambda: True,
    )
    p.runner = SimpleNamespace()
    p.config = SimpleNamespace(
        kv_cache_dtype="bf16",
        hf_config=SimpleNamespace(num_hidden_layers=3),
        compilation_config=CompilationConfig(),
    )
    p._build_draft_model(lambda cfg, layer_offset: object())
    assert p.runner.draft_kv_builder is builder
    assert p._write_context.__func__ is cls._write_window_state_context
    assert p._block_tables.__func__ is cls._window_state_block_tables
