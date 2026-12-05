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
