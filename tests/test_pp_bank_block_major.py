# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_BANK_BLOCK_MAJOR: Kimi-K3's residual bank over the PP IPC boundary
holds the same blocks as the token-major bank, with one copy a stage."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

H, LAYERS, BLOCK = 8, 93, 12
BLOCKS = -(-LAYERS // BLOCK)
kimi = pp_ipc = None


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global kimi, pp_ipc
    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
        pp_ipc = load("atom.distributed.pp_ipc")
        yield
    kimi = pp_ipc = None


def _stage(start, end, block_major):
    model = kimi.KimiLinearModel.__new__(kimi.KimiLinearModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        attn_res_block_size=BLOCK, num_hidden_layers=LAYERS, hidden_size=H
    )
    model.start_layer, model.end_layer = start, end
    model._bank_block_major = block_major
    return model


def _run(model, bank):
    """What the stage's layers do to the bank: fill the blocks they close."""
    for layer in range(model.start_layer, model.end_layer):
        if layer % BLOCK == 0:
            values = torch.arange(bank.shape[0] * H).view(-1, H) + 1000 * layer
            bank.select(1, layer // BLOCK).copy_(values.to(bank.dtype))


class _Ring:
    """A receiver over host memory: `send` is the peer's copies into slot 0."""

    def __init__(self, monkeypatch, model, max_tokens):
        rx = self.rx = pp_ipc.PPIpcReceiver.__new__(pp_ipc.PPIpcReceiver)
        empty = model.make_empty_intermediate_tensors(1, torch.bfloat16, "cpu")
        rx.layout = [(k, tuple(t.shape[1:])) for k, t in empty.tensors.items()]
        rx.dtype, rx.esize, rx.device = torch.bfloat16, 2, torch.device("cpu")
        rx.bank_blocks, rx._aux = model.pp_ipc_bank_blocks(), None
        rx.key_bytes = [max_tokens * torch.Size(s).numel() * 2 for _, s in rx.layout]
        rx.key_offs = [sum(rx.key_bytes[:j]) for j in range(len(rx.layout))]
        rx.slot_bytes = sum(rx.key_bytes)
        rx.buf = torch.zeros(rx.slot_bytes, dtype=torch.uint8)
        rx.src = rx.group = None
        rx.retired = SimpleNamespace(reap=lambda: None)
        rx.ready = SimpleNamespace(wait=lambda *a: None)
        rx.consumed = SimpleNamespace(record=lambda *a: None)
        monkeypatch.setattr(pp_ipc, "_recv_obj", lambda *a: self.meta)
        monkeypatch.setattr(pp_ipc, "_send_obj", lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)

    def send(self, tensors):
        for (key, _), off, limit in zip(
            self.rx.layout, self.rx.key_offs, self.rx.key_bytes
        ):
            t = tensors[key]
            assert t.is_contiguous()  # PPIpcSender._copy's contract
            raw = t.reshape(-1).view(torch.uint8)
            assert raw.numel() <= limit
            self.rx.buf[off : off + raw.numel()] = raw
        rows = tensors["hidden_states"].shape[0]
        self.meta = {"slot": 0, "rows": rows, "ready": None, "aux_cols": 0}
        return self.rx.recv()[0].tensors


def _through_the_stages(monkeypatch, block_major, rows, split):
    """The bank each stage ends with, as [T, blocks, H], over the real ring."""
    hidden = torch.randn(rows, H, generator=torch.Generator().manual_seed(rows))
    hidden = hidden.to(torch.bfloat16)
    banks, received, start = [], None, 0
    for count in split:
        model = _stage(start, start + count, block_major)
        if received is None:
            bank = model.block_bank(hidden)
        else:
            sent = {"hidden_states": hidden, "block_residual": received}
            got = _Ring(monkeypatch, model, max_tokens=rows + 5).send(sent)
            assert torch.equal(got["hidden_states"], hidden)
            bank = model.block_bank(hidden, got["block_residual"])
            if block_major:
                assert bank is got["block_residual"]  # no second copy
        assert bank.shape == (rows, BLOCKS, H) and bank.stride(-1) == 1
        _run(model, bank)
        received = model.block_bank_prefix(bank)
        if block_major:  # no gather: the wire tensor is the bank's own memory
            assert received.data_ptr() == bank.data_ptr()
        start += count
        banks.append(bank[:, : -(-start // BLOCK)].clone())
    assert start == LAYERS
    return banks


@pytest.mark.parametrize("rows", [1, 7, 64])
@pytest.mark.parametrize(
    "split", [(11, 11, 12, 12, 12, 12, 12, 11), (12, 12, 12, 12, 12, 11, 11, 11)]
)
def test_every_stage_holds_the_token_major_bank(monkeypatch, rows, split):
    want = _through_the_stages(monkeypatch, False, rows, split)
    got = _through_the_stages(monkeypatch, True, rows, split)
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


def test_token_major_stays_the_default():
    model = _stage(12, 24, kimi.KimiLinearModel._bank_block_major)
    assert model.pp_ipc_bank_blocks() == 0
    bank = model.block_bank(torch.zeros(5, H), torch.ones(5, 1, H))
    assert bank.is_contiguous() and bank.shape == (5, BLOCKS, H)
    assert model.block_bank_prefix(bank).shape == (5, 2, H)


def test_a_wrong_prefix_is_still_refused():
    for block_major in (False, True):
        model = _stage(24, 36, block_major)
        with pytest.raises(ValueError, match="does not match"):
            model.block_bank(torch.zeros(5, H), torch.zeros(5, 3, H))
        with pytest.raises(ValueError, match="missing"):
            model.block_bank(torch.zeros(5, H))
