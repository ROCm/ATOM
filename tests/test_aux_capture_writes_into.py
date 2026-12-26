# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Aux taps whose `extract` writes the capture buffer's rows itself
(`AuxCaptureSpec.writes_into`): the hook offers the rows, and copying them
back onto themselves is a no-op."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

drafter_module = None
aux_capture = None


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    # The drafter chain imports AITER; the shared import seam stands in for
    # the kernel modules where AITER cannot run (the CPU job) and restores the
    # module state afterwards.
    global drafter_module, aux_capture
    with atom_without_aiter() as load:
        drafter_module = load("atom.spec_decode.drafter")
        aux_capture = load("atom.spec_decode.aux_capture")
        yield
    drafter_module = None
    aux_capture = None


def _context(monkeypatch, *, offset=0, order=None, is_draft=False):
    ctx = SimpleNamespace(
        is_draft=is_draft, ubatch_token_offset=offset, ubatch_token_order=order
    )
    monkeypatch.setattr(
        aux_capture, "get_forward_context", lambda: SimpleNamespace(context=ctx)
    )


def _hook(buffer, extract, writes_into):
    return aux_capture.aux_hook(extract, buffer, writes_into=writes_into)


def _writing_extract(calls):
    def extract(output, module, out_for=None):
        calls.append(out_for)
        if out_for is None:
            return output * 2
        out = out_for(output.shape[0])
        if out.shape != output.shape:  # as stream_mean(out=) does: refuse it
            raise ValueError("out does not fit")
        torch.mul(output, 2, out=out)
        calls.append(out.data_ptr())
        return out

    return extract


@pytest.mark.parametrize("offset", [0, 5])
def test_extract_writes_the_offered_rows(monkeypatch, offset):
    _context(monkeypatch, offset=offset)
    buffer = torch.zeros(16, 4)
    output = torch.arange(12.0).view(3, 4)
    calls = []
    hook = _hook(buffer, _writing_extract(calls), writes_into=True)
    hook(None, (), output)
    assert calls[0] is not None
    assert calls[1] == buffer[offset].data_ptr()  # written where it lives
    assert torch.equal(buffer[offset : offset + 3], output * 2)
    assert not buffer[:offset].any() and not buffer[offset + 3 :].any()


def test_a_returned_new_tensor_is_still_copied(monkeypatch):
    _context(monkeypatch, offset=2)
    buffer = torch.zeros(8, 4)
    output = torch.ones(3, 4)

    def extract(output, module, out_for=None):
        return output + 1  # ignores the offered rows

    hook = _hook(buffer, extract, writes_into=True)
    hook(None, (), output)
    assert torch.equal(buffer[2:5], output + 1)


def test_micro_batch_token_order_keeps_the_copy(monkeypatch):
    order = torch.tensor([6, 1, 3])
    _context(monkeypatch, order=order)
    buffer = torch.zeros(8, 4)
    output = torch.arange(12.0).view(3, 4)
    calls = []
    hook = _hook(buffer, _writing_extract(calls), writes_into=True)
    hook(None, (), output)
    assert calls == [None]
    assert torch.equal(buffer[order], output * 2)


def test_without_writes_into_extract_is_called_as_before(monkeypatch):
    _context(monkeypatch, offset=1)
    buffer = torch.zeros(8, 4)
    output = torch.ones(2, 4)
    seen = []

    def extract(output, module):
        seen.append(True)
        return output * 3

    hook = _hook(buffer, extract, writes_into=False)
    hook(None, (), output)
    assert seen == [True]
    assert torch.equal(buffer[1:3], output * 3)


def test_draft_forwards_are_skipped(monkeypatch):
    _context(monkeypatch, is_draft=True)
    buffer = torch.zeros(4, 4)
    hook = _hook(buffer, _writing_extract([]), writes_into=True)
    hook(None, (), torch.ones(2, 4))
    assert not buffer.any()


def test_rows_past_the_buffer_raise(monkeypatch):
    """A destination cut short by the buffer end is refused, as a copy past
    it was before, rather than swapped for a new tensor."""
    _context(monkeypatch, offset=3)
    buffer = torch.zeros(4, 4)
    hook = _hook(buffer, _writing_extract([]), writes_into=True)
    with pytest.raises(ValueError, match="does not fit"):
        hook(None, (), torch.ones(3, 4))


def test_a_traced_forward_keeps_the_copy(monkeypatch):
    """Level 0 only: while tracing, the extract is not offered rows and the
    hook copies its tensor as for any other spec."""
    _context(monkeypatch, offset=1)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    buffer = torch.zeros(8, 4)
    output = torch.ones(2, 4)
    calls = []
    hook = _hook(buffer, _writing_extract(calls), writes_into=True)
    hook(None, (), output)
    assert calls == [None]
    assert torch.equal(buffer[1:3], output * 2)


class _Target(nn.Module):
    """A target with an embedding (the `-1` tap) and one decoder layer."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Identity()
        self.layers = nn.ModuleList([nn.Identity()])


class _ResidualLayer(nn.Module):
    """A Qwen-style decoder layer: returns ``(hidden, residual)`` apart, for
    the next layer's fused add + RMSNorm, and says how they sum
    (`Qwen3NextDecoderLayer.aux_hidden_state`)."""

    def forward(self, x):
        return x * 2, x + 1

    @staticmethod
    def aux_hidden_state(output):
        hidden_states, residual = output
        return hidden_states if residual is None else hidden_states + residual


class _ResidualTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Identity()
        self.layers = nn.ModuleList([_ResidualLayer()])


@pytest.mark.parametrize("offset", [0, 2])
def test_a_residual_layer_tap_captures_hidden_plus_residual(monkeypatch, offset):
    """The one aux capture a Qwen target gets (it binds no buffers of its
    own): the layer hook writes ``hidden + residual`` at this forward's rows,
    including a TBO micro-batch's offset."""
    _context(monkeypatch, offset=offset)
    spec = drafter_module.AuxCaptureSpec(
        layer_ids=(0,),
        hidden_size=4,
        extract=lambda output, module: module.aux_hidden_state(output),
    )
    drafter = SimpleNamespace(
        _aux_capture_spec=lambda: spec,
        max_num_tokens=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    target = _ResidualTarget()
    drafter_module.Drafter.arm_aux_capture(drafter, target)
    assert target.layers[0]._forward_hooks

    x = torch.arange(12.0).view(3, 4)
    target.layers[0](x)

    [rows] = drafter._aux_buffers
    assert torch.equal(rows[offset : offset + 3], x * 3 + 1)
    assert not rows[:offset].any() and not rows[offset + 3 :].any()


def test_the_embedding_tap_of_a_writes_into_spec_is_copied(monkeypatch):
    """A `writes_into` spec with taps (-1, 0): the embedding tap takes its
    tensor verbatim (`_identity_extract` is not offered rows) and is copied;
    layer 0 writes its rows itself."""
    _context(monkeypatch, offset=1)
    calls = []
    spec = drafter_module.AuxCaptureSpec(
        layer_ids=(-1, 0),
        hidden_size=4,
        extract=_writing_extract(calls),
        writes_into=True,
    )
    drafter = SimpleNamespace(
        _aux_capture_spec=lambda: spec,
        max_num_tokens=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    target = _Target()
    drafter_module.Drafter.arm_aux_capture(drafter, target)

    embedded = torch.arange(12.0).view(3, 4)
    target.embed_tokens(embedded)
    target.layers[0](embedded + 1)

    embed_rows, layer_rows = drafter._aux_buffers
    assert torch.equal(embed_rows[1:4], embedded)
    assert not embed_rows[0].any() and not embed_rows[4:].any()
    assert calls[0] is not None  # layer 0 was offered its rows
    assert torch.equal(layer_rows[1:4], (embedded + 1) * 2)
