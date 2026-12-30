# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A structured-output controller over a byte-per-token ASCII vocabulary, the
one-request batches it is driven with, and the mask checks run on each device:
shared by `test_structured_output` and `gpu.test_structured_output`."""

import json
from types import SimpleNamespace as NS
from typing import ClassVar

import llguidance as llg
import torch

from atom.structured_output import StructuredOutput, StructuredRequest
from atom.structured_output import backend_guidance as xgr
from atom.structured_output.utils import StructuredOutputMask


def ascii_controller(monkeypatch):
    """A controller whose grammar tokenizer is the 128-byte ASCII vocabulary,
    token 127 its EOS."""

    class AsciiTokenizer:
        eos_token_id = 127
        bos_token_id = None
        tokens: ClassVar[list[bytes]] = [bytes([i]) for i in range(128)]
        special_token_ids: ClassVar[list[int]] = [127]

        def __call__(self, value):
            return list(value if isinstance(value, bytes) else value.encode())

    info = llg.LLTokenizer(llg.TokenizerWrapper(AsciiTokenizer()))
    monkeypatch.setattr(xgr, "grammar_tokenizer", lambda *args: info)
    return StructuredOutput(None, 128, [127])


def batch(
    controller,
    history=(),
    *,
    start=0,
    initial=True,
    marker="",
    schema=None,
    request_id=11,
    prefill=0,
):
    schema = json.dumps(schema or {"const": {"x": 1}})
    key = (schema, None, marker)
    if initial:
        controller.compile(*key)
    return NS(
        structured_requests={
            0: StructuredRequest(key if initial else None, start, tuple(history))
        },
        req_ids=[request_id],
        is_final_chunk=None,
        total_seqs_num_prefill=prefill,
    )


def check_packed_mask_preserves_exact_logits_and_unrequested_rows(device, dtype, vocab):
    torch.manual_seed(19)
    # Strided vocabulary and batch axes, and reordered speculative target/bonus
    # rows. High bits of signed int32 words must work as well as low bits.
    storage = torch.randn(14, vocab * 2, dtype=dtype, device=device)
    logits = storage[::2, ::2]
    expected = storage.clone()
    rows = [5, 0, 3]
    buffer = StructuredOutputMask(vocab)
    masks = buffer.prepare(len(rows), logits.device)
    masks.random_(-(2**31), 2**31 - 1)
    masks[0].zero_()
    masks[1].fill_(-1)
    tokens = torch.arange(vocab)
    for i, row in enumerate(rows):
        allowed = ((masks[i, tokens // 32] >> (tokens % 32)) & 1).bool()
        expected[::2, ::2][row].masked_fill_(~allowed.to(device), -float("inf"))
    buffer.apply(logits.unsqueeze(1), rows)
    assert torch.equal(storage, expected)


def check_buffer_reuse_growth_and_changing_batches(device):
    buffer = StructuredOutputMask(65)
    pointers = {}
    for size in [1, 8, 2, 0, 7, 16, 1]:
        logits = torch.ones(max(size, 1), 65, device=device)
        masks = buffer.prepare(size, logits.device)
        masks.fill_(-1 if size % 2 else 0)
        pointer = buffer.host_masks.data_ptr()
        if buffer.capacity in pointers:
            assert pointer == pointers[buffer.capacity]
        pointers[buffer.capacity] = pointer
        buffer.apply(logits.unsqueeze(1), list(range(size)))
        assert torch.all(logits == (1 if size % 2 or size == 0 else -float("inf")))
