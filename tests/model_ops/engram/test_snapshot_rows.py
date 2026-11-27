# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`engram_snapshot_rows`: the row ids hashed from the frozen snapshot on the
side stream are the ones `engram_snapshot(rows=...)` hashes before the fork.

On a GPU as is; on a CPU runner under the Triton interpreter:
``TRITON_INTERPRET=1 HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= pytest -p nogpu_plugin``.
"""

import os

import numpy as np
import pytest
import torch

if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("requires GPU or TRITON_INTERPRET=1", allow_module_level=True)

from atom.model_ops.engram.device.hashing import (  # noqa: E402
    EngramBatch,
    EngramHashTables,
    engram_cursor_rows_reference,
    engram_row_indices_reference,
    engram_snapshot,
    engram_snapshot_rows,
)
from atom.model_ops.engram.mapping import EngramConfig  # noqa: E402


def _hash_bounds():
    """`test_hash_bounds`' configs, loaded by path: an installed `tests`
    package can shadow this tree's."""
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).with_name("test_hash_bounds.py")
    spec = importlib.util.spec_from_file_location("_engram_hash_bounds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_bounds = _hash_bounds()
V41_FLASH, build, tiny_config = _bounds.V41_FLASH, _bounds.build, _bounds.tiny_config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_case(mapping, lengths, seed):
    rng = np.random.default_rng(seed)
    vocab = mapping.tokenizer_vocab_size
    width = mapping.config.max_ngram_size - 1
    tokens = [rng.integers(0, vocab, size=n, dtype=np.int64) for n in lengths]
    histories = [rng.integers(0, vocab, size=width, dtype=np.int64) for _ in lengths]
    histories[0][-1] = -1  # a DEAD committed token
    masks = [np.ones(n, dtype=bool) for n in lengths]
    masks[-1][-1] = False  # a token with no id of its own
    return tokens, histories, masks


@pytest.mark.parametrize("config", [tiny_config(), EngramConfig.from_hf(V41_FLASH)])
@pytest.mark.parametrize("lengths", [[1, 1], [1, 6, 3], [6] * 8, [129, 3, 1]])
@pytest.mark.parametrize("pad", [0, 5, 19])
def test_side_stream_rows_match_fused(config, lengths, pad):
    mapping = build(config)
    tables = EngramHashTables.from_mapping(mapping, DEVICE)
    tokens, histories, masks = make_case(mapping, lengths, 11)
    count = sum(lengths)
    width = count + pad
    n = len(lengths)
    # permuted slots, as the serving cache hands them out
    slots = torch.arange(n - 1, -1, -1, dtype=torch.int32, device=DEVICE)
    cursor = torch.zeros(n + 1, tables.ngram, dtype=torch.int64, device=DEVICE)
    cursor[slots.long(), 1:] = torch.as_tensor(np.stack(histories), device=DEVICE)
    raw = np.zeros(width, dtype=np.int64)
    raw[:count] = np.concatenate(tokens)
    dead = np.zeros(width, dtype=bool)
    dead[:count] = ~np.concatenate(masks)
    input_ids = torch.as_tensor(raw, dtype=torch.int32, device=DEVICE)
    dead_t = torch.as_tensor(dead, device=DEVICE)
    batch_ids = np.zeros(width, dtype=np.int32)
    batch_ids[:count] = np.repeat(np.arange(n), lengths)
    cu = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    starts = np.arange(n) * 31 + 2
    positions = np.zeros(width, dtype=np.int64)
    positions[:count] = np.concatenate(
        [np.arange(s, s + k) for s, k in zip(starts, lengths)]
    )
    live = torch.tensor([count], dtype=torch.int32, device=DEVICE)
    layers = list(config.layer_ids)

    def run(fused):
        compressed = torch.full((width,), -7, dtype=torch.int32, device=DEVICE)
        batch = EngramBatch(
            compressed=compressed,
            batch_ids=torch.as_tensor(batch_ids, device=DEVICE),
            cu_seqlens=torch.as_tensor(cu, device=DEVICE),
            history=cursor[:, 1:],
            history_index=slots,
        )
        snapshot = torch.empty(width, tables.ngram, dtype=torch.int64, device=DEVICE)
        candidates = torch.full(
            (n + 1, max(lengths) + 2, tables.ngram), -99, dtype=torch.int64,
            device=DEVICE,
        )  # fmt: skip
        rows = torch.full(
            (len(layers), width, tables.heads), -5, dtype=torch.int64, device=DEVICE
        )
        engram_snapshot(
            tables,
            batch,
            snapshot,
            cursor_positions=torch.as_tensor(positions, device=DEVICE),
            cursor_out=candidates,
            live=live,
            compress=(input_ids, dead_t),
            rows=(layers, rows) if fused else None,
        )
        if not fused:
            original = cursor.clone()
            # the main stream advances the cursor after the fork: the side
            # stream's hash must not read it
            cursor[:, 1:].fill_(31)
            engram_snapshot_rows(tables, layers, snapshot, rows)
            cursor.copy_(original)
        return snapshot, candidates, rows

    snap_a, cand_a, rows_a = run(True)
    snap_b, cand_b, rows_b = run(False)
    assert torch.equal(snap_a, snap_b)
    assert torch.equal(cand_a, cand_b)
    assert torch.equal(rows_a, rows_b)
    for i, layer in enumerate(layers):
        np.testing.assert_array_equal(
            rows_b[i, :count].cpu().numpy(),
            engram_row_indices_reference(mapping, layer, tokens, histories, masks),
        )
        assert torch.all(rows_b[i, count:] == -1)
    expected = engram_cursor_rows_reference(mapping, tokens, histories, starts, masks)
    for i, (length, want) in enumerate(zip(lengths, expected)):
        np.testing.assert_array_equal(cand_b[i, :length].cpu().numpy(), want)


def test_rows_rejects_bad_layout():
    mapping = build(tiny_config())
    tables = EngramHashTables.from_mapping(mapping, DEVICE)
    layers = list(mapping.config.layer_ids)
    snapshot = torch.full((4, tables.ngram), -2, dtype=torch.int64, device=DEVICE)
    with pytest.raises(ValueError):
        engram_snapshot_rows(
            tables, layers, snapshot,
            torch.empty(len(layers), 5, tables.heads, dtype=torch.int64, device=DEVICE),
        )  # fmt: skip
    rows = torch.empty(len(layers), 4, tables.heads, dtype=torch.int64, device=DEVICE)
    engram_snapshot_rows(tables, layers, snapshot, rows)
    assert torch.all(rows == -1)
