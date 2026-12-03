# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The device verdict's metadata shift (`spec_decode_shift`): a deferred DSpark
decode laid out at the reservation, then shifted by the previous verify's
rejected counts, must land on exactly the metadata the host would have written
had it waited for the verdict.

Each case lays a step out both ways with the builder's own host arithmetic
(`token_layout`), at the real counts and at the reservation, and shifts the
second: uniform and ragged query lengths, carried and new requests interleaved,
pad rows and pad tokens, a KV block wider than the page, full capacity. The
kernel runs in the Triton interpreter on CPU, and on a GPU when there is one.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(rel: str, name: str, interpret: bool = False):
    """A module loaded by path; with ``interpret`` its Triton kernels run in
    the interpreter (no GPU)."""
    old = os.environ.get("TRITON_INTERPRET")
    if interpret:
        os.environ["TRITON_INTERPRET"] = "1"
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if old is None:
            os.environ.pop("TRITON_INTERPRET", None)
        else:
            os.environ["TRITON_INTERPRET"] = old
    return module


_LAYOUT = "atom/model_ops/attentions/token_layout/"
decode_positions = _load(_LAYOUT + "decode.py", "_dv_decode").decode_positions
slot_mapping = _load(_LAYOUT + "slots.py", "_dv_slots").slot_mapping
build_cu_seqlens = _load(_LAYOUT + "batch_ids.py", "_dv_batch_ids").build_cu_seqlens

MAX_BS = 64
W = 48  # block-table columns


@pytest.fixture(scope="module")
def shift_interp():
    pytest.importorskip("triton")
    return _load("atom/model_ops/spec_decode_shift.py", "_dv_shift_i", True)


def _host_layout(ctx, lens, table, page, kvb, running_bs):
    """What `AiterAttentionMetadataBuilder.stage_decode` writes for these
    context lengths: positions, slots, kv_indptr."""
    cu = np.zeros(len(lens) + 1, dtype=np.int32)
    np.cumsum(lens, out=cu[1:])
    pos = decode_positions(ctx, lens, cu).astype(np.int64)
    slots = slot_mapping(pos, lens, table, page)
    indptr = np.zeros(MAX_BS + 1, dtype=np.int32)
    build_cu_seqlens(-(-ctx // kvb), running_bs, out=indptr)
    return cu, pos, slots, indptr


def _case(seed, bs, running_bs, max_q, page, kvb, ragged, prev_bs=None):
    rng = np.random.default_rng(seed)
    if ragged:
        lens = rng.integers(1, max_q + 1, bs).astype(np.int32)
    else:
        lens = np.full(bs, max_q, dtype=np.int32)
    table = np.zeros((MAX_BS, W), dtype=np.int32)
    table[:bs] = rng.permutation(MAX_BS * W)[: bs * W].reshape(bs, W)
    prev_bs = prev_bs or bs + 3
    rejected_prev = rng.integers(0, max_q, prev_bs).astype(np.int32)
    # Carried requests sit at other rows of the previous batch; new ones (-1)
    # took no part in its verify.
    src = rng.permutation(prev_bs)[:bs].astype(np.int32)
    src[rng.random(bs) < 0.25] = -1
    r = np.where(src >= 0, rejected_prev[np.maximum(src, 0)], 0).astype(np.int32)
    # The reservation: the real length plus the previous window's rejected slots.
    real = rng.integers(max_q + 1, page * (W - 2), bs).astype(np.int32)
    reserved = real + r
    return SimpleNamespace(
        lens=lens,
        table=table,
        rejected_prev=rejected_prev,
        src=src,
        real=real,
        reserved=reserved,
        bs=bs,
        running_bs=running_bs,
        max_q=max_q,
        page=page,
        kvb=kvb,
    )


def _shifted(shift_mod, c, device):
    """The step laid out at the reservation, shifted on ``device``; returns
    (context_lens, positions, slot_mapping, kv_indptr) as numpy, and the
    number of scheduled tokens."""
    cu, pos, slots, indptr = _host_layout(
        c.reserved, c.lens, c.table, c.page, c.kvb, c.running_bs
    )
    tokens = int(cu[-1])
    pad_tokens = 7
    ctx = np.zeros(MAX_BS, dtype=np.int32)
    ctx[: c.bs] = c.reserved
    positions = np.zeros(tokens + pad_tokens, dtype=np.int64)  # pads: 0
    positions[:tokens] = pos
    slot_map = np.full(tokens + pad_tokens, -1, dtype=np.int64)  # pads: -1
    slot_map[:tokens] = slots
    cu_full = np.full(MAX_BS + 1, tokens, dtype=np.int32)
    cu_full[: c.bs + 1] = cu
    src = np.full(MAX_BS, -1, dtype=np.int32)
    src[: c.bs] = c.src

    def t(a):
        return torch.from_numpy(a.copy()).to(device)

    out = [t(ctx), t(positions), t(slot_map), t(indptr)]
    shift_mod.shift_decode_metadata(
        decode_src=t(src),
        rejected=t(c.rejected_prev),
        cu_seqlens_q=t(cu_full),
        block_tables=t(c.table),
        context_lens=out[0],
        positions=out[1],
        slot_mapping=out[2],
        kv_indptr=out[3],
        bs=c.bs,
        running_bs=c.running_bs,
        max_q=c.max_q,
        max_bs=MAX_BS,
        page_size=c.page,
        kv_block_size=c.kvb,
    )
    return [x.cpu().numpy() for x in out], tokens


def _check(shift_mod, c, device):
    (ctx, positions, slots, indptr), tokens = _shifted(shift_mod, c, device)
    _, want_pos, want_slots, want_indptr = _host_layout(
        c.real, c.lens, c.table, c.page, c.kvb, c.running_bs
    )
    np.testing.assert_array_equal(ctx[: c.bs], c.real)
    np.testing.assert_array_equal(ctx[c.bs :], 0)  # pad rows untouched
    np.testing.assert_array_equal(positions[:tokens], want_pos)
    np.testing.assert_array_equal(slots[:tokens], want_slots)
    np.testing.assert_array_equal(positions[tokens:], 0)  # pad tokens untouched
    np.testing.assert_array_equal(slots[tokens:], -1)
    np.testing.assert_array_equal(
        indptr[: c.running_bs + 1], want_indptr[: c.running_bs + 1]
    )


CASES = [
    # (bs, running_bs, max_q, page, kv block, ragged)
    pytest.param(13, 16, 8, 16, 16, False, id="dspark-k7-page16"),
    pytest.param(13, 16, 8, 16, 64, False, id="kv-block-wider-than-page"),
    pytest.param(5, 8, 8, 64, 64, False, id="page64"),
    pytest.param(29, 32, 8, 16, 16, True, id="ragged-q-buckets"),
    pytest.param(64, 64, 8, 16, 16, False, id="full-capacity"),
    pytest.param(1, 1, 2, 16, 1, False, id="one-request-k1"),
]


@pytest.mark.parametrize("bs, running_bs, max_q, page, kvb, ragged", CASES)
def test_the_shift_lands_on_the_host_layout_at_the_real_counts(
    shift_interp, bs, running_bs, max_q, page, kvb, ragged
):
    for seed in range(3):
        c = _case(seed, bs, running_bs, max_q, page, kvb, ragged)
        _check(shift_interp, c, "cpu")


def test_a_step_with_nothing_rejected_is_left_as_laid_out(shift_interp):
    c = _case(7, 13, 16, 8, 16, 16, False)
    c.rejected_prev[:] = 0
    c.reserved = c.real
    _check(shift_interp, c, "cpu")


def test_new_requests_keep_the_host_layout(shift_interp):
    """A request with no row in the previous batch (``decode_src`` -1) is laid
    out from the host's length, whatever the previous rows rejected."""
    c = _case(8, 13, 16, 8, 16, 16, False)
    c.src[:] = -1
    c.reserved = c.real
    _check(shift_interp, c, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("bs, running_bs, max_q, page, kvb, ragged", CASES)
def test_the_shift_on_the_gpu(bs, running_bs, max_q, page, kvb, ragged):
    pytest.importorskip("triton")
    shift = _load("atom/model_ops/spec_decode_shift.py", "_dv_shift_gpu")
    for seed in range(3):
        _check(shift, _case(seed, bs, running_bs, max_q, page, kvb, ragged), "cuda")
