# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ATOM's side of the opus flat-row gate (``ATOM_OPUS_MLA``): what
``opus_mla.unusable_reason`` refuses before asking aiter, and which decode
buckets ``OpusMla.takes`` sends to the kernel.

Runs against the AITER stand-ins with aiter's limits replaced, so the CPU job
runs it; aiter's real limits are tests/compile_only/test_opus_mla_dispatch.py's.
"""

from __future__ import annotations

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as load:
    opus_mla = load("atom.model_ops.opus_mla")

USABLE = {
    "kv_dtype": torch.float8_e4m3fn,
    "page_size": 1,
    "sparse": False,
    "triton": False,
    "kv_shuffled": False,
    "dcp_gathered": True,
}
SHAPE = {"num_heads": 96, "cp_world_size": 8, "max_bs": 128, "max_q_len": 6}


@pytest.fixture
def aiter(monkeypatch):
    """aiter's limits: whatever reason it gives (None: it can run the call)
    and the smallest batch it measured the kernel faster at."""
    limits = {"reason": None, "least": 4, "asked": []}

    def unsupported_reason(num_heads, max_q_len, **kwargs):
        limits["asked"].append((num_heads, max_q_len))
        return limits["reason"]

    monkeypatch.setattr(opus_mla, "unsupported_reason", unsupported_reason)
    monkeypatch.setattr(opus_mla, "min_batch", lambda *args: limits["least"])
    return limits


def test_a_usable_decode_has_no_reason(aiter):
    assert opus_mla.unusable_reason(**USABLE, **SHAPE) is None
    assert aiter["asked"] == [(96, 6)]


@pytest.mark.parametrize(
    "change, named",
    [
        ({"kv_format": "nvfp4"}, "nvfp4 MLA KV cache"),
        ({"kv_shuffled": True}, "ATOM_MLA_KV_SHUFFLED"),
        ({"triton": True}, "ATOM_USE_TRITON_MLA"),
        ({"sparse": True}, "sparse"),
        ({"dcp_gathered": False}, "gathered head width"),
        ({"max_q_len": 1}, "no speculative decoding"),
    ],
    ids=["nvfp4", "shuffled", "triton", "sparse", "dcp-own-heads", "one-token"],
)
def test_atom_refuses_what_only_it_knows_of(aiter, change, named):
    assert named in opus_mla.unusable_reason(**{**USABLE, **SHAPE, **change})
    assert aiter["asked"] == []


def test_aiters_reason_is_the_reason(aiter):
    aiter["reason"] = "page size 64"
    assert opus_mla.unusable_reason(**USABLE, **SHAPE) == "page size 64"


@pytest.mark.parametrize("least", [None, 129])
def test_no_bucket_aiter_measured_faster_is_a_reason(aiter, least):
    aiter["least"] = least
    reason = opus_mla.unusable_reason(**USABLE, **SHAPE)
    assert "batches up to 128: aiter keeps mla_decode_fwd" in reason


class _Decoder:
    def __init__(self, max_batch, device, max_q_len, num_heads):
        self.max_batch = max_batch


def _opus(monkeypatch, max_bs=64, max_q_len=6):
    monkeypatch.setattr(opus_mla, "OpusMlaFlatDecode", _Decoder)
    return opus_mla.OpusMla(
        num_heads=96, cp_world_size=8, max_bs=max_bs, max_q_len=max_q_len, device="cpu"
    )


def test_takes_the_batches_from_aiters_least_to_the_decoders_most(monkeypatch, aiter):
    opus = _opus(monkeypatch, max_bs=64)
    assert [bs for bs in (0, 3, 4, 64, 65) if opus.takes(bs, 6)] == [4, 64]


def test_takes_mtp_query_lengths_the_decoder_was_sized_for(monkeypatch, aiter):
    opus = _opus(monkeypatch, max_q_len=6)
    assert [q for q in range(1, 9) if opus.takes(32, q)] == [2, 3, 4, 5, 6]


def test_takes_nothing_aiter_keeps_on_mla_decode_fwd(monkeypatch, aiter):
    opus = _opus(monkeypatch)
    aiter["least"] = None
    assert not any(opus.takes(bs, 6) for bs in (1, 32, 64))
