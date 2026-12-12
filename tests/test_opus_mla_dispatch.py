# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which decodes run the opus flat-row MLA kernel (``ATOM_OPUS_MLA``), and what
ATOM hands aiter's decoder.

A recording decoder stands in for ``OpusMlaFlatDecode``, so no kernel runs; the
modules import aiter, so the file skips where it is absent. The builder's real
``prepare_decode`` / ``build_for_cudagraph_capture`` and the kernel itself are
in tests/model_ops/test_opus_mla_gpu.py.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("aiter")

from aiter.ops.opus import mla_flat

from atom.model_ops import attention_mla, opus_mla
from atom.utils.forward_context import AttentionMetaData

FP8 = torch.float8_e4m3fn
WORKERS = 256
USABLE = {
    "kv_dtype": FP8,
    "page_size": 1,
    "sparse": False,
    "triton": False,
    "kv_shuffled": False,
    "dcp_gathered": True,
}
SHAPE = {"num_heads": 96, "cp_world_size": 8, "max_bs": 128, "max_q_len": 6}


@pytest.fixture(autouse=True)
def gfx950(monkeypatch):
    """aiter's limits read the live arch; these tests are about ATOM's side."""
    monkeypatch.setattr(mla_flat, "get_gfx_runtime", lambda: "gfx950")


class _Decoder:
    """Records what ``opus_mla`` asks of ``OpusMlaFlatDecode``."""

    def __init__(self, max_batch, device, max_q_len, num_heads):
        self.max_batch, self.max_q_len, self.num_heads = max_batch, max_q_len, num_heads
        item_cap = mla_flat.item_cap_for(max_batch, max_q_len, num_heads, WORKERS)
        self.item_cap = item_cap
        self.o_accum = torch.empty(item_cap * 128, 512, dtype=torch.bfloat16)
        self.calls = []

    def plan(self, kv_indptr, q_len, num_heads, cp_world_size=1):
        q_len = q_len if isinstance(q_len, int) else np.asarray(q_len).tolist()
        self.calls.append(
            ("plan", np.asarray(kv_indptr).tolist(), q_len, num_heads, cp_world_size)
        )

    def clear(self):
        self.calls.append(("clear",))

    def __call__(self, *args):
        self.calls.append(("decode", args))
        return "lse"


@pytest.fixture
def fake_decoder(monkeypatch):
    monkeypatch.setattr(opus_mla, "OpusMlaFlatDecode", _Decoder)


def _opus(num_heads=96, cp_world_size=8, max_bs=128, max_q_len=6):
    return opus_mla.OpusMla(
        num_heads=num_heads,
        cp_world_size=cp_world_size,
        max_bs=max_bs,
        max_q_len=max_q_len,
        device="cpu",
    )


# ---- what the kernel can run, and where aiter measured it faster


def test_a_usable_decode_has_no_reason():
    assert opus_mla.unusable_reason(**USABLE, **SHAPE) is None


@pytest.mark.parametrize(
    "change, named",
    [
        # aiter's limits
        ({"kv_dtype": torch.bfloat16}, "bfloat16"),
        ({"kv_dtype": torch.float8_e4m3fnuz}, "float8_e4m3fnuz"),
        ({"page_size": 64}, "page size 64"),
        # 11 tokens x 96 heads is past the 8 chunks of 128 rows a request takes
        ({"max_q_len": 11}, "1024 rows"),
        # the most a layer's KV pool can reach: one 32-bit descriptor
        ({"kv_bytes": 1 << 32}, "4.00 GiB"),
        # ATOM's
        ({"kv_shuffled": True}, "ATOM_MLA_KV_SHUFFLED"),
        ({"triton": True}, "ATOM_USE_TRITON_MLA"),
        ({"sparse": True}, "sparse"),
        ({"dcp_gathered": False}, "gathered head width"),
        ({"max_q_len": 1}, "no speculative decoding"),
        ({"kv_format": "nvfp4"}, "nvfp4 MLA KV cache"),
        # aiter keeps mla_decode_fwd at every bucket
        ({"num_heads": 32, "cp_world_size": 1}, "aiter keeps mla_decode_fwd"),
        # 12 or 16 heads without CP start at batch 4
        ({"num_heads": 16, "cp_world_size": 1, "max_bs": 3}, "batches up to 3"),
    ],
    ids=lambda v: "-".join(v) if isinstance(v, dict) else None,
)
def test_each_limit_is_named(change, named):
    assert named in opus_mla.unusable_reason(**{**USABLE, **SHAPE, **change})


def test_the_arch_is_aiters_to_check(monkeypatch):
    monkeypatch.setattr(mla_flat, "get_gfx_runtime", lambda: "gfx942")
    assert "gfx942" in opus_mla.unusable_reason(**USABLE, **SHAPE)


def test_shapes_aiter_takes():
    reason = opus_mla.unusable_reason
    assert reason(**USABLE, **{**SHAPE, "max_q_len": 8}) is None
    # past the query lengths aiter measured (MEASURED_MAX_Q)
    assert "aiter keeps mla_decode_fwd" in reason(**USABLE, **{**SHAPE, "max_q_len": 9})
    assert reason(**USABLE, **{**SHAPE, "num_heads": 16, "cp_world_size": 1}) is None
    assert reason(**USABLE, **{**SHAPE, "num_heads": 16, "max_q_len": 5}) is not None


# ---- the builder's decoder


def test_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_OPUS_MLA", raising=False)
    assert not envs.ATOM_OPUS_MLA
    monkeypatch.setenv("ATOM_OPUS_MLA", "1")
    assert envs.ATOM_OPUS_MLA


def test_decoder_is_sized_for_the_largest_decode_bucket(fake_decoder):
    # aiter sizes the work items from the widest request; 6 tokens x 96 heads
    # = 576 rows = 5 chunks a request
    opus = _opus(max_bs=256, max_q_len=6)
    assert (opus.decoder.max_batch, opus.decoder.max_q_len) == (256, 6)
    assert opus.decoder.num_heads == 96
    assert opus.decoder.item_cap == 256 * 5 + 7 * 5 + WORKERS
    # 6 tokens x 16 heads = 96 rows = 1 chunk
    assert _opus(16, 1, 64, 6).decoder.item_cap == 64 + 7 + WORKERS


def test_buckets_under_round_robin_cp(fake_decoder):
    opus = _opus(max_bs=128, max_q_len=6)
    assert [bs for bs in (0, 1, 2, 128, 129) if opus.takes(bs, 6)] == [1, 2, 128]
    assert opus.takes(32, 2)
    # aiter takes one token a request from batch 8 at 96 heads; ATOM keeps
    # the kernel to MTP decode
    assert not opus.takes(32, 1)
    # a query longer than the decoder was sized for
    assert not opus.takes(32, 7)


def test_buckets_without_cp(fake_decoder):
    opus = _opus(num_heads=16, cp_world_size=1, max_bs=64, max_q_len=6)
    assert [bs for bs in (1, 2, 3, 4, 64, 65) if opus.takes(bs, 6)] == [4, 64]
    assert not opus.takes(32, 1)


def test_plan_covers_the_scheduled_requests_at_their_own_lengths(fake_decoder):
    opus = _opus()
    kv_indptr = np.arange(0, 5 * 100, 100, dtype=np.int32)
    plan = opus.plan(kv_indptr, np.array([6, 3, 6, 1], dtype=np.int32), 6)
    assert opus.decoder.calls == [
        ("plan", [0, 100, 200, 300, 400], [6, 3, 6, 1], 96, 8)
    ]
    assert (plan.decoder, plan.num_heads, plan.max_q_len) == (opus.decoder, 96, 6)


def test_an_empty_step_plans_the_bucket_length(fake_decoder):
    opus = _opus(num_heads=16, cp_world_size=1)
    opus.plan(np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), 6)
    assert opus.decoder.calls == [("plan", [0], 6, 16, 1)]


def test_capture_publishes_an_empty_plan(fake_decoder):
    opus = _opus()
    plan = opus.capture_plan(6)
    assert opus.decoder.calls == [("clear",)]
    assert (plan.num_heads, plan.max_q_len) == (96, 6)


def _kv_cache(rows, dim=576, dtype=FP8):
    """A layer's slice of the KV pool, ``[blocks, rows_per_block, dim]``."""
    return SimpleNamespace(
        dtype=dtype,
        shape=(rows, 1, dim),
        numel=lambda: rows * dim,
        element_size=lambda: 1,
    )


def test_kv_cache_is_checked_once_it_exists(fake_decoder, caplog):
    opus = _opus()
    assert not opus.kv_checked
    with caplog.at_level(logging.INFO, logger="atom"):
        assert opus.check_kv(_kv_cache((1 << 32) // 576))
        assert opus.kv_checked and not caplog.records
        assert not opus.check_kv(_kv_cache((1 << 32) // 576 + 1))
        assert "4.00 GiB" in caplog.text and "mla_decode_fwd" in caplog.text
        caplog.clear()
        assert not opus.check_kv(_kv_cache(64, dim=512))
        assert "KV rows of 512" in caplog.text


def test_build_logs_why_not(fake_decoder, caplog):
    shape = dict(SHAPE)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert opus_mla.build(**USABLE, **shape, device="cpu") is not None
        assert "96 heads under DCP 8" in caplog.text
        caplog.clear()
        unusable = {**USABLE, "triton": True}
        assert opus_mla.build(**unusable, **shape, device="cpu") is None
        assert "not used: the Triton MLA backend" in caplog.text
        caplog.clear()
        shape.update(num_heads=32, cp_world_size=1)
        assert opus_mla.build(**USABLE, **shape, device="cpu") is None
        assert "aiter keeps mla_decode_fwd there" in caplog.text


def test_a_kv_pool_that_can_pass_4_gib_allocates_no_decoder(monkeypatch, caplog):
    def no_decoder(**kwargs):
        raise AssertionError("allocated a decoder")

    monkeypatch.setattr(opus_mla, "OpusMlaFlatDecode", no_decoder)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert opus_mla.build(**USABLE, **SHAPE, device="cpu", kv_bytes=1 << 32) is None
    assert "4.00 GiB" in caplog.text and "mla_decode_fwd" in caplog.text


def test_decode_passes_the_decoder_its_arguments(fake_decoder):
    opus = _opus()
    plan = opus.capture_plan(6)
    lse = opus_mla.decode(
        plan,
        "q",
        "kv",
        "o",
        "qo_indptr",
        "kv_indptr",
        "kv_indices",
        sm_scale=0.1,
        q_scale="qs",
        kv_scale="ks",
        g_kv_indptr="g",
        cp_world_size=8,
        cp_rank=3,
    )
    assert lse == "lse"
    assert opus.decoder.calls[-1] == (
        "decode",
        ("q", "kv", "o", "qo_indptr", "kv_indptr", "kv_indices")
        + (0.1, "qs", "ks", "g", 8, 3),
    )


# ---- the step's metadata, and the layer's decode call

HEADS, RANK, ROPE, Q_LEN, BS = 16, 512, 64, 4, 3


def test_metadata_declares_no_plan():
    assert AttentionMetaData().opus_plan is None


def test_plan_serves_only_the_decode_it_was_built_for():
    plan = opus_mla.OpusMlaPlan(None, HEADS, Q_LEN)
    q = torch.empty(BS * Q_LEN, HEADS, RANK + ROPE, dtype=FP8)
    kv = torch.empty(64, 1, 1, RANK + ROPE, dtype=FP8)
    assert plan.serves(q, kv, Q_LEN, True)
    # an MTP drafter's step 0: the target's scheduled rows, unpadded
    assert plan.serves(q[:-Q_LEN], kv, Q_LEN, True)
    # its later steps: one token a request
    assert not plan.serves(q, kv, 1, True)
    # DSpark's bidirectional draft block
    assert not plan.serves(q, kv, Q_LEN, False)
    # a layer of another width
    assert not plan.serves(q[:, :12], kv, Q_LEN, True)
    # a draft KV cache of another dtype (--spec-decode-kv-cache-dtype)
    bf16 = torch.bfloat16
    assert not plan.serves(q.to(bf16), kv.to(bf16), Q_LEN, True)
    assert not plan.serves(q, kv.to(bf16), Q_LEN, True)

    # a KV cache the kernel's 32-bit descriptor cannot address
    def cache(numel):
        return SimpleNamespace(
            dtype=FP8, shape=kv.shape, numel=lambda: numel, element_size=lambda: 1
        )

    fits, past = cache((1 << 32) - 1), cache(1 << 32)
    assert plan.serves(q, fits, Q_LEN, True) and not plan.serves(q, past, Q_LEN, True)


def _layer(dcp_world_size=1, heads=HEADS, device="cpu"):
    # Only the decode portion, as tests/model_ops/test_mla_sparse_mtp_plan_rows.
    layer = attention_mla.MLAAttention.__new__(attention_mla.MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.num_heads = heads
    layer.head_pad = 0
    layer.dcp_world_size = dcp_world_size
    layer.dcp_rank = dcp_world_size - 1
    layer.use_seg_mla = False
    layer.use_triton_mla = False
    layer.kv_shuffled = False
    layer.is_sparse_mla = False
    layer.kv_lora_rank = RANK
    layer.qk_rope_head_dim = ROPE
    layer.scale = (RANK + ROPE) ** -0.5
    layer.dtype = torch.bfloat16
    layer._q_scale = torch.ones(1, device=device)
    layer._k_scale = torch.ones(1, device=device)
    layer._dpa_persistent_supported = True
    layer.dcp_persistent_supported = True
    layer.sparse_dcp_metadata_rebuild = False
    layer._pad_decode_query_heads = lambda q: q
    layer._restore_decode_query_heads = lambda o, heads: o
    layer._v_up_proj_and_o_proj = lambda o: o
    return layer


def _metadata(plan):
    i32 = torch.int32
    metadata = AttentionMetaData(
        max_seqlen_q=Q_LEN,
        cu_seqlens_q=torch.arange(0, (BS + 1) * Q_LEN, Q_LEN, dtype=i32),
        kv_indptr=torch.arange(0, (BS + 1) * 8, 8, dtype=i32),
        kv_indices=torch.arange(BS * 8, dtype=i32),
        kv_last_page_lens=torch.ones(BS, dtype=i32),
    )
    metadata.g_kv_indptr = torch.arange(0, (BS + 1) * 64, 64, dtype=i32)
    metadata.opus_plan = plan
    return metadata


@pytest.fixture
def calls(monkeypatch):
    """The kernel each ``_forward_decode`` reached, with its arguments."""
    seen = []
    monkeypatch.setattr(
        attention_mla, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        attention_mla, "should_use_persistent_mode", lambda **kwargs: True
    )

    def fake_mla_decode_fwd(*args, **kwargs):
        seen.append(("mla_decode_fwd", args, kwargs))
        return None, "default lse" if kwargs["return_lse"] else None

    def fake_opus_decode(*args, **kwargs):
        seen.append(("opus", args, kwargs))
        return torch.full((BS * Q_LEN, HEADS), 7.0)

    monkeypatch.setattr(attention_mla, "mla_decode_fwd", fake_mla_decode_fwd)
    monkeypatch.setattr(attention_mla, "opus_mla_decode", fake_opus_decode)
    return seen


def _decode(layer, metadata, rows=BS * Q_LEN, dtype=FP8, **kwargs):
    q = torch.empty(rows, HEADS, RANK + ROPE, dtype=dtype)
    kv = torch.empty(64, RANK + ROPE, dtype=dtype)
    return layer._forward_decode(q, kv, metadata, **kwargs)


def test_layer_runs_the_steps_plan(calls):
    plan = opus_mla.OpusMlaPlan(None, HEADS, Q_LEN)
    layer, metadata = _layer(), _metadata(plan)
    _decode(layer, metadata)
    ((name, args, kwargs),) = calls
    assert name == "opus" and args[0] is plan
    q, kv, o, qo_indptr, kv_indptr, kv_indices = args[1:]
    assert q.shape == (BS * Q_LEN, HEADS, RANK + ROPE)
    assert kv.shape == (64, 1, 1, RANK + ROPE)
    assert o.shape == (BS * Q_LEN, HEADS, RANK) and o.dtype == torch.bfloat16
    assert qo_indptr is metadata.cu_seqlens_q
    assert kv_indptr is metadata.kv_indptr and kv_indices is metadata.kv_indices
    assert kwargs == {
        "sm_scale": layer.scale,
        "q_scale": layer._q_scale,
        "kv_scale": layer._k_scale,
        "g_kv_indptr": None,
        "cp_world_size": 1,
        "cp_rank": 0,
    }


def test_layer_passes_round_robin_cp_and_returns_the_lse(calls):
    layer = _layer(dcp_world_size=8)
    metadata = _metadata(opus_mla.OpusMlaPlan(None, HEADS, Q_LEN))
    o, lse = _decode(layer, metadata, return_lse=True)
    ((name, _, kwargs),) = calls
    assert name == "opus" and o.shape == (BS * Q_LEN, HEADS, RANK)
    assert lse.shape == (BS * Q_LEN, HEADS) and bool((lse == 7.0).all())
    assert kwargs["g_kv_indptr"] is metadata.g_kv_indptr
    assert (kwargs["cp_world_size"], kwargs["cp_rank"]) == (8, 7)


def test_layer_without_a_plan_keeps_mla_decode_fwd(calls):
    _decode(_layer(), _metadata(None))
    assert [name for name, _, _ in calls] == ["mla_decode_fwd"]


def test_drafter_steps_keep_mla_decode_fwd(calls):
    """The MTP drafter runs on the target's metadata. Its step 0 is the
    target's decode over the scheduled rows; later steps rewrite the metadata
    to one token a request, and DSpark's draft block clears ``causal``."""
    layer = _layer()
    metadata = _metadata(opus_mla.OpusMlaPlan(None, HEADS, Q_LEN))
    _decode(layer, metadata, rows=(BS - 1) * Q_LEN)
    metadata.max_seqlen_q = 1
    _decode(layer, metadata, rows=BS)
    metadata.max_seqlen_q = Q_LEN
    metadata.causal = False
    _decode(layer, metadata)
    assert [name for name, _, _ in calls] == [
        "opus",
        "mla_decode_fwd",
        "mla_decode_fwd",
    ]


def test_a_layer_of_another_width_or_dtype_keeps_mla_decode_fwd(calls):
    _decode(_layer(), _metadata(opus_mla.OpusMlaPlan(None, 96, Q_LEN)))
    plan = opus_mla.OpusMlaPlan(None, HEADS, Q_LEN)
    _decode(_layer(), _metadata(plan), dtype=torch.bfloat16)
    assert [name for name, _, _ in calls] == ["mla_decode_fwd"] * 2
