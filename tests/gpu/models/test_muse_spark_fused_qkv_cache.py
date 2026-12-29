# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Muse's fused QKV cache write on the pool unified attention reads.

Under ATOM_USE_UNIFIED_ATTN=1 the KV pool is 5-D SHUFFLE at the scheduler's
block, 64 tokens for a BF16 cache. `MuseSparkPagedAttention` must leave in it
what the separate operators leave -- per-head RMSNorm of Q and K, the Q scale,
RoPE, then `reshape_and_cache(asm_layout=True)` -- and hand attention the same
Q. NoPE layers write through an identity rotation, and with ``muse_reuse_v``
the writer skips its token-order V copy.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter.rotary_embedding import RotaryEmbedding

from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.models.muse_spark.attention import MuseSparkPagedAttention
from atom.models.muse_spark.math_ops import muse_rms

HEADS, KV_HEADS, HEAD_DIM = 8, 2, 64
BLOCKS, BLOCK, PACK = 320, 64, 8  # PACK: BF16 elements of a 16 B tile
Q_SCALE, EPS, MAX_POSITION = 5.4730064863875, 1e-5, 4096
Q_SIZE, KV_SIZE = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
SLOT_SHAPE = (BLOCKS * BLOCK, KV_HEADS, HEAD_DIM)


def _pool():
    """Zeroed (k, v) of one layer, shaped as `ShuffleLayout.kv_views` does."""
    opts = {"dtype": torch.bfloat16, "device": "cuda"}
    return (
        torch.zeros(BLOCKS, KV_HEADS, HEAD_DIM // PACK, BLOCK, PACK, **opts),
        torch.zeros(BLOCKS, KV_HEADS, BLOCK // PACK, HEAD_DIM, PACK, **opts),
    )


def _in_slot_order(key, value):
    """Both caches as [slot, kv_head, head_dim], read through that layout."""
    return (
        key.permute(0, 3, 1, 2, 4).reshape(SLOT_SHAPE),
        value.permute(0, 2, 4, 1, 3).reshape(SLOT_SHAPE),
    )


def _context(key, value, slots):
    cache = SimpleNamespace(k_cache=key, v_cache=value, k_scale=None, v_scale=None)
    return SimpleNamespace(
        kv_cache_data={"layer_0": cache},
        attn_metadata=SimpleNamespace(slot_mapping=slots),
    )


def _impl_kwargs(rope):
    return {
        "num_heads": HEADS,
        "head_dim": HEAD_DIM,
        "scale": HEAD_DIM**-0.5,
        "num_kv_heads": KV_HEADS,
        "alibi_slopes": None,
        "kv_cache_dtype": "bf16",
        "rotary_emb": rope,
    }


# 8 and 65 rows: decode steps either side of the fused op's small-step tile;
# 1027: a prefill at its default tile; 16384: a full batch at the largest.
@pytest.mark.parametrize("rows", [8, 65, 1027, 16384])
@pytest.mark.parametrize("reuse_v", [False, True])
@pytest.mark.parametrize("with_rope", [True, False])
def test_fused_write_fills_a_64_token_shuffle_pool_like_the_separate_operators(
    with_rope, reuse_v, rows
):
    torch.manual_seed(64)
    dtype = torch.bfloat16
    rope = None
    if with_rope:
        rope = RotaryEmbedding(HEAD_DIM, HEAD_DIM, MAX_POSITION, 10000, True, dtype)
        rope = rope.to("cuda")
    qkv = torch.randn(rows, Q_SIZE + 2 * KV_SIZE, device="cuda").to(dtype)
    positions = torch.randint(0, MAX_POSITION, (rows,), device="cuda")
    # A graph-padded step marks its unused rows with slot -1.
    live = rows - rows // 8
    slots = torch.randperm(BLOCKS * BLOCK, device="cuda")[:rows]
    slots[live:] = -1

    def head_rms(x):
        return muse_rms(x.reshape(-1, HEAD_DIM), None, EPS).reshape(x.shape)

    # MuseSparkAttention.forward_heads off the fused path, then the stock impl.
    q, k, v = qkv.split([Q_SIZE, KV_SIZE, KV_SIZE], dim=-1)
    q = (head_rms(q).to(dtype) * Q_SCALE).contiguous()
    k = head_rms(k).to(dtype).contiguous()
    if rope is not None:
        q, k = rope(positions, q, k)
    sep_k, sep_v = _pool()
    stock = PagedAttentionImpl(**_impl_kwargs(None))
    sep_q, *_ = stock.rope_cache(
        q.view(-1, HEADS, HEAD_DIM),
        k.view(-1, KV_HEADS, HEAD_DIM),
        v.contiguous().view(-1, KV_HEADS, HEAD_DIM),
        None,
        positions,
        _context(sep_k, sep_v, slots),
    )

    q, k, v = qkv.split([Q_SIZE, KV_SIZE, KV_SIZE], dim=-1)
    new_k, new_v = _pool()
    muse = MuseSparkPagedAttention(
        **_impl_kwargs(rope),
        muse_q_scale=Q_SCALE,
        muse_norm_eps=EPS,
        muse_reuse_v=reuse_v,
        muse_max_model_len=MAX_POSITION,
    )
    new_q, _, new_v_out, *_ = muse.rope_cache(
        q.view(-1, HEADS, HEAD_DIM),
        k.view(-1, KV_HEADS, HEAD_DIM),
        v.view(-1, KV_HEADS, HEAD_DIM),
        qkv,
        positions,
        _context(new_k, new_v, slots),
    )

    assert (stock._cache_format, muse._cache_format) == ("SHUFFLE", "SHUFFLE")
    # The V handed to attention is the projection's V either way.
    assert torch.equal(
        new_v_out.reshape(rows, KV_SIZE)[:live], qkv[:live, Q_SIZE + KV_SIZE :]
    )
    sep_k, sep_v = _in_slot_order(sep_k, sep_v)
    new_k, new_v = _in_slot_order(new_k, new_v)
    # V is copied: the rows that went in, at their slots, and nothing elsewhere.
    v_in = qkv[:live, Q_SIZE + KV_SIZE :].view(live, KV_HEADS, HEAD_DIM)
    assert torch.equal(new_v[slots[:live]], v_in)
    assert torch.equal(new_v, sep_v)
    # K and Q are computed: the two paths round a few elements apart by one
    # BF16 step (2**-6 for |k| < 4, 2**-3 for |q| < 32), never more.
    for new, sep, step in (
        (new_k, sep_k, 2**-6),
        (new_q.view(-1, HEADS, HEAD_DIM), sep_q.view(-1, HEADS, HEAD_DIM), 2**-3),
    ):
        new, sep = new.float(), sep.float()
        assert (new - sep).abs().max() <= 2 * step
        assert (new != sep).float().mean() < 1e-3
