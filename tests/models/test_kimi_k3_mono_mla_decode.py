# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``kimi_k3.mono.mla_decode`` against ``MLAAttention.forward_impl``'s decode
branch for the configuration the folds bind (DCP 1, no QREP, no decode q
writer, dense unshuffled MLA): the same aiter calls with the same arguments, so
a change to that branch fails here instead of drifting from the folds. CPU
only: aiter's ops are recorded, not run."""

import types
from types import SimpleNamespace

import pytest
import torch

ROWS, HEADS, LORA, ROPE = 4, 12, 512, 64
FP8 = torch.float8_e4m3fn


def _modules():
    try:
        from atom.model_ops import attention_mla as am
        from atom.models.kimi_k3.mono import mla_decode as md
    except (ImportError, RuntimeError) as e:  # the GPU stack, absent or no GPU
        pytest.skip(f"attention_mla does not import here: {e!r}")
    return am, md


def _impl(am, head_pad, persistent, q_proj):
    impl = SimpleNamespace(
        layer_num=3,
        is_sparse_mla=False,
        qrep_enabled=False,
        use_seg_mla=False,
        kv_shuffled=False,
        use_triton_mla=False,
        dcp_world_size=1,
        owns_sparse_indexer=False,
        _decode_q_writer=None,
        _fused_q_head_pad=head_pad > 0,
        head_pad=head_pad,
        num_heads=HEADS,
        padded_num_heads=HEADS + head_pad,
        kv_lora_rank=LORA,
        qk_rope_head_dim=ROPE,
        dtype=torch.bfloat16,
        scale=0.125,
        _q_scale=torch.ones(1),
        _k_scale=torch.full((1,), 2.0),
        rotary_emb=SimpleNamespace(
            cos_cache=torch.zeros(8, 32),
            sin_cache=torch.zeros(8, 32),
            is_neox_style=False,
        ),
        decode_is_persistent=lambda: persistent,
        _q_proj_and_k_up_proj=q_proj,
        _v_up_proj_and_o_proj=lambda o: o,
    )
    for name in (
        "_forward_decode",
        "_pad_decode_query_heads",
        "_restore_decode_query_heads",
        "_pad_query_heads",
        "_restore_query_heads",
        "_should_rebuild_sparse_dcp_persistent_metadata",
    ):
        setattr(impl, name, types.MethodType(getattr(am.MLAAttention, name), impl))
    return impl


def _meta():
    i32 = torch.int32
    return SimpleNamespace(
        causal=True,
        dtype_q=FP8,
        slot_mapping=torch.arange(ROWS, dtype=torch.int64),
        cu_seqlens_q=torch.arange(ROWS + 1, dtype=i32),
        kv_indptr=torch.arange(ROWS + 1, dtype=i32),
        kv_indices=torch.arange(ROWS, dtype=i32),
        kv_last_page_lens=torch.ones(ROWS, dtype=i32),
        max_seqlen_q=1,
        **{
            n: torch.zeros(2, dtype=i32)
            for n in (
                "work_meta_data",
                "work_indptr",
                "work_info_set",
                "reduce_indptr",
                "reduce_final_map",
                "reduce_partial_map",
            )
        },
    )


def _recorder(log, name):
    def op(*args, **kwargs):
        log.append((name, args, kwargs))
        return None, None

    return op


def _same(a, b, shared):
    """Equal arguments: the same object for a shared input (or a view of the
    same storage at the same offset), else the same shape, dtype and strides
    for a tensor allocated inside, else ``==``."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if (a.shape, a.dtype, a.stride()) != (b.shape, b.dtype, b.stride()):
            return False
        if a.untyped_storage().data_ptr() in shared:
            return a.data_ptr() == b.data_ptr()
        return b.untyped_storage().data_ptr() not in shared
    return a == b


def _assert_same_calls(prod, kimi, shared):
    assert [c[0] for c in prod] == [c[0] for c in kimi]
    for (name, pa, pk), (_, ka, kk) in zip(prod, kimi):
        assert len(pa) == len(ka), name
        for i, (x, y) in enumerate(zip(pa, ka)):
            assert _same(x, y, shared), f"{name} argument {i}"
        assert pk.keys() == kk.keys(), name
        for k in pk:
            assert _same(pk[k], kk[k], shared), f"{name} {k}"


@pytest.mark.parametrize("head_pad", [0, 4])
@pytest.mark.parametrize("persistent", [False, True])
def test_mla_decode_makes_forward_impls_decode_calls(monkeypatch, head_pad, persistent):
    am, md = _modules()
    q = torch.zeros(ROWS, 1536, dtype=FP8)
    q_scale = torch.ones(ROWS, 1)
    k_nope = torch.zeros(ROWS, LORA, dtype=torch.bfloat16)
    k_rope = torch.zeros(ROWS, ROPE, dtype=torch.bfloat16)
    positions = torch.arange(ROWS, dtype=torch.int64)
    q_nope = torch.zeros(ROWS, HEADS, LORA, dtype=torch.bfloat16)
    q_rope = torch.zeros(ROWS, HEADS, ROPE, dtype=torch.bfloat16)
    kv_cache = torch.zeros(16, 1, LORA + ROPE, dtype=torch.uint8).view(FP8)
    meta = _meta()
    projections = []

    def q_proj(x, x_scale=None, group=False):
        projections.append((x, x_scale, group))
        return q_nope, q_rope

    impl = _impl(am, head_pad, persistent, q_proj)
    shared = {
        t.untyped_storage().data_ptr()
        for t in (q, q_scale, k_nope, k_rope, positions, q_nope, q_rope, kv_cache)
        + tuple(v for v in vars(meta).values() if isinstance(v, torch.Tensor))
        + (impl._q_scale, impl._k_scale, impl.rotary_emb.cos_cache)
        + (impl.rotary_emb.sin_cache,)
    }
    monkeypatch.delenv("ATOM_MLA_PAGE_SIZE", raising=False)

    prod = []
    ctx = SimpleNamespace(
        attn_metadata=meta,
        context=SimpleNamespace(is_prefill=False, is_dummy_run=False),
        kv_cache_data={"layer_3": SimpleNamespace(k_cache=kv_cache)},
    )
    monkeypatch.setattr(am, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(am, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(
        am, "fused_qk_rope_concat_and_cache_mla", _recorder(prod, "rope_cache")
    )
    monkeypatch.setattr(am, "mla_decode_fwd", _recorder(prod, "decode"))
    o_prod = am.MLAAttention.forward_impl(
        impl, q, k_nope, k_rope, positions=positions, q_scale=q_scale
    )

    kimi = []
    monkeypatch.setattr(
        md, "fused_qk_rope_concat_and_cache_mla", _recorder(kimi, "rope_cache")
    )
    monkeypatch.setattr(md, "mla_decode_fwd", _recorder(kimi, "decode"))
    q_out = md.write_q_out(impl, q, q_scale, k_nope, k_rope, positions, kv_cache, meta)
    o_kimi = md.latent_decode(impl, q_out, kv_cache, meta)

    assert [c[0] for c in prod] == ["rope_cache", "decode"]
    assert len(projections) == 2 and projections[0] == projections[1]
    _assert_same_calls(prod, kimi, shared)
    # v-up is the identity here: forward_impl's output is the latent
    assert (o_kimi.shape, o_kimi.stride()) == (o_prod.shape, o_prod.stride())
    assert o_kimi.shape == (ROWS, HEADS, LORA)
