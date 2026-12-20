# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1's row-parallel prefill front (``KimiFullAttention.dsa_front``,
``ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT``) against the replicated front, at the
served shapes (hidden 7168, ``fused_qkv_a`` N 2272, the indexer's ``wq_b``
[4096, 1536]) on a 16K-token prefill step split over DCP 8: every row a rank
computes -- its rows of ``fused_qkv_a``, the q/kv norms and ``wq_b``, and every
row's index keys -- byte for byte what the replicated front computes there.

The projections are AITER's ``tgemm.mm`` on BF16 weights, the call ATOM's
unquantized Linear makes (``out=`` where it writes in place)."""

from types import MethodType, SimpleNamespace

import pytest
import torch

Q, KV, ROPE, INDEX_K, INDEX_HEADS, HIDDEN = 1536, 512, 64, 128, 32, 7168


class _Linear:
    """ATOM's unquantized Linear's GEMM over ``weight`` [N, K]."""

    def __init__(self, weight):
        self.weight = weight

    def supports_out(self):
        return True

    def __call__(self, x, x_scale=None, out=None):
        from aiter.tuned_gemm import tgemm

        assert x_scale is None
        if out is None:
            return tgemm.mm(x, self.weight, None, otype=torch.bfloat16)
        return tgemm.mm(x, self.weight, None, otype=torch.bfloat16, out=out)

    def make_row_view(self, start, length):
        return _Linear(self.weight.narrow(0, start, length))


@pytest.fixture(scope="module")
def layer():
    from aiter import QuantType

    from atom.models.kimi_k3 import model as km

    torch.manual_seed(0)
    sizes = [Q, KV, ROPE, INDEX_K, INDEX_HEADS]

    def w(*shape):
        return (torch.randn(*shape, device="cuda") * 0.02).to(torch.bfloat16)

    def norm(n):
        return SimpleNamespace(weight=1 + w(n), eps=1e-6)

    attn = SimpleNamespace(
        q_lora_rank=Q,
        kv_lora_rank=KV,
        projection_split_sizes=sizes,
        fused_qkv_a_proj=_Linear(w(sum(sizes), HIDDEN)),
        q_a_layernorm=norm(Q),
        kv_a_layernorm=norm(KV),
        qknorm_dtype=torch.bfloat16,
        qknorm_quant_type_value=QuantType.No.value,
        qknorm_e8m0_scale=False,
        indexer=SimpleNamespace(
            wq_b=_Linear(w(INDEX_HEADS * INDEX_K, Q)),
            n_head=INDEX_HEADS,
            head_dim=INDEX_K,
        ),
    )
    attn._qk_norms = MethodType(km.KimiFullAttention._qk_norms, attn)
    return km, attn


def _front(km, attn, x, plan, monkeypatch):
    metadata = SimpleNamespace(dsa_row_parallel=plan)
    monkeypatch.setattr(
        km, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    out = km.KimiFullAttention.dsa_front(attn, x)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("tokens", [16384, 12290])
def test_the_front_on_a_ranks_rows_is_the_replicated_front(layer, tokens, monkeypatch):
    km, attn = layer
    x = torch.randn(tokens, HIDDEN, device="cuda").to(torch.bfloat16)
    ref = _front(km, attn, x, None, monkeypatch)
    k = slice(Q + KV + ROPE, Q + KV + ROPE + INDEX_K)
    world = 8
    stride = -(-tokens // world)
    for rank in range(world):
        first, end = min(rank * stride, tokens), min((rank + 1) * stride, tokens)
        plan = SimpleNamespace(front=True, first=first, end=end)
        projected, q, kv, index_q = _front(km, attn, x, plan, monkeypatch)
        own = slice(first, end)
        assert torch.equal(projected[own], ref[0][own]), f"rank {rank}: fused_qkv_a"
        assert torch.equal(projected[:, k], ref[0][:, k]), f"rank {rank}: index keys"
        assert torch.equal(q[own], ref[1][own]), f"rank {rank}: q_a norm"
        assert torch.equal(kv[own], ref[2][own]), f"rank {rank}: kv_a norm"
        assert torch.equal(index_q[own], ref[3][own]), f"rank {rank}: wq_b"
