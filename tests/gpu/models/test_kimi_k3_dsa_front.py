# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1's row-parallel prefill front (``KimiFullAttention.dsa_front``,
``ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT``) against the replicated front, at the
served shapes (hidden 7168, ``fused_qkv_a`` N 2272, the indexer's ``wq_b``
[4096, 1536]) on a 16K-token prefill step split over DCP 8: every row a rank
computes -- its rows of ``fused_qkv_a``, the q/kv norms and ``wq_b``, and every
row's index keys -- what the replicated front computes there, to bf16 rounding.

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


class _Indexer:
    """The indexer's wq_b, recording the q it is handed (the front's own wq_b
    output)."""

    n_head, head_dim = INDEX_HEADS, INDEX_K

    def __init__(self, wq_b):
        self.wq_b = wq_b

    def __call__(
        self,
        hidden,
        qr,
        qr_scale,
        positions,
        *,
        projected_k_weights=None,
        projected_q=None,
    ):
        self.index_q = projected_q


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
        indexer=_Indexer(_Linear(w(INDEX_HEADS * INDEX_K, Q))),
    )
    attn._qk_norms = MethodType(km.KimiFullAttention._qk_norms, attn)
    attn._dsa_front_rows = MethodType(km.KimiFullAttention._dsa_front_rows, attn)
    return km, attn


def _front_plan(km, first, end):
    """A front step's `DsaRowParallel`: the front reads its rows alone."""
    plan = object.__new__(km.dsa_row_parallel.DsaRowParallel)
    plan.split = SimpleNamespace(first=first, end=end)
    plan.new_slots = torch.arange(end - first)
    return plan


def _front(km, attn, x, plan, monkeypatch):
    metadata = SimpleNamespace(dcp_sparse_prefill_kv=plan)
    monkeypatch.setattr(
        km, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    positions = torch.arange(x.shape[0], device=x.device)
    projected, q, kv = km.KimiFullAttention.dsa_front(attn, x, positions)
    torch.cuda.synchronize()
    return projected, q, kv, attn.indexer.index_q


def _row_ulps(got, ref):
    """``|got - ref|`` in bf16 ulps of each row's absmax."""
    amax = ref.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(amax)) - 7)  # bf16: 7 mantissa bits
    return (got.float() - ref.float()).abs() / ulp


def _exact(km, attn, x):
    """The front in float64 from the BF16 operands: what both fronts round."""
    sizes = attn.projection_split_sizes
    projected = x.double() @ attn.fused_qkv_a_proj.weight.double().T
    q_c, kv_c = projected[:, : sizes[0]], projected[:, sizes[0] : sum(sizes[:2])]

    def norm(v, n):
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + n.eps)
        return v * n.weight.double()

    q = norm(q_c, attn.q_a_layernorm)
    kv = norm(kv_c, attn.kv_a_layernorm)
    return projected, q, kv, q @ attn.indexer.wq_b.weight.double().T


@pytest.mark.parametrize("tokens", [16384, 12290])
def test_the_front_on_a_ranks_rows_is_the_replicated_front(layer, tokens, monkeypatch):
    """Not byte-equal: AITER's GEMM for a rank's ~2K rows (or the 128 index-key
    columns) is another kernel than for all the rows, and sums K in another
    order. ``fused_qkv_a`` and the index keys stay within one bf16 ulp of their
    row's absmax of the replicated ones, and every output's error against the
    float64 front is the replicated front's, to one such ulp."""
    km, attn = layer
    x = torch.randn(tokens, HIDDEN, device="cuda").to(torch.bfloat16)
    ref = _front(km, attn, x, None, monkeypatch)
    exact = _exact(km, attn, x)
    k = slice(Q + KV + ROPE, Q + KV + ROPE + INDEX_K)
    names = ("fused_qkv_a", "index keys", "q_a norm", "kv_a norm", "wq_b")
    worst = dict.fromkeys(names, (0.0, 0.0, 0.0, 0.0))
    world = 8
    stride = -(-tokens // world)
    for rank in range(world):
        first, end = min(rank * stride, tokens), min((rank + 1) * stride, tokens)
        plan = _front_plan(km, first, end)
        got = _front(km, attn, x, plan, monkeypatch)
        own = slice(first, end)
        pairs = (
            (got[0][own], ref[0][own], exact[0][own]),
            (got[0][:, k], ref[0][:, k], exact[0][:, k]),
            (got[1][own], ref[1][own], exact[1][own]),
            (got[2][own], ref[2][own], exact[2][own]),
            (got[3][own], ref[3][own], exact[3][own]),
        )
        for name, (g, r, e) in zip(names, pairs):
            ulps = float(_row_ulps(g, r).max())
            diff = float((g.float() - r.float()).abs().max())
            err_g = float(_row_ulps(g, e).max())
            err_r = float(_row_ulps(r, e).max())
            worst[name] = tuple(map(max, worst[name], (ulps, diff, err_g, err_r)))
    for name, (ulps, diff, err_g, err_r) in worst.items():
        print(
            f"T {tokens} {name}: max |front - replicated| {diff:.3g} = {ulps:.3g} "
            f"row ulps; vs float64 front {err_g:.3g}, replicated {err_r:.3g} row ulps"
        )
    for name, (ulps, _diff, err_g, err_r) in worst.items():
        # The GEMMs of the same operands: one rounding apart at most.
        assert name not in names[:2] or ulps <= 1.0, f"{name}: {ulps} row ulps"
        assert err_g <= err_r + 1.0, f"{name}: {err_g} vs {err_r} row ulps"
