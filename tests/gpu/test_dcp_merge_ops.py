# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DCP support code that imports Triton and AITER: merge-path ops, the DCP
storage helpers, the QREP row view and the gathered query-head width tables.
DCPConfig, the QREP gate and the persistence predicates, which need neither,
are checked in tests/test_dcp_merge_ops.py.

Ops from ``atom/model_ops/dcp_ops.py`` that the sparse work leans on:

  * ``correct_attn_out``        -- the LSE merge kernel behind ``cp_lse_ag_out_rs``
  * ``get_dcp_local_seq_lens``  -- how many tokens of a sequence this rank holds
  * ``reorg_kvcache``           -- AllGathered chunk blocks -> per-seq contiguous

Plus ``ColumnParallelLinear.make_row_view``, the narrow q_proj for prefill that
DCP query replication (QREP) rests on.

And the gathered query-head width tables from ``atom/model_ops/attention_mla.py``
-- pure config-time functions whose wrong answer is a silently miscomputing
kernel, not a crash. See the section comment further down for which widths are
unsafe where.

The merge is the load-bearing one. ``cp_lse_ag_out_rs`` reconstructs a global
softmax from per-rank partial attentions, so the test here is not "the kernel
runs" but "summing the corrected per-rank outputs reproduces plain dense
attention over the union" -- the premise the whole DCP design rests on.

The empty-rank case gets its own test because it is the one this branch changed:
under sparse prefill a rank routinely owns no candidate for a row, and aiter then
returns ``o=NaN`` with ``lse=-inf``. Without the ``factor == 0 -> 0`` scrub in
the kernel, ``NaN * 0 = NaN`` survives the ReduceScatter and poisons EVERY
rank's output for that row -- silently, with no fault.

``get_dcp_local_seq_lens`` and ``reorg_kvcache`` run on CPU tensors, but
`dcp_ops` imports Triton; the merge and row-view tests need a GPU.
"""

import collections
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
import triton
from aiter import dtypes

from atom.config import QuantizationConfig
from atom.distributed.dcp_utils import mla_dcp_sparse_prefill_is_persistent
from atom.model_ops.attention_mla import (
    _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT,
    _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT_FP8,
    _MLA_DCP_SPARSE_PREFILL_WIDTHS,
    MLAAttention,
    mla_dcp_kernel_num_heads,
    mla_dcp_sparse_prefill_num_heads,
)
from atom.model_ops.dcp_ops import (
    CPTritonContext,
    _dcp_a2a_pack_kernel,
    _dcp_a2a_unpack_combine_kernel,
    _lse_pack_slots,
    correct_attn_out,
    dcp_global_pos,
    dcp_local_index,
    dcp_owner_rank,
    get_dcp_local_seq_lens,
    reorg_kvcache,
)
from atom.model_ops.linear import ColumnParallelLinear
from atom.model_ops.utils import dynamic_per_batched_tensor_quant
from atom.quant_spec import LayerQuantConfig, QuantType

DEV = "cuda"
NEG_INF = -float("inf")


# ─────────────────────────────────────────────────────────── correct_attn_out ──


def _dense_and_shards(B, H, L, D, N, dtype, seed=0):
    """One attention problem, plus its N disjoint round-robin shards.

    Mirrors DCP: global position p lives on rank p % N. Returns the dense
    reference (o, lse) and the per-rank partial (o_r, lse_r), all in fp32.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(B, H, D, generator=g, device=DEV, dtype=torch.float32)
    k = torch.randn(B, H, L, D, generator=g, device=DEV, dtype=torch.float32)
    v = torch.randn(B, H, L, D, generator=g, device=DEV, dtype=torch.float32)
    scale = D**-0.5

    logits = torch.einsum("bhd,bhld->bhl", q, k) * scale
    dense_o = torch.einsum("bhl,bhld->bhd", torch.softmax(logits, dim=-1), v)
    dense_lse = torch.logsumexp(logits, dim=-1)

    outs, lses = [], []
    for r in range(N):
        part = logits[:, :, r::N]
        outs.append(
            torch.einsum(
                "bhl,bhld->bhd", torch.softmax(part, dim=-1), v[:, :, r::N]
            ).to(dtype)
        )
        lses.append(torch.logsumexp(part, dim=-1))
    return dense_o, dense_lse, outs, torch.stack(lses)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("N", [2, 4, 8])
def test_merge_reproduces_dense_attention(dtype, N):
    """Sum of the corrected per-rank outputs == dense attention over the union."""
    B, H, L, D = 6, 4, 128, 64
    dense_o, dense_lse, outs, lses = _dense_and_shards(B, H, L, D, N, dtype)

    merged = torch.zeros(B, H, D, device=DEV, dtype=torch.float32)
    for r in range(N):
        # correct_attn_out writes in place; hand it a private copy per rank, the
        # way each rank owns its own buffer.
        corrected, glse = correct_attn_out(outs[r].clone(), lses, r)
        merged += corrected.float()  # the ReduceScatter(sum) in cp_lse_ag_out_rs
        # every rank must agree on the global LSE, that is what makes the
        # per-rank correction factors sum to one
        torch.testing.assert_close(glse, dense_lse, rtol=1e-5, atol=1e-5)

    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(merged, dense_o, rtol=tol, atol=tol)


def test_correct_attn_out_reuses_context():
    """A second eager decode uses the compiled launcher with a fresh grid."""
    ctx = CPTritonContext()
    for batch in (1, 3):
        out = torch.randn(batch, 16, 512, device=DEV, dtype=torch.bfloat16)
        lses = torch.randn(2, batch, 16, device=DEV)
        expected = correct_attn_out(out.clone(), lses, cp_rank=1)
        actual = correct_attn_out(out, lses, cp_rank=1, ctx=ctx)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_rank_contributes_zero_not_nan():
    """lse=-inf + o=NaN (a rank owning no candidate) must correct to 0.

    This is the ``tl.where(factor == 0.0, 0.0, output)`` line. Drop it and the
    assertion below fails with NaN everywhere, on every rank, for that row.
    """
    B, H, D, N = 3, 4, 32, 4
    # Only ranks 0 and 1 own anything; 2 and 3 are empty for every row.
    lses = torch.stack(
        [
            torch.randn(B, H, device=DEV),
            torch.randn(B, H, device=DEV),
            torch.full((B, H), NEG_INF, device=DEV),
            torch.full((B, H), NEG_INF, device=DEV),
        ]
    )
    outs = [
        torch.randn(B, H, D, device=DEV),
        torch.randn(B, H, D, device=DEV),
        torch.full((B, H, D), float("nan"), device=DEV),
        torch.full((B, H, D), float("nan"), device=DEV),
    ]

    merged = torch.zeros(B, H, D, device=DEV)
    for r in range(N):
        corrected, _ = correct_attn_out(outs[r].clone(), lses, r)
        if r >= 2:
            assert torch.all(corrected == 0), "empty rank must contribute exactly 0"
        merged += corrected

    assert torch.isfinite(merged).all(), "NaN from an empty rank reached the sum"

    # And the surviving two ranks still merge to the right answer: dropping the
    # empty ranks entirely must give the same result.
    ref = torch.zeros(B, H, D, device=DEV)
    for r in range(2):
        corrected, _ = correct_attn_out(outs[r].clone(), lses[:2], r)
        ref += corrected
    torch.testing.assert_close(merged, ref, rtol=1e-5, atol=1e-5)


def test_all_ranks_empty_stays_finite():
    """Every rank empty for a row: global lse is -inf and the output is 0."""
    B, H, D, N = 2, 2, 16, 4
    lses = torch.full((N, B, H), NEG_INF, device=DEV)
    out = torch.full((B, H, D), float("nan"), device=DEV)
    corrected, glse = correct_attn_out(out, lses, 0)
    assert torch.all(corrected == 0)
    assert torch.all(torch.isneginf(glse))


def test_nan_and_posinf_in_gathered_lse_are_sanitized():
    """A rank reporting NaN/+inf must be treated as if it reported -inf.

    aiter allocates its lse buffer with torch.empty and has been caught leaving
    it unwritten on some kernel paths, so a garbage value from a peer is a real
    possibility; the kernel folds it to -inf rather than letting it swallow the
    whole softmax.
    """
    B, H, D, N = 4, 4, 32, 4
    g = torch.Generator(device=DEV).manual_seed(3)
    lses = torch.randn(N, B, H, generator=g, device=DEV)
    out = torch.randn(B, H, D, generator=g, device=DEV)

    clean = lses.clone()
    clean[2] = NEG_INF
    dirty = lses.clone()
    dirty[2, :, ::2] = float("nan")
    dirty[2, :, 1::2] = float("inf")

    got_o, got_lse = correct_attn_out(out.clone(), dirty, 0)
    exp_o, exp_lse = correct_attn_out(out.clone(), clean, 0)
    torch.testing.assert_close(got_o, exp_o, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_lse, exp_lse, rtol=1e-6, atol=1e-6)


def test_non_contiguous_lses_view():
    """The kernel writes the global LSE with `lses`' own B/H strides.

    Hence the empty_strided allocation: a contiguous output tensor would be
    written with the wrong offsets as soon as `lses` is a view.
    """
    B, H, D, N = 5, 4, 32, 4
    g = torch.Generator(device=DEV).manual_seed(4)
    big = torch.randn(N, B, 2 * H, generator=g, device=DEV)
    view = big[:, :, :H]
    assert not view.is_contiguous()

    out = torch.randn(B, H, D, generator=g, device=DEV)
    got_o, got_lse = correct_attn_out(out.clone(), view, 1)
    exp_o, exp_lse = correct_attn_out(out.clone(), view.contiguous(), 1)
    torch.testing.assert_close(got_o, exp_o, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got_lse, exp_lse, rtol=1e-6, atol=1e-6)


def test_non_power_of_two_world_size_is_rejected():
    """N is baked in as N_ROUNDED for tl.arange; fail loudly, not cryptically."""
    out = torch.randn(2, 2, 16, device=DEV)
    lses = torch.randn(3, 2, 2, device=DEV)
    with pytest.raises(AssertionError, match="power of two"):
        correct_attn_out(out, lses, 0)


# ─────────────────────────────────────────────────────── get_dcp_local_seq_lens ──


def _brute_local_len(seq_len, dcp_size, dcp_rank, interleave):
    """Definition, straight from the storage rule: token i lives on rank
    (i // cp_kv_cache_interleave_size) % dcp_size."""
    return sum(1 for i in range(seq_len) if (i // interleave) % dcp_size == dcp_rank)


@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_local_seq_lens_match_the_storage_rule(dcp_size, interleave):
    lens = np.arange(0, 201, dtype=np.int64)
    per_rank = [
        get_dcp_local_seq_lens(lens, dcp_size, r, interleave) for r in range(dcp_size)
    ]
    for r in range(dcp_size):
        expect = np.array(
            [_brute_local_len(int(L), dcp_size, r, interleave) for L in lens]
        )
        np.testing.assert_array_equal(
            per_rank[r], expect, err_msg=f"rank {r}, interleave {interleave}"
        )
    # No token is dropped or double-counted -- a shard-length bug here desyncs
    # the KV writes from the reads with no error anywhere.
    np.testing.assert_array_equal(sum(per_rank), lens)


# ──────────────────────────────────── dcp_owner_rank / dcp_local_index (Part 1) ──
# Block-level interleave (cp_kv_cache_interleave_size > 1) enabler: these two
# helpers centralize the owner + local-index math that was inlined as `% W` /
# `// W` all over the DCP paths. Every write/read site will call them, so a bug
# here silently desyncs KV writes from reads. The tests pin them to the storage
# rule (token i -> rank (i//S)%W, local index (i//(S*W))*S + i%S) and cross-check
# against get_dcp_local_seq_lens and the vLLM slot formula.


def _brute_local_index(i, dcp_size, dcp_rank, interleave):
    """Local index of global token i on its owning rank, by counting: how many
    earlier tokens (j < i) also land on the same rank."""
    assert (i // interleave) % dcp_size == dcp_rank
    return sum(1 for j in range(i) if (j // interleave) % dcp_size == dcp_rank)


@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 2, 4, 8])
def test_dcp_owner_and_local_index_match_storage_rule(dcp_size, interleave):
    pos = np.arange(0, 500, dtype=np.int64)
    owners = dcp_owner_rank(pos, dcp_size, interleave)
    local = dcp_local_index(pos, dcp_size, interleave)
    for i in range(len(pos)):
        r = (i // interleave) % dcp_size
        assert int(owners[i]) == r, f"owner i={i} S={interleave} W={dcp_size}"
        assert int(local[i]) == _brute_local_index(
            i, dcp_size, r, interleave
        ), f"local_index i={i} S={interleave} W={dcp_size}"


@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 2, 4, 8])
def test_dcp_global_pos_inverts_local_index(dcp_size, interleave):
    # dcp_global_pos(local_index(g), owner(g)) must round-trip to g. The sparse
    # candidate exchange rebuilds global ids this way, and the tie-break needs
    # them to be a correct total order over global positions.
    pos = np.arange(0, 500, dtype=np.int64)
    for g in pos:
        r = int(dcp_owner_rank(g, dcp_size, interleave))
        j = int(dcp_local_index(g, dcp_size, interleave))
        assert int(dcp_global_pos(j, r, dcp_size, interleave)) == int(
            g
        ), f"g={g} S={interleave} W={dcp_size} r={r} j={j}"
    # And S=1 reduces to the round-robin j*W + r.
    j = pos
    for r in range(dcp_size):
        np.testing.assert_array_equal(
            dcp_global_pos(j, r, dcp_size, 1), j * dcp_size + r
        )


@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
def test_dcp_helpers_reduce_to_round_robin_when_interleave_1(dcp_size):
    # S == 1 must be bit-identical to the old inline round-robin (owner = i%W,
    # local index = i//W) -- this is the S=1 regression guarantee.
    pos = np.arange(0, 300, dtype=np.int64)
    np.testing.assert_array_equal(dcp_owner_rank(pos, dcp_size, 1), pos % dcp_size)
    np.testing.assert_array_equal(dcp_local_index(pos, dcp_size, 1), pos // dcp_size)


@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 2, 4, 8])
def test_dcp_local_index_max_equals_local_seq_len(dcp_size, interleave):
    # The largest local index a rank produces for a seq of length L, plus 1, must
    # equal that rank's get_dcp_local_seq_lens(L) -- the two must agree or writes
    # overflow / underflow the reserved per-rank KV.
    for L in [0, 1, 7, 63, 64, 65, 130, 257, 500]:
        pos = np.arange(0, L, dtype=np.int64)
        owners = dcp_owner_rank(pos, dcp_size, interleave)
        local = dcp_local_index(pos, dcp_size, interleave)
        for r in range(dcp_size):
            owned = local[owners == r]
            expect = int(
                get_dcp_local_seq_lens(np.array([L]), dcp_size, r, interleave)[0]
            )
            got = int(owned.max()) + 1 if owned.size else 0
            assert got == expect, f"L={L} r={r} S={interleave} W={dcp_size}"


@pytest.mark.parametrize("dcp_size", [2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 2, 4, 8])
@pytest.mark.parametrize("block_size", [8, 16, 64])
def test_dcp_slot_matches_vllm_reference(dcp_size, interleave, block_size):
    # Cross-check the (block_table_index, slot_offset) our helpers imply against
    # vLLM's merged slot kernel (block_table.py:413-439), the authoritative
    # block-level layout. Requires block_size % S == 0 (the config constraint).
    if block_size % interleave != 0:
        pytest.skip("block_size must be a multiple of cp_kv_cache_interleave_size")
    vbs = block_size * dcp_size
    for i in range(4 * vbs + 3):
        r = (i // interleave) % dcp_size
        # ours
        loc = dcp_local_index(i, dcp_size, interleave)
        our_blk = i // vbs
        our_off = loc % block_size
        assert loc // block_size == our_blk  # block_size % S == 0 keeps these aligned
        # vLLM reference on the virtual-block offset
        vb_off = i % vbs
        assert (vb_off // interleave) % dcp_size == r
        ref_loc = (vb_off // (dcp_size * interleave)) * interleave + (
            vb_off % interleave
        )
        ref_blk = i // vbs + ref_loc // block_size
        ref_off = ref_loc % block_size
        assert (our_blk, our_off) == (
            ref_blk,
            ref_off,
        ), f"i={i} S={interleave} W={dcp_size} bs={block_size}"


# ─────────────────────────────────────────────────────────────── reorg_kvcache ──

POISON = -777.0  # padding slot content: must never reach the output


def _build_chunk(cached_lens, dcp, block_size, chunk_size, chunk_idx, dim=4, pe=2):
    """Recreate one AllGathered chunk exactly as _build_mla_chunk_meta_dcp does.

    Each row carries its GLOBAL token position as its value, so the check can be
    written against the DCP storage rule instead of against reorg's own index
    arithmetic. Padding slots carry POISON.
    """
    vbs = block_size * dcp
    bs = len(cached_lens)
    local_lens = np.stack(
        [get_dcp_local_seq_lens(np.asarray(cached_lens), dcp, r) for r in range(dcp)],
        axis=1,
    )  # [bs, dcp]
    padded_local = -(-np.asarray(cached_lens) // vbs) * block_size  # ceil * block

    c_lo = chunk_idx * chunk_size
    c_hi = c_lo + chunk_size
    plc = np.clip(np.minimum(padded_local, c_hi) - c_lo, 0, None)  # [bs]
    real = np.clip(np.minimum(local_lens, c_hi) - c_lo, 0, None)  # [bs, dcp]
    toks = int(plc.sum())

    kv_c = torch.full((dcp * toks, 1, dim), POISON)
    k_pe = torch.full((dcp * toks, 1, pe), POISON)
    for r in range(dcp):
        off = 0
        for s in range(bs):
            for j in range(int(plc[s])):
                if j < int(real[s, r]):  # real token, else a padded slot
                    tag = float((c_lo + j) * dcp + r)  # global position
                    kv_c[r * toks + off + j] = tag
                    k_pe[r * toks + off + j] = -tag
            off += int(plc[s])

    return {
        "kv_c": kv_c,
        "k_pe": k_pe,
        "plc": plc.astype(int).tolist(),
        "local_lens": local_lens.astype(int).tolist(),
        "real": real,
        "toks": toks,
        "sum_seq_len": int(real.sum()),
        "max_seq_len": int(real.sum(axis=1).max(initial=0)),
        "c_lo": c_lo,
        "c_hi": c_hi,
    }


@pytest.mark.parametrize("chunk_idx", [0, 1, 2, 3])
def test_reorg_kvcache_rebuilds_each_sequence(chunk_idx):
    dcp, block_size, chunk_size = 4, 4, 4
    # 37: not block-aligned, ranks end up with unequal local lengths (10/9/9/9)
    #  3: shorter than dcp, so rank 3 owns nothing at all
    # 64: exactly block-aligned, spans every chunk
    #  0: no cached context
    cached_lens = [37, 3, 64, 0]
    c = _build_chunk(cached_lens, dcp, block_size, chunk_size, chunk_idx)

    kv_c, k_pe = reorg_kvcache(
        c["kv_c"],
        c["k_pe"],
        padded_local_chunk_seq_lens_lst=c["plc"],
        local_context_lens_allranks=c["local_lens"],
        sum_seq_len=c["sum_seq_len"],
        max_seq_len=c["max_seq_len"],
        chunk_size=chunk_size,
        chunk_idx=chunk_idx,
        toks=c["toks"],
    )

    assert kv_c.shape[0] == c["sum_seq_len"]
    assert k_pe.shape[0] == c["sum_seq_len"]
    got = kv_c[:, 0, 0]
    assert torch.all(got != POISON), "a padding slot survived into the output"
    torch.testing.assert_close(k_pe[:, 0, 0], -got)
    assert torch.all(kv_c == got.view(-1, 1, 1)), "rows are not internally uniform"

    # Per-seq contents, stated in terms of the DCP storage rule rather than of
    # reorg's slicing: sequence s must receive exactly the global positions it
    # has cached whose LOCAL index falls in this chunk's window.
    pos = 0
    for s, glen in enumerate(cached_lens):
        n = int(c["real"][s].sum())
        seg = got[pos : pos + n].tolist()
        pos += n
        want = {float(p) for p in range(glen) if c["c_lo"] <= p // dcp < c["c_hi"]}
        assert set(seg) == want, f"seq {s}: wrong token set in chunk {chunk_idx}"
        assert len(seg) == len(want), f"seq {s}: duplicated tokens"

        # Layout contract: rank-major, ascending within a rank. The context
        # attention is unmasked so the order does not change the result, but a
        # scrambled order would mean the segment walk is off.
        by_rank = [[t for t in seg if int(t) % dcp == r] for r in range(dcp)]
        assert seg == [t for grp in by_rank for t in grp], "not rank-major"
        for grp in by_rank:
            assert grp == sorted(grp), "not ascending within a rank"
    assert pos == c["sum_seq_len"]


def test_reorg_kvcache_rejects_a_wrong_total():
    """The internal asserts are the only guard the caller has; keep them live."""
    dcp, block_size, chunk_size = 4, 4, 4
    c = _build_chunk([37, 3, 64, 0], dcp, block_size, chunk_size, 0)
    with pytest.raises(AssertionError):
        reorg_kvcache(
            c["kv_c"],
            c["k_pe"],
            padded_local_chunk_seq_lens_lst=c["plc"],
            local_context_lens_allranks=c["local_lens"],
            sum_seq_len=c["sum_seq_len"] + 1,  # wrong on purpose
            max_seq_len=c["max_seq_len"],
            chunk_size=chunk_size,
            chunk_idx=0,
            toks=c["toks"],
        )


# ──────────────────────────────────────────────────── project-before-merge ──


def _per_head_project(o, w):
    """The V up-projection: ``[B, H, L] x [H, L, V] -> [B, H, V]``, per head."""
    return torch.einsum("bhl,hlv->bhv", o, w)


def _merge_partials(o_per_rank, lses):
    """``cp_lse_ag_out_rs`` without the collectives: correct each rank, then sum.

    ``correct_attn_out`` applies rank r's weight in place, and the ReduceScatter
    that follows it in the real path is a plain sum across ranks -- the head-dim
    scatter only decides who keeps which slice, it does not change values. So
    summing here reproduces the merged result.
    """
    n = lses.shape[0]
    acc = None
    for r in range(n):
        out_r, _ = correct_attn_out(o_per_rank[r].clone(), lses, r, ctx=None)
        acc = out_r.clone() if acc is None else acc + out_r
    return acc


@pytest.mark.parametrize("n_ranks", [2, 8])
def test_projection_commutes_with_the_merge(n_ranks):
    """The premise project-before-merge rests on.

    The merge is a per-(token, head) SCALAR weighting followed by a sum across
    ranks; the V up-projection is per-head LINEAR. A scalar commutes with a
    linear map, and a linear map distributes over the sum, so projecting each
    rank's partial and then merging must equal merging first and projecting the
    result. That identity is what lets the merge exchange ``v_head_dim`` per
    head instead of ``kv_lora_rank``.
    """
    b, h, latent, v_dim = 3, 8, 32, 16
    g = torch.Generator(device=DEV).manual_seed(n_ranks)
    o = torch.randn(n_ranks, b, h, latent, generator=g, device=DEV)
    lses = torch.randn(n_ranks, b, h, generator=g, device=DEV)
    w_v = torch.randn(h, latent, v_dim, generator=g, device=DEV)

    merge_then_project = _per_head_project(_merge_partials(o, lses), w_v)
    project_then_merge = _merge_partials(
        torch.stack([_per_head_project(o[r], w_v) for r in range(n_ranks)]), lses
    )

    # Not bitwise: the two orders sum a different number of terms in a different
    # sequence. fp32 tolerances, since that is what the kernel accumulates in.
    torch.testing.assert_close(
        project_then_merge, merge_then_project, rtol=1e-5, atol=1e-5
    )


def test_projection_does_not_defeat_the_empty_rank_scrub():
    """A rank owning no KV for a row returns ``o=NaN`` with ``lse=-inf``.

    The merge kernel forces that contribution to zero (``factor == 0 -> 0``).
    Projecting first puts a matmul in front of the scrub, and ``NaN`` through a
    matmul is still ``NaN`` -- so the question is whether the scrub still catches
    it. If it does not, one empty rank poisons EVERY rank's output for that row,
    silently and with no fault raised.
    """
    b, h, latent, v_dim, n_ranks = 2, 4, 32, 16, 2
    g = torch.Generator(device=DEV).manual_seed(7)
    o = torch.randn(n_ranks, b, h, latent, generator=g, device=DEV)
    lses = torch.randn(n_ranks, b, h, generator=g, device=DEV)
    w_v = torch.randn(h, latent, v_dim, generator=g, device=DEV)

    # Rank 0 owns nothing for row (0, 0): aiter's signature for that case.
    o[0, 0, 0] = float("nan")
    lses[0, 0, 0] = NEG_INF

    projected = torch.stack([_per_head_project(o[r], w_v) for r in range(n_ranks)])
    got = _merge_partials(projected, lses)
    assert torch.isfinite(got).all(), "empty-rank NaN survived the projection"

    # With rank 0 contributing nothing, the row must equal rank 1 alone -- whose
    # weight is exp(lse_1 - logsumexp(lse_1)) == 1.
    torch.testing.assert_close(got[0, 0], projected[1, 0, 0], rtol=1e-5, atol=1e-5)


# ──────────────────────────────────────────────────────── A2A merge backend ──


def _a2a_roundtrip(o_per_rank, lse_per_rank, n_ranks, owned_counts_per_rank=None):
    """pack -> all-to-all -> combine, with the collective done as a local permute.

    ``all_to_all_single`` needs a real process group, which a single-process test
    does not have. But the collective is a pure permutation -- rank r's chunk n
    becomes rank n's chunk r -- so stacking the send buffers reproduces exactly
    what every rank would receive. That leaves the two Triton kernels and the LSE
    bit-packing as the only things under test, which is where the bugs would be.

    Returns ``[B, H_total, D]``: each rank owns heads ``[j*H_local, ...)``, so
    concatenating the per-rank outputs in rank order rebuilds the original head
    layout.
    """
    b, h_total, d = o_per_rank[0].shape
    h_local = h_total // n_ranks
    dtype = o_per_rank[0].dtype
    pack = _lse_pack_slots(dtype)

    sends = []
    for r in range(n_ranks):
        # An unwritten record is NaN, not stale data, so the combine drops it
        # and the reference comparison fails.
        send = torch.full(
            (n_ranks, b, h_local, d + pack), float("nan"), dtype=dtype, device=DEV
        )
        o_r = o_per_rank[r].contiguous()
        l_r = lse_per_rank[r].contiguous().to(torch.float32)
        has_owned_counts = owned_counts_per_rank is not None
        counts_r = owned_counts_per_rank[r].contiguous() if has_owned_counts else l_r
        _dcp_a2a_pack_kernel[(b, n_ranks)](
            o_r,
            l_r,
            counts_r,
            send,
            o_r.stride(0),
            o_r.stride(1),
            l_r.stride(0),
            l_r.stride(1),
            send.stride(0),
            send.stride(1),
            send.stride(2),
            H_LOCAL=h_local,
            H_ROUNDED=triton.next_power_of_2(h_local),
            HEAD_DIM=d,
            LSE_PACK=pack,
            HAS_OWNED_COUNTS=has_owned_counts,
        )
        sends.append(send)

    outs = []
    for j in range(n_ranks):
        recv = torch.stack([sends[r][j] for r in range(n_ranks)]).contiguous()
        out = torch.empty((b, h_local, d), dtype=dtype, device=DEV)
        out_lse = torch.empty((b, h_local), dtype=torch.float32, device=DEV)
        _dcp_a2a_unpack_combine_kernel[(b, h_local)](
            recv,
            out,
            out_lse,
            recv.stride(0),
            recv.stride(1),
            recv.stride(2),
            out.stride(0),
            out.stride(1),
            out_lse.stride(0),
            out_lse.stride(1),
            n_ranks,
            HEAD_DIM=d,
            LSE_PACK=pack,
            N_ROUNDED=triton.next_power_of_2(n_ranks),
            WRITE_LSE=True,
        )
        outs.append(out)
    return torch.cat(outs, dim=1)


@pytest.mark.parametrize("n_ranks", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a2a_reproduces_the_ag_rs_merge(n_ranks, dtype):
    """The two backends must agree: same weighted sum, same head ownership.

    They arrive there differently -- ag_rs pre-multiplies each rank's partial and
    lets ReduceScatter sum, a2a moves everything to the owning rank and does both
    locally -- so this is a comparison, not a bit-for-bit check.

    bf16 is the case that matters most: it is what decode actually runs, and it
    is the only one where the fp32 LSE has to survive being split across two
    16-bit slots of the transfer buffer.
    """
    b, h, d = 3, 8, 32
    g = torch.Generator(device=DEV).manual_seed(n_ranks)
    o = [
        torch.randn(b, h, d, generator=g, device=DEV).to(dtype) for _ in range(n_ranks)
    ]
    lse = [torch.randn(b, h, generator=g, device=DEV) for _ in range(n_ranks)]

    got = _a2a_roundtrip(o, lse, n_ranks)
    ref = _merge_partials(torch.stack(o), torch.stack(lse))

    tol = 1e-5 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)


def test_a2a_handles_a_non_power_of_two_head_split():
    """K3's shape: H=96 over DCP 8, so each destination owns 12 heads.

    The pack kernel handles one destination's whole H_LOCAL slice per program,
    and tl.arange needs a power of two, so 12 heads are processed as 16 lanes
    with the top 4 masked. Those lanes must neither write outside the
    destination's slice nor drop a real head.

    _a2a_roundtrip fills the staging buffer with NaN before packing: a head the
    pack kernel skipped is NaN, not stale data, so the combine drops it and the
    reference comparison fails.
    """
    b, h, d, n_ranks = 3, 96, 128, 8
    assert (h // n_ranks) & (h // n_ranks - 1), "meaningless if H_LOCAL is 2**k"
    g = torch.Generator(device=DEV).manual_seed(96)
    o = [
        torch.randn(b, h, d, generator=g, device=DEV).to(torch.bfloat16)
        for _ in range(n_ranks)
    ]
    lse = [torch.randn(b, h, generator=g, device=DEV) for _ in range(n_ranks)]

    got = _a2a_roundtrip(o, lse, n_ranks)
    ref = _merge_partials(torch.stack(o), torch.stack(lse))

    torch.testing.assert_close(got.float(), ref.float(), rtol=3e-2, atol=3e-2)


def test_a2a_lse_survives_the_16_bit_split():
    """A bf16 buffer stores the fp32 LSE as two raw 16-bit halves.

    Nothing does arithmetic on those slots -- the collective copies bits -- so the
    value must come back EXACTLY, not approximately. If it did not, every rank's
    softmax weights would be subtly wrong in a way the tolerance above could hide.

    Checked by giving each rank a distinct LSE and one-hot outputs, so the merged
    result is a pure function of the weights.
    """
    b, h, d, n_ranks = 2, 4, 32, 4
    g = torch.Generator(device=DEV).manual_seed(11)
    lse = [torch.randn(b, h, generator=g, device=DEV) * 5.0 for _ in range(n_ranks)]
    # Rank r contributes the constant r, so out == sum_r weight_r * r exactly.
    o = [
        torch.full((b, h, d), float(r), device=DEV, dtype=torch.bfloat16)
        for r in range(n_ranks)
    ]

    got = _a2a_roundtrip(o, lse, n_ranks).float()

    stacked = torch.stack(lse)  # [N, B, H]
    w = torch.softmax(stacked, dim=0)  # exp(lse_r - global_lse)
    want = sum(w[r].unsqueeze(-1) * float(r) for r in range(n_ranks))
    torch.testing.assert_close(
        got, want.expand_as(got).contiguous(), rtol=8e-3, atol=8e-3
    )


def test_a2a_scrubs_the_empty_rank():
    """A dummy-backed empty rank has finite LSE and a meaningless output.

    The existing pack kernel must use the true count to send LSE=-inf, after
    which the combine kernel forces its contribution to a hard zero. This is
    the launch-free sparse-DCP zero-row path used by decode and prefill.
    """
    b, h, d, n_ranks = 2, 4, 32, 2
    g = torch.Generator(device=DEV).manual_seed(5)
    o = [
        torch.randn(b, h, d, generator=g, device=DEV).bfloat16() for _ in range(n_ranks)
    ]
    lse = [torch.randn(b, h, generator=g, device=DEV) for _ in range(n_ranks)]
    o[0][0] = float("nan")
    owned_counts = [
        torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        torch.tensor([1, 1], dtype=torch.int32, device=DEV),
    ]

    got = _a2a_roundtrip(o, lse, n_ranks, owned_counts)
    assert torch.isfinite(got).all(), "empty-rank NaN reached the a2a output"
    # Rank 0 contributed nothing, so the row is rank 1 alone (weight 1).
    torch.testing.assert_close(got[0].float(), o[1][0].float(), rtol=8e-3, atol=8e-3)


def _on_every_rank(monkeypatch, n, run):
    """``run(rank)`` as each rank in turn, its all-to-alls fed by every rank's sends.

    What a rank sends depends on its own inputs alone, so a first pass records
    each rank's sends and a second hands rank j, call by call, chunk j of every
    rank's send -- the permutation ``all_to_all_single`` performs. Returns the
    outputs and how many all-to-alls a rank ran.
    """
    sent = [[] for _ in range(n)]
    rank, calls = 0, iter(())

    def record(recv, send, group):
        sent[rank].append(send.clone())

    def serve(recv, send, group):
        k = next(calls)
        chunks = [sent[r][k].view(n, -1)[rank] for r in range(n)]
        recv.view(n, -1).copy_(torch.stack(chunks))

    for fake in (record, serve):
        monkeypatch.setattr(torch.distributed, "all_to_all_single", fake)
        outs = []
        for rank in range(n):
            calls = iter(range(len(sent[rank])))
            outs.append(run(rank))
    return outs, len(sent[0])


def _cp_lse_a2a_on_every_rank(monkeypatch, o, lse, owned_counts, **kwargs):
    from atom.model_ops.dcp_ops import cp_lse_a2a, cp_lse_a2a_head_major

    head_major = kwargs.pop("head_major", False)
    merge = cp_lse_a2a_head_major if head_major else cp_lse_a2a
    group = SimpleNamespace(world_size=len(o), device_group=None)

    def run(rank):
        x = o[rank].transpose(0, 1).contiguous() if head_major else o[rank]
        return merge(x, lse[rank], group, owned_counts=owned_counts[rank], **kwargs)

    return _on_every_rank(monkeypatch, len(o), run)[0]


@pytest.mark.parametrize(
    "dtype, quant",
    [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)],
)
def test_head_major_a2a_matches_the_packed_one_bitwise(monkeypatch, dtype, quant):
    """Sending the head-major output with its LSE apart feeds the combine the
    same values the pack did, so every rank's result is the same bits, the
    dummy-backed empty row included. Head-major fused quant is rejected."""
    b, h, d, n_ranks = 5, 16, 32, 4
    g = torch.Generator(device=DEV).manual_seed(3)
    o = [
        torch.randn(b, h, d, generator=g, device=DEV).to(dtype) for _ in range(n_ranks)
    ]
    lse = [torch.randn(b, h, generator=g, device=DEV) for _ in range(n_ranks)]
    o[0][1] = float("nan")
    owned_counts = [
        torch.ones(b, dtype=torch.int32, device=DEV) for _ in range(n_ranks)
    ]
    owned_counts[0][1] = 0
    kwargs = {"quant_dtype": dtypes.fp8} if quant else {"return_lse": True}

    if quant:
        with pytest.raises(TypeError):
            _cp_lse_a2a_on_every_rank(
                monkeypatch, o, lse, owned_counts, head_major=True, **kwargs
            )
        return

    packed = _cp_lse_a2a_on_every_rank(monkeypatch, o, lse, owned_counts, **kwargs)
    head_major = _cp_lse_a2a_on_every_rank(
        monkeypatch, o, lse, owned_counts, head_major=True, **kwargs
    )

    if not quant:
        roundtrip = _a2a_roundtrip(o, lse, n_ranks, owned_counts)
        assert torch.equal(torch.cat([out for out, _ in packed], dim=1), roundtrip)
    for want, got in zip(packed, head_major, strict=True):
        for x, y in zip(want, got, strict=True):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@pytest.mark.parametrize("merge_in_fp32", [False, True])
@pytest.mark.parametrize("fp8_absorb", [False, True])
def test_project_merge_out_head_major_matches_the_packed_one(
    monkeypatch, fp8_absorb, merge_in_fp32
):
    """The DCP tail returns the same bits with ``head_major`` as without. Only
    the bf16 projection stores ``[H, B, V]``, so only it skips the pack and
    sends the LSE in a second all-to-all."""
    b, h, latent, v_dim, n_ranks = 8, 16, 128, 32, 4
    g = torch.Generator(device=DEV).manual_seed(9)
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.pbm_enabled, layer.dcp_comm_backend = True, "a2a"
    layer.dcp_group = SimpleNamespace(world_size=n_ranks, device_group=None)
    layer.num_heads, layer.kv_lora_rank, layer.v_head_dim = h // n_ranks, latent, v_dim
    layer.o_proj = lambda x: x
    w_v = torch.randn(h, v_dim, latent, generator=g, device=DEV).bfloat16()
    layer.W_V_dcp, layer.W_V_dcp_scale = (
        dynamic_per_batched_tensor_quant(w_v, dtype=dtypes.fp8)
        if fp8_absorb
        else (w_v, None)
    )
    layer.W_V_scale = layer.W_V_dcp_scale  # what _v_up_proj reads for a None scale
    o = [
        torch.randn(b, h, latent, generator=g, device=DEV).bfloat16()
        for _ in range(n_ranks)
    ]
    lse = [torch.randn(b, h, generator=g, device=DEV) for _ in range(n_ranks)]
    owned_counts = [
        torch.ones(b, dtype=torch.int32, device=DEV) for _ in range(n_ranks)
    ]
    owned_counts[0][1] = 0

    def tail(head_major):
        return _on_every_rank(
            monkeypatch,
            n_ranks,
            lambda r: (
                layer._dcp_project_merge_out_head_major
                if head_major and not fp8_absorb
                else layer._dcp_project_merge_out
            )(
                o[r],
                lse[r],
                merge_in_fp32=merge_in_fp32,
                owned_counts=owned_counts[r],
            ),
        )

    packed, packed_a2as = tail(False)
    head_major, head_major_a2as = tail(True)
    assert (packed_a2as, head_major_a2as) == (1, 1 if fp8_absorb else 2)
    for want, got in zip(packed, head_major, strict=True):
        assert torch.equal(want, got)


def test_lse_pack_slots_covers_the_transfer_dtypes():
    """fp32 needs one slot, 16-bit dtypes need two; anything else must raise
    rather than silently truncate the LSE."""
    assert _lse_pack_slots(torch.float32) == 1
    assert _lse_pack_slots(torch.bfloat16) == 2
    assert _lse_pack_slots(torch.float16) == 2
    with pytest.raises(NotImplementedError, match="a2a merge buffer dtype"):
        _lse_pack_slots(torch.float8_e4m3fn)


def test_cp_lse_a2a_is_a_no_op_without_a_dcp_group():
    """dcp==1 has nothing to merge; the input must come back untouched."""
    from atom.model_ops.dcp_ops import cp_lse_a2a

    o = torch.randn(2, 4, 8)
    lse = torch.randn(2, 4)
    group = SimpleNamespace(world_size=1)
    assert cp_lse_a2a(o, lse, group) is o
    out, out_lse = cp_lse_a2a(o, lse, group, return_lse=True)
    assert out is o and out_lse is lse


def test_head_major_merge_requires_a_dcp_group():
    from atom.model_ops.dcp_ops import cp_lse_a2a_head_major

    with pytest.raises(AssertionError, match="requires DCP"):
        cp_lse_a2a_head_major(
            torch.randn(4, 2, 8), torch.randn(2, 4), SimpleNamespace(world_size=1)
        )


# ─────────────────────────────────────────────── the PCP sparse-prefill plan ──


@pytest.mark.parametrize("nonps, plans", [(True, 0), (False, 1)])
@pytest.mark.parametrize("padded_heads,prefill_heads", [(64, 64), (128, 96)])
def test_pcp_reindex_builds_work_plan_only_when_read(
    monkeypatch, nonps, plans, padded_heads, prefill_heads
):
    """Under PCP the owned-query reindex rebuilds the sparse-prefill work plan;
    the non-persistent kernel reads none, so it must not be built or attached."""
    from atom.distributed import pcp_utils
    from atom.model_ops.attentions import aiter_mla

    built = []
    monkeypatch.setattr(
        aiter_mla, "get_mla_metadata_v1", lambda *a, **k: built.append(a)
    )
    monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(pcp_utils, "get_pcp_rank", lambda: 0)
    builder = SimpleNamespace(
        device="cpu",
        index_topk=2048,
        dcp_sparse_prefill_nonps=nonps,
        dcp_world_size=1,
        padded_num_attention_heads=padded_heads,
        sparse_prefill_num_heads=prefill_heads,
        block_size=1,
        dtype_q=None,
        dtype_kv=None,
        model_runner=SimpleNamespace(forward_vars=collections.defaultdict(object)),
    )
    forward_vars = builder.model_runner.forward_vars
    forward_vars["sparse_cu_seqlens_q"] = SimpleNamespace(
        gpu=torch.arange(5, dtype=torch.int32)
    )
    forward_vars["sparse_kv_last_page_lens"] = SimpleNamespace(
        gpu=torch.ones(4, dtype=torch.int32)
    )
    builder._dcp_sparse_prefill_mode = "q"
    builder._sparse_prefill_kv_granularity = 16
    builder._sparse_prefill_work_view_cache = {}
    for name in (
        "_sparse_prefill_work_plan",
        "_sparse_prefill_work_views",
        "_sparse_prefill_work_widths",
    ):
        setattr(
            builder,
            name,
            MethodType(getattr(aiter_mla.AiterMLAMetadataBuilder, name), builder),
        )
    md = SimpleNamespace(
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.arange(4, dtype=torch.int32),
        slot_mapping=torch.arange(4),
        batch_id_per_q_token=torch.zeros(4, dtype=torch.int32),
    )
    aiter_mla.AiterMLAMetadataBuilder._apply_pcp_reindex(
        builder, md, 4, np.array([1, 2, 3, 4]), ""
    )
    assert len(built) == plans
    if plans:
        assert built[0][3] == prefill_heads
    assert hasattr(md, "sparse_prefill_work_meta_data") == bool(plans)
    assert md.sparse_cu_seqlens_q.tolist() == [0, 1, 2]  # rank 0 owns q0, q2


# ───────────────────────────────────────── the sparse-prefill metadata builder ──


def _builder_runner(monkeypatch, world, cache_dtype, **hf_extra):
    """A model runner the real `AiterMLAMetadataBuilder.__init__` accepts."""
    from atom.model_ops.attentions import aiter_mla, backends

    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setenv("ATOM_MLA_KV_SHUFFLED", "0")
    monkeypatch.setattr(backends, "attn_head_shard_size", lambda: 8)
    for module in (backends, aiter_mla):
        monkeypatch.setattr(module, "get_dcp_world_size", lambda: world)
        monkeypatch.setattr(module, "get_dcp_rank", lambda: 0)
    from atom.model_ops import attention_mla

    monkeypatch.setattr(attention_mla, "dcp_persistent_supported", lambda *_: True)
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            num_attention_heads=96,
            index_topk=2048,
            index_n_heads=32,
            index_head_dim=128,
            **hf_extra,
        ),
        max_model_len=16384,
        max_num_batched_tokens=16,
        kv_cache_dtype=cache_dtype,
        mla_kv_format=None,
        index_cache_dtype="fp8",
        attn_prefill_chunk_size=0,
        speculative_config=None,
        enable_tbo=False,
        enable_tbo_decode=False,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    runner = SimpleNamespace(
        config=cfg,
        block_size=128,
        device=torch.device("cuda"),
        max_num_batched_tokens=16,
        max_bs=4,
        num_spec_tokens=0,
        has_mla_indexer=True,
        forward_vars={},
    )
    return runner


@pytest.mark.parametrize(
    "world,cache_dtype,decode_heads,prefill_heads",
    [
        (2, "bf16", 32, 32),
        (2, "fp8", 32, 32),
        (4, "bf16", 48, 64),
        (4, "fp8", 48, 64),
        # BF16 keeps its 128-head group; FP8 runs the native 96.
        (8, "bf16", 96, 128),
        (8, "fp8", 96, 96),
    ],
)
def test_sparse_prefill_builder_allocates_for_its_consumer(
    monkeypatch, world, cache_dtype, decode_heads, prefill_heads
):
    """12 heads per rank need distinct decode and prefill work buffers."""
    from aiter import get_mla_metadata_info_v1

    from atom.model_ops.attentions import aiter_mla

    runner = _builder_runner(monkeypatch, world, cache_dtype)
    builder = aiter_mla.AiterMLAMetadataBuilder(runner)
    assert builder.persistent_num_heads == decode_heads
    assert builder.sparse_prefill_num_heads == prefill_heads
    names = (
        "work_meta_data",
        "work_indptr",
        "work_info_set",
        "reduce_indptr",
        "reduce_final_map",
        "reduce_partial_map",
    )
    for prefix, rows, heads in (
        ("", 4, decode_heads),
        ("sparse_prefill_", 16, prefill_heads),
    ):
        info = get_mla_metadata_info_v1(
            rows,
            1,
            heads,
            builder.dtype_q,
            builder.dtype_kv,
            is_sparse=True,
            fast_mode=True,
        )
        for name, (shape, dtype) in zip(names, info, strict=True):
            tensor = runner.forward_vars[prefix + name]
            expected_shape = (shape,) if isinstance(shape, int) else tuple(shape)
            assert tuple(tensor.shape) == expected_shape
            assert tensor.dtype == dtype


@pytest.mark.parametrize(
    "world,kpool,cache_dtype,granularity,local_granularity",
    [
        (1, 1, "bf16", 2048, 2048),
        (1, 64, "bf16", 4096, 4096),
        (1, 64, "fp8", 16, 16),
        # The dcp>1 "q" plan is whole for FP8 too: its native use runs
        # without split buffers.
        (8, 64, "fp8", 4096, 16),
    ],
)
def test_builder_plans_bf16_sparse_prefill_rows_whole(
    monkeypatch, world, kpool, cache_dtype, granularity, local_granularity
):
    """A pooled BF16 row is 2176 wide (top-k plus the unscored tail pool), so
    planning it whole takes 4096, not top-k's 2048."""
    from atom.model_ops.attentions import aiter_mla

    monkeypatch.setenv("ATOM_GLM5_KPOOL", "1")
    runner = _builder_runner(monkeypatch, world, cache_dtype, index_kpool=kpool)
    builder = aiter_mla.AiterMLAMetadataBuilder(runner)
    assert builder._sparse_prefill_kv_granularity == granularity
    assert builder._sparse_prefill_local_kv_granularity == local_granularity
    if world > 1:
        assert granularity >= builder.index_topk_out


@pytest.mark.parametrize("lengths", [(45, 17), (1,), (13, 17, 3)])
def test_dcp_prefill_key_gather_ignores_padded_request_tables(monkeypatch, lengths):
    """A pass reads its own requests' table rows, not running_bs padding."""
    from aiter import dtypes, indexer_k_quant_and_cache

    from atom.model_ops.indexer import score
    from atom.model_ops.indexer import workspace as ws
    from atom.model_ops.indexer.rows import ConcatKeys, IndexCache

    total = sum(lengths)
    keys = torch.ones(total, 128, dtype=torch.bfloat16, device=DEV)
    token = torch.arange(total, device=DEV)
    for digit in range(2):
        code = ((token >> (4 * digit)) & 15) - 8
        keys[:, 2 * digit] = code
        keys[:, 2 * digit + 1] = -code
    # Distinct nonidentity pages for each real request; padding points at an
    # unwritten page so reading it cannot reproduce the expected token tags.
    table = torch.tensor([[3], [2], [1], [0]], dtype=torch.int32, device=DEV)
    slots = torch.cat(
        [
            torch.arange(length, device=DEV) + (3 - request) * 128
            for request, length in enumerate(lengths)
        ]
    )
    cache = torch.full((4, 128, 132), 0xA5, dtype=torch.uint8, device=DEV)
    indexer_k_quant_and_cache(keys, cache, slots, 128, "ue8m0", preshuffle=True)
    # Put readable guards after the logical view. A gather that erroneously
    # uses four table rows sees a bogus extra request overlapping valid rows.
    cums = [0] + np.cumsum(lengths).tolist()
    backing = torch.tensor(
        cums + [0, total, total, total], dtype=torch.int32, device=DEV
    )
    gather = ws.DcpGather(total, backing[: len(cums)], torch.arange(total, device=DEV))
    workspace = ws.ConcatKeyWorkspace(total, 128, dtypes.fp8, DEV, total)
    step = ConcatKeys(table, None, total, None, workspace)
    whole = ws.ConcatPass(0, len(lengths), 0, total, 0, 0, 0, 1, 0, 0, (), gather)
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(score, "get_dcp_group", lambda: group)
    monkeypatch.setattr(score, "_all_gather_slot", lambda *args: None)
    values, scales = score._gather_pass_keys(IndexCache(cache, None, 128), step, whole)
    torch.testing.assert_close(values.float() * scales, keys.float(), rtol=0, atol=0)


def test_dcp_kernel_and_sparse_prefill_num_heads_can_diverge(monkeypatch):
    """Prefill uses queried native widths and retains BF16 small-head grouping."""
    from types import SimpleNamespace

    from atom.model_ops import attention_mla

    monkeypatch.setattr(
        attention_mla,
        "get_mla_decode_shape_support",
        lambda width, *a, **k: SimpleNamespace(
            native=width in (16, 32, 64, 96, 128), supported=True
        ),
    )
    widths = {
        dcp: (
            mla_dcp_kernel_num_heads(12, dcp, kv_cache_dtype="bf16", persistent=True),
            mla_dcp_sparse_prefill_num_heads(
                12,
                dcp,
                persistent=True,
                dtype_q=torch.bfloat16,
                dtype_kv=torch.bfloat16,
            )[0],
        )
        for dcp in (4, 8)
    }
    assert widths == {4: (48, 64), 8: (96, 128)}
    assert (
        mla_dcp_sparse_prefill_num_heads(
            12, 8, persistent=False, dtype_q=torch.bfloat16, dtype_kv=torch.bfloat16
        )[0]
        == 128
    )


# ═══════════════════════════════ ColumnParallelLinear.make_row_view (GPU) ══
#
# DCP query replication widens q_proj so decode holds the whole DCP group's
# heads and can skip its AllGather Q. Prefill needs only this rank's heads, and
# slicing the *output* of the wide projection still paid for the whole group
# (measured +14.8 ms/step of prefill on GLM-5.2 tp8/dcp8). make_row_view instead
# hands prefill a zero-copy row VIEW of the weight.
#
# Why a plain row slice is legal on an already-shuffled weight: shuffle_weight
# reshapes to (N//16, 16, K//BK, BK//K, K) and permutes with N//16 still
# leading, so elements move only WITHIN a 16-row block and blocks never mix.
# Get the boundary wrong and there is no error -- the layer quietly serves
# another rank's heads. Hence bitwise equality below, not a tolerance: this is
# pure work elimination, not an approximation.


DCP = 8
HEADS_PER_RANK = 8
QK_HEAD_DIM = 256  # 192 nope + 64 rope, as on GLM-5.2
ROWS = HEADS_PER_RANK * QK_HEAD_DIM  # 2048 rows per rank
N_WIDE = ROWS * DCP  # 16384, the whole DCP group
K = 2048  # q_lora_rank
TOKENS = 512


@pytest.fixture(scope="module")
def tp_group(tmp_path_factory):
    """world=1 TP group so ColumnParallelLinear can be constructed.

    Deliberately 1: the layer must not re-shard, so `output_size` stays the
    group-wide N and the row view is the only slicing under test.
    """
    import os

    import torch.distributed as dist
    from aiter import destroy_dist_env
    from aiter.dist.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    if dist.is_initialized():
        yield
        return
    # The group and the environment it leaves must not outlive this module:
    # aiter pins HIP_VISIBLE_DEVICES to the world it starts ("0" here), and a
    # later test's spawned multi-GPU workers inherit it and see one device.
    leaked = ("HIP_VISIBLE_DEVICES",)
    saved = {name: os.environ.get(name) for name in leaked}
    torch.cuda.set_device(0)
    # A file, not a fixed TCP port another run on the host may hold.
    rendezvous = tmp_path_factory.mktemp("tp_group") / "init"
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"file://{rendezvous}",
    )
    initialize_model_parallel(tensor_model_parallel_size=1)
    try:
        yield
    finally:
        destroy_dist_env()
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _build_layer(quant_type=None, n_wide=N_WIDE):
    """A group-wide q_proj taken through the real post-loading path;
    `quant_type` defaults to per_1x128."""
    quant_type = QuantType.per_1x128 if quant_type is None else quant_type
    qc = QuantizationConfig()
    qc.global_spec = LayerQuantConfig(
        quant_type=quant_type, quant_dtype=dtypes.fp8, is_dynamic=True
    )
    layer = ColumnParallelLinear(
        input_size=K, output_size=n_wide, bias=False, quant_config=qc, prefix="q_b_proj"
    ).to(DEV)

    g = torch.Generator(device=DEV).manual_seed(0)
    w = torch.randn(n_wide, K, generator=g, device=DEV, dtype=torch.bfloat16) * 0.05
    layer.weight.data = w.to(layer.weight.dtype)
    if quant_type == QuantType.per_1x128:
        s = torch.rand((n_wide + 127) // 128, (K + 127) // 128, generator=g, device=DEV)
        layer.weight_scale.data = (s * 0.01 + 0.01).to(layer.weight_scale.dtype)
    layer.process_weights_after_loading()
    return layer


def test_row_view_matches_output_slicing_bitwise(tp_group):
    """Every rank's view must equal that rank's slice of the wide projection."""
    layer = _build_layer()
    g = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(TOKENS, K, generator=g, device=DEV, dtype=torch.bfloat16)

    wide = layer(x).view(-1, DCP * HEADS_PER_RANK, QK_HEAD_DIM)
    for rank in range(DCP):
        narrow = layer.make_row_view(rank * ROWS, ROWS)(x).view(
            -1, HEADS_PER_RANK, QK_HEAD_DIM
        )
        want = wide[:, rank * HEADS_PER_RANK : (rank + 1) * HEADS_PER_RANK, :]
        assert torch.equal(narrow, want), (
            f"rank {rank}: row view differs from the wide projection's slice "
            "-- the slice is landing on the wrong rows"
        )


def test_row_view_is_zero_copy(tp_group):
    """The point is to avoid a second weight, so it must share storage."""
    layer = _build_layer()
    view = layer.make_row_view(3 * ROWS, ROWS)
    assert (
        view.weight.untyped_storage().data_ptr()
        == layer.weight.untyped_storage().data_ptr()
    )
    assert view.weight.shape == (ROWS, K)
    assert view.output_size == ROWS


def test_row_view_slices_the_blockscale(tp_group):
    """per_1x128 scale is [N/128, K/128] and unshuffled: it slices by 128."""
    layer = _build_layer()
    rank = 5
    view = layer.make_row_view(rank * ROWS, ROWS)
    assert view.weight_scale.shape == (ROWS // 128, K // 128)
    assert torch.equal(
        view.weight_scale.data,
        layer.weight_scale.data[rank * ROWS // 128 : (rank + 1) * ROWS // 128],
    )


def test_row_view_does_not_disturb_the_parent(tp_group):
    """Taking a view must leave the full projection usable and unchanged."""
    layer = _build_layer()
    g = torch.Generator(device=DEV).manual_seed(2)
    x = torch.randn(TOKENS, K, generator=g, device=DEV, dtype=torch.bfloat16)

    before = layer(x).clone()
    layer.make_row_view(0, ROWS)
    assert torch.equal(layer(x), before)
    assert layer.output_size == N_WIDE


@pytest.mark.parametrize("start, length", [(8, ROWS), (0, 24), (ROWS + 16, ROWS)])
def test_row_view_rejects_misaligned_slices(tp_group, start, length):
    """A shuffled weight may only be cut on 16-row blocks; per_1x128 wants 128.

    Without this the slice silently yields a scrambled weight, so the assert is
    the only thing standing between a typo and wrong attention output.
    """
    layer = _build_layer()
    with pytest.raises(AssertionError):
        layer.make_row_view(start, length)


def test_row_view_rejects_out_of_range(tp_group):
    layer = _build_layer()
    with pytest.raises(AssertionError, match="out of range"):
        layer.make_row_view(N_WIDE - ROWS + 128, ROWS)


def test_row_view_refuses_unhandled_scale_layout(tp_group):
    """Only the scale layouts that were verified are allowed through.

    per_Tensor has a scalar scale that the shallow copy shares correctly, but a
    layout with a per-output-channel scale this code has not been taught to
    slice must raise rather than hand back a mismatched scale.
    """
    layer = _build_layer(quant_type=QuantType.per_1x32)
    assert layer.quant_type == QuantType.per_1x32
    with pytest.raises(NotImplementedError, match="per-output-channel scale"):
        layer.make_row_view(0, ROWS)


# ────────────────────────────────────────────── gathered query-head widths ──
#
# Both DCP call sites all-gather Q on the head dim, so the width reaching the
# kernel is ``num_heads * dcp_world_size``, not the per-rank count. Not every
# width computes correctly there: gqa=64 is served only by the PERSISTENT decode
# kernel (fp8/fp8 aborts on it, bf16 silently miscomputes), and fp8 has no gqa=32
# kernel outside persistent mode either. So the width table has to be picked by
# the mode the kernel actually runs in.
#
# The invariant under test is the PAIRING: whichever persistence predicate a call
# site uses, the width it pads to must come from the matching table. Asserting a
# predicate's current value instead would just have to be edited by whoever
# legitimately enables persistent sparse prefill; the pairing keeps holding
# across that change, which is the point.

# Per-rank counts that put the GATHERED width on each interesting value: 8 heads
# x dcp8 and 16 x dcp4 both land on 64, the width GLM-5.2 uses and the one that
# is wrong outside persistent mode.
HEAD_WIDTH_SHAPES = [(8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (32, 4), (4, 8)]
HEAD_WIDTH_MIN = 16


@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_non_persistent_decode_never_dispatches_gqa64(num_heads, dcp, dtype):
    """gqa=64 is wrong for BOTH dtypes without persistent mode."""
    w = mla_dcp_kernel_num_heads(
        num_heads, dcp, HEAD_WIDTH_MIN, kv_cache_dtype=dtype, persistent=False
    )
    assert w != 64, f"non-persistent {dtype} decode selected gqa=64 ({num_heads}x{dcp})"


@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
def test_non_persistent_fp8_decode_also_skips_gqa32(num_heads, dcp):
    """fp8 has no gqa=32 kernel outside persistent mode; bf16 does."""
    w = mla_dcp_kernel_num_heads(
        num_heads, dcp, HEAD_WIDTH_MIN, kv_cache_dtype="fp8", persistent=False
    )
    assert w != 32, f"non-persistent fp8 decode selected gqa=32 ({num_heads}x{dcp})"


@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_decode_width_comes_from_the_matching_table(num_heads, dcp, dtype):
    gathered = max(num_heads * dcp, HEAD_WIDTH_MIN)
    for persistent in (False, True):
        w = mla_dcp_kernel_num_heads(
            num_heads, dcp, HEAD_WIDTH_MIN, kv_cache_dtype=dtype, persistent=persistent
        )
        if persistent:
            allowed = range(16, 129, 16)
        else:
            allowed = (
                _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT_FP8
                if dtype == "fp8"
                else _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT
            )
        if gathered <= allowed[-1]:  # past the table it falls back and warns
            assert (
                w in allowed
            ), f"{dtype} persistent={persistent}: {w} not in {allowed}"
            assert w >= gathered, "width must cover the gathered heads"


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
def test_sparse_prefill_width_matches_its_own_persistence_predicate(
    num_heads, dcp, rebuild
):
    """Persistent prefill selects a queried native width or conservative padding."""
    persistent = mla_dcp_sparse_prefill_is_persistent(
        dcp, True, sparse_metadata_rebuild=rebuild
    )
    w = mla_dcp_sparse_prefill_num_heads(
        num_heads,
        dcp,
        HEAD_WIDTH_MIN,
        persistent=persistent,
        dtype_q=torch.bfloat16,
        dtype_kv=torch.bfloat16,
    )[0]
    allowed = range(16, 129, 16) if persistent else _MLA_DCP_SPARSE_PREFILL_WIDTHS
    gathered = max(num_heads * dcp, HEAD_WIDTH_MIN)
    if gathered <= allowed[-1]:
        assert w in allowed, f"persistent={persistent}: {w} not in {allowed}"
        assert w >= gathered
    if not persistent:
        assert w != 64, "non-persistent sparse prefill must not dispatch gqa=64"


def test_sparse_prefill_queries_native_gqa64(monkeypatch):
    from types import SimpleNamespace

    from atom.model_ops import attention_mla

    monkeypatch.setattr(
        attention_mla,
        "get_mla_decode_shape_support",
        lambda width, *a, **k: SimpleNamespace(native=width == 64, supported=True),
    )
    assert (
        mla_dcp_sparse_prefill_num_heads(
            8,
            8,
            HEAD_WIDTH_MIN,
            persistent=True,
            dtype_q=torch.bfloat16,
            dtype_kv=torch.bfloat16,
        )[0]
        == 64
    ), "persistent sparse prefill should reach gqa=64, not pad past it"
    assert (
        mla_dcp_sparse_prefill_num_heads(
            8,
            8,
            HEAD_WIDTH_MIN,
            persistent=False,
            dtype_q=torch.bfloat16,
            dtype_kv=torch.bfloat16,
        )[0]
        == 128
    ), (
        "the non-persistent pad table still pads 64 to 128; only the "
        "non-persistent gqa64 kernel (mla_dcp_sparse_prefill_mode) runs at 64"
    )
