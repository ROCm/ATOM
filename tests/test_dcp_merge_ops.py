# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DCP support code: merge-path ops, the QREP config gate, and the QREP row view.

Ops from ``atom/model_ops/dcp_ops.py`` that the sparse work leans on:

  * ``correct_attn_out``        -- the LSE merge kernel behind ``cp_lse_ag_out_rs``
  * ``get_dcp_local_seq_lens``  -- how many tokens of a sequence this rank holds
  * ``reorg_kvcache``           -- AllGathered chunk blocks -> per-seq contiguous

Plus the two pieces DCP query replication (QREP) rests on:

  * ``DCPConfig`` / ``qrep_unsupported_reason`` -- parsing and feasibility gating
  * ``ColumnParallelLinear.make_row_view``      -- the narrow q_proj for prefill

And the gathered query-head width tables from ``atom/model_ops/attention_mla.py``
-- same category as the QREP gate above: pure config-time functions whose wrong
answer is a silently miscomputing kernel, not a crash. See the section comment
further down for which widths are unsafe where.

The merge is the load-bearing one. ``cp_lse_ag_out_rs`` reconstructs a global
softmax from per-rank partial attentions, so the test here is not "the kernel
runs" but "summing the corrected per-rank outputs reproduces plain dense
attention over the union" -- the premise the whole DCP design rests on.

The empty-rank case gets its own test because it is the one this branch changed:
under sparse prefill a rank routinely owns no candidate for a row, and aiter then
returns ``o=NaN`` with ``lse=-inf``. Without the ``factor == 0 -> 0`` scrub in
the kernel, ``NaN * 0 = NaN`` survives the ReduceScatter and poisons EVERY
rank's output for that row -- silently, with no fault.

``get_dcp_local_seq_lens`` and ``reorg_kvcache`` run on CPU tensors; the merge
and row-view tests need a GPU. The config tests need neither, which is why the
`dcp_ops` import below is guarded per-test rather than module-wide: a
module-level skip would take the config tests down with it on the CPU CI
runner, and those are the only ones that gate actually runs.
"""

import ast
import collections
import inspect
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import gpu_stack_import

# atom.config and atom.distributed.dcp_utils both import cleanly without
# triton/aiter, so the tests below run on the CPU gate.
from atom.config import (
    DCPConfig,
    q_proj_has_row_sliceable_scale,
    q_proj_is_qrep_widened,
    qrep_enabled_for_layer,
    qrep_for_step,
    qrep_unsupported_reason,
)
from atom.distributed.dcp_utils import (
    mla_dcp_decode_is_persistent,
    mla_dcp_sparse_prefill_is_persistent,
    mla_dcp_sparse_prefill_kv_splits,
    mla_dcp_sparse_prefill_mode,
    mla_dcp_sparse_prefill_uses_nonps,
)

try:
    import triton
    from aiter import dtypes

    import atom.model_ops.attention_mla as attention_mla_module
    from atom.config import QuantizationConfig
    from atom.model_ops.attention_mla import (
        _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT,
        _MLA_DCP_KERNEL_WIDTHS_NON_PERSISTENT_FP8,
        _MLA_DCP_SPARSE_PREFILL_WIDTHS,
        MLAAttention,
        mla_dcp_decode_query_len,
        mla_dcp_kernel_num_heads,
        mla_dcp_sparse_prefill_num_heads,
    )
    from atom.model_ops.dcp_ops import (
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

    _DCP_OPS_ERR = None
except ImportError as _e:  # triton absent on a CPU-only runner
    _DCP_OPS_ERR = str(_e)

needs_dcp_ops = pytest.mark.skipif(
    _DCP_OPS_ERR is not None, reason=f"requires full atom import env: {_DCP_OPS_ERR}"
)
needs_gpu = pytest.mark.skipif(
    _DCP_OPS_ERR is not None or not torch.cuda.is_available(),
    reason="Triton kernel needs a GPU",
)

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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
def test_all_ranks_empty_stays_finite():
    """Every rank empty for a row: global lse is -inf and the output is 0."""
    B, H, D, N = 2, 2, 16, 4
    lses = torch.full((N, B, H), NEG_INF, device=DEV)
    out = torch.full((B, H, D), float("nan"), device=DEV)
    corrected, glse = correct_attn_out(out, lses, 0)
    assert torch.all(corrected == 0)
    assert torch.all(torch.isneginf(glse))


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_dcp_ops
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


@needs_dcp_ops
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


@needs_dcp_ops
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


@needs_dcp_ops
@pytest.mark.parametrize("dcp_size", [1, 2, 4, 8])
def test_dcp_helpers_reduce_to_round_robin_when_interleave_1(dcp_size):
    # S == 1 must be bit-identical to the old inline round-robin (owner = i%W,
    # local index = i//W) -- this is the S=1 regression guarantee.
    pos = np.arange(0, 300, dtype=np.int64)
    np.testing.assert_array_equal(dcp_owner_rank(pos, dcp_size, 1), pos % dcp_size)
    np.testing.assert_array_equal(dcp_local_index(pos, dcp_size, 1), pos // dcp_size)


@needs_dcp_ops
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


@needs_dcp_ops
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


@needs_dcp_ops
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


@needs_dcp_ops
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


# ══════════════════════════════════════════ DCPConfig + the QREP gate (CPU) ══
#
# DCPConfig parsing and the DCP query-replication (QREP) gate.
# QREP now defaults to ON, which changes what a missing test costs: a refactor
# that quietly disables it produces no error and no visible symptom -- just a
# slower server. That already happened: a merge re-parented the gate under
# `if dcp_config.interleave_size > 1`, so with the default interleave_size=1
# QREP was force-disabled in every ordinary configuration while the log blamed
# `dcp <= 1`. It went unnoticed through a full day of benchmarking. Hence the
# two guards below: the gate must key off the DCP size and NOT interleave_size,
# and the shipped default must stay on.
#
# These need neither a GPU nor dcp_ops, so they are the DCP tests the CPU gate
# actually runs.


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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_dcp_ops
def test_lse_pack_slots_covers_the_transfer_dtypes():
    """fp32 needs one slot, 16-bit dtypes need two; anything else must raise
    rather than silently truncate the LSE."""
    assert _lse_pack_slots(torch.float32) == 1
    assert _lse_pack_slots(torch.bfloat16) == 2
    assert _lse_pack_slots(torch.float16) == 2
    with pytest.raises(NotImplementedError, match="a2a merge buffer dtype"):
        _lse_pack_slots(torch.float8_e4m3fn)


@needs_dcp_ops
def test_cp_lse_a2a_is_a_no_op_without_a_dcp_group():
    """dcp==1 has nothing to merge; the input must come back untouched."""
    from atom.model_ops.dcp_ops import cp_lse_a2a

    o = torch.randn(2, 4, 8)
    lse = torch.randn(2, 4)
    group = SimpleNamespace(world_size=1)
    assert cp_lse_a2a(o, lse, group) is o
    out, out_lse = cp_lse_a2a(o, lse, group, return_lse=True)
    assert out is o and out_lse is lse


@needs_dcp_ops
def test_head_major_merge_requires_a_dcp_group():
    from atom.model_ops.dcp_ops import cp_lse_a2a_head_major

    with pytest.raises(AssertionError, match="requires DCP"):
        cp_lse_a2a_head_major(
            torch.randn(4, 2, 8), torch.randn(2, 4), SimpleNamespace(world_size=1)
        )


# ─────────────────────────────────────────────────────────── DCPConfig parsing ──


def test_defaults():
    cfg = DCPConfig()
    assert cfg.interleave_size == 1
    # Deliberately pinned: both ship enabled. Flipping either default is a
    # product decision, so it should require editing a test that says so.
    # It also decides what "pass nothing" means for an A/B control arm, which
    # is the way a default flip silently turns a comparison into a no-op.
    assert cfg.enable_query_replication is True
    assert cfg.enable_project_before_merge is True
    # auto: Config resolves it to the mailbox where validated, else a2a. Pinned
    # because it also decides what an A/B control arm gets when it passes
    # nothing: a control arm must now pass "a2a" explicitly.
    assert cfg.comm_backend == "auto"


def test_from_dict_parses_both_keys():
    cfg = DCPConfig.from_dict(
        {
            "interleave_size": 16,
            "enable_query_replication": False,
            "enable_project_before_merge": False,
            "comm_backend": "a2a",
        }
    )
    assert cfg.interleave_size == 16
    assert cfg.enable_query_replication is False
    assert cfg.enable_project_before_merge is False
    assert cfg.comm_backend == "a2a"


def test_from_dict_empty_and_none_give_defaults():
    for arg in (None, {}):
        cfg = DCPConfig.from_dict(arg)
        assert (
            cfg.interleave_size,
            cfg.enable_query_replication,
            cfg.enable_project_before_merge,
            cfg.comm_backend,
        ) == (1, True, True, "auto")


def test_from_dict_coerces_types():
    """JSON is permissive; the dataclass should not be."""
    cfg = DCPConfig.from_dict(
        {
            "interleave_size": "8",
            "enable_query_replication": 0,
            "enable_project_before_merge": 0,
        }
    )
    assert cfg.interleave_size == 8 and isinstance(cfg.interleave_size, int)
    assert cfg.enable_query_replication is False
    assert cfg.enable_project_before_merge is False


def test_from_dict_rejects_unknown_key():
    """Typos must fail loudly -- a silently ignored key reads as 'it did not work'."""
    with pytest.raises(ValueError, match="Unknown --dcp-config key"):
        DCPConfig.from_dict({"interleve_size": 4})


def test_from_dict_rejects_the_old_flag_name():
    """`enable_dcp_query_replication` was the pre-DCPConfig top-level flag.

    Anyone carrying an old command line should get an error naming the supported
    keys, not a server that silently ignores the setting.
    """
    with pytest.raises(ValueError, match="enable_dcp_query_replication"):
        DCPConfig.from_dict({"enable_dcp_query_replication": True})


def test_comm_backend_rejects_unknown_value():
    """A typo here would silently keep the default backend, so it must raise."""
    with pytest.raises(AssertionError, match="comm_backend"):
        DCPConfig.from_dict({"comm_backend": "all2all"})


def test_interleave_size_must_be_positive():
    with pytest.raises(AssertionError, match="interleave_size"):
        DCPConfig.from_dict({"interleave_size": 0})


# ────────────────────────────────────────────────────────────────── QREP gate ──


@pytest.mark.parametrize(
    "dcp, mxfp4, expected",
    [
        (8, False, None),  # the ordinary case: supported
        (2, False, None),
        (1, False, "decode_context_parallel_size <= 1 (no DCP group)"),
        (8, True, "fp4 (mxfp4) BMM weights"),
        # dcp is checked first: with no DCP group the other reasons are moot.
        (1, True, "decode_context_parallel_size <= 1 (no DCP group)"),
    ],
)
def test_gate_truth_table(dcp, mxfp4, expected):
    assert qrep_unsupported_reason(dcp, mxfp4) == expected


def test_gate_takes_no_interleave_input():
    """The gate must not be able to see the KV interleave granularity.

    ⚠️ Scope, stated plainly: this checks the FUNCTION, not the call site. The
    merge bug lived at the call site (the gate was nested inside an
    ``if interleave_size > 1`` branch in ``Config.__post_init__``), and **this
    test would not catch that recurring** -- covering it would mean building a
    real Config, which needs a model directory and an HF config. What this does
    buy: interleave can no longer reach the decision *through the signature*, so
    re-coupling the two requires deliberately passing it in, and the docstring
    on `qrep_unsupported_reason` says not to.
    """
    params = inspect.signature(qrep_unsupported_reason).parameters
    assert "interleave" not in " ".join(params), (
        "the QREP gate must not depend on the KV interleave granularity; "
        f"got parameters {list(params)}"
    )


@pytest.mark.parametrize(
    "qrep, seg, prefill, prefill_qrep, expected",
    [
        (True, False, False, False, True),  # decode: always, when the layer has QREP
        (True, False, False, True, True),
        (True, False, True, False, False),  # sparse prefill: gathers by default
        (True, False, True, True, True),  # ... and replicates under the env
        (True, True, False, False, False),  # seg: q_out is per-rank sized
        (True, True, True, True, False),
        (False, False, False, False, False),  # no QREP on the layer: never
        (False, False, True, True, False),
    ],
)
def test_qrep_for_step_truth_table(qrep, seg, prefill, prefill_qrep, expected):
    assert qrep_for_step(qrep, seg, prefill, prefill_qrep) is expected


@pytest.mark.parametrize(
    "env, dcp, heads, fp8, gfx950, page, mbt, expected",
    [
        ("1", 4, 64, True, True, "1", 16384, True),  # tp4/dcp4: the one shape it serves
        ("1", 8, 64, True, True, "1", 16384, True),  # tp8/dcp8, 8 heads a rank
        ("1", 4, 64, True, True, "1", 32768, True),  # largest step budget it takes
        ("1", 4, 64, True, True, "1", 65536, False),  # more q rows than it takes
        ("0", 4, 64, True, True, "1", 16384, False),  # opt-in only
        ("1", 1, 64, True, True, "1", 16384, False),  # no DCP group
        ("1", 2, 32, True, True, "1", 16384, False),  # kernel is gqa64 only
        ("1", 4, 128, True, True, "1", 16384, False),
        ("1", 4, 64, False, True, "1", 16384, False),  # bf16 q/KV
        ("1", 4, 64, True, False, "1", 16384, False),  # not gfx950
        ("1", 4, 64, True, True, "16", 16384, False),  # paged MLA
    ],
)
def test_sparse_prefill_nonps_gate(
    monkeypatch, env, dcp, heads, fp8, gfx950, page, mbt, expected
):
    from atom.distributed import dcp_utils

    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_NONPS", env)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", page)
    monkeypatch.setattr(dcp_utils, "_runs_on_gfx950", lambda: gfx950)
    assert mla_dcp_sparse_prefill_uses_nonps(dcp, heads, fp8, mbt) is expected


@pytest.mark.parametrize("arch,expected", [("gfx950", True), ("gfx1250", False)])
def test_sparse_prefill_nonps_asks_the_gpu_it_runs_on(monkeypatch, arch, expected):
    """Not whether DCP decode runs persistent: gfx1250 PS1 does, and its
    non-persistent kernel takes 64-token pages only."""
    import sys
    import types

    for parent in ("aiter", "aiter.jit", "aiter.jit.utils"):
        if parent not in sys.modules:  # CPU runner: no aiter
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: arch
    monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL_NONPS", "1")
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    assert mla_dcp_sparse_prefill_uses_nonps(4, 64, True, 16384) is expected


def test_sparse_prefill_nonps_is_on_by_default(monkeypatch):
    from atom.distributed import dcp_utils

    monkeypatch.delenv("ATOM_DCP_SPARSE_PREFILL_NONPS", raising=False)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr(dcp_utils, "_runs_on_gfx950", lambda: True)
    assert mla_dcp_sparse_prefill_uses_nonps(4, 64, True, 16384)


@pytest.mark.parametrize("persistent, width", [(True, 64), (False, 128)])
def test_sparse_prefill_nonps_overrides_mode_and_width(persistent, width):
    """The non-persistent gqa64 kernel runs non-persistent at exactly 64, whatever
    the persistent table and the non-persistent pad table would pick; off, both
    pass through untouched."""
    assert mla_dcp_sparse_prefill_mode(True, persistent, width) == (False, 64)
    assert mla_dcp_sparse_prefill_mode(False, persistent, width) == (persistent, width)


@pytest.mark.parametrize("dcp", [2, 4, 8])
def test_sparse_prefill_nonps_runs_one_split(dcp):
    """One split for the non-persistent kernel, whose multi-split calls need
    total_q * splits <= 32768 -- a full 16K step at the default splits would
    exceed it."""
    assert mla_dcp_sparse_prefill_kv_splits(True, dcp) == 1
    assert 16384 * mla_dcp_sparse_prefill_kv_splits(True, dcp) <= 32768
    assert mla_dcp_sparse_prefill_kv_splits(False, dcp) == max(2, 16 // dcp)
    assert 16384 * mla_dcp_sparse_prefill_kv_splits(False, 4) > 32768


@pytest.mark.parametrize("nonps, plans", [(True, 0), (False, 1)])
@pytest.mark.parametrize("padded_heads,prefill_heads", [(64, 64), (128, 96)])
def test_pcp_reindex_builds_work_plan_only_when_read(
    monkeypatch, nonps, plans, padded_heads, prefill_heads
):
    """Under PCP the owned-query reindex rebuilds the sparse-prefill work plan;
    the non-persistent kernel reads none, so it must not be built or attached."""
    pcp_utils = gpu_stack_import("atom.distributed.pcp_utils")
    aiter_mla = gpu_stack_import("atom.model_ops.attentions.aiter_mla")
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


def test_gate_reason_is_human_readable():
    """The reason string is logged verbatim; it should name the actual cause."""
    reason = qrep_unsupported_reason(1, False)
    assert "decode_context_parallel_size" in reason


def test_gate_does_not_look_at_speculative_config():
    """QREP's provenance of q_out is invisible to both verify-path consumers
    (`cprr` and the sparse indexer's candidate exchange), so speculative decode
    never needed this gate. Pin it at the signature, not a value assertion --
    a re-added `speculative_config` keyword-with-default would pass a value
    check again but not this one, same as `test_gate_takes_no_interleave_input`.
    """
    params = inspect.signature(qrep_unsupported_reason).parameters
    assert not any(
        "spec" in p for p in params
    ), f"the QREP gate must not key off the speculative config; got {list(params)}"


# ─────────────────────────────────────── per-layer QREP eligibility (CPU) ──
#
# `q_proj_is_qrep_widened` keeps layers that never opted into QREP (eagle3 /
# DSpark drafts, GLM-5.3's `_ZeroRopePad`) on the AllGather path instead of
# misreading a narrow q as the wide QREP layout. It and `qrep_enabled_for_layer`
# live in atom.config, not atom.model_ops.attention_mla, so these tests run on
# the CPU-only CI gate instead of being silently skipped there.


class _FakeLinear:
    def __init__(self, out_features, in_features=8, effective_tp_overridden=False):
        self.weight = torch.empty(out_features, in_features)
        self.effective_tp_overridden = effective_tp_overridden


class _NoWeight:
    """Stand-in for `_ZeroRopePad`: wraps a linear but exposes no `.weight`."""

    def __init__(self, inner):
        self.inner = inner


def test_q_proj_is_qrep_widened_true_when_shard_matches():
    q_proj = _FakeLinear(
        out_features=64 * 128, effective_tp_overridden=True
    )  # qrep_num_heads * qk_head_dim
    assert q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_for_plain_per_rank_shard():
    """The un-widened case: e.g. an eagle3 / DSpark draft's own q_proj, built
    without `qrep_tp_override`, still at the plain `num_heads/tp` width."""
    q_proj = _FakeLinear(out_features=8 * 128)  # num_local_heads * qk_head_dim
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_when_no_weight_attr():
    """GLM-5.3's `_ZeroRopePad` wraps its inner Linear without exposing
    `.weight` on itself -- must fall back cleanly, not raise."""
    q_proj = _NoWeight(_FakeLinear(out_features=8 * 128, effective_tp_overridden=True))
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_q_proj_is_qrep_widened_false_when_shape_matches_but_not_overridden():
    """The tp == dcp degeneracy: qrep_tp_override's override_tp_size becomes
    tp // dcp == 1 there, a no-op, so a QREP-widened q_proj and a plain
    ReplicatedLinear that was never sharded at all end up the same width --
    shape alone can't tell them apart. Provenance can: only a layer that
    actually went through LinearBase's override path sets
    `effective_tp_overridden`.
    """
    q_proj = _FakeLinear(out_features=64 * 128)  # right shape, wrong provenance
    assert not q_proj_is_qrep_widened(q_proj, qrep_num_heads=64, qk_head_dim=128)


def test_qrep_enabled_for_layer_is_the_and_not_just_the_helper():
    """Pins the `and`, not just `q_proj_is_qrep_widened` -- a weakened or
    dropped `and` at the call site would leave every helper test green while
    re-enabling QREP for unwired layers.
    """
    widened = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    narrow = _FakeLinear(out_features=8 * 128)
    assert qrep_enabled_for_layer(True, widened, qrep_num_heads=64, qk_head_dim=128)
    assert not qrep_enabled_for_layer(
        False, widened, qrep_num_heads=64, qk_head_dim=128
    ), "must not enable QREP just because q_proj happens to be wide enough"
    assert not qrep_enabled_for_layer(
        True, narrow, qrep_num_heads=64, qk_head_dim=128
    ), "must not enable QREP for a layer whose q_proj was never widened"


class _FakeQuantType:
    """Stand-in for a pybind11-bound aiter QuantType member: has a `.name`."""

    def __init__(self, name):
        self.name = name


def test_q_proj_has_row_sliceable_scale_true_when_no_quant_type():
    """Unquantized (e.g. bf16), no `quant_type` attribute at all: safe."""
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    assert q_proj_has_row_sliceable_scale(q_proj)


def test_q_proj_has_row_sliceable_scale_true_for_safe_quant_types():
    for name in ("No", "per_Tensor", "per_1x128", "per_Token"):
        q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
        q_proj.quant_type = _FakeQuantType(name)
        assert q_proj_has_row_sliceable_scale(
            q_proj
        ), f"{name} should be safe to row-slice"


def test_q_proj_has_row_sliceable_scale_false_for_mxfp4_per_1x32():
    """The is_quark_static_mxfp4 gap: the env-var mxfp4 gate says nothing
    about a specific layer's actual quant type. A genuinely mxfp4-quantized
    q_proj (per_1x32) isn't one make_row_view can row-slice.
    """
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not q_proj_has_row_sliceable_scale(q_proj)


def test_q_proj_has_row_sliceable_scale_false_before_weight_scale_exists():
    """The online-quant-streaming timing gap this check used to miss: a
    layer built with `source_quant_dtype` set (LinearBase.__init__) defers
    creating `weight_scale` to `process_weights_after_loading`, well after
    MLAAttention.__init__ runs -- so `q_proj` here has no `weight_scale`
    attribute yet, even though `quant_type` (set unconditionally at
    construction) already says `per_1x32`. Reading the absent `weight_scale`
    as "safe" would enable QREP on a layer that raises the first time
    prefill actually row-slices its real, later-built scale.
    """
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not hasattr(q_proj, "weight_scale")
    assert not q_proj_has_row_sliceable_scale(q_proj)


def test_qrep_enabled_for_layer_falls_back_when_scale_not_row_sliceable():
    q_proj = _FakeLinear(out_features=64 * 128, effective_tp_overridden=True)
    q_proj.quant_type = _FakeQuantType("per_1x32")
    assert not qrep_enabled_for_layer(
        True, q_proj, qrep_num_heads=64, qk_head_dim=128
    ), "a widened q_proj whose scale can't be row-sliced must still fall back"


_ATTENTION_MLA_PATH = (
    Path(__file__).resolve().parent.parent / "atom" / "model_ops" / "attention_mla.py"
)


def test_mlaattention_init_actually_calls_qrep_enabled_for_layer():
    """Pins the real call site, not just the functions it calls.

    Every test above exercises `qrep_enabled_for_layer` / `q_proj_is_qrep_widened`
    / `q_proj_has_row_sliceable_scale` directly -- none of them would notice if
    `MLAAttention.__init__`'s own `self.qrep_enabled = qrep_enabled_for_layer(...)`
    were changed to pass the wrong arguments, hardcode a value, or call
    something else entirely. Read by `ast` on the source text, not by
    importing: `attention_mla.py` needs triton/aiter at module scope, so this
    stays on the CPU gate like the rest of this file's QREP coverage.
    """
    tree = ast.parse(_ATTENTION_MLA_PATH.read_text(encoding="utf-8"))
    calls = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "qrep_enabled_for_layer"
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "qrep_enabled"
    ]
    assert len(calls) == 1, (
        "expected exactly one `self.qrep_enabled = qrep_enabled_for_layer(...)` "
        f"assignment in attention_mla.py; found {len(calls)}"
    )
    (call,) = calls
    assert (
        not call.keywords
    ), "expected qrep_enabled_for_layer's call site to use positional args"

    def _name(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return f"{node.value.id}.{node.attr}"
        return None

    arg_names = [_name(arg) for arg in call.args]
    assert arg_names == [
        "wants_qrep",
        "self.q_proj",
        "self.qrep_num_heads",
        "self.qk_head_dim",
    ], f"qrep_enabled_for_layer's call site changed shape: got {arg_names}"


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


@needs_gpu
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


@pytest.mark.parametrize("cache_dtype", ["bf16", "fp8"])
def test_builder_preallocates_a_fallback_set_for_decode_and_verify(
    monkeypatch, cache_dtype
):
    """The real __init__ sizes one fallback set covering decode and verify.

    CPU stand-ins replace host pinning, AITER sizing and the prefill warmups;
    the stand-in sizes are fake, so this checks coverage, not AITER's sizes.
    """
    from aiter_stub import atom_under_stubs

    with atom_under_stubs() as load:
        m = load("atom.model_ops.attentions.aiter_mla")

    class Buffer:
        def __init__(self, *size, dtype=torch.int32, **_):
            self.cpu = torch.zeros(*size, dtype=dtype)
            self.gpu, self.np = self.cpu.clone(), self.cpu.numpy()

        def copy_to_gpu(self, *_, **__):
            return self.gpu

    def base_init(self, runner):
        self.model_runner, self.device = runner, runner.device
        self.max_bs = runner.max_bs
        self.max_num_batched_tokens = runner.max_num_batched_tokens
        self.num_attention_heads = 12
        self.max_num_blocks_per_seq = self.block_table_cols = 128
        self.cp_kv_cache_interleave_size = 1

    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setenv("ATOM_MLA_KV_SHUFFLED", "0")
    monkeypatch.setattr(m.CommonAttentionBuilder, "__init__", base_init)
    dtype = torch.float8_e4m3fn if cache_dtype == "fp8" else torch.bfloat16
    for name, value in {
        "get_dcp_world_size": lambda: 8,
        "get_dcp_rank": lambda: 0,
        "mla_dense_min_query_heads": lambda *a: 12,
        "mla_dcp_persistent_width": lambda *a, **k: 96,
        "mla_dcp_kernel_num_heads": lambda *a, **k: 96,
        "sparse_indexer_fp4_enabled": lambda *a, **k: False,
        "Fp4LaunchStorages": lambda *a: None,
        "CpuGpuBuffer": Buffer,
        "kv_cache_torch_dtype": lambda _: dtype,
        "mla_dcp_sparse_prefill_uses_nonps": lambda *a: False,
        "_decode_groups": lambda *a: 16,
        # Verify sets are per token: make them larger than the decode set.
        "get_mla_metadata_info_v1": lambda bs, q, h, *a, **k: [
            ((bs * q * h + 1,), torch.int32)
        ]
        * 6,
    }.items():
        monkeypatch.setattr(m, name, value, raising=False)
    cls = m.AiterMLAMetadataBuilder
    monkeypatch.setattr(cls, "_warm_dcp_sparse_prefill_kv", lambda self: None)
    monkeypatch.setattr(cls, "_concat_prefill_scored", lambda self: False)
    monkeypatch.setattr(cls, "_publishes_decode_index_rows", lambda self: False)
    monkeypatch.setattr(cls, "_resolve_dcp_sparse_prefill_mode", lambda s, d: None)
    from conftest import atom_config_double

    # Every Config field __init__ may read, at its real default.
    cfg = atom_config_double(
        hf_config=SimpleNamespace(
            num_attention_heads=96,
            index_topk=2048,
            index_n_heads=32,
            index_head_dim=128,
        ),
        max_model_len=16384,
        max_num_batched_tokens=16,
        kv_cache_dtype=cache_dtype,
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
        device=torch.device("cpu"),
        max_num_batched_tokens=16,
        max_bs=4,
        num_spec_tokens=3,
        has_mla_indexer=True,
        forward_vars={},
    )
    builder = cls(runner)
    assert builder.sparse_dcp_metadata_rebuild
    var = runner.forward_vars
    for name in m.PERSISTENT_WORK_BUFFERS:
        fallback = var[f"sparse_dcp_fallback_{name}"]
        for prefix in ("", "sparse_mtp_"):
            assert fallback.numel() >= var[prefix + name].numel(), (prefix, name)
            assert fallback.dtype == var[prefix + name].dtype
    # __init__ also publishes the set, with the q_len=1 work-indptr prefix.
    published = builder.sparse_dcp_fallback
    assert published[1].numel() == 17
    for name, tensor in zip(m.PERSISTENT_WORK_BUFFERS, published):
        assert tensor.data_ptr() == var[f"sparse_dcp_fallback_{name}"].data_ptr()


@needs_gpu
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


@needs_gpu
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


def test_rebuild_sparse_dcp_persistent_metadata_call_sites_use_their_own_width():
    """Decode and folded prefill rebuild with their own query widths."""
    tree = ast.parse(_ATTENTION_MLA_PATH.read_text(encoding="utf-8"))
    by_enclosing_func = {}
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_rebuild_sparse_dcp_persistent_metadata"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                by_enclosing_func[func.name] = ast.unparse(node.args[6])
    assert by_enclosing_func == {
        "_sparse_dcp_decode_work_buffers": "self.dcp_kernel_num_heads",
        "_forward_prefill_mla": "q.shape[1]",
    }, (
        "a _rebuild_sparse_dcp_persistent_metadata call site is passing the "
        f"wrong gathered_num_heads (7th positional arg): got {by_enclosing_func}"
    )


@needs_dcp_ops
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


# ──────────────── QREP wiring at the q_proj producers (CPU, source-level) ──
#
# Pins the other half of the safety net above: models that are SUPPOSED to
# get QREP actually pass `qrep_tp_override` into q_proj. Nothing else covers
# this -- dropping the override from a draft model leaves every other test
# green, with only a silently-lost AllGather saving as the symptom. Read
# from source (ast), not by constructing a layer, which would need a GPU
# and put this behind @needs_gpu, off the CPU gate.

_ATOM_MODELS = Path(__file__).resolve().parent.parent / "atom" / "models"

# Query projections here must carry qrep_tp_override. Each entry is the path
# relative to ``atom/models/``, not a bare file name: a model that is a package
# names its module ``model.py``, so bare names collapse every such model onto
# one ambiguous ``"model.py"`` key.
_QREP_WIRED_MODELS = (
    "deepseek_v2.py",  # DeepSeek V2/V3/V3.2 and GLM-5.2 (GlmMoeDsaForCausalLM)
    "kimi_k3/model.py",  # Kimi-K3 target
    "kimi_k3_dspark.py",  # DSpark draft for Kimi-K3
    "eagle3_deepseek_mla.py",  # eagle3 MLA draft
)

# MLA models that deliberately do NOT wire QREP, with the reason. A newly added
# MLA model has to land in one list or the other -- that is what the census
# below forces, so "nobody remembered the override" cannot pass silently.
_QREP_UNWIRED_MODELS = {
    "glm5_next.py": (
        "GLM-5.3-Flash wraps q_proj in _ZeroRopePad, which hardcodes the "
        "per-rank head count and exposes no .weight for the width check to see "
        "through; wiring it takes three coordinated changes, not the one-line "
        "override."
    ),
}


def _q_proj_linear_calls(path):
    """Every ``self.q_proj``/``self.q_b_proj = <Linear>(...)`` in the module,
    each paired with its enclosing function (typically ``__init__``).

    The enclosing function is returned alongside the call so the override-name
    lookup below can be scoped to it, instead of the whole module: two
    unrelated classes in the same file binding the same variable name to two
    different things must not let one satisfy the other.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr in ("q_proj", "q_b_proj")
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    found.append((target.attr, node.value, node.lineno, func))
    return found


def _qrep_override_names(scope):
    """Local names bound to ``qrep_tp_override(...)`` within `scope`.

    `scope` is a function node, not the whole module -- two unrelated classes
    binding the same variable name must not let one satisfy the other.
    Matches both spellings (`**qrep_tp_override(tp)` inline, or bound to a
    name first) since pinning only the inline form would pass just one of
    the four wired models.
    """
    names = set()
    for node in ast.walk(scope):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "qrep_tp_override"
        ):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _passes_qrep_override(call, override_names):
    """Whether the call gets `qrep_tp_override`'s kwargs, inline or via a name."""
    for kw in call.keywords:
        if kw.arg is not None:
            continue
        v = kw.value
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id == "qrep_tp_override"
        ):
            return True
        if isinstance(v, ast.Name) and v.id in override_names:
            return True
    return False


def test_qrep_override_names_is_scoped_to_the_enclosing_function():
    """A name bound in one function must not satisfy a call in another.

    This used to be checked module-globally (any name ever bound to
    `qrep_tp_override(...)` anywhere in the file passed at any q_proj call
    on any branch), which a coincidental variable-name collision across two
    unrelated classes/functions in the same file could fool.
    """
    source = """
def build_wired(tp_size):
    q_qrep_override = qrep_tp_override(tp_size)
    self.q_proj = ColumnParallelLinear(**q_qrep_override)

def build_unwired(tp_size):
    q_qrep_override = some_other_thing(tp_size)
    self.q_proj = ColumnParallelLinear(**q_qrep_override)
"""
    tree = ast.parse(source)
    functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}

    def _q_proj_call(func):
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "q_proj"
            ):
                return node.value
        raise AssertionError("no q_proj assignment found")

    wired_call = _q_proj_call(functions["build_wired"])
    unwired_call = _q_proj_call(functions["build_unwired"])

    assert _passes_qrep_override(
        wired_call, _qrep_override_names(functions["build_wired"])
    )
    assert not _passes_qrep_override(
        unwired_call, _qrep_override_names(functions["build_unwired"])
    ), "a same-named variable bound in a DIFFERENT function must not pass"

    # Confirms the scoping above is actually doing the work: checked against
    # the whole module's bound names instead, the same call incorrectly
    # passes, because build_wired's binding is visible module-wide.
    assert _passes_qrep_override(unwired_call, _qrep_override_names(tree)), (
        "sanity check failed -- if this now also fails, the synthetic source "
        "above no longer reproduces the module-wide false pass this test "
        "guards against"
    )


@pytest.mark.parametrize("filename", _QREP_WIRED_MODELS)
def test_q_proj_producers_pass_qrep_tp_override(filename):
    """Both target models and both speculative drafts must widen q_proj.

    The drafts are the ones with no other coverage at all: a draft builds its
    own q_proj independently of the target, so forgetting the override there
    costs the AllGather saving for those layers while every functional test
    still passes.
    """
    path = _ATOM_MODELS / filename
    calls = _q_proj_linear_calls(path)
    assert calls, f"{filename}: no self.q_proj/self.q_b_proj assignment found"
    missing = [
        f"{filename}:{lineno} (self.{attr})"
        for attr, call, lineno, func in calls
        if not _passes_qrep_override(call, _qrep_override_names(func))
    ]
    assert not missing, (
        "query projections built without qrep_tp_override -- MLAAttention will "
        "fall back to AllGather Q for their layers: " + ", ".join(missing)
    )


def _builds_mla_modules(path):
    """Whether this file constructs an ``MLAModules(...)``, robust to aliasing.

    A real check (import-tracked name, actually called), not a literal
    substring match on ``"MLAModules("`` -- which an aliased import
    (``import ... as MM``) would evade, and a comment merely mentioning the
    name would falsely trip.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    local_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
            "attention_mla"
        ):
            local_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "MLAModules"
            )
    if not local_names:
        return False
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in local_names
        for node in ast.walk(tree)
    )


def test_every_mla_model_has_an_explicit_qrep_decision():
    """A new MLA model must be classified, not silently left unwired.

    `rglob`, not `glob`: a non-recursive scan would miss an MLA model added
    under a subpackage (`atom/models/<family>/...`), the direction some of
    `atom/model_ops/` already organizes new code in.

    Models are keyed by their path relative to `atom/models/`. `path.name`
    would key every packaged model as `model.py`, so the first one to land
    there would satisfy the census for all of them.
    """
    producers = {
        path.relative_to(_ATOM_MODELS).as_posix()
        for path in _ATOM_MODELS.rglob("*.py")
        if _builds_mla_modules(path)
    }
    undecided = producers - set(_QREP_WIRED_MODELS) - set(_QREP_UNWIRED_MODELS)
    assert not undecided, (
        "these models build an MLA q_proj but are in neither the QREP-wired "
        f"list nor the documented-unwired list: {sorted(undecided)}. Add "
        "qrep_tp_override to the query projection, or record why it cannot be "
        "wired in _QREP_UNWIRED_MODELS."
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

    try:
        from aiter import destroy_dist_env
        from aiter.dist.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
        )
    except ImportError as e:
        # A fixture that raises reports as a setup ERROR, not a skip -- which is
        # exactly how a missing @needs_gpu on a consumer surfaced on a CPU-only
        # runner. Skipping here keeps that mistake from turning CI red.
        pytest.skip(f"requires aiter: {e}", allow_module_level=False)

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
    """A group-wide q_proj taken through the real post-loading path.

    `quant_type` defaults inside the body, not in the signature: a default
    argument is evaluated at import time, and `QuantType` only exists when the
    guarded aiter import above succeeded. Evaluating it in the signature would
    turn a missing aiter into a collection-time NameError that takes the
    CPU-only config tests in this file down with it.
    """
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
def test_row_view_does_not_disturb_the_parent(tp_group):
    """Taking a view must leave the full projection usable and unchanged."""
    layer = _build_layer()
    g = torch.Generator(device=DEV).manual_seed(2)
    x = torch.randn(TOKENS, K, generator=g, device=DEV, dtype=torch.bfloat16)

    before = layer(x).clone()
    layer.make_row_view(0, ROWS)
    assert torch.equal(layer(x), before)
    assert layer.output_size == N_WIDE


@needs_gpu
@pytest.mark.parametrize("start, length", [(8, ROWS), (0, 24), (ROWS + 16, ROWS)])
def test_row_view_rejects_misaligned_slices(tp_group, start, length):
    """A shuffled weight may only be cut on 16-row blocks; per_1x128 wants 128.

    Without this the slice silently yields a scrambled weight, so the assert is
    the only thing standing between a typo and wrong attention output.
    """
    layer = _build_layer()
    with pytest.raises(AssertionError):
        layer.make_row_view(start, length)


@needs_gpu
def test_row_view_rejects_out_of_range(tp_group):
    layer = _build_layer()
    with pytest.raises(AssertionError, match="out of range"):
        layer.make_row_view(N_WIDE - ROWS + 128, ROWS)


@needs_gpu
def test_row_view_refuses_unhandled_scale_layout(tp_group):
    """Only the scale layouts that were verified are allowed through.

    per_Tensor has a scalar scale that the shallow copy shares correctly, but a
    layout with a per-output-channel scale this code has not been taught to
    slice must raise rather than hand back a mismatched scale.
    """
    layer = _build_layer(quant_type=QuantType.per_1x32)
    if getattr(layer, "quant_type", None) != QuantType.per_1x32:
        pytest.skip("per_1x32 not constructible in this build")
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


@needs_dcp_ops
@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
def test_non_persistent_decode_never_dispatches_gqa64(num_heads, dcp, dtype):
    """gqa=64 is wrong for BOTH dtypes without persistent mode."""
    w = mla_dcp_kernel_num_heads(
        num_heads, dcp, HEAD_WIDTH_MIN, kv_cache_dtype=dtype, persistent=False
    )
    assert w != 64, f"non-persistent {dtype} decode selected gqa=64 ({num_heads}x{dcp})"


@needs_dcp_ops
@pytest.mark.parametrize("num_heads, dcp", HEAD_WIDTH_SHAPES)
def test_non_persistent_fp8_decode_also_skips_gqa32(num_heads, dcp):
    """fp8 has no gqa=32 kernel outside persistent mode; bf16 does."""
    w = mla_dcp_kernel_num_heads(
        num_heads, dcp, HEAD_WIDTH_MIN, kv_cache_dtype="fp8", persistent=False
    )
    assert w != 32, f"non-persistent fp8 decode selected gqa=32 ({num_heads}x{dcp})"


@needs_dcp_ops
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


@needs_dcp_ops
def test_dcp_decode_query_len_is_the_verify_pass():
    """The drafted tokens plus the one they follow; one without speculation."""
    spec = SimpleNamespace(num_speculative_tokens=7)
    assert mla_dcp_decode_query_len(SimpleNamespace(speculative_config=spec)) == 8
    assert mla_dcp_decode_query_len(SimpleNamespace(speculative_config=None)) == 1


def _ask_aiter(monkeypatch, answer):
    """Route the multi-token width through a stand-in for aiter's helper."""
    calls = []

    def get_mla_decode_num_heads(*args, **kwargs):
        calls.append((args, kwargs))
        return answer

    monkeypatch.setattr(
        attention_mla_module, "get_mla_decode_num_heads", get_mla_decode_num_heads
    )
    return calls


def _no_shape(arch="gfx950", reasons=("no lse_cprr_ps kernel for this shape",)):
    """A stand-in for aiter's answer about a shape it does not serve."""
    return lambda *_args, **_kwargs: SimpleNamespace(arch=arch, reasons=list(reasons))


@needs_dcp_ops
@pytest.mark.parametrize("dtype", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "causal,cp_world_size", [(True, 2), (False, 1)], ids=["verify", "draft_block"]
)
def test_multi_token_decode_takes_aiters_width(
    monkeypatch, dtype, causal, cp_world_size
):
    """A persistent decode of more than one row pads to the head count aiter
    names for the call it makes (there is no arch branch): a causal verify masks through
    round-robin KV shards over the DCP group, the DSpark draft's non-causal
    block does not. A single-row decode keeps the persistent table."""
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    calls = _ask_aiter(monkeypatch, 32)

    def width(max_seqlen_q):
        return mla_dcp_kernel_num_heads(
            8,
            2,
            16,
            kv_cache_dtype=dtype,
            persistent=True,
            max_seqlen_q=max_seqlen_q,
            causal=causal,
        )

    assert width(max_seqlen_q=5) == 32
    kv = dtypes.fp8 if dtype == "fp8" else torch.bfloat16
    assert calls == [
        (
            (16, 5, kv, kv),
            {
                "persistent": True,
                "page_size": 1,
                "return_lse": True,
                "causal": causal,
                "cp_world_size": cp_world_size,
                "cp_round_robin": causal,
            },
        )
    ]
    assert width(max_seqlen_q=1) == 16
    assert len(calls) == 1, "a single-row decode does not ask"


@needs_dcp_ops
def test_multi_token_decode_without_a_kernel_refuses(monkeypatch):
    """The error quotes aiter's reasons, not an arch list."""
    _ask_aiter(monkeypatch, None)
    monkeypatch.setattr(
        attention_mla_module,
        "mla_dcp_decode_shape_support",
        _no_shape("gfx1250", ["planner rejects 9 rows"]),
    )
    with pytest.raises(
        ValueError,
        match=r"16 gathered query heads at query lengths \(9,\) .*q=9: planner rejects",
    ):
        mla_dcp_kernel_num_heads(
            8, 2, 16, kv_cache_dtype="fp8", persistent=True, max_seqlen_q=9
        )


@needs_dcp_ops
def test_speculative_dcp_decode_refuses_without_a_persistent_kernel(monkeypatch):
    """The non-persistent decode masks a verify pass on local KV order."""
    spec = SimpleNamespace(num_speculative_tokens=3)
    monkeypatch.setattr(
        attention_mla_module,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            speculative_config=spec,
            dspark=SimpleNamespace(confidence_schedule=False),
        ),
    )
    _ask_aiter(monkeypatch, 16)
    monkeypatch.setattr(
        attention_mla_module, "dcp_persistent_supported", lambda *_: False
    )
    monkeypatch.setattr(
        attention_mla_module, "mla_dcp_decode_shape_support", _no_shape()
    )
    layer = object.__new__(attention_mla_module.MLAAttention)
    layer.num_heads, layer.min_query_heads, layer.kv_cache_dtype = 8, 16, "fp8"
    layer.causal_decode, layer.is_sparse_mla, layer.decode_query_len = True, False, 0
    with pytest.raises(
        ValueError, match="persistent round-robin MLA decode.*no lse_cprr_ps kernel"
    ):
        layer._configure_dcp_decode_head_padding(2)


def _spec_dcp_layer(
    monkeypatch,
    *,
    causal=True,
    sparse=False,
    decode_query_len=0,
    k=4,
    num_heads=8,
    schedule=False,
):
    """A bare MLAAttention under native speculative decode with k drafted tokens
    (verify q = k + 1), with DSpark's confidence_schedule on or off."""
    spec = SimpleNamespace(num_speculative_tokens=k)
    monkeypatch.setattr(
        attention_mla_module,
        "get_current_atom_config",
        lambda: SimpleNamespace(
            speculative_config=spec,
            max_num_batched_tokens=16384,
            dspark=SimpleNamespace(confidence_schedule=schedule),
        ),
    )
    monkeypatch.setattr(
        attention_mla_module, "mla_dcp_decode_shape_support", _no_shape()
    )
    layer = object.__new__(attention_mla_module.MLAAttention)
    layer.num_heads, layer.min_query_heads, layer.kv_cache_dtype = num_heads, 16, "fp8"
    layer.causal_decode, layer.is_sparse_mla = causal, sparse
    layer.decode_query_len = decode_query_len
    return layer


@needs_dcp_ops
def test_dspark_draft_block_sizes_for_its_block_width(monkeypatch):
    """The draft's non-causal block asks aiter at its block width T, not the
    verify's k + 1, and is never refused (it has no round-robin mask)."""
    calls = _ask_aiter(monkeypatch, 64)
    monkeypatch.setattr(
        attention_mla_module, "dcp_persistent_supported", lambda *_: True
    )
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    layer = _spec_dcp_layer(monkeypatch, causal=False, decode_query_len=4)
    layer._configure_dcp_decode_head_padding(8)
    assert {args[1] for args, _ in calls} == {4}
    assert layer.dcp_kernel_num_heads == 64


@needs_dcp_ops
def test_persistent_width_is_none_when_aiter_names_no_width(monkeypatch):
    """aiter naming no width for a multi-row call is an answer, not an error:
    the persistent width is None, so both metadata builders stay
    non-persistent and only the layer's refusal speaks."""
    _ask_aiter(monkeypatch, None)

    def unreachable(*_args):
        raise AssertionError("no width to check")

    monkeypatch.setattr(attention_mla_module, "dcp_persistent_supported", unreachable)
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            8, 2, 16, kv_cache_dtype="fp8", max_seqlen_q=9
        )
        is None
    )
    assert (
        attention_mla_module.mla_dcp_layers_persistent_width(
            [_spec_dcp_layer(monkeypatch)], 8, 2, 16, kv_cache_dtype="fp8"
        )
        is None
    )


@needs_dcp_ops
def test_speculative_dcp_decode_refuses_when_aiter_names_no_width(monkeypatch):
    """No stub width: aiter names none for the verify (e.g. gfx942, or gfx1250
    without the FlyDSL PS1 route), so the refusal fires with aiter's reasons
    instead of an error from inside the width query."""
    _ask_aiter(monkeypatch, None)
    layer = _spec_dcp_layer(monkeypatch)
    monkeypatch.setattr(
        attention_mla_module,
        "mla_dcp_decode_shape_support",
        _no_shape("gfx942", ["no persistent decode kernel"]),
    )
    with pytest.raises(
        ValueError,
        match=r"persistent round-robin MLA decode for 16 gathered query heads at "
        r"every query length the layer decodes \(1, 5\) .*aiter on gfx942: q=1: "
        r"no persistent decode kernel",
    ) as err:
        layer._configure_dcp_decode_head_padding(2)
    assert "num_speculative_tokens" not in str(err.value)


def _ps1_head_rules(rows):
    """A stand-in for aiter's get_mla_decode_num_heads under gfx1250's PS1 rules:
    the fewest of 16 / 32 / 64 / 96 / 128 heads, at least the gathered count,
    that takes ``q`` rows -- ``rows`` gives the row limit per head count, 96
    takes any, 128 only one row."""

    def get_mla_decode_num_heads(heads, q, *_args, **_kwargs):
        for h in (16, 32, 64, 96, 128):
            if h >= heads and (h == 96 or q <= rows.get(h, 1)):
                return h
        return None

    return get_mla_decode_num_heads


# Row limits per head count: aiter main + ROCm/aiter#8181, and with #7913.
_PS1_ROWS = {"aiter8181": {16: 4, 32: 4, 64: 2}, "aiter7913": {16: 4, 32: 8, 64: 8}}


@needs_dcp_ops
@pytest.mark.parametrize(
    "rules,k", [("aiter8181", 2), ("aiter7913", 8)], ids=["8181_k2", "7913_k8"]
)
def test_draft_builder_plans_the_width_its_layers_pad_to(monkeypatch, rules, k):
    """The DSpark draft's KV group: the builder plans the call the draft makes
    (non-causal, T = k rows) at the width the draft layer pads to (64), not the
    target's causal k + 1 verify (96 under these rules)."""
    monkeypatch.setattr(
        attention_mla_module,
        "get_mla_decode_num_heads",
        _ps1_head_rules(_PS1_ROWS[rules]),
    )
    monkeypatch.setattr(
        attention_mla_module, "dcp_persistent_supported", lambda *_: True
    )
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    layer = _spec_dcp_layer(monkeypatch, causal=False, decode_query_len=k, k=k)
    layer._configure_dcp_decode_head_padding(8)
    width = attention_mla_module.mla_dcp_layers_persistent_width(
        [layer], layer.num_heads, 8, layer.min_query_heads, kv_cache_dtype="fp8"
    )
    assert attention_mla_module._layer_dcp_decode_query_lens(layer) == (k,)
    assert width == layer.dcp_kernel_num_heads == 64
    # What the plugin's builder planned before: the target's causal verify.
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            layer.num_heads,
            8,
            layer.min_query_heads,
            kv_cache_dtype="fp8",
            max_seqlen_q=k + 1,
        )
        == 96
    )


def _use_aiter_rules(monkeypatch, runs):
    """Faithful stand-ins for aiter's two answers the width logic reads, from
    one rule: ``runs(width, q)``, whether aiter runs ``width`` gathered heads
    persistent at ``q`` rows with the LSE the DCP merge reads.
    get_mla_decode_num_heads is aiter's own loop over it: the requested count
    where mla_decode_fwd dispatches it at all (16, or a multiple of 16 up to
    128), then each kernel head count above it, from aiter's own list
    (``MLA_DECODE_KERNEL_HEAD_COUNTS``), so it never answers a count no aiter
    does (65, 129). dcp_persistent_supported is its one-row answer."""
    counts = attention_mla_module.MLA_DECODE_KERNEL_HEAD_COUNTS

    def get_mla_decode_num_heads(heads, q, *_args, **_kwargs):
        dispatched = {heads} if heads <= 128 and heads % 16 == 0 else set()
        for width in sorted(dispatched | {w for w in counts if w > heads}):
            if runs(width, q):
                return width
        return None

    monkeypatch.setattr(
        attention_mla_module, "get_mla_decode_num_heads", get_mla_decode_num_heads
    )
    monkeypatch.setattr(
        attention_mla_module,
        "dcp_persistent_supported",
        lambda width, *_args: runs(width, 1),
    )
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")


@needs_dcp_ops
@pytest.mark.parametrize(
    "plugin,schedule,k,expected",
    [
        (False, False, 0, (1,)),
        (False, False, 1, (1, 2)),
        (False, False, 3, (1, 4)),
        (True, False, 3, (1, 2, 3, 4)),
        (False, True, 3, (1, 2, 3, 4)),
    ],
    ids=["no_spec", "native_k1", "native_k3", "plugin", "confidence_schedule"],
)
def test_dense_layer_decode_query_lens(monkeypatch, plugin, schedule, k, expected):
    """A dense causal layer under native speculative decode runs the verify's
    k + 1 and the one-row MTP draft steps only: native MTP / Eagle, and DSpark
    without confidence_schedule, verify all k drafted tokens every step. Every
    length from 1 to k + 1 only where shorter verifies run: vLLM plugin
    requests verifying fewer drafted tokens, DSpark's confidence_schedule
    buckets."""
    monkeypatch.setattr(attention_mla_module, "is_plugin_mode", lambda: plugin)
    spec = SimpleNamespace(num_speculative_tokens=k) if k else None
    config = SimpleNamespace(
        speculative_config=spec, dspark=SimpleNamespace(confidence_schedule=schedule)
    )
    assert attention_mla_module.mla_dcp_decode_query_lens(config) == expected


@needs_dcp_ops
@pytest.mark.parametrize("num_heads,gathered", [(16, 128), (8, 64)], ids=["128", "64"])
def test_mtp_dcp_refuses_where_no_width_has_lse_at_one_row(
    monkeypatch, num_heads, gathered
):
    """Dense MLA, MTP k=2, DCP8, where aiter runs every width past one row but
    none at one row with the final LSE the DCP merge reads (the one-row MTP
    draft steps would merge garbage). The width is decided over both lengths:
    not persistent, and the verify is refused -- never persistent at one row
    on a route without LSE."""
    _use_aiter_rules(monkeypatch, runs=lambda width, q: q > 1)
    layer = _spec_dcp_layer(monkeypatch, k=2, num_heads=num_heads)
    # Sized for the verify alone, it would be persistent.
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            num_heads, 8, 16, kv_cache_dtype="fp8", query_lens=(3,)
        )
        == gathered
    )
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            num_heads, 8, 16, kv_cache_dtype="fp8", query_lens=(1, 3)
        )
        is None
    )
    with pytest.raises(
        ValueError, match=r"every query length the layer decodes \(1, 3\)"
    ):
        layer._configure_dcp_decode_head_padding(8)


@needs_dcp_ops
def test_mtp_dcp_stays_persistent_where_every_length_shares_a_width(monkeypatch):
    """96 gathered heads that run at one row and at the 5-row verify: one
    persistent width for both, no refusal."""
    _use_aiter_rules(monkeypatch, runs=lambda width, q: True)
    layer = _spec_dcp_layer(monkeypatch, k=4, num_heads=12)
    layer._configure_dcp_decode_head_padding(8)
    assert layer.dcp_persistent_supported is True
    assert layer.dcp_kernel_num_heads == 96


# aiter's routes for the DCP decode call (fp8 KV, LSE, round-robin past one
# row) on gfx950 with AITER_ENABLE_EXPERIMENTAL=1, as its shape query reports
# them: HK, which writes no final LSE, at these (heads, rows); and no fp8 lse +
# round-robin asm kernel at 2 rows for 16 / 48 heads. asm runs everything else.
_GFX950_EXPERIMENTAL_FP8_HK = {
    (64, 1),
    (128, 1),
    (32, 2),
    (64, 2),
    (16, 4),
    (32, 4),
    (48, 4),
    (80, 4),
    (112, 4),
}
_GFX950_FP8_NO_LSE_CPRR_KERNEL = {(16, 2), (48, 2)}


def _gfx950_experimental_fp8(width, q):
    return (width, q) not in (
        _GFX950_EXPERIMENTAL_FP8_HK | _GFX950_FP8_NO_LSE_CPRR_KERNEL
    )


@needs_dcp_ops
@pytest.mark.parametrize(
    "num_heads,query_lens,expected",
    [
        (8, (1, 3), 96),
        (2, (1, 4), 96),
        (6, (1, 4), 96),
        (8, (1, 2, 3), 96),
        (2, (1, 2, 3, 4), 96),
        (16, (1, 2, 3), None),
    ],
    ids=["64_1_3", "16_1_4", "48_1_4", "64_k2", "16_k3", "128_k2"],
)
def test_a_wider_kernel_width_runs_where_aiters_own_does_not(
    monkeypatch, num_heads, query_lens, expected
):
    """gfx950, experimental, fp8, DCP8: aiter names 64 for the 3-row verify of
    64 gathered heads (and for the 4-row one of 16 / 48), but at one row 64
    routes to HK, which writes no final LSE. 96 runs at every length, so the
    layer pads to 96 rather than refusing. 128 gathered heads route to HK at
    one row with no wider width left: no width."""
    _use_aiter_rules(monkeypatch, runs=_gfx950_experimental_fp8)
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            num_heads, 8, 16, kv_cache_dtype="fp8", query_lens=query_lens
        )
        == expected
    )


@needs_dcp_ops
@pytest.mark.parametrize("num_heads,k", [(8, 2), (8, 3), (2, 3), (6, 3)])
def test_mtp_dcp_layer_pads_past_a_one_row_route_without_lse(monkeypatch, num_heads, k):
    """The same rules through the layer: dense MLA, MTP k = 2 / 3, DCP8 -- the
    layer and its kernel width agree on 96."""
    _use_aiter_rules(monkeypatch, runs=_gfx950_experimental_fp8)
    layer = _spec_dcp_layer(monkeypatch, k=k, num_heads=num_heads)
    layer._configure_dcp_decode_head_padding(8)
    assert layer.dcp_persistent_supported is True
    assert layer.dcp_kernel_num_heads == 96


@needs_dcp_ops
@pytest.mark.parametrize(
    "num_heads,schedule,expected",
    [(2, False, 16), (6, False, 48), (2, True, 32), (6, True, 64)],
    ids=["16_native", "48_native", "16_schedule", "48_schedule"],
)
def test_native_mtp_keeps_the_gathered_width_where_only_a_short_verify_pads(
    monkeypatch, num_heads, schedule, expected
):
    """gfx950 fp8 (not experimental), MTP k = 2, DCP8, 16 or 48 gathered heads:
    aiter has no lse + round-robin kernel at 2 rows for those widths. Native
    MTP never decodes 2 rows (only the 3-row verify and 1-row draft steps), so
    the layer keeps the gathered width. DSpark's confidence_schedule adds the
    2-row verify, and only then does the layer pad, to 32 / 64."""
    _use_aiter_rules(
        monkeypatch,
        runs=lambda width, q: (width, q) not in _GFX950_FP8_NO_LSE_CPRR_KERNEL,
    )
    layer = _spec_dcp_layer(monkeypatch, k=2, num_heads=num_heads, schedule=schedule)
    layer._configure_dcp_decode_head_padding(8)
    assert layer.dcp_persistent_supported is True
    assert layer.dcp_kernel_num_heads == expected


@needs_dcp_ops
@pytest.mark.parametrize("backend,one_row", [("opus", None), ("flydsl_ps1", 32)])
def test_no_table_answer_counts_only_where_aiter_names_the_width(
    monkeypatch, backend, one_row
):
    """aiter answers supported=None on routes without an availability table
    (opus, FlyDSL PS1). Past one row its own width query counts that as a width
    that runs, and that width is taken. At one row only FlyDSL PS1 counts, as
    before, so a DCP decode without speculative decode does not move onto
    opus."""
    from aiter.ops.attention import MlaAsmStatus, MlaBackend

    import atom.distributed.dcp_utils as dcp_utils_module

    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")
    monkeypatch.setattr(
        dcp_utils_module,
        "mla_dcp_decode_shape_support",
        lambda *_args, **_kwargs: SimpleNamespace(
            supported=None,
            asm_status=MlaAsmStatus.NOT_ASM,
            backend=MlaBackend(backend),
        ),
    )
    _ask_aiter(monkeypatch, 32)
    assert (
        attention_mla_module.mla_dcp_persistent_width(4, 8, 16, kv_cache_dtype="fp8")
        == one_row
    )
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            4, 8, 16, kv_cache_dtype="fp8", causal=False, query_lens=(4,)
        )
        == 32
    )


@needs_dcp_ops
@pytest.mark.parametrize(
    "wide_runs_at_one_row,expected", [(True, 96), (False, None)], ids=["runs", "not"]
)
def test_widest_width_must_run_at_every_length(
    monkeypatch, wide_runs_at_one_row, expected
):
    """aiter's widths need not nest: 64 gathered heads run at one row, but aiter
    names 96 for the 5-row verify. The layer pads to 96 at both only if 96 runs
    at one row too (the shape query is asked there); 128 does not either, so
    otherwise no width."""
    _use_aiter_rules(
        monkeypatch,
        runs=lambda width, q: (
            width >= 96
            if q > 1
            else width == 64 or (wide_runs_at_one_row and width == 96)
        ),
    )
    assert (
        attention_mla_module.mla_dcp_persistent_width(
            8, 8, 16, kv_cache_dtype="fp8", query_lens=(1, 5)
        )
        == expected
    )


@needs_dcp_ops
@pytest.mark.parametrize(
    "gfx,spec,dcp,rebuild,runs,page,refused",
    [
        ("gfx1250", True, 2, True, True, 1, False),
        ("gfx1250", True, 8, True, True, 1, False),
        ("gfx942", True, 2, True, True, 1, False),
        ("gfx1250", True, 2, False, True, 1, True),
        ("gfx1250", True, 8, True, False, 1, True),
        ("gfx1250", True, 2, True, True, 64, True),
        ("gfx942", True, 2, False, True, 1, True),
        ("gfx950", True, 2, False, True, 1, False),
        ("gfx1250", False, 2, False, True, 1, False),
        ("gfx1250", True, 1, False, True, 1, False),
    ],
    ids=[
        "gfx1250_persistent",
        "gfx1250_dcp8_persistent",
        "gfx942_persistent",
        "no_rebuild",
        "no_persistent_kernel",
        "page64",
        "gfx942_no_rebuild",
        "gfx950",
        "no_spec",
        "dcp1",
    ],
)
def test_sparse_speculative_dcp_needs_persistent_decode_off_gfx950(
    monkeypatch, gfx, spec, dcp, rebuild, runs, page, refused
):
    """Sparse / DSA layers never reach the round-robin refusal (they decode at
    q_len=1). Speculative decode + DCP on them is validated on gfx950 in either
    decode mode and elsewhere in the persistent one: aiter's persistent decode
    with LSE at the gathered width, the work plan rebuilt per layer, page 1."""
    _use_aiter_rules(monkeypatch, runs=lambda width, q: runs)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", str(page))
    layer = _spec_dcp_layer(monkeypatch, sparse=True)
    layer.sparse_dcp_metadata_rebuild = rebuild
    if not spec:
        monkeypatch.setattr(
            attention_mla_module,
            "get_current_atom_config",
            lambda: SimpleNamespace(
                speculative_config=None, max_num_batched_tokens=16384
            ),
        )
    monkeypatch.setattr(attention_mla_module, "get_gfx", lambda: gfx)
    if refused:
        with pytest.raises(
            ValueError, match="needs the persistent sparse DCP decode off gfx950"
        ):
            layer._configure_dcp_decode_head_padding(dcp)
    else:
        layer._configure_dcp_decode_head_padding(dcp)


@needs_dcp_ops
@pytest.mark.parametrize(
    "causal,sparse,dcp",
    [(False, False, 2), (True, False, 1), (True, True, 2)],
    ids=["draft_block", "dcp1", "sparse"],
)
def test_speculative_dcp_refusal_skips(monkeypatch, causal, sparse, dcp):
    """No refusal for the draft's non-causal block, for dcp = 1 (no DCP
    decode) or for sparse / DSA layers, which decode and verify as per-token
    q_len=1 rows: a sparse layer does not even ask for a multi-token width."""
    calls = _ask_aiter(monkeypatch, 16)
    monkeypatch.setattr(
        attention_mla_module, "dcp_persistent_supported", lambda *_: False
    )
    layer = _spec_dcp_layer(
        monkeypatch, causal=causal, sparse=sparse, decode_query_len=4
    )
    # sparse / DSA + speculative decode + DCP needs the persistent sparse decode
    # off gfx950, which this layer lacks (see the gate test)
    monkeypatch.setattr(attention_mla_module, "get_gfx", lambda: "gfx950")
    layer._configure_dcp_decode_head_padding(dcp)
    if sparse:
        assert calls == [], "a sparse layer sizes its q_len=1 call"


@needs_dcp_ops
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


def test_sparse_prefill_persistence_does_not_look_at_dtype():
    """Was gated on KV cache dtype (fp8-only); see
    mla_dcp_sparse_prefill_is_persistent's docstring for why that gate was
    wrong. A value assertion would not catch a dtype parameter re-added as an
    optional keyword with a default; pin the decoupling at the signature
    instead.
    """
    params = inspect.signature(mla_dcp_sparse_prefill_is_persistent).parameters
    assert not any("dtype" in p or "kv_cache" in p for p in params), (
        "the DCP sparse-prefill persistence predicate must not key off KV "
        f"cache dtype; got parameters {list(params)}"
    )


@pytest.mark.parametrize(
    "dcp,q,causal,cp_world_size",
    [(8, 1, True, 1), (8, 8, True, 8), (8, 8, False, 1), (1, 8, True, 1)],
    ids=["one_row", "causal_verify", "draft_block", "no_dcp"],
)
def test_dcp_decode_call_is_the_one_forward_makes(dcp, q, causal, cp_world_size):
    """Only a causal multi-row decode takes the round-robin kernel; aiter routes
    gfx1250 to the asm table (no kernel) for cp_world_size > 1 without it."""
    from atom.distributed.dcp_utils import mla_dcp_decode_call

    call = mla_dcp_decode_call(dcp, q, causal)
    assert call["cp_world_size"] == cp_world_size
    assert call["cp_round_robin"] is (cp_world_size > 1)
    assert call["causal"] is causal and call["return_lse"] is True


@pytest.mark.parametrize(
    "supported,backend,expected",
    [
        (True, "asm", True),
        (False, "asm", False),
        (None, "flydsl_ps1", True),
        # No table on opus either, but a one-row DCP decode does not count it
        # (a decode of more than one row takes aiter's width instead).
        (None, "opus", False),
        # A failed asm query is not a yes.
        (None, "asm", False),
    ],
)
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "bf16"])
def test_dcp_persistent_supported_reads_aiters_answer(
    monkeypatch, supported, backend, expected, kv_cache_dtype
):
    import enum
    import sys
    import types

    from atom.distributed.dcp_utils import dcp_persistent_supported

    class MlaBackend(str, enum.Enum):
        ASM = "asm"
        FLYDSL_PS1 = "flydsl_ps1"
        OPUS = "opus"

    calls = []

    def get_mla_decode_shape_support(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(supported=supported, backend=MlaBackend(backend))

    fp8 = object()
    aiter = types.ModuleType("aiter")
    aiter.dtypes = SimpleNamespace(fp8=fp8)
    ops = types.ModuleType("aiter.ops")
    attention = types.ModuleType("aiter.ops.attention")
    attention.MlaBackend = MlaBackend
    attention.get_mla_decode_shape_support = get_mla_decode_shape_support
    for name, module in (
        ("aiter", aiter),
        ("aiter.ops", ops),
        ("aiter.ops.attention", attention),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("ATOM_MLA_PAGE_SIZE", "1")

    assert dcp_persistent_supported(64, kv_cache_dtype, 8) is expected
    dtype = fp8 if kv_cache_dtype == "fp8" else torch.bfloat16
    assert calls == [
        (
            (64, 1, dtype, dtype),
            {
                "persistent": True,
                "page_size": 1,
                # One row: no round-robin KV, as the forward pass calls it.
                "return_lse": True,
                "causal": True,
                "cp_world_size": 1,
                "cp_round_robin": False,
            },
        )
    ]


@pytest.mark.parametrize("dcp_world_size", [1, 2, 8])
@pytest.mark.parametrize("dcp_persistent_supported", [False, True])
@pytest.mark.parametrize("sparse_metadata_rebuild", [False, True])
def test_sparse_prefill_persistence_is_decodes_with_is_sparse_true(
    dcp_world_size, dcp_persistent_supported, sparse_metadata_rebuild
):
    """`mla_dcp_sparse_prefill_is_persistent` is a thin `is_sparse=True` call
    into `mla_dcp_decode_is_persistent`, not a second copy of its body --
    pins that the delegation actually agrees with the general function
    across the inputs that matter, not just that it happens to today by
    construction.
    """
    assert mla_dcp_sparse_prefill_is_persistent(
        dcp_world_size,
        dcp_persistent_supported,
        sparse_metadata_rebuild=sparse_metadata_rebuild,
    ) == mla_dcp_decode_is_persistent(
        True,
        dcp_world_size,
        dcp_persistent_supported,
        sparse_metadata_rebuild=sparse_metadata_rebuild,
    )


def test_decode_is_persistent_false_below_dcp_2():
    assert not mla_dcp_decode_is_persistent(
        False, 1, True, sparse_metadata_rebuild=True
    )


def test_decode_is_persistent_sparse_requires_metadata_rebuild():
    """Dense decode (`is_sparse=False`) never looks at `sparse_metadata_rebuild`
    at all; sparse decode is unconditionally non-persistent without it."""
    assert mla_dcp_decode_is_persistent(False, 8, True, sparse_metadata_rebuild=False)
    assert not mla_dcp_decode_is_persistent(
        True, 8, True, sparse_metadata_rebuild=False
    )
    assert mla_dcp_decode_is_persistent(True, 8, True, sparse_metadata_rebuild=True)


def test_decode_is_persistent_requires_platform_support():
    assert not mla_dcp_decode_is_persistent(
        False, 8, False, sparse_metadata_rebuild=True
    )


@needs_dcp_ops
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
