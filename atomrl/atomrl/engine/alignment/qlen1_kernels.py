# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Decode-shaped attention for many query rows in one launch.

ATOM decode scores a token with one q_len=1 ``flash_attn_varlen_func`` call:
one query row over its key prefix. Prefill and training reproduce that value
bit for bit only through the same q_len=1 specialization, which costs one
launch per token per layer when done row by row. This runs every row in one
call while keeping each row's arithmetic:

- ``cu_seqlens_k_padded`` holds each row's physical key start and
  ``cu_seqlens_k`` its real length, so rows read overlapping prefixes of one
  K/V buffer without copying them.
- The query heads that share a KV head attend to the same keys, so they enter
  as the rows of one non-causal sequence of length ``hq // hk``. K/V is then
  read once per KV head instead of once per query head.

Both match the one-row calls bit for bit at lengths 127 to 4096.
"""

import os

import torch
import triton
import triton.language as tl


def _launch(cache, key, warmup, grid, args, device_index):
    """Launch a compiled Triton kernel, compiling it with ``warmup`` on first use.

    Calls the compiled launcher directly on the raw current stream: no launch
    hooks and no ``torch.cuda.Stream`` object, about 4 us less host time than
    ``compiled[grid](...)`` with ``torch.cuda.current_stream()``. ``args``
    include the constexpr values, as ``compiled[grid]`` takes them.
    """
    entry = cache.get(key)
    if entry is None:
        compiled = warmup()
        compiled._init_handles()
        entry = (compiled.run, compiled.function, compiled.packed_metadata)
        cache[key] = entry
    run, function, metadata = entry
    run(
        grid[0],
        grid[1],
        grid[2],
        torch._C._cuda_getCurrentRawStream(device_index),
        function,
        metadata,
        None,
        None,
        None,
        *args,
    )


def row_prefix_attention_planned(
    q, k, v, cu_q, cu_k, padded_starts, max_len, softmax_scale
):
    """Attention of query row ``i`` over ``k[padded_starts[i] : padded_starts[i] + len_i]``.

    ``q`` is ``(rows, hq, d)``; ``k``/``v`` are ``(keys, hk, d)``. The query
    heads of one KV head enter as the rows of one non-causal entry (the grouped
    layout). ``cu_q`` is ``arange(0, rep * rows + 1, rep)``, ``cu_k`` the prefix
    sums of the row lengths and ``padded_starts`` the row starts followed by
    ``k.shape[0]``. Decode builds them once per step for every layer.
    """
    rows, hq, dim = q.shape
    hk = k.shape[1]
    rep = hq // hk
    grouped = (
        q.contiguous()
        .view(rows, hk, rep, dim)
        .transpose(1, 2)
        .reshape(rows * rep, hk, dim)
    )
    out, _ = _varlen_fwd(
        grouped,
        k,
        v,
        cu_q,
        cu_k,
        rep,
        max_len,
        softmax_scale,
        False,
        k_padded=padded_starts,
    )
    return out.view(rows, rep, hk, dim).transpose(1, 2).reshape(rows, hq, dim)


def grouped_padding(src, hq, rep):
    """``cu_seqlens_q_padded`` of ``row_prefix_attention_inplace``: entry ``e`` is row ``src[e]``.

    ``src`` lists at least one row; the last entry ends the final row's heads at
    ``(rows - 1) * hq + rep``, which is negative for no rows. A step with no
    decode rows never reaches attention, and ``row_prefix_attention_inplace``
    has the same precondition, so an empty ``src`` raises here instead of
    returning that sentinel.
    """
    rows = len(src)
    if rows == 0:
        raise ValueError("grouped_padding needs at least one row, got none")
    return [int(r) * hq for r in src] + [(rows - 1) * hq + rep]


def row_prefix_attention_inplace(
    q, k, v, cu_q, q_padded, cu_k, padded_starts, max_len, softmax_scale
):
    """``row_prefix_attention_planned`` reading and writing ``(rows, hq, d)`` in place.

    Query head ``g * rep + j`` of row ``r`` is token ``r * hq + j`` of KV head
    ``g`` under token stride ``d`` and head stride ``rep * d``, so the grouped
    layout is a strided view and ``q_padded`` (from ``grouped_padding``) puts
    each entry at its row. The kernel and every entry's data are those of the
    copied layout; only the addresses change. ``q`` must be contiguous.
    """
    rows, hq, dim = q.shape
    hk = k.shape[1]
    rep = hq // hk
    total = (rows - 1) * hq + rep
    out = torch.empty_like(q)
    _varlen_fwd(
        q.as_strided((total, hk, dim), (dim, rep * dim, 1)),
        k,
        v,
        cu_q,
        cu_k,
        rep,
        max_len,
        softmax_scale,
        False,
        out=out.as_strided((total, hk, dim), (dim, rep * dim, 1)),
        q_padded=q_padded,
        k_padded=padded_starts,
    )
    return out


# Must not exceed the Q tile of the hd128 bf16 asm group kernels (256 rows in
# hsa/gfx950/fmha_v3_fwd/fmha_fwd.csv). A batch entry that fits in one Q tile
# takes the same per-row path as a q_len=1 call; a longer causal entry
# schedules its second half of Q tiles differently and loses that equality.
CAUSAL_CHUNK = 256


# Split-KV: a row with more than SPLIT_KEYS keys attends to each SPLIT_KEYS
# block of its prefix, counted from the sequence's first key, in its own batch
# entry; ``_merge_partials`` combines the blocks in order. A row with at most
# SPLIT_KEYS keys is one entry and needs no merge. The split depends on the
# row's own position only, so decode, prefill and training split it alike.
# A multiple of CAUSAL_CHUNK, so no chunk straddles a block boundary.
# ATOMRL_ALIGN_SPLIT_KEYS changes it; the trainer and every ATOM worker must
# read the same value, or their logprobs stop matching.
def _env_int(name: str, default: int) -> int:
    """``int($name)``, or ``default`` when unset or empty; a bad value names itself."""
    raw = os.environ.get(name) or str(default)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None


SPLIT_KEYS = _env_int("ATOMRL_ALIGN_SPLIT_KEYS", 1024)
if SPLIT_KEYS <= 0 or SPLIT_KEYS % CAUSAL_CHUNK:
    raise ValueError(
        f"ATOMRL_ALIGN_SPLIT_KEYS={SPLIT_KEYS} must be a positive multiple of {CAUSAL_CHUNK}"
    )


def alignment_signature() -> str:
    """The numeric constants trainer and rollout must read alike, as one log line.

    ``decode_align.install`` logs it in every rollout process and
    ``enable_atom_forward`` in the trainer, so a launcher that set one of these
    variables on one side only shows up as two different lines at startup.
    """
    from atomrl.lumen.ops import aligned_bf16

    return (
        f"SPLIT_KEYS={SPLIT_KEYS} CAUSAL_CHUNK={CAUSAL_CHUNK} "
        f"ALIGN_GEMM={'rowinv' if aligned_bf16.enabled() else 'default'} "
        f"ALIGN_QK_NORM={int(aligned_bf16.qk_norm_enabled())}"
    )


_merge_kernel = None
# Compiled merge kernels by argument dtypes and 16-byte pointer alignment, the
# properties Triton specializes on. Launching a compiled kernel skips about
# 8 us of JIT dispatch per call.
_merge_compiled = {}
_MERGE_CHUNK = 8


def _varlen_fwd(
    q,
    k,
    v,
    cu_q,
    cu_k,
    max_q,
    max_k,
    softmax_scale,
    causal,
    out=None,
    q_padded=None,
    k_padded=None,
):
    """(out, lse) of aiter varlen attention without dropout, window or sink.

    For bf16 hd128 this is the fmha_v3 call ``flash_attn_varlen_func`` ends
    in, with the same arguments, minus about 13 us of Python dispatch.
    """
    if q.dtype != torch.bfloat16 or q.shape[-1] != 128 or v.shape[-1] != 128:
        raise ValueError(
            f"q_len=1 attention needs bf16 head dim 128, got {q.dtype} {q.shape[-1]}"
        )
    global _v3_op
    compiling = torch.compiler.is_compiling()
    op = _v3_op
    if op is None or compiling:
        # aiter's wrapper builds and loads the module on first use; later
        # eager calls go to the pybind op it ends in, about 4 us less host time.
        from aiter.ops.mha import fmha_v3_varlen_fwd as op
    result = op(
        q,
        k,
        v,
        cu_q,
        cu_k,
        int(max_q),
        int(max_k),
        0,  # min_seqlen_q
        0.0,  # dropout_p
        softmax_scale,
        0.0,  # logits_soft_cap
        False,  # zero_tensors
        causal,
        -1,
        -1,  # window
        True,  # return_softmax_lse
        False,  # return_dropout_randval
        1,  # how_v3_bf16_cvt
        out,
        None,
        None,
        None,  # block_table, bias, alibi_slopes
        None,
        None,
        None,  # q/k/v descale
        None,  # gen
        q_padded,
        k_padded,
    )
    if _v3_op is None and not compiling:
        from aiter.jit.core import get_module

        _v3_op = get_module("module_fmha_v3_varlen_fwd").fmha_v3_varlen_fwd
    return result[0], result[1]


_v3_op = None


def _merge_partials(o, lse, o_strides, l_strides, idx, npart, dst, out, rep):
    """``out[dst[r]] = sum_p w_p * o_p / sum_p w_p`` over row ``r``'s partials.

    ``idx[r, :npart[r]]`` are the partial entries of row ``r`` in block order
    and ``w_p = exp(lse_p - max lse)``. Query head ``h`` of entry ``e`` sits
    at ``e * se + (h // rep) * skv + (h % rep) * sj`` in ``o`` (strides
    ``o_strides``) and in ``lse`` (``l_strides``), which covers the grouped
    decode layout and the flat training layout with one kernel.

    Every row needs ``npart[r] >= 1`` with a finite lse in one of them, or the
    weight sum is 0 and the row becomes NaN. The planners guarantee it: a row
    has at least one key (``decode_split_plan`` and ``_static_lists`` refuse
    an empty one), and a padded row merges one scratch entry.
    """
    global _merge_kernel
    if _merge_kernel is None:
        # The partials of a row are summed one by one in block order. The
        # unrolled CHUNK only lets the loads of CHUNK partials overlap. A
        # partial past npart reads lse -inf and o 0, so it adds exactly 0 to
        # s and acc; a select there would stop the multiply-add from fusing.
        @triton.jit(
            do_not_specialize=[
                "o_se",
                "o_skv",
                "o_sj",
                "l_se",
                "l_skv",
                "l_sj",
                "idx_s",
                "out_sr",
            ]
        )
        def kernel(
            o_ptr,
            lse_ptr,
            idx_ptr,
            np_ptr,
            dst_ptr,
            out_ptr,
            o_se,
            o_skv,
            o_sj,
            l_se,
            l_skv,
            l_sj,
            idx_s,
            out_sr,
            REP: tl.constexpr,
            D: tl.constexpr,
            CHUNK: tl.constexpr,
        ):
            r = tl.program_id(0)
            h = tl.program_id(1)
            kvh = h // REP
            j = h % REP
            n = tl.load(np_ptr + r)
            offs = tl.arange(0, D)
            lse_head = lse_ptr + kvh * l_skv + j * l_sj
            o_head = o_ptr + kvh * o_skv + j * o_sj + offs
            m = tl.full((), float("-inf"), tl.float32)
            for base in range(0, n, CHUNK):
                for c in tl.static_range(CHUNK):
                    live = base + c < n
                    e = tl.load(idx_ptr + r * idx_s + base + c, mask=live, other=0).to(
                        tl.int64
                    )
                    m = tl.maximum(
                        m, tl.load(lse_head + e * l_se, mask=live, other=float("-inf"))
                    )
            s = tl.zeros((), tl.float32)
            acc = tl.zeros((D,), tl.float32)
            for base in range(0, n, CHUNK):
                for c in tl.static_range(CHUNK):
                    live = base + c < n
                    e = tl.load(idx_ptr + r * idx_s + base + c, mask=live, other=0).to(
                        tl.int64
                    )
                    w = tl.exp(
                        tl.load(lse_head + e * l_se, mask=live, other=float("-inf")) - m
                    )
                    part = tl.load(o_head + e * o_se, mask=live, other=0.0).to(
                        tl.float32
                    )
                    s += w
                    acc += w * part
            row = tl.load(dst_ptr + r).to(tl.int64)
            val = (acc / s).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row * out_sr + h * D + offs, val)

        _merge_kernel = kernel
    heads, dim = out.shape[1], out.shape[2]
    tensors = (o, lse, idx, npart, dst, out)
    args = (*tensors, *o_strides, *l_strides, idx.stride(0), out.stride(0))
    grid = (idx.shape[0], heads, 1)
    key = (rep, dim) + tuple((t.dtype, t.data_ptr() % 16 == 0) for t in tensors)
    _launch(
        _merge_compiled,
        key,
        lambda: _merge_kernel.warmup(
            *args, REP=rep, D=dim, CHUNK=_MERGE_CHUNK, grid=grid
        ),
        grid,
        (*args, rep, dim, _MERGE_CHUNK),
        out.get_device(),
    )


_copy_kernel = None
_copy_compiled = {}


def pool_write(k_new, v_new, dst, k_pool, v_pool):
    """``k_pool[dst[i]] = k_new[i]`` and ``v_pool[dst[i]] = v_new[i]`` in one launch.

    ``k_new``/``v_new`` are ``(rows, hk, d)`` with contiguous rows (any row
    stride); the pools are contiguous.
    """
    global _copy_kernel
    if _copy_kernel is None:

        @triton.jit(do_not_specialize=["k_sr", "v_sr"])
        def kernel(
            k_ptr, v_ptr, dst_ptr, kp_ptr, vp_ptr, k_sr, v_sr, ROW: tl.constexpr
        ):
            r = tl.program_id(0)
            offs = tl.arange(0, ROW)
            row = tl.load(dst_ptr + r).to(tl.int64)
            if tl.program_id(1) == 0:
                tl.store(
                    kp_ptr + row * ROW + offs,
                    tl.load(k_ptr + r.to(tl.int64) * k_sr + offs),
                )
            else:
                tl.store(
                    vp_ptr + row * ROW + offs,
                    tl.load(v_ptr + r.to(tl.int64) * v_sr + offs),
                )

        _copy_kernel = kernel
    rows = k_new.shape[0]
    width = k_new.shape[1] * k_new.shape[2]
    tensors = (k_new, v_new, dst, k_pool, v_pool)
    args = (*tensors, k_new.stride(0), v_new.stride(0))
    grid = (rows, 2, 1)
    key = (width,) + tuple((t.dtype, t.data_ptr() % 16 == 0) for t in tensors)
    _launch(
        _copy_compiled,
        key,
        lambda: _copy_kernel.warmup(*args, ROW=width, grid=grid),
        grid,
        (*args, width),
        k_pool.get_device(),
    )


_group_kernel = None
_group_compiled = {}


def group_queries(q, src, hk):
    """``grouped[e * rep + j, g] = q[src[e], g * rep + j]`` in one launch.

    The grouped layout of ``row_prefix_attention_planned`` with row ``src[e]`` as
    entry ``e``. ``q`` is ``(rows, hq, d)`` with contiguous heads (any row
    stride). A plain copy, so the values are those of the view and gather.
    """
    global _group_kernel
    if _group_kernel is None:

        @triton.jit(do_not_specialize=["q_sr"])
        def kernel(
            q_ptr,
            src_ptr,
            out_ptr,
            q_sr,
            HQ: tl.constexpr,
            HK: tl.constexpr,
            D: tl.constexpr,
        ):
            e = tl.program_id(0)
            row = tl.load(src_ptr + e).to(tl.int64)
            offs = tl.arange(0, HQ * D)
            h = offs // D
            c = offs % D
            rep = HQ // HK
            val = tl.load(q_ptr + row * q_sr + offs)
            dst = ((h % rep) * HK + h // rep) * D + c
            tl.store(out_ptr + e.to(tl.int64) * (HQ * D) + dst, val)

        _group_kernel = kernel
    entries = src.shape[0]
    _rows, hq, dim = q.shape
    out = torch.empty((entries * (hq // hk), hk, dim), dtype=q.dtype, device=q.device)
    tensors = (q, src, out)
    args = (*tensors, q.stride(0))
    grid = (entries, 1, 1)
    key = (hq, hk, dim) + tuple((t.dtype, t.data_ptr() % 16 == 0) for t in tensors)
    _launch(
        _group_compiled,
        key,
        lambda: _group_kernel.warmup(*args, HQ=hq, HK=hk, D=dim, grid=grid),
        grid,
        (*args, hq, hk, dim),
        out.get_device(),
    )
    return out


_write_group_kernel = None
_write_group_compiled = {}
_no_rope_tables = {}


def _no_rope(dst, q):
    """``(pos, cos, sin)`` for a launch without RoPE.

    The kernel never loads them when ``ROPE`` is false, but the launch still
    takes three pointers. ``pos`` is ``dst``, an integer index tensor like the
    positions; ``cos`` and ``sin`` are empty tables in ``q``'s dtype, like a
    real RoPE's. A branch that read them later would see empty floating-point
    tables, not row indices read as rotation values.
    """
    table = _no_rope_tables.get((q.device, q.dtype))
    if table is None:
        table = _no_rope_tables[(q.device, q.dtype)] = torch.empty(
            0, dtype=q.dtype, device=q.device
        )
    return dst, table, table


def pool_write_group_queries(k_new, v_new, dst, k_pool, v_pool, q, src, hk, rope=None):
    """``pool_write`` and ``group_queries`` in one launch; returns the grouped queries.

    Program ``(i, 0)``/``(i, 1)`` writes K/V row ``i``, program ``(e, 2)``
    groups entry ``e``; an entry whose ``src`` is negative is left unwritten.
    Plain copies, so the values are those of the two calls.

    With ``rope = (positions, cos, sin)`` the q and k rows are first rotated
    as ``aiter.rope_cached_positions_2c_fwd_inplace`` rotates them with
    neox style and ``reuse_freqs_front_part``: ``cos``/``sin`` hold
    ``d // 2`` values per position, and each half pair is computed in fp32 as
    ``x0 * c - x1 * s`` and ``x1 * c + x0 * s``. The bf16 products are exact
    in fp32, so fusing a multiply into the add cannot change a value.
    """
    global _write_group_kernel
    if _write_group_kernel is None:

        @triton.jit
        def rotate(ptr, pos_ptr, cos_ptr, sin_ptr, r, H: tl.constexpr, D: tl.constexpr):
            f = tl.arange(0, D // 2)
            pos = tl.load(pos_ptr + r).to(tl.int64)
            c = tl.load(cos_ptr + pos * (D // 2) + f).to(tl.float32)[None, :]
            s = tl.load(sin_ptr + pos * (D // 2) + f).to(tl.float32)[None, :]
            at = tl.arange(0, H)[:, None] * D + f[None, :]
            x0 = tl.load(ptr + at).to(tl.float32)
            x1 = tl.load(ptr + at + D // 2).to(tl.float32)
            return at, x0 * c - x1 * s, x1 * c + x0 * s

        @triton.jit(do_not_specialize=["n_kv", "n_q", "k_sr", "v_sr", "q_sr"])
        def kernel(
            k_ptr,
            v_ptr,
            dst_ptr,
            kp_ptr,
            vp_ptr,
            q_ptr,
            src_ptr,
            out_ptr,
            pos_ptr,
            cos_ptr,
            sin_ptr,
            n_kv,
            n_q,
            k_sr,
            v_sr,
            q_sr,
            ROW: tl.constexpr,
            HQ: tl.constexpr,
            HK: tl.constexpr,
            D: tl.constexpr,
            ROPE: tl.constexpr,
        ):
            i = tl.program_id(0)
            which = tl.program_id(1)
            rep = HQ // HK
            if which == 2:
                row = tl.load(src_ptr + i, mask=i < n_q, other=-1).to(tl.int64)
                if row >= 0:
                    out_row = out_ptr + i.to(tl.int64) * (HQ * D)
                    if ROPE:
                        at, o0, o1 = rotate(
                            q_ptr + row * q_sr, pos_ptr, cos_ptr, sin_ptr, row, HQ, D
                        )
                        h = tl.arange(0, HQ)[:, None]
                        dst_at = at + ((h % rep) * HK + h // rep - h) * D
                        tl.store(out_row + dst_at, o0.to(out_ptr.dtype.element_ty))
                        tl.store(
                            out_row + dst_at + D // 2, o1.to(out_ptr.dtype.element_ty)
                        )
                    else:
                        offs = tl.arange(0, HQ * D)
                        h = offs // D
                        c = offs % D
                        val = tl.load(q_ptr + row * q_sr + offs)
                        tl.store(out_row + ((h % rep) * HK + h // rep) * D + c, val)
            elif i < n_kv:
                offs = tl.arange(0, ROW)
                row = tl.load(dst_ptr + i).to(tl.int64)
                if which == 0:
                    if ROPE:
                        at, o0, o1 = rotate(
                            k_ptr + i.to(tl.int64) * k_sr,
                            pos_ptr,
                            cos_ptr,
                            sin_ptr,
                            i,
                            HK,
                            D,
                        )
                        tl.store(
                            kp_ptr + row * ROW + at, o0.to(kp_ptr.dtype.element_ty)
                        )
                        tl.store(
                            kp_ptr + row * ROW + at + D // 2,
                            o1.to(kp_ptr.dtype.element_ty),
                        )
                    else:
                        tl.store(
                            kp_ptr + row * ROW + offs,
                            tl.load(k_ptr + i.to(tl.int64) * k_sr + offs),
                        )
                else:
                    tl.store(
                        vp_ptr + row * ROW + offs,
                        tl.load(v_ptr + i.to(tl.int64) * v_sr + offs),
                    )

        _write_group_kernel = kernel
    n_kv = k_new.shape[0]
    n_q = src.shape[0]
    _rows, hq, dim = q.shape
    out = torch.empty((n_q * (hq // hk), hk, dim), dtype=q.dtype, device=q.device)
    width = k_new.shape[1] * k_new.shape[2]
    pos, cos, sin = rope if rope is not None else _no_rope(dst, q)
    tensors = (k_new, v_new, dst, k_pool, v_pool, q, src, out, pos, cos, sin)
    args = (*tensors, n_kv, n_q, k_new.stride(0), v_new.stride(0), q.stride(0))
    grid = (max(n_kv, n_q), 3, 1)
    use_rope = rope is not None
    key = (width, hq, hk, dim, use_rope) + tuple(
        (t.dtype, t.data_ptr() % 16 == 0) for t in tensors
    )
    _launch(
        _write_group_compiled,
        key,
        lambda: _write_group_kernel.warmup(
            *args, ROW=width, HQ=hq, HK=hk, D=dim, ROPE=use_rope, grid=grid
        ),
        grid,
        (*args, width, hq, hk, dim, use_rope),
        out.get_device(),
    )
    return out


def _upload(parts, device):
    """Host int lists as int32 device views of one pinned buffer."""
    flat = [x for part in parts for x in part]
    host = torch.tensor(flat, dtype=torch.int32).pin_memory()
    buf = host.to(device, non_blocking=True)
    views, offset = [], 0
    for part in parts:
        views.append(buf[offset : offset + len(part)])
        offset += len(part)
    return views


def _pad_rows(lists):
    width = max(len(x) for x in lists)
    return [x for row in lists for x in row + [0] * (width - len(row))], width


def causal_chunk_meta(q_bounds, k_bounds, total_keys, device):
    """Plan of ``chunked_causal_attention`` for packed sequences.

    ``q_bounds`` and ``k_bounds`` are the host-side sequence boundaries of the
    packed query and key rows; a sequence may have more keys than queries, the
    extra ones being a cached prefix. Every sequence is cut into chunks of
    ``CAUSAL_CHUNK`` query rows. A chunk whose rows hold at most
    ``SPLIT_KEYS`` keys is one causal entry over the whole prefix. Otherwise
    the chunk's last block is a causal entry from the block start, and every
    full block before it is a non-causal entry over a copy of the chunk's
    queries.
    """
    ca_q, ca_k, ca_start = [0], [0], []
    nc_src, nc_q, nc_k, nc_start = [], [0], [0], []
    merged = []  # (row, [non-causal partial rows]) of rows with more than one block
    max_q = max_k = 1
    for s in range(len(q_bounds) - 1):
        a, b = q_bounds[s], q_bounds[s + 1]
        ka = k_bounds[s]
        prefix = k_bounds[s + 1] - ka - (b - a)
        c = a
        while c < b:
            first = prefix + c - a  # keys before the chunk's first row
            # A cached prefix can put a block boundary inside a chunk; cut there.
            n = min(CAUSAL_CHUNK, b - c, SPLIT_KEYS - first % SPLIT_KEYS)
            last = first + n  # keys of the chunk's last row
            blocks = first // SPLIT_KEYS
            base = []
            for blk in range(blocks):
                base.append(len(nc_src))
                nc_src.extend(range(c, c + n))
                nc_q.append(nc_q[-1] + n)
                nc_k.append(nc_k[-1] + SPLIT_KEYS)
                nc_start.append(ka + blk * SPLIT_KEYS)
            ca_q.append(ca_q[-1] + n)
            ca_k.append(ca_k[-1] + last - blocks * SPLIT_KEYS)
            ca_start.append(ka + blocks * SPLIT_KEYS)
            max_q = max(max_q, n)
            max_k = max(max_k, last - blocks * SPLIT_KEYS)
            if blocks:
                merged.extend((c + i, [b0 + i for b0 in base]) for i in range(n))
            c += n
    ca_start.append(total_keys)
    nc_start.append(total_keys)
    parts = [ca_q, ca_k, ca_start]
    plan = {"max_q": max_q, "max_k": max_k, "partials": len(nc_src)}
    if merged:
        rows_total = q_bounds[-1]
        idx, width = _pad_rows([part + [len(nc_src) + row] for row, part in merged])
        npart = [len(part) + 1 for _row, part in merged]
        dst = [row for row, _part in merged]
        parts += [nc_src, nc_q, nc_k, nc_start, idx, npart, dst]
        plan["nc_max_q"] = max(nc_q[i + 1] - nc_q[i] for i in range(len(nc_q) - 1))
        plan["width"] = width
        plan["rows_total"] = rows_total
    views = _upload(parts, device)
    plan["ca"] = views[:3]
    if merged:
        nc_src_t, nc_q_t, nc_k_t, nc_start_t, idx_t, np_t, dst_t = views[3:]
        plan["nc"] = (nc_src_t.long(), nc_q_t, nc_k_t, nc_start_t)
        plan["merge"] = (idx_t.view(-1, plan["width"]), np_t, dst_t)
    return plan


def chunked_causal_attention(q, k, v, plan, softmax_scale):
    """Causal attention over packed sequences with q_len=1 arithmetic per row.

    Rows with at most ``SPLIT_KEYS`` keys get the values of one q_len=1 call
    over the row's causal prefix bit for bit; longer rows get the split-KV
    values decode computes with ``decode_split_attention``. ``plan`` comes from
    ``causal_chunk_meta``.
    """
    rows, hq, dim = q.shape
    n1 = plan["partials"]
    o = torch.empty((n1 + rows, hq, dim), dtype=q.dtype, device=q.device)
    out = o[n1:]
    cu_q, cu_k, k_start = plan["ca"]
    _, lse_ca = _varlen_fwd(
        q,
        k,
        v,
        cu_q,
        cu_k,
        plan["max_q"],
        plan["max_k"],
        softmax_scale,
        True,
        out=out,
        q_padded=cu_q,
        k_padded=k_start,
    )
    if "merge" not in plan:
        return out
    nc_src, nc_q, nc_k, nc_start = plan["nc"]
    _, lse_nc = _varlen_fwd(
        q.index_select(0, nc_src),
        k,
        v,
        nc_q,
        nc_k,
        plan["nc_max_q"],
        SPLIT_KEYS,
        softmax_scale,
        False,
        out=o[:n1],
        q_padded=nc_q,
        k_padded=nc_start,
    )
    lse = torch.cat([lse_nc, lse_ca], 1)
    rep = hq // k.shape[1]
    idx, npart, dst = plan["merge"]
    # The kernel reads every partial of a row before it writes that row, so
    # writing over the causal partials in place is safe.
    _merge_partials(
        o,
        lse,
        (hq * dim, rep * dim, dim),
        (1, rep * lse.stride(0), lse.stride(0)),
        idx,
        npart,
        dst,
        out,
        rep,
    )
    return out


def decode_split_plan(src, starts, lens, pool_rows, rep, device):
    """Plan of ``decode_split_attention``; ``None`` if no row needs a split.

    Query row ``src[i]`` attends to ``lens[i]`` keys from pool row
    ``starts[i]``. Every ``SPLIT_KEYS`` block of a row is one grouped entry.
    """
    if max(lens, default=0) <= SPLIT_KEYS:
        return None
    if min(lens) < 1:
        # A row with no key would have no partial, and the merge divides by
        # the sum of their weights.
        raise ValueError(
            f"decode_split_plan needs at least one key per row, got {lens}"
        )
    gather, cu_q, cu_k, k_start, idx = [], [0], [0], [], []
    for row, start, length in zip(src, starts, lens):
        mine = []
        for p in range(0, length, SPLIT_KEYS):
            mine.append(len(gather))
            gather.append(row)
            cu_q.append(cu_q[-1] + rep)
            cu_k.append(cu_k[-1] + min(SPLIT_KEYS, length - p))
            k_start.append(start + p)
        idx.append(mine)
    k_start.append(pool_rows)
    flat_idx, width = _pad_rows(idx)
    views = _upload(
        [gather, cu_q, cu_k, k_start, flat_idx, [len(x) for x in idx], list(src)],
        device,
    )
    return {
        "gather": views[0].long(),
        "attn": views[1:4],
        "merge": (views[4].view(-1, width), views[5], views[6]),
        "entries": len(gather),
    }


def decode_split_attention(q, k_pool, v_pool, plan, softmax_scale, pending=None):
    """Decode rows over the pool, split as ``causal_chunk_meta`` splits them.

    The grouped layout of ``row_prefix_attention_planned`` (query heads of one KV head
    as the rows of one entry) with each row repeated once per block. The merge
    writes every row back to its own index of ``q``. ``pending`` is a
    ``(k_new, v_new, dst)`` ``pool_write`` still to run before the attention;
    it needs contiguous heads in ``q``.
    """
    rows, hq, dim = q.shape
    hk = k_pool.shape[1]
    rep = hq // hk
    if pending is not None:
        k_new, v_new, dst = pending
        grouped = pool_write_group_queries(
            k_new, v_new, dst, k_pool, v_pool, q, plan["gather"], hk
        )
    elif q.stride(2) == 1 and q.stride(1) == dim:
        grouped = group_queries(q, plan["gather"], hk)
    else:
        grouped = (
            q.contiguous()
            .view(rows, hk, rep, dim)
            .transpose(1, 2)
            .index_select(0, plan["gather"])
        )
        grouped = grouped.reshape(-1, hk, dim)
    cu_q, cu_k, k_start = plan["attn"]
    o, lse = _varlen_fwd(
        grouped,
        k_pool,
        v_pool,
        cu_q,
        cu_k,
        rep,
        SPLIT_KEYS,
        softmax_scale,
        False,
        k_padded=k_start,
    )
    out = torch.empty_like(q)
    idx, npart, dst = plan["merge"]
    _merge_partials(
        o,
        lse,
        (rep * hk * dim, dim, hk * dim),
        (rep, lse.stride(0), 1),
        idx,
        npart,
        dst,
        out,
        rep,
    )
    return out


def decode_static_attention(
    q, k_new, v_new, k_pool, v_pool, st, softmax_scale, rope=None
):
    """``decode_split_attention`` with a launch shape fixed by ``q.shape[0]``.

    Every decode row owns ``st["width"]`` grouped entries, so a step of
    ``rows`` rows always launches ``rows * width`` entries and every index
    lives in the buffers of ``st`` (filled on the host before the step). A
    CUDA graph captured once per batch size then replays any step. Entries a
    row does not need get no query rows in ``st["cu_q"]``, so attention skips
    them, and are never merged. A row of at
    most ``SPLIT_KEYS`` keys is one entry merged alone, which returns its
    partial unchanged. ``k_new``/``v_new`` are the step's K/V rows, written to
    the pool rows ``st["write_dst"]`` in the launch that groups the queries.
    With ``rope`` (see ``pool_write_group_queries``) q and k are rotated in
    that launch too.
    """
    rows, hq, dim = q.shape
    hk = k_pool.shape[1]
    rep = hq // hk
    entries = rows * st["width"]
    if not (q.stride(2) == 1 and q.stride(1) == dim):
        q = q.contiguous()
    grouped = pool_write_group_queries(
        k_new,
        v_new,
        st["write_dst"][:rows],
        k_pool,
        v_pool,
        q,
        st["gather"][:entries],
        hk,
        rope,
    )
    o, lse = _varlen_fwd(
        grouped,
        k_pool,
        v_pool,
        st["cu_q"][: entries + 1],
        st["cu_k"][: entries + 1],
        rep,
        SPLIT_KEYS,
        softmax_scale,
        False,
        k_padded=st["k_start"][: entries + 1],
    )
    out = torch.empty_like(q)
    _merge_partials(
        o,
        lse,
        (rep * hk * dim, dim, hk * dim),
        (rep, lse.stride(0), 1),
        st["idx"][:rows],
        st["npart"][:rows],
        st["dst"][:rows],
        out,
        rep,
    )
    return out
