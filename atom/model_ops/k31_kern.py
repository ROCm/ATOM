# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1 prefill kernels from a directory outside ATOM (``ATOM_K31_KERN_DIR``).

The directory holds ``attn/`` (``sparse_mla_k31``, ``mqa_logits_k31``, ``kv_b_k31`` and,
if there, ``mqa_logits_hk``), ``moe/`` (``k31moe``) and ``kda/`` (``kda_prefill``).
``ATOM_K31_KERN`` names the hooks to bind, a comma list of moe, mla, mqa, kda and kvb;
all five by default. Without a directory nothing is imported and every hook stays None:
the callers then run the kernels they always ran.
Opt-in, outside the default list: kvbq, the sparse-prefill K-up writes the FP8 q_out itself
(``attn/kup_k31.py``; one rounding instead of BF16 then FP8).
Also opt-in: vgate, the DSA output gate sigmoid(g_proj) * attn in the V-up epilogue (the
snapshot's ``kv_b_bmm``; same bits; needs kvb), and ofp8, sparse MLA writes o in FP8 with the
V-up's group scales (same bits; needs mla and kvb).
"""

import logging
import os
import re
import sys

from atom.utils import envs

_log = logging.getLogger("atom")
_warned = set()


def _fallback(what, err):
    """Log the first fallback to the stock kernel per hook, with the reason (silent fallbacks hid a 0 gain once)."""
    key = (what, re.sub(r"\d+", "#", str(err))[:120])  # once per reason, not per size
    if key not in _warned:
        _warned.add(key)
        _log.warning("k31_kern %s: falling back to the stock kernel: %s", what, err)


_DIR = envs.ATOM_K31_KERN_DIR
_ON = set(envs.ATOM_K31_KERN.split(",")) if _DIR else set()
_done = False
mla = None  # sparse_mla_prefill_k31(q, kv_cache, o, kv_indptr, kv_indices, sm_scale, q_scale, kv_scale)
kda = None  # kda_prefill (conv -> K1 -> K2 -> o_norm, states in place)
mqa = (
    None  # fp8_mqa_logits with aiter's signature (falls back to aiter outside its case)
)
kvb = None  # kv_b_config(M, W): tile config for the kv_b fp8 bmm, None = aiter's json
kvbq = False  # sparse-prefill K-up straight into the fp8 q_out (MLAAttention._k31_fp8_absorb)
kup = None  # kup_fp8(q_nope, W_K, W_K_scale, q_out, q_pe=None): that K-up
vgate = False  # the V-up applies the DSA output gate (KimiFullAttention._gated_core)
ofp8 = False  # smla hands the V-up an fp8 o + group scales (MLAAttention._forward_prefill_mla)
kvb_split = None  # kv_b_bmm(bmm, x, W, W_scale, **kw): M-even launch + tail (snapshots that have it)


def kvb_bmm(bmm, x, w, ws, **kw):
    """_aiter_triton_fp8_bmm(x [heads, tokens, K], w [heads, N, K], ws, **kw) with the snapshot's kv_b tiling."""
    if kvb_split is not None:
        return kvb_split(bmm, x, w, ws, **kw)
    cfg = kvb(x.shape[1], w) if kvb is not None else None
    return bmm(x, w, ws, **kw) if cfg is None else bmm(x, w, ws, config=cfg, **kw)


def install() -> None:
    """Idempotent: put the directory on sys.path, route the MoE GEMMs, bind the other hooks."""
    global _done, mla, mqa, kda, kvb, kvb_split, kvbq, kup, vgate, ofp8
    if _done or not _ON:
        return
    _done = True
    for sub in ("attn", "moe", "kda"):
        p = os.path.join(_DIR, sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    if "mla" in _ON:
        from sparse_mla_k31 import sparse_mla_prefill_k31

        mla = sparse_mla_prefill_k31
    if "mqa" in _ON:
        if os.path.exists(os.path.join(_DIR, "attn", "mqa_logits_hk.py")):
            from mqa_logits_hk import (
                fp8_mqa_logits,  # HIP kernel; falls back to mqa_logits_k31 off its fast path
            )
        else:
            from mqa_logits_k31 import fp8_mqa_logits

        mqa = fp8_mqa_logits
    if "kvb" in _ON:
        import kv_b_k31

        kvb = kv_b_k31.kv_b_config
        kvb_split = getattr(kv_b_k31, "kv_b_bmm", None)
        vgate = "vgate" in _ON and kvb_split is not None
        ofp8 = "ofp8" in _ON and kvb_split is not None and mla is not None
    for name, bound in (("vgate", vgate), ("ofp8", ofp8)):
        if name in _ON and not bound:
            _log.warning(
                "k31_kern %s: off, it needs kvb, kv_b_k31.kv_b_bmm (and mla for ofp8)",
                name,
            )
    if "kvbq" in _ON:
        from kup_k31 import kup_fp8

        kup, kvbq = kup_fp8, True
    if "kda" in _ON:
        from kda_prefill import kda_prefill

        kda = kda_prefill
    if "moe" in _ON:
        import aiter.ops.flydsl.mxfp4_gemm1_kernels as m1
        import k31moe.ops as k31

        orig = m1.flydsl_mxfp4_gemm1

        k31_g1 = getattr(k31, "gemm1_r4", k31.gemm1)

        def gemm1(**kw):
            try:  # k31moe asserts before compiling or launching on any variant it does not cover
                return k31_g1(**kw)
            except AssertionError as e:
                _fallback("moe gemm1", e)
                return orig(**kw)

        m1.flydsl_mxfp4_gemm1 = gemm1  # _mxfp4_a4w4_stage1 imports it at call time

        import aiter.ops.flydsl.kernels.mxmoe_dispatcher as md

        orig2 = md.mxfp4_moe_gemm2

        def gemm2(*a, **kw):
            if a:
                return orig2(*a, **kw)
            try:  # covers BM128 A4W4 atomic bf16 at >= 6144 tokens only
                return k31.gemm2(**kw)
            except AssertionError as e:
                _fallback("moe gemm2", e)
                return orig2(**kw)

        md.mxfp4_moe_gemm2 = gemm2  # moev2/segments/flydsl.py imports it at call time


install()
