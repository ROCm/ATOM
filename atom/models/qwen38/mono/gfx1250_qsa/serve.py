# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Serving the gfx1250 QSA preprocessing kernel from ``Qwen4ExpAttention.forward``.

``install(model, atom_config)`` runs after load, before warm-up and graph capture: it gives every QSA layer of the
target stack a ``LayerMonoQSAPrep`` (``self_attn._mono_prep``). On a decode / verify forward with BF16 QSA caches
the layer hands its qkv projection to it, which runs the index projection, the kernel, the group selection, the
sparse attention with the expansion / split-K reduce / output gate folded in (``attn.py``; native ``_select``,
``_attend`` and ``sigmoid_mul`` with ATOM_QWEN38_MONO_QSA_TAIL=0) and o_proj; every other forward runs as before.
"""

import logging
import os

import torch
from aiter.jit.utils.chip_info import get_cu_num

from atom.model_ops.qwen4_exp.ops.gated import is_per_token_fp8_linear, sigmoid_mul
from atom.model_ops.qwen4_exp.ops.qsa import (
    _table_width_bucket,
    qsa_apply_mrope,
    qsa_select_paged_groups,
)
from atom.model_ops.qwen4_exp.ops.qsa_gfx1250 import qsa_gfx1250_supports
from atom.models.qwen38.mono.gfx1250_qsa.attn import qsa_gated_sparse_gqa
from atom.models.qwen38.mono.gfx1250_qsa.prep import MonoQSAPrep, mono_qsa_prep_refusal
from atom.models.qwen38.mono.kernels.target import device_arch
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


def native_prep(attn, qkv, hidden, positions, qsa):
    """The production path from the projections to (query, index q), writing the same caches."""
    rows = hidden.shape[0]
    _, q, k, v = qkv.split([attn.q_size, attn.q_size, attn.kv_size, attn.kv_size], -1)
    q, k = attn.qk_norm(q, k)
    query, key = qsa_apply_mrope(
        attn.rotary_emb,
        positions,
        q.view(rows, attn.num_heads, attn.head_dim),
        k.view(rows, attn.num_kv_heads, attn.head_dim),
    )
    attn._store_kv(
        key, v.view(rows, attn.num_kv_heads, attn.head_dim), qsa.slot_mapping
    )
    return query, attn._index_caches(hidden, positions, qsa)


def native_tail(attn, query, index_q, gate, qsa):
    """The production path from (query, index q) to the o_proj input."""
    selected = attn._select(index_q, qsa)
    out = attn._attend(
        query, selected, qsa.block_tables, qsa.token_to_req, qsa.block_tables.shape[0]
    )
    return sigmoid_mul(out.reshape(query.shape[0], -1), gate)


def mono_tail(attn, query, index_q, gate, qsa):
    """`native_tail` with the expansion, the split-K reduce and the gate folded into the sparse attention, or None
    when the gfx1250 attention cannot take these operands."""
    if (
        not qsa_gfx1250_supports(query, attn.k_cache, attn.v_cache)
        or qsa.block_tables.stride(1) != 1
    ):
        return None
    groups, width = qsa_select_paged_groups(
        index_q,
        attn.compressed_key_cache,
        qsa.block_tables,
        qsa.token_to_req,
        qsa.logical_positions,
        qsa.seq_lens,
        attn.indexer.token_topk,
        attn.indexer.compress_ratio,
        max_seq_len=qsa.max_seq_len,
        allow_flydsl=False,
        compressed_k_scale=None,
    )
    if width == 0 or groups.shape[1] == 0:
        return None
    return qsa_gated_sparse_gqa(
        query,
        attn.k_cache,
        attn.v_cache,
        groups.contiguous(),
        width,
        qsa.seq_lens,
        qsa.logical_positions,
        qsa.block_tables,
        qsa.token_to_req,
        gate,
        attn.scaling,
        attn.indexer.compress_ratio,
        _table_width_bucket(qsa.block_tables.shape[1]),
        get_cu_num(),
    )


class _CacheRows:
    """The cache rows a step writes (K / V / raw / positions at its slots, compressed at its group slots)."""

    def __init__(self, attn, qsa):
        caches, pos, _ = MonoQSAPrep.caches(attn)
        self.tok = [caches[0], caches[1], caches[2]] + (
            [pos] if pos is not None else []
        )
        self.cmp = caches[3]
        s, c = qsa.slot_mapping, qsa.compressed_slot_mapping
        self.s = s[s >= 0].long()
        self.c = c[c >= 0].long()

    def take(self):
        return [t[self.s].clone() for t in self.tok] + [self.cmp[self.c].clone()]

    def put(self, rows):
        for t, r in zip(self.tok, rows[:-1]):
            t[self.s] = r
        self.cmp[self.c] = rows[-1]


class LayerMonoQSAPrep:
    def __init__(self, prep: MonoQSAPrep, attn, checks: int, tail: bool):
        self.prep, self.index = prep, attn.layer_num
        self.args = prep.layer_args(attn)
        self.checks = checks
        self.tail = tail and not is_per_token_fp8_linear(attn.o_proj)

    def serves(self, attn, qkv):
        ctx = get_forward_context()
        md = ctx.attn_metadata
        qsa = getattr(md, "qsa_metadata", None) if md is not None else None
        if (
            qsa is None
            or ctx.context.is_prefill
            or ctx.context.is_draft
            or qkv.dtype != torch.bfloat16
        ):
            return None
        if attn.k_scale_cache is not None or attn.compressed_key_scale is not None:
            return None
        return qsa

    def run(self, attn, qkv, hidden, positions):
        """The layer's attention output (after o_proj), or None when this forward is not one it serves."""
        qsa = self.serves(attn, qkv)
        if qsa is None:
            return None
        qsa = qsa.for_tokens(hidden.shape[0])
        capturing = torch.cuda.is_current_stream_capturing()
        if (
            _BENCH["attns"]
            and self.index == _BENCH["first"]
            and not capturing
            and hidden.shape[0] not in _BENCH["done"]
        ):
            _bench(hidden, qkv, positions, qsa)
        gate = qkv[:, : attn.q_size]
        if self.checks > 0 and not capturing:
            self.checks -= 1
            query, index_q = self._checked(attn, qkv, hidden, positions, qsa)
        else:
            query, index_q = self.prep(
                self.args, qkv, attn.indexer.project(hidden), positions, attn, qsa
            )
        if self.tail:
            gated = mono_tail(attn, query, index_q, gate, qsa)
            if gated is not None:
                return attn.o_proj(gated)
        selected = attn._select(index_q, qsa)
        out = attn._attend(
            query,
            selected,
            qsa.block_tables,
            qsa.token_to_req,
            qsa.block_tables.shape[0],
        )
        return attn._gate_out(out, gate, hidden.shape[0])

    def _checked(self, attn, qkv, hidden, positions, qsa):
        gate = qkv[:, : attn.q_size]
        rows = _CacheRows(attn, qsa)
        before = rows.take()
        ref = native_prep(attn, qkv, hidden, positions, qsa)
        after_ref = rows.take()
        sel_ref = attn._select(ref[1], qsa)
        out_ref = attn._attend(
            ref[0],
            sel_ref,
            qsa.block_tables,
            qsa.token_to_req,
            qsa.block_tables.shape[0],
        )
        gated_ref = sigmoid_mul(out_ref.reshape(hidden.shape[0], -1), gate)
        tail_ref = mono_tail(attn, ref[0], ref[1], gate, qsa) if self.tail else None
        rows.put(before)
        out = self.prep(
            self.args, qkv, attn.indexer.project(hidden), positions, attn, qsa
        )
        sel = attn._select(out[1], qsa)
        att = attn._attend(
            out[0], sel, qsa.block_tables, qsa.token_to_req, qsa.block_tables.shape[0]
        )
        gated = mono_tail(attn, out[0], out[1], gate, qsa) if self.tail else None
        torch.cuda.synchronize()
        after = rows.take()
        rows.put(after_ref)

        def rel(a, b):
            a, b = a.float(), b.float()
            return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

        live = qsa.logical_positions >= 0
        same = (sel[live] == sel_ref[live]).float().mean().item() if live.any() else 1.0
        names = ["k", "v", "raw"] + (["pos"] if len(after) == 5 else []) + ["groups"]
        caches = " ".join(
            f"{n} {rel(a, b):.1e}" for n, a, b in zip(names, after, after_ref)
        )
        tail = "off"
        if tail_ref is not None and gated is not None:
            exact = (
                (tail_ref[live] == gated_ref[live]).float().mean().item()
                if live.any()
                else 1.0
            )
            tail = (
                f"rel {rel(tail_ref[live], gated_ref[live]):.2e} (bit-exact {exact:.4f}), gated out rel "
                f"{rel(gated[live], gated_ref[live]):.2e}"
            )
        logger.info(
            "Qwen mono QSA prep check layer %d rows %d groups %d: query rel %.2e | index q rel %.2e | caches %s | "
            "selection same %.4f | attention out rel %.2e | tail %s",
            self.index,
            hidden.shape[0],
            rows.c.numel(),
            rel(out[0][live], ref[0][live]),
            rel(out[1][live], ref[1][live]),
            caches,
            same,
            rel(att[live], out_ref[live]),
            tail,
        )
        return ref


_BENCH = {"attns": None, "first": None, "done": set()}


def _bench(hidden, qkv, positions, qsa, reps: int = 20):
    """Debug (ATOM_QWEN38_MONO_QSA_BENCH=1): all served layers, in order, as one CUDA graph per variant, from the qkv
    projection to the o_proj input (index projection included): native, the mono preprocessing with the native
    tail, and both mono. Each layer's touched cache rows are restored afterwards."""
    rows = hidden.shape[0]
    _BENCH["done"].add(rows)
    attns = _BENCH["attns"]
    snaps = [_CacheRows(a, qsa) for a in attns]
    saved = [s.take() for s in snaps]
    gate = qkv[:, : attns[0].q_size]

    def native():
        for a in attns:
            native_tail(a, *native_prep(a, qkv, hidden, positions, qsa), gate, qsa)

    def run(tail):
        def fn():
            for a in attns:
                lm = a._mono_prep
                query, index_q = lm.prep(
                    lm.args, qkv, a.indexer.project(hidden), positions, a, qsa
                )
                tail(a, query, index_q, gate, qsa)

        return fn

    out = {}
    variants = [("native", native), ("prep", run(native_tail))]
    if attns[0]._mono_prep.tail:
        variants.append(("mono", run(mono_tail)))
    for name, fn in variants:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        out[name] = a.elapsed_time(b) * 1e3 / reps / len(attns)
        del g
    for s, r in zip(snaps, saved):
        s.put(r)
    logger.info(
        "Qwen mono QSA bench rows %d (qkv -> o_proj input, %d layers in one graph): %s",
        rows,
        len(attns),
        ", ".join(
            f"{k} {v:.2f} us/layer ({100 * (v / out['native'] - 1):+.1f}%)"
            for k, v in out.items()
        ),
    )


def install(model, atom_config) -> int:
    """Give every QSA layer of the target stack a ``LayerMonoQSAPrep``; the count served."""
    if not envs.ATOM_QWEN38_MONO_QSA:
        return 0
    arch = device_arch()
    if arch != "gfx1250" or int(getattr(atom_config, "tensor_parallel_size", 1)) != 1:
        logger.info(
            "Qwen mono QSA prep off: %s",
            f"arch {arch}" if arch != "gfx1250" else "TP > 1",
        )
        return 0
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None) or []
    prep = None
    served = []
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not getattr(attn, "is_qsa_attention", False):
            continue
        why = mono_qsa_prep_refusal(attn)
        if why is not None:
            logger.info(
                "Qwen mono QSA prep: layer %s stays native (%s)", attn.layer_num, why
            )
            continue
        if prep is None:
            prep = MonoQSAPrep()
            logger.info("Qwen mono QSA prep: kernel built")
        attn._mono_prep = LayerMonoQSAPrep(
            prep, attn, envs.ATOM_QWEN38_MONO_QSA_CHECK, envs.ATOM_QWEN38_MONO_QSA_TAIL
        )
        served.append(attn)
    logger.info(
        "Qwen mono QSA prep: %d QSA layers on the kernel, fused tail on %d",
        len(served),
        sum(a._mono_prep.tail for a in served),
    )
    if served and os.environ.get("ATOM_QWEN38_MONO_QSA_BENCH") == "1":
        _BENCH["attns"] = served
        _BENCH["first"] = served[0].layer_num
    return len(served)
