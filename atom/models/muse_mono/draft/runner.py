# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One TP rank's Muse-Spark-Open DFlash2 draft block as one resident launch
(``k_muse_draft``).

``DraftPack`` is this rank's share of the draft's weights in the kernel's
layout (``pack_rows``), packed once from the loaded modules -- at install,
before the memory profile, so the KV budget counts it. ``MuseDraftRunner`` is
created by the wrapper (``dispatch.MonoDraftModel``) on the first routed block
outside a capture (``LazyRunner``): it checks the loaded draft and its pool
against what the kernel computes, builds the kernel, opens the peer arenas
(collective) and from then on

  * ``stage`` copies one step's 8 context rows (taps, positions, slots) into
    its buffers and arms the next launch to write their KV (``ctx_n`` = 8,
    cleared by the launch);
  * ``backbone`` launches the block: the embedded rows in, ``final_norm``'s
    output out (what the stock ``block_backbone`` returns).

Every per-step value is read by the kernel from device memory at an address
the launch was built with, so a launch captured into the draft's block graph
replays against each step's staged rows and block metadata.

Nothing here is a switch: what the kernel computes is fixed by the source, and
a draft or pool the kernel does not compute is refused (``MonoUnsupported``),
agreed over the TP group, never served half.
"""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path

import torch

from atom.models.muse_mono.draft import abi as A
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

CSRC = Path(__file__).resolve().parent / "csrc"
MAIN = "muse_draft.hip"
CODE_NAME = "muse_draft"
# the device words (int32): the epoch at [EPOCH_WORD], the staged context row
# count at [CTX_WORD] (128 B apart)
EPOCH_WORD, CTX_WORD, NWORDS = 0, 32, 128
# the layer table's GEMV weights (``MdLayer`` order) and their deals
LAYER_GEMVS = (
    ("kpa", A.G_KP),
    ("qkv", A.G_QKV),
    ("o", A.G_O),
    ("kpm", A.G_KP),
    ("gu", A.G_GU),
    ("dn", A.G_DN),
)


# ---------------------------------------------------------------- packing


def pack_rows(w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``w`` [R, K] bf16 as the kernel reads it: [R / 16][K / 32][64 lanes][8], lane l of chunk (tile i, chunk c) holding row 16 i + l % 16, k 32 c + (l / 16) * 8 .. + 7. Into ``out`` (same shape, in place) when given."""
    if w.dim() != 2 or w.dtype != torch.bfloat16:
        raise ValueError(
            f"pack_rows takes a 2-D bf16 tensor, not {w.dtype} {tuple(w.shape)}"
        )
    r, k = w.shape
    if r % 16 or k % 32:
        raise ValueError(f"pack_rows: [{r}, {k}] is not a multiple of [16, 32]")
    v = w.reshape(r // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4)
    if out is None:
        return v.reshape(r // 16, k // 32, 64, 8).contiguous()
    if tuple(out.shape) != (r // 16, k // 32, 64, 8) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"pack_rows: out {out.dtype} {tuple(out.shape)} for [{r}, {k}]"
        )
    out.view(r // 16, k // 32, 4, 16, 8).copy_(v)
    return out


def unpack_rows(p: torch.Tensor) -> torch.Tensor:
    """``pack_rows``' inverse: [R / 16][K / 32][64][8] -> [R, K]."""
    tiles, kc = p.shape[0], p.shape[1]
    return (
        p.view(tiles, kc, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(tiles * 16, kc * 32)
    )


def _rows(w: torch.Tensor, first: int, n: int, k: int, what: str) -> torch.Tensor:
    """Rows ``first`` .. ``first + n`` of a [>= first + n, k] bf16 weight (a
    linear's output rows may be zero-padded past its size)."""
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[1] != k
        or w.shape[0] < first + n
    ):
        raise MonoUnsupported(
            f"{what}: {w.dtype} {tuple(w.shape)}, the kernel reads bf16 rows {first}..{first + n} of K {k}"
        )
    return w[first : first + n]


def draft_shards(draft, rank: int) -> dict:
    """This rank's GEMV weights of ``draft`` as [rows, K] bf16 views (no copy):
    ``fc`` and, per layer, the ``LAYER_GEMVS`` names. ``fc`` and the conv
    projections are replicated modules: the rank takes its rows (fc's 1024
    output columns, the projections' 256 coefficient rows); qkv / o / gate_up /
    down are the rank's own TP shards already."""
    out = {"fc": _rows(draft.fc.weight, A.OWN * rank, A.OWN, A.FCK, "fc"), "layers": []}
    for i, layer in enumerate(draft.layers):
        at, mlp = layer.self_attn, layer.mlp
        out["layers"].append(
            {
                "kpa": _rows(
                    layer.attention_conv.kernel_projection.weight,
                    A.COEF_R * rank,
                    A.COEF_R,
                    A.HID,
                    f"layers.{i}.attention_conv",
                ),
                "qkv": _rows(
                    at.qkv_proj.weight, 0, A.QKV, A.HID, f"layers.{i}.qkv_proj"
                ),
                "o": _rows(at.o_proj.weight, 0, A.HID, A.QROWS, f"layers.{i}.o_proj"),
                "kpm": _rows(
                    layer.mlp_conv.kernel_projection.weight,
                    A.COEF_R * rank,
                    A.COEF_R,
                    A.HID,
                    f"layers.{i}.mlp_conv",
                ),
                "gu": _rows(
                    mlp.gate_up_proj.weight, 0, A.GU, A.HID, f"layers.{i}.gate_up_proj"
                ),
                "dn": _rows(
                    mlp.down_proj.weight, 0, A.HID, A.INTER, f"layers.{i}.down_proj"
                ),
            }
        )
    return out


class DraftPack:
    """This rank's packed GEMV weights (``pack_rows``). Private copies: the stock modules keep theirs for every step the kernel does not take."""

    def __init__(self, draft, rank: int) -> None:
        if len(draft.layers) != A.NLAYER:
            raise MonoUnsupported(
                f"{len(draft.layers)} draft layers, the kernel runs {A.NLAYER}"
            )
        self.rank = rank
        shards = draft_shards(draft, rank)
        self.fc = pack_rows(shards["fc"])
        self.layers = [
            {name: pack_rows(w) for name, w in layer.items()}
            for layer in shards["layers"]
        ]
        self.nbytes = self.fc.numel() * 2 + sum(
            t.numel() * 2 for layer in self.layers for t in layer.values()
        )

    def refresh(self, draft) -> None:
        """Repack in place from ``draft``'s current weights (an update wrote
        them): the addresses a launch or a graph holds stay valid."""
        shards = draft_shards(draft, self.rank)
        pack_rows(shards["fc"], out=self.fc)
        for mine, theirs in zip(self.layers, shards["layers"]):
            for name, w in theirs.items():
                pack_rows(w, out=mine[name])


# ---------------------------------------------------------------- the draft the kernel computes


def _norm_eps(norm, what: str) -> float:
    return float(norm.eps)


def _bf16_vector(t: torch.Tensor, n: int, what: str) -> torch.Tensor:
    if t.dtype != torch.bfloat16 or t.numel() != n or not t.is_contiguous():
        raise MonoUnsupported(
            f"{what}: {t.dtype} {tuple(t.shape)}, the kernel reads bf16 [{n}]"
        )
    return t


def bind_draft(draft) -> dict:
    """What the kernel reads of the loaded ``draft`` besides the GEMVs, each checked against what the kernel computes: the norms (one eps), the conv base kernels, the rope table, the window, and every layer's KV pool (bf16 [entries, E, 1, 128] contiguous). Raises ``MonoUnsupported``."""
    attn0 = draft.layers[0].self_attn
    read = attn0.block_attn
    if read is None:
        raise MonoUnsupported("the draft layers have no block read")
    window = int(draft.config.sliding_window)
    if not 0 < window <= A.MAXWIN or read.window_left != window - 1:
        raise MonoUnsupported(
            f"window {window} (read window_left {read.window_left}); the kernel covers <= {A.MAXWIN}"
        )
    if abs(float(read.softmax_scale) - A.HD**-0.5) > 1e-12:
        raise MonoUnsupported(
            f"softmax scale {read.softmax_scale}; the kernel's exp2 scale is 128^-0.5 log2(e)"
        )
    if read.casts_q:
        raise MonoUnsupported(
            "the block read casts q to fp8; this build runs the bf16 draft KV path"
        )
    if (attn0.num_heads, attn0.num_kv_heads, attn0.head_dim) != (A.NQ, 1, A.HD):
        raise MonoUnsupported(
            f"heads {attn0.num_heads}/{attn0.num_kv_heads} x {attn0.head_dim} a rank"
        )
    rope = attn0.rotary_emb
    cos, sin = rope.cos_cache, rope.sin_cache
    rows = cos.shape[0]
    for name, t in (("cos", cos), ("sin", sin)):
        if (
            t.dtype != torch.bfloat16
            or t.numel() != rows * (A.HD // 2)
            or not t.is_contiguous()
        ):
            raise MonoUnsupported(f"rope {name} table {t.dtype} {tuple(t.shape)}")
    if not rope.is_neox_style:
        raise MonoUnsupported("a GPT-J style rope; the kernel rotates neox halves")
    eps = {
        _norm_eps(draft.hidden_norm, "hidden_norm"),
        _norm_eps(draft.final_norm, "final_norm"),
    }
    layers = []
    for i, layer in enumerate(draft.layers):
        at = layer.self_attn
        if (
            at.rotary_emb.cos_cache.data_ptr() != cos.data_ptr()
            or at.rotary_emb.sin_cache.data_ptr() != sin.data_ptr()
        ):
            raise MonoUnsupported(f"layers.{i}: another rope table")
        if at.block_attn is not read:
            raise MonoUnsupported(f"layers.{i}: another block read")
        for conv in (layer.attention_conv, layer.mlp_conv):
            if (conv.kernel_size, conv.group_size, conv.block_width) != (
                2,
                A.GROUP,
                A.T,
            ):
                raise MonoUnsupported(
                    f"layers.{i}: conv {conv.kernel_size} taps, group {conv.group_size}, width {conv.block_width}"
                )
        for norm, what in (
            (layer.input_layernorm, "input_layernorm"),
            (layer.post_attention_layernorm, "post_attention_layernorm"),
            (at.q_norm, "q_norm"),
            (at.k_norm, "k_norm"),
        ):
            eps.add(_norm_eps(norm, f"layers.{i}.{what}"))
        layers.append(
            {
                "n_in": _bf16_vector(
                    layer.input_layernorm.weight, A.HID, f"layers.{i}.input_layernorm"
                ),
                "n_post": _bf16_vector(
                    layer.post_attention_layernorm.weight,
                    A.HID,
                    f"layers.{i}.post_attention_layernorm",
                ),
                "n_q": _bf16_vector(at.q_norm.weight, A.HD, f"layers.{i}.q_norm"),
                "n_k": _bf16_vector(at.k_norm.weight, A.HD, f"layers.{i}.k_norm"),
                "cb_attn": _bf16_vector(
                    layer.attention_conv.base_kernel,
                    4 * A.HID,
                    f"layers.{i}.attention_conv.base_kernel",
                ),
                "cb_mlp": _bf16_vector(
                    layer.mlp_conv.base_kernel,
                    4 * A.HID,
                    f"layers.{i}.mlp_conv.base_kernel",
                ),
            }
        )
    if len(eps) != 1:
        raise MonoUnsupported(f"rms eps {sorted(eps)}; the kernel takes one")
    return {
        "window": window,
        "rope_cos": cos,
        "rope_sin": sin,
        "rope_max": rows - 1,
        "eps": eps.pop(),
        "n_hidden": _bf16_vector(draft.hidden_norm.weight, A.HID, "hidden_norm"),
        "n_final": _bf16_vector(draft.final_norm.weight, A.HID, "final_norm"),
        "layers": layers,
    }


def pool_of(draft) -> tuple[list, int]:
    """Every layer's (k_cache, v_cache) and the pool's entry span E, checked:
    bf16, [entries, E, 1, 128] contiguous."""
    pools, page = [], None
    for i, layer in enumerate(draft.layers):
        kv = layer.self_attn.kv
        if not kv.bound:
            raise MonoUnsupported(f"layers.{i}: no KV pool bound")
        k, v = kv.k_cache, kv.v_cache
        for name, c in (("K", k), ("V", v)):
            if (
                c.dtype != torch.bfloat16
                or c.dim() != 4
                or tuple(c.shape[2:]) != (1, A.HD)
                or not c.is_contiguous()
            ):
                raise MonoUnsupported(
                    f"layers.{i} {name} pool {c.dtype} {tuple(c.shape)}; the kernel writes bf16 [entries, E, 1, {A.HD}]"
                )
            # the kernel addresses KV slots with a 32-bit byte offset sl << 8
            if int(c.shape[0]) * int(c.shape[1]) > 0xFFFFFF:
                raise MonoUnsupported(
                    f"layers.{i} {name} pool {int(c.shape[0]) * int(c.shape[1])} slots exceeds the kernel's "
                    "32-bit voffset (<= 0xFFFFFF)"
                )
        for name, s in (("k_scale", kv.k_scale), ("v_scale", kv.v_scale)):
            if s is not None and not bool((s.float() == 1.0).all()):
                raise MonoUnsupported(f"layers.{i}: {name} is not 1.0")
        if page is None:
            page = int(k.shape[1])
        if int(k.shape[1]) != page or int(v.shape[1]) != page:
            raise MonoUnsupported(
                f"layers.{i}: entry span {k.shape[1]} / {v.shape[1]} != {page}"
            )
        pools.append((k, v))
    read = draft.layers[0].self_attn.block_attn
    if read.block_size != page:
        raise MonoUnsupported(
            f"the block read's entries span {read.block_size}, the pool's {page}"
        )
    return pools, page


def bind_embed(draft):
    """This rank's vocab-shard embedding, or None when the draft exposes no vocab-parallel ``embed_tokens`` (the old ``a.emb`` fallback)."""
    embed = draft.embed_tokens
    if embed is None:
        return None
    try:
        vs = embed.vocab_start_idx
        ve = embed.vocab_end_idx
    except AttributeError:
        return None  # replicated / unsharded embedding: keep the stock embed_block path
    weight = embed.weight
    noise = draft.noise_token_id
    if weight is None or vs is None or ve is None or noise is None:
        raise MonoUnsupported(
            "embed_tokens: missing weight / vocab shard / noise_token_id"
        )
    vs, ve, noise = int(vs), int(ve), int(noise)
    shard = ve - vs
    if (
        weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or int(weight.shape[0]) != shard
        or int(weight.shape[1]) != A.HID
        or shard <= 0
        or shard * A.NRANK > 0x7FFFFFFF
        or not weight.is_contiguous()
        or vs % shard != 0
        or not (-0x80000000 <= noise <= 0x7FFFFFFF)
    ):
        raise MonoUnsupported(
            f"embed_tokens: {weight.dtype} {tuple(weight.shape)} shard [{vs}, {ve}) noise {noise}"
        )
    return {
        "weight": weight,
        "vocab_start": vs,
        "vocab_end": ve,
        "noise_id": noise,
    }


def _gpu_buffer(buf):
    try:
        return buf.gpu
    except AttributeError:
        return None


def _static_source_ptrs(drafter):
    """(tap_ptrs[5], ctx_pos_ptr, ctx_slot_ptr) of the target's persistent
    buffers when drafter is available, else zeros (copy fallback).  These are
    the pointers a draft graph capture bakes; ``stage`` validates each step
    against them and copies into the runner's own buffers on any mismatch."""
    taps = [0] * A.NTAP
    pos = slot = 0
    if drafter is None:
        return taps, pos, slot
    # Prefer the drafter's ``aux_blocks`` accessor; the fallback below rejects an
    # incompatible shape and falls back to copying.
    from atom.spec_decode.drafter import aux_blocks

    try:
        try:
            bufs = aux_blocks(drafter)
        except (AttributeError, IndexError):
            try:
                bufs = drafter._aux_buffers
            except AttributeError:
                bufs = None
        try:
            captures_aux = drafter._captures_aux
        except AttributeError:
            captures_aux = False
        if captures_aux and bufs is not None and len(bufs) == A.NTAP:
            ok = all(
                isinstance(b, torch.Tensor)
                and b.dtype == torch.bfloat16
                and b.dim() == 2
                and int(b.shape[0]) >= A.NCTX
                and int(b.shape[1]) == A.HID
                and b.is_contiguous()
                and int(b.data_ptr()) != 0
                for b in bufs
            )
            if ok:
                taps = [int(b.data_ptr()) for b in bufs]
        try:
            fv = drafter.runner.forward_vars
        except AttributeError:
            fv = None
        if fv:
            p = fv.get("positions")
            pg = _gpu_buffer(p)
            if (
                isinstance(pg, torch.Tensor)
                and pg.dtype == torch.int64
                and pg.is_contiguous()
                and pg.numel() >= A.NCTX
            ):
                pos = int(pg.data_ptr())
            try:
                wc_name = drafter._write_context.__name__
            except AttributeError:
                wc_name = ""
            if wc_name == "_write_window_state_context":
                s = fv.get("draft_ring_slots")
            else:
                s = fv.get("draft_ctx_slots") or fv.get("slot_mapping")
            sg = _gpu_buffer(s)
            if (
                isinstance(sg, torch.Tensor)
                and sg.dtype == torch.int64
                and sg.is_contiguous()
                and sg.numel() >= A.NCTX
            ):
                slot = int(sg.data_ptr())
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return [0] * A.NTAP, 0, 0
    return taps, pos, slot


# ---------------------------------------------------------------- the runner


class MuseDraftRunner:
    """The draft kernel of one TP rank, its buffers and its peers' arenas."""

    def __init__(
        self,
        draft,
        pack: DraftPack | None,
        *,
        group=None,
        rank=None,
        world=None,
        drafter=None,
    ) -> None:
        from atom.mono.runtime.consensus import bind_agreed
        from atom.mono.runtime.lifecycle import owned_peer_buffer

        if group is None or rank is None or world is None:
            from aiter.dist.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
                get_tp_group,
            )

            group = get_tp_group().cpu_group if group is None else group
            rank = get_tensor_model_parallel_rank() if rank is None else rank
            world = get_tensor_model_parallel_world_size() if world is None else world
        self.model, self.rank, self.world = draft, int(rank), int(world)
        self._drafter = drafter
        self.kernel = None
        self._frozen = None
        self._ctx_n_tensor_cache = None
        self._stage_direct_cache = None
        bind_agreed(lambda: self._bind(draft, pack), group)
        # collective: every rank allocated and agreed above
        self.peers, self._finalizer = owned_peer_buffer(
            self, A.ARENA_BYTES, group, self.rank, A.NRANK, self.device
        )
        bind_agreed(self._finish, group)

    # -- bind (rank-local; agreed by the caller)

    def _bind(self, draft, pack) -> None:
        from atom.models.muse_mono import hipmod

        if self.world != A.NRANK:
            raise MonoUnsupported(f"TP{self.world}; the kernel is TP{A.NRANK}")
        if pack is None:
            raise MonoUnsupported("the draft's weights were not packed at install")
        if pack.rank != self.rank:
            raise MonoUnsupported(
                f"weights packed for rank {pack.rank}, this is rank {self.rank}"
            )
        self.pack = pack
        self.fixed = bind_draft(draft)
        self.pools, self.page = pool_of(draft)
        self.embed = bind_embed(draft)
        if self.embed is not None:
            shard = self.embed["vocab_end"] - self.embed["vocab_start"]
            if self.embed["vocab_start"] // shard != self.rank:
                raise MonoUnsupported(
                    f"embed_tokens shard [{self.embed['vocab_start']}, {self.embed['vocab_end']}) "
                    f"is not rank {self.rank}'s of {A.NRANK}"
                )
        dev = pack.fc.device
        self.device = dev
        sources = hipmod.Sources.from_dir(CSRC, MAIN)
        entry = hipmod.EntryRequirement(
            threads=A.NTHR, kernarg_size=ctypes.sizeof(A.MdArgs)
        )
        kernels = hipmod.load_kernels(
            sources,
            {A.KERNEL: entry},
            name=CODE_NAME,
            rank=self.rank,
            resident={A.KERNEL: A.NCTA},
        )
        self.kernel = kernels[A.KERNEL]
        # device memory the kernel reads and writes across CTAs of other XCDs
        # Scratch buffers read and written across CTAs; initialized once at bind.

        self.scratch = torch.zeros(A.SCRATCH_BYTES, dtype=torch.uint8, device=dev)
        self.words = torch.zeros(NWORDS, dtype=torch.int32, device=dev)
        self.taps = torch.zeros((A.NCTX, A.FCK), dtype=torch.bfloat16, device=dev)
        # The block's [8][8192] embedding input (anchor + 7 noise rows), filled by the kernel from the arena
        self.emb = torch.zeros((A.T, A.HID), dtype=torch.bfloat16, device=dev)
        # context positions [0, 8), their slots [8, 16)
        self.meta = torch.zeros(2 * A.NCTX, dtype=torch.int64, device=dev)
        # the error block: pinned host memory the kernel writes before its trap
        self.err = torch.zeros(A.ERR_BYTES // 4, dtype=torch.int32).pin_memory()
        self.table = torch.zeros(
            A.NLAYER * ctypes.sizeof(A.MdLayer), dtype=torch.uint8, device=dev
        )
        self._write_table()

    def _finish(self) -> None:
        """After the handshake: the frozen part of the kernarg."""
        peers = [int(x) for x in self.peers.addresses.tolist()]
        if len(peers) != A.NRANK:
            raise MonoUnsupported(
                f"{len(peers)} peer arenas, the kernel reads {A.NRANK}"
            )
        f = self.fixed
        a = A.MdArgs()
        a.abi = A.ABI_VERSION
        a.rank = self.rank
        a.page = self.page
        a.window = f["window"]
        a.rope_max = f["rope_max"]
        a.eps = f["eps"]
        a.epoch = self.words.data_ptr() + 4 * EPOCH_WORD
        a.err = self.err.data_ptr()
        a.arena_local = self.peers.local
        for d, addr in enumerate(peers):
            a.arena_peer[d] = addr
        a.scratch = self.scratch.data_ptr()
        a.layers = self.table.data_ptr()
        a.w_fc = self.pack.fc.data_ptr()
        a.n_hidden = f["n_hidden"].data_ptr()
        a.n_final = f["n_final"].data_ptr()
        a.rope_cos = f["rope_cos"].data_ptr()
        a.rope_sin = f["rope_sin"].data_ptr()
        a.taps = self.taps.data_ptr()
        # The arena tail (embedding rows + reserved flags) is zero-initialized at
        # allocation; clear it explicitly too and drain it on the device before the CPU bind barrier
        self.peers.bytes[A.AR_EMB : A.ARENA_BYTES].zero_()
        torch.cuda.synchronize()
        # Vocab-shard embedding + direct input id pointer (old a.emb stays the fallback)
        self.fused_embed = self.embed is not None
        a.emb = self.emb.data_ptr()
        a.emb_ids = 0
        if self.embed is not None:
            a.emb_weight = self.embed["weight"].data_ptr()
            a.vocab_start = self.embed["vocab_start"]
            a.vocab_end = self.embed["vocab_end"]
            a.noise_id = self.embed["noise_id"]
        else:
            a.emb_weight = 0
            a.vocab_start = 0
            a.vocab_end = 0
            a.noise_id = 0
        # Target static tap / context pointers when known; stage() validates them each step
        self._tap_src, self._ctx_pos_src, self._ctx_slot_src = _static_source_ptrs(
            self._drafter
        )
        for i in range(A.NTAP):
            a.tap_ptr[i] = self._tap_src[i]
        self._tap_cur = list(self._tap_src)
        self._ctx_pos_cur = (
            self._ctx_pos_src if self._ctx_pos_src else self.meta.data_ptr()
        )
        self._ctx_slot_cur = (
            self._ctx_slot_src
            if self._ctx_slot_src
            else self.meta.data_ptr() + 8 * A.NCTX
        )
        self._staged_taps = None
        self._staged_pos = None
        self._staged_slots = None
        # No DraftGraph captured yet; once a capture runs backbone() records per-field bake modes
        self._graph_direct_taps = False
        self._graph_direct_pos = False
        self._graph_direct_slot = False
        a.ctx_pos = self._ctx_pos_cur
        a.ctx_slot = self._ctx_slot_cur
        a.ctx_n = self.words.data_ptr() + 4 * CTX_WORD
        self._frozen = a
        if self.rank == 0:
            logger.info(
                "%s direct keys at finish: taps=%d/5 pos=%s slot=%s",
                CODE_NAME,
                sum(1 for p in self._tap_src if p),
                self._ctx_pos_src != 0,
                self._ctx_slot_src != 0,
            )

    def _write_table(self) -> None:
        """The ``[NLAYER]`` ``MdLayer`` table: packed weights, norms, conv
        bases and the pool's two planes per layer (rewritten in place when a
        pool moves: ``check_pools``)."""
        recs = (A.MdLayer * A.NLAYER)()
        for rec, w, fx, (k, v) in zip(
            recs, self.pack.layers, self.fixed["layers"], self.pools
        ):
            rec.w_kpa, rec.w_qkv, rec.w_o = (
                w["kpa"].data_ptr(),
                w["qkv"].data_ptr(),
                w["o"].data_ptr(),
            )
            rec.w_kpm, rec.w_gu, rec.w_dn = (
                w["kpm"].data_ptr(),
                w["gu"].data_ptr(),
                w["dn"].data_ptr(),
            )
            rec.n_in, rec.n_post = fx["n_in"].data_ptr(), fx["n_post"].data_ptr()
            rec.n_q, rec.n_k = fx["n_q"].data_ptr(), fx["n_k"].data_ptr()
            rec.cb_attn, rec.cb_mlp = fx["cb_attn"].data_ptr(), fx["cb_mlp"].data_ptr()
            rec.k_cache, rec.v_cache = k.data_ptr(), v.data_ptr()
        host = torch.frombuffer(bytearray(bytes(recs)), dtype=torch.uint8)
        self.table.copy_(host)
        self._pool_ptrs = tuple((k.data_ptr(), v.data_ptr()) for k, v in self.pools)

    def refresh_embed(self, draft) -> None:
        """Re-read the vocab-shard embedding after a weight update (eager; a
        live graph re-captures on weight updates like every other baked pointer)."""
        info = bind_embed(draft)
        self.embed = info
        self.fused_embed = info is not None
        if self._frozen is None:
            return
        if info is not None:
            shard = info["vocab_end"] - info["vocab_start"]
            if info["vocab_start"] // shard != self.rank:
                raise MonoUnsupported(
                    f"embed_tokens shard [{info['vocab_start']}, {info['vocab_end']}) "
                    f"is not rank {self.rank}'s of {A.NRANK}"
                )
            self._frozen.emb_weight = info["weight"].data_ptr()
            self._frozen.vocab_start = info["vocab_start"]
            self._frozen.vocab_end = info["vocab_end"]
            self._frozen.noise_id = info["noise_id"]
        else:
            self._frozen.emb_weight = 0
            self._frozen.vocab_start = 0
            self._frozen.vocab_end = 0
            self._frozen.noise_id = 0

    def check_pools(self) -> None:
        """Rebind the layer table when the draft's pool planes moved (an
        eager call; a captured launch reads the table, so it follows)."""
        ptrs = tuple(
            (
                layer.self_attn.kv.k_cache.data_ptr(),
                layer.self_attn.kv.v_cache.data_ptr(),
            )
            for layer in self.model.layers
        )
        if ptrs != self._pool_ptrs:
            self.pools, page = pool_of(self.model)
            if page != self.page:
                raise MonoUnsupported(
                    f"the pool's entry span moved {self.page} -> {page}"
                )
            self._write_table()

    # -- per step

    def prepare(self, rows: int, *shape) -> bool:
        """A block of ``T`` rows is the one step this kernel takes."""
        return rows == A.T and not shape

    def ctx_n_tensor(self) -> torch.Tensor:
        """The staged-context count word as a 1-element int32 CUDA tensor view.

        Cache the view keyed on the words storage pointer/shape/stride/dtype so the unified step does not allocate a fresh slice view twice per step; any reallocation/mutation invalidates and rebuilds.
        """
        words = self.words
        cache = self._ctx_n_tensor_cache
        sig = (
            int(words.data_ptr()),
            words.dtype,
            tuple(words.shape),
            tuple(words.stride()),
        )
        if cache is not None and cache[0] is words and cache[1] == sig:
            return cache[2]
        view = words[CTX_WORD : CTX_WORD + 1]
        self._ctx_n_tensor_cache = (words, sig, view)
        return view

    def arm_ctx_n(self) -> None:
        """Arm the next launch to fold the staged context rows (``ctx_n`` = 8)."""
        self.ctx_n_tensor().fill_(A.NCTX)

    @staticmethod
    def _stage_tensor_sig(t):
        if not isinstance(t, torch.Tensor):
            return None
        return (
            True,
            int(t.data_ptr()),
            t.dtype,
            tuple(t.shape),
            tuple(t.stride()),
            bool(t.is_contiguous()),
        )

    def _stage_direct_key(self, taps, positions, slots):
        """O(1) guard over the 5 taps + context positions/slots + the static direct-pointer contract. Returns None for odd input."""
        if not (isinstance(taps, (list, tuple)) and len(taps) == A.NTAP):
            return None
        ts = self._stage_tensor_sig
        tap_sigs = tuple(ts(t) for t in taps)
        if any(sig is None for sig in tap_sigs):
            return None
        pos_sig = ts(positions)
        slot_sig = ts(slots)
        if pos_sig is None or slot_sig is None:
            return None
        if not all(sig[0] for sig in tap_sigs):
            return None
        if not pos_sig[0] or not slot_sig[0]:
            return None
        return (
            tap_sigs,
            pos_sig,
            slot_sig,
            tuple(int(x) for x in self._tap_src),
            int(self._ctx_pos_src),
            int(self._ctx_slot_src),
            bool(self._graph_direct_taps),
            bool(self._graph_direct_pos),
            bool(self._graph_direct_slot),
        )

    def stage(
        self,
        taps,
        positions: torch.Tensor,
        slots: torch.Tensor,
        *,
        arm_ctx_n: bool = True,
    ) -> bool:
        """One step's 8 context rows into the buffers the next launch reads, and that launch armed to write their KV (``ctx_n`` = 8).

        The 5 taps and the context positions/slots are used directly (zero copy) when they are contiguous bf16/int64 at the target's static pointers the launch was built with; any other layout/pointer falls back to copying into ``self.taps`` / ``self.meta``.

        The steady unified step repeats the same direct-pointer match every step. A cached match keyed on every tap's/context's pointer+dtype+shape+stride+contiguity and the static source pointers skips the per-tap validation loop; any mismatch clears the cache and runs the original validate/copy/reject path below unchanged.

        Returns False (without touching any state or copying) when a field was baked as a direct pointer into a recorded DraftGraph and this step's source does not match that pointer: the caller must write the context rows the stock way and leave ``ctx_n`` disarmed.
        """
        ckey = self._stage_direct_key(taps, positions, slots)
        cache = self._stage_direct_cache
        if ckey is not None and cache is not None and cache == ckey:
            self._tap_cur = list(self._tap_src)
            self._staged_taps = [t for t in taps]
            self._ctx_pos_cur = self._ctx_pos_src
            self._staged_pos = positions.reshape(-1)
            self._ctx_slot_cur = self._ctx_slot_src
            self._staged_slots = slots.reshape(-1)
            if arm_ctx_n:
                self.arm_ctx_n()
            return True
        if cache is not None:
            self._stage_direct_cache = None
        ok_taps = isinstance(taps, (list, tuple)) and len(taps) == A.NTAP
        if ok_taps:
            for t in taps:
                if not (
                    isinstance(t, torch.Tensor)
                    and t.dtype == torch.bfloat16
                    and t.dim() == 2
                    and int(t.shape[0]) == A.NCTX
                    and int(t.shape[1]) == A.HID
                    and t.is_contiguous()
                ):
                    ok_taps = False
                    break
        match_taps = (
            ok_taps
            and self._tap_src[0] != 0
            and all(int(t.data_ptr()) != 0 for t in taps)
            and tuple(int(t.data_ptr()) for t in taps) == tuple(self._tap_src)
        )
        ok_pos = (
            isinstance(positions, torch.Tensor)
            and positions.dtype == torch.int64
            and positions.is_contiguous()
            and positions.numel() == A.NCTX
        )
        match_pos = (
            ok_pos
            and self._ctx_pos_src != 0
            and int(positions.data_ptr()) == self._ctx_pos_src
        )
        ok_slot = (
            isinstance(slots, torch.Tensor)
            and slots.dtype == torch.int64
            and slots.is_contiguous()
            and slots.numel() == A.NCTX
        )
        match_slot = (
            ok_slot
            and self._ctx_slot_src != 0
            and int(slots.data_ptr()) == self._ctx_slot_src
        )
        # A recorded graph reads the pointers baked at capture; never silently switch it to
        # self.taps/self.meta. Refuse the stage so dispatch takes the stock-write, ctx_n=0 path.
        if (
            (self._graph_direct_taps and not match_taps)
            or (self._graph_direct_pos and not match_pos)
            or (self._graph_direct_slot and not match_slot)
        ):
            return False
        if match_taps:
            self._tap_cur = list(self._tap_src)
            self._staged_taps = [t for t in taps]
        else:
            torch.cat(tuple(taps), dim=-1, out=self.taps)
            self._tap_cur = [0] * A.NTAP
            self._staged_taps = None
        if match_pos:
            self._ctx_pos_cur = self._ctx_pos_src
            self._staged_pos = positions.reshape(-1)
        else:
            self.meta[: A.NCTX].copy_(positions.reshape(-1))
            self._ctx_pos_cur = self.meta.data_ptr()
            self._staged_pos = None
        if match_slot:
            self._ctx_slot_cur = self._ctx_slot_src
            self._staged_slots = slots.reshape(-1)
        else:
            self.meta[A.NCTX :].copy_(slots.reshape(-1))
            self._ctx_slot_cur = self.meta.data_ptr() + 8 * A.NCTX
            self._staged_slots = None
        if arm_ctx_n:
            self.arm_ctx_n()
        if match_taps and match_pos and match_slot and ckey is not None:
            self._stage_direct_cache = ckey
        return True

    def staged(self):
        """The staged rows as the stock ``write_context_kv`` takes them:
        ``([taps], positions, slots)``, from the source tensors when zero-copied."""
        taps = self._staged_taps if self._staged_taps is not None else [self.taps]
        pos = self._staged_pos if self._staged_pos is not None else self.meta[: A.NCTX]
        sl = (
            self._staged_slots
            if self._staged_slots is not None
            else self.meta[A.NCTX :]
        )
        return taps, pos, sl

    def disarm(self) -> None:
        """The staged rows are no launch's to write (written another way)."""
        self.ctx_n_tensor().zero_()

    def prepare_step_for_graph(self) -> bool:
        """Whether a unified outer-graph replay can consume the context rows staged by the last ``stage`` call. The captured draft kernel bakes the static source pointers (``_tap_src`` / ``_ctx_pos_src`` / ``_ctx_slot_src``) with the vocab-parallel embedded input path; the step's staged rows must be direct-pointer matches with no copy fallback, or the replay would read stale buffers. Host metadata only; never launches or copies."""
        if not self.fused_embed:
            return False
        if not (
            self._graph_direct_taps
            and self._graph_direct_pos
            and self._graph_direct_slot
        ):
            return False
        if not (
            all(int(p) != 0 for p in self._tap_src)
            and int(self._ctx_pos_src) != 0
            and int(self._ctx_slot_src) != 0
        ):
            return False
        if tuple(int(p) for p in self._tap_cur) != tuple(int(p) for p in self._tap_src):
            return False
        if int(self._ctx_pos_cur) != int(self._ctx_pos_src):
            return False
        if int(self._ctx_slot_cur) != int(self._ctx_slot_src):
            return False
        return not (
            self._staged_taps is None
            or self._staged_pos is None
            or self._staged_slots is None
        )

    def backbone(
        self, emb: torch.Tensor, positions, slots, ctx_lens, block_tables
    ) -> torch.Tensor:
        """One launch -> ``final_norm``'s output [8, 8192] bf16.

        ``emb`` is either the staged anchor-id tensor (int32 [1]: the kernel reads both embedding rows itself) or the [8, 8192] bf16 embedding (fallback). ``positions`` / ``slots`` int64 [8], ``ctx_lens`` int32 [>= 1], ``block_tables`` int32 [>= 1, W] (row 0 read): the block's own metadata, read at launch.
        """
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # The graph bakes the pre-resolved static pointers whenever available, independent of
            # any earlier eager fallback's _tap_cur/_ctx_*_cur; stage() then refuses (stock write +
            # ctx_n=0) on any pointer mismatch instead of letting the replayed graph read stale data.
            self._graph_direct_taps = all(int(x) != 0 for x in self._tap_src)
            self._graph_direct_pos = self._ctx_pos_src != 0
            self._graph_direct_slot = self._ctx_slot_src != 0
            self._tap_cur = (
                list(self._tap_src) if self._graph_direct_taps else [0] * A.NTAP
            )
            self._ctx_pos_cur = (
                self._ctx_pos_src if self._graph_direct_pos else self.meta.data_ptr()
            )
            self._ctx_slot_cur = (
                self._ctx_slot_src
                if self._graph_direct_slot
                else self.meta.data_ptr() + 8 * A.NCTX
            )
        ids = isinstance(emb, torch.Tensor) and emb.dtype == torch.int32
        if ids:
            if not (self.fused_embed and emb.numel() == 1 and emb.is_contiguous()):
                raise MonoUnsupported(
                    "an int32 block anchor needs the bound vocab-parallel embedding"
                )
            dev = emb.device
        else:
            dev = emb.device
        out = torch.empty((A.T, A.HID), dtype=torch.bfloat16, device=dev)
        a = A.MdArgs.from_buffer_copy(self._frozen)
        if ids:
            a.emb = self.emb.data_ptr()
            a.emb_ids = emb.data_ptr()
        else:
            a.emb = emb.data_ptr()
            a.emb_ids = 0
            a.emb_weight = 0
        if self._tap_cur[0] != 0:
            for i in range(A.NTAP):
                a.tap_ptr[i] = self._tap_cur[i]
        else:
            a.tap_ptr[0] = 0
            a.taps = self.taps.data_ptr()
        a.ctx_pos = self._ctx_pos_cur
        a.ctx_slot = self._ctx_slot_cur
        a.blk_pos = positions.data_ptr()
        a.blk_slot = slots.data_ptr()
        a.ctx_len = ctx_lens.data_ptr()
        a.blk_table = block_tables.data_ptr()
        a.out = out.data_ptr()
        self.kernel.launch(a, A.NCTA, A.NTHR)
        return out

    def errors(self) -> list[dict]:
        """The error records the kernel left (``abi.error_records``)."""
        return A.error_records(self.err.tolist())
