# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One TP rank's Muse-Spark-Open DFlash2 draft block as one resident launch
(``k_muse_draft``).

``DraftPack`` (``draft/weights.py``) is this rank's share of the draft's
weights in the kernel's layout, packed once at install before the memory
profile. ``MuseDraftRunner`` is created by the wrapper
(``dispatch.MonoDraftModel``) on the first routed block outside a capture:
it checks the loaded draft and its pool, builds the kernel, opens the peer
arenas (collective); ``stage`` stages one step's 8 context rows and arms the
next launch to write their KV, ``backbone`` launches the block. A draft or
pool the kernel does not compute is refused (``MonoUnsupported``), agreed
over the TP group.
"""

from __future__ import annotations

import ctypes
import logging

import torch

from atom.models.muse_spark.mono.draft import abi as draft_abi
from atom.models.muse_spark.mono.draft.weights import (
    DraftPack,
    bind_draft,
    bind_embed,
    pool_of,
)
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

CODE_NAME = "muse_draft"
# the device words (int32): the epoch at [EPOCH_WORD], the staged context row
# count at [CTX_WORD] (128 B apart)
EPOCH_WORD, CTX_WORD, NWORDS = 0, 32, 128


# ---------------------------------------------------------------- static source pointers


def _gpu_tensor(buffer):
    return None if buffer is None else buffer.gpu


def _static_source_ptrs(drafter):
    """(tap_ptrs[5], ctx_pos_ptr, ctx_slot_ptr) of the target's persistent buffers when drafter is available, else zeros (copy fallback). These are the pointers a draft graph capture bakes; ``stage`` validates each step against them and copies into the runner's own buffers on any mismatch."""
    taps = [0] * draft_abi.NTAP
    pos = slot = 0
    if drafter is None:
        return taps, pos, slot
    from atom.spec_decode.drafter import aux_blocks

    owner = drafter.runner.attn_metadata_builder.state_owner
    uses_window_state = owner is not None and owner.has_pool
    if drafter.captures_aux:
        bufs = aux_blocks(drafter)
        if len(bufs) == draft_abi.NTAP and all(
            isinstance(b, torch.Tensor)
            and b.dtype == torch.bfloat16
            and b.dim() == 2
            and int(b.shape[0]) >= draft_abi.NCTX
            and int(b.shape[1]) == draft_abi.HID
            and b.is_contiguous()
            and int(b.data_ptr()) != 0
            for b in bufs
        ):
            taps = [int(b.data_ptr()) for b in bufs]
    forward_vars = drafter.runner.forward_vars
    pg = _gpu_tensor(forward_vars.get("positions"))
    if (
        isinstance(pg, torch.Tensor)
        and pg.dtype == torch.int64
        and pg.is_contiguous()
        and pg.numel() >= draft_abi.NCTX
    ):
        pos = int(pg.data_ptr())
    if uses_window_state:
        slot_var = forward_vars.get("draft_ring_slots")
    else:
        slot_var = forward_vars.get("draft_ctx_slots") or forward_vars.get(
            "slot_mapping"
        )
    sg = _gpu_tensor(slot_var)
    if (
        isinstance(sg, torch.Tensor)
        and sg.dtype == torch.int64
        and sg.is_contiguous()
        and sg.numel() >= draft_abi.NCTX
    ):
        slot = int(sg.data_ptr())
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
            self, draft_abi.ARENA_BYTES, group, self.rank, draft_abi.NRANK, self.device
        )
        bind_agreed(self._finish, group)

    # -- bind (rank-local; agreed by the caller)

    def _bind(self, draft, pack) -> None:
        from atom.models.muse_spark.mono import hipmod

        if self.world != draft_abi.NRANK:
            raise MonoUnsupported(f"TP{self.world}; the kernel is TP{draft_abi.NRANK}")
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
                    f"is not rank {self.rank}'s of {draft_abi.NRANK}"
                )
        dev = pack.fc.device
        self.device = dev
        entry = hipmod.EntryRequirement(
            threads=draft_abi.NTHR, kernarg_size=ctypes.sizeof(draft_abi.MdArgs)
        )
        kernels = hipmod.load_kernels(
            CODE_NAME,
            {draft_abi.KERNEL: entry},
            resident={draft_abi.KERNEL: draft_abi.NCTA},
        )
        self.kernel = kernels[draft_abi.KERNEL]
        # device memory the kernel reads and writes across CTAs of other XCDs
        # Scratch buffers read and written across CTAs; initialized once at bind.

        self.scratch = torch.zeros(
            draft_abi.SCRATCH_BYTES, dtype=torch.uint8, device=dev
        )
        self.words = torch.zeros(NWORDS, dtype=torch.int32, device=dev)
        self.taps = torch.zeros(
            (draft_abi.NCTX, draft_abi.FCK), dtype=torch.bfloat16, device=dev
        )
        # The block's [8][8192] embedding input (anchor + 7 noise rows), filled by the kernel from the arena
        self.emb = torch.zeros(
            (draft_abi.T, draft_abi.HID), dtype=torch.bfloat16, device=dev
        )
        # context positions [0, 8), their slots [8, 16)
        self.meta = torch.zeros(2 * draft_abi.NCTX, dtype=torch.int64, device=dev)
        # the error block: pinned host memory the kernel writes before its trap
        self.err = torch.zeros(draft_abi.ERR_BYTES // 4, dtype=torch.int32).pin_memory()
        self.table = torch.zeros(
            draft_abi.NLAYER * ctypes.sizeof(draft_abi.MdLayer),
            dtype=torch.uint8,
            device=dev,
        )
        self._write_table()

    def _finish(self) -> None:
        """After the handshake: the frozen part of the kernarg."""
        peers = [int(x) for x in self.peers.addresses.tolist()]
        if len(peers) != draft_abi.NRANK:
            raise MonoUnsupported(
                f"{len(peers)} peer arenas, the kernel reads {draft_abi.NRANK}"
            )
        f = self.fixed
        a = draft_abi.MdArgs()
        a.abi = draft_abi.ABI_VERSION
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
        self.peers.bytes[draft_abi.AR_EMB : draft_abi.ARENA_BYTES].zero_()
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
        for i in range(draft_abi.NTAP):
            a.tap_ptr[i] = self._tap_src[i]
        self._tap_cur = list(self._tap_src)
        self._ctx_pos_cur = (
            self._ctx_pos_src if self._ctx_pos_src else self.meta.data_ptr()
        )
        self._ctx_slot_cur = (
            self._ctx_slot_src
            if self._ctx_slot_src
            else self.meta.data_ptr() + 8 * draft_abi.NCTX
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
        """The ``[NLAYER]`` ``MdLayer`` table: packed weights, norms, conv bases and per-layer pools."""
        recs = (draft_abi.MdLayer * draft_abi.NLAYER)()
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
        """Re-read the vocab-shard embedding after a weight update (eager; a live graph re-captures on weight updates)."""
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
                    f"is not rank {self.rank}'s of {draft_abi.NRANK}"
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
        """Rebind the layer table when the draft's pool planes moved."""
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

    @property
    def context_pos_ptr(self) -> int:
        return int(self._ctx_pos_src)

    @property
    def context_slot_ptr(self) -> int:
        return int(self._ctx_slot_src)

    @property
    def tap_src_ptrs(self) -> tuple[int, ...]:
        return tuple(int(p) for p in self._tap_src)

    @property
    def graph_direct_baked(self) -> bool:
        """Whether a recorded DraftGraph baked all three direct source pointer fields."""
        return bool(
            self._graph_direct_taps
            and self._graph_direct_pos
            and self._graph_direct_slot
        )

    # -- per step

    def prepare(self, rows: int, *shape) -> bool:
        """A block of ``T`` rows is the one step this kernel takes."""
        return rows == draft_abi.T and not shape

    def ctx_n_tensor(self) -> torch.Tensor:
        """The staged-context count word as a 1-element int32 CUDA tensor view (cached on the words storage signature)."""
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
        self.ctx_n_tensor().fill_(draft_abi.NCTX)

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
        if not (isinstance(taps, (list, tuple)) and len(taps) == draft_abi.NTAP):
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

        The 5 taps and context positions/slots are used directly (zero copy) when they are contiguous bf16/int64 at the target's static pointers; otherwise they are copied into ``self.taps`` / ``self.meta``. A cached direct-pointer match skips revalidation on the steady unified step. Returns False (without touching state) when a recorded DraftGraph baked a direct pointer that this step's source does not match: the caller writes the rows the stock way and leaves ``ctx_n`` disarmed.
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
        ok_taps = isinstance(taps, (list, tuple)) and len(taps) == draft_abi.NTAP
        if ok_taps:
            for t in taps:
                if not (
                    isinstance(t, torch.Tensor)
                    and t.dtype == torch.bfloat16
                    and t.dim() == 2
                    and int(t.shape[0]) == draft_abi.NCTX
                    and int(t.shape[1]) == draft_abi.HID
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
            and positions.numel() == draft_abi.NCTX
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
            and slots.numel() == draft_abi.NCTX
        )
        match_slot = (
            ok_slot
            and self._ctx_slot_src != 0
            and int(slots.data_ptr()) == self._ctx_slot_src
        )
        # A recorded graph reads the pointers baked at capture; refuse the stage so dispatch takes the stock-write path.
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
            self._tap_cur = [0] * draft_abi.NTAP
            self._staged_taps = None
        if match_pos:
            self._ctx_pos_cur = self._ctx_pos_src
            self._staged_pos = positions.reshape(-1)
        else:
            self.meta[: draft_abi.NCTX].copy_(positions.reshape(-1))
            self._ctx_pos_cur = self.meta.data_ptr()
            self._staged_pos = None
        if match_slot:
            self._ctx_slot_cur = self._ctx_slot_src
            self._staged_slots = slots.reshape(-1)
        else:
            self.meta[draft_abi.NCTX :].copy_(slots.reshape(-1))
            self._ctx_slot_cur = self.meta.data_ptr() + 8 * draft_abi.NCTX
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
        pos = (
            self._staged_pos
            if self._staged_pos is not None
            else self.meta[: draft_abi.NCTX]
        )
        sl = (
            self._staged_slots
            if self._staged_slots is not None
            else self.meta[draft_abi.NCTX :]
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
        """One launch -> ``final_norm``'s output [8, 8192] bf16. ``emb`` is the int32 [1] anchor-id tensor (the kernel reads both embedding rows) or the [8, 8192] bf16 embedding; ``positions`` / ``slots`` int64 [8], ``ctx_lens`` int32 [>= 1], ``block_tables`` int32 [>= 1, W]."""
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # The graph bakes the pre-resolved static pointers whenever available; stage() refuses on any mismatch.
            self._graph_direct_taps = all(int(x) != 0 for x in self._tap_src)
            self._graph_direct_pos = self._ctx_pos_src != 0
            self._graph_direct_slot = self._ctx_slot_src != 0
            self._tap_cur = (
                list(self._tap_src) if self._graph_direct_taps else [0] * draft_abi.NTAP
            )
            self._ctx_pos_cur = (
                self._ctx_pos_src if self._graph_direct_pos else self.meta.data_ptr()
            )
            self._ctx_slot_cur = (
                self._ctx_slot_src
                if self._graph_direct_slot
                else self.meta.data_ptr() + 8 * draft_abi.NCTX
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
        out = torch.empty(
            (draft_abi.T, draft_abi.HID), dtype=torch.bfloat16, device=dev
        )
        a = draft_abi.MdArgs.from_buffer_copy(self._frozen)
        if ids:
            a.emb = self.emb.data_ptr()
            a.emb_ids = emb.data_ptr()
        else:
            a.emb = emb.data_ptr()
            a.emb_ids = 0
            a.emb_weight = 0
        if self._tap_cur[0] != 0:
            for i in range(draft_abi.NTAP):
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
        self.kernel.launch(a, draft_abi.NCTA, draft_abi.NTHR)
        return out

    def errors(self) -> list[dict]:
        """The error records the kernel left (``abi.error_records``)."""
        return draft_abi.error_records(self.err.tolist())
