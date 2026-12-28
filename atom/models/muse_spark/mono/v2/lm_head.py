# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fused TP8 LM head, greedy argmax and 8-rank spec-status reduce (k_muse_lm_head)."""

from __future__ import annotations

import ctypes
import logging
import weakref
from typing import NamedTuple

import torch

from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.verify_head import VerifyHead, _verify_alone_reads_logits
from atom.models.muse_spark.mono import hipmod
from atom.models.muse_spark.mono.config import ROWS
from atom.models.muse_spark.mono.runner import tp_group
from atom.models.muse_spark.mono.v2 import lm_head_abi as abi
from atom.models.muse_spark.mono.v2.rings import (
    RING_TIMEOUT_S,
    SC_MAP_SEQ,
    MappedHostRings,
)
from atom.models.muse_spark.mono.v2.runner import _pack_rows
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.sampling_params import is_greedy
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")
# _muse_next_id_kernel is a scalar program (one request): one warp covers it.
NEXT_ID_NUM_WARPS = 1


class MuseVerifyOutput(NamedTuple):
    """A verify step's outputs: token ids, spec status and the static next ids."""

    token_ids: torch.Tensor
    spec_status: torch.Tensor
    next_token_ids: torch.Tensor | None = None


def _verifier_batch_size(verifier) -> int:
    return int(verifier.batch_size)


def _verifier_num_tokens_per_req(verifier) -> int:
    return int(verifier.num_tokens_per_req)


def next_ids_buffer(head, verifier) -> torch.Tensor:
    """The head-owned int32 next-id buffer of ``verifier`` (module helper)."""
    return head.next_ids_buffer(verifier)


class MuseV2VerifyHead(VerifyHead):
    """Drop-in wrapper around ATOM's ArgmaxVerifyHead that runs k_muse_lm_head on bs=1, q=8 greedy steps."""

    supports_lm_head_graph = False
    scheduled_rows_only = True

    def __init__(self, fallback, max_num_tokens: int | None = None) -> None:
        self._fallback = fallback
        # MuseV2VerifyHead serves greedy steps only; non-greedy steps fall back.
        self.samples = False
        self.ids_agree = fallback.ids_agree
        self.lm_head = fallback.lm_head
        self.verifiers = fallback.verifiers
        if max_num_tokens is not None and self.verifiers is not None:
            self.verifiers.prepare(int(max_num_tokens))
        self.input_ids = fallback.input_ids
        self.row_ids = fallback.picked_ids

        group = tp_group()
        self.rank = int(group.rank_in_group)
        self.tp = int(group.world_size)
        w = self.lm_head.weight

        def _validate_and_load():
            if self.tp != 8 or w.dtype != torch.bfloat16 or w.shape[1] != 8192:
                raise MonoUnsupported(
                    f"k_muse_lm_head unsupported shape {tuple(w.shape)} tp={self.tp}"
                )
            ntiles = (int(w.shape[0]) + 15) // 16
            if ntiles > 1536 + abi.NCTA:
                raise MonoUnsupported(
                    f"k_muse_lm_head unsupported tile count {ntiles} "
                    f"(vocab_shard={int(w.shape[0])})"
                )
            req = hipmod.EntryRequirement
            entry = req(abi.NTHR, ctypes.sizeof(abi.LmHeadArgs))
            pub_entry = req(abi.PUB_NTHR, ctypes.sizeof(abi.PubVerifyArgs))
            verify_pub_entry = req(abi.PUB_NTHR, ctypes.sizeof(abi.VerifyAndPubArgs))
            lm_verify_pub_entry = req(abi.NTHR, ctypes.sizeof(abi.LmHeadVerifyPubArgs))
            kernels = hipmod.load_kernels(
                abi.KERNEL_NAME,
                {
                    abi.KERNEL_ENTRY: entry,
                    abi.KERNEL_ENTRY_TOPK16: entry,
                    abi.KERNEL_ENTRY_PUB: pub_entry,
                    abi.KERNEL_ENTRY_VERIFY_PUB: verify_pub_entry,
                    abi.KERNEL_ENTRY_LM_VERIFY_PUB: lm_verify_pub_entry,
                },
                resident={
                    abi.KERNEL_ENTRY: abi.NCTA,
                    abi.KERNEL_ENTRY_TOPK16: abi.NCTA,
                    abi.KERNEL_ENTRY_LM_VERIFY_PUB: abi.NCTA,
                },
            )
            return ntiles, kernels

        self.ntiles, kernels = bind_agreed(_validate_and_load, group.cpu_group)
        self.device = w.device
        self.vocab_shard = int(w.shape[0])
        pad_rows = self.ntiles * 16 - self.vocab_shard
        if pad_rows > 0:
            wp = torch.zeros(
                (self.ntiles * 16, 8192), dtype=torch.bfloat16, device=self.device
            )
            wp[: self.vocab_shard].copy_(w)
        else:
            wp = w
        self._packed_w = _pack_rows(wp)
        self.scratch = torch.zeros(
            abi.SCRATCH_BYTES, dtype=torch.uint8, device=self.device
        )
        self.kernel = kernels[abi.KERNEL_ENTRY]
        self.kernel_topk16 = kernels[abi.KERNEL_ENTRY_TOPK16]
        self.kernel_pub = kernels[abi.KERNEL_ENTRY_PUB]
        self.kernel_verify_pub = kernels[abi.KERNEL_ENTRY_VERIFY_PUB]
        self.kernel_lm_head_verify_pub = kernels[abi.KERNEL_ENTRY_LM_VERIFY_PUB]
        self._verify_pub_args = None
        self._verify_pub_verifier = None
        self._fused_pub_args = None
        self._fused_pub_verifier = None
        self.peers, self._finalizer = owned_peer_buffer(
            self, abi.ARENA_BYTES, group.cpu_group, self.rank, 8, self.device
        )
        self.peers.bytes[: abi.EPOCH_OFF].fill_(0xFF)
        self.peers.bytes[
            abi.TOPK16_ARENA_OFF : abi.TOPK16_ARENA_OFF + abi.TOPK16_ARENA_DATA_BYTES
        ].fill_(0xFF)
        torch.cuda.synchronize()
        bind_agreed(lambda: None, group.cpu_group)

        # Mapped coherent host rings: every rank maps them or construction fails.
        self._pub_seq = 0
        self._last_pub_seq = None
        self._zero_sdma_draft_arm = False
        self._zero_sdma_rings = None
        self._zero_sdma_enabled = False
        self._zero_sdma_finalizer = None
        self._next_ids_bufs: dict[int, torch.Tensor] = {}
        if (
            self.verifiers is not None
            and _verifier_num_tokens_per_req(self.verifiers) == ROWS
        ):
            rings = MappedHostRings(timeout=RING_TIMEOUT_S)
            self._zero_sdma_rings = rings
            self._zero_sdma_enabled = True
            self._zero_sdma_finalizer = weakref.finalize(self, rings.close)
            self._zero_sdma_finalizer.atexit = False
        self._pub_args = abi.PubVerifyArgs()
        rings = self._zero_sdma_rings
        draft_ring = rings.draft_ring if rings is not None else 0

        self._tk_vals = torch.empty((7, 16), dtype=torch.float32, device=self.device)
        self._tk_ids = torch.empty((7, 16), dtype=torch.int64, device=self.device)
        self._tk_drafts = torch.empty(
            (1, abi.WALK_T), dtype=torch.int64, device=self.device
        )
        self._proj_packed = None
        self._proj_src = None
        self._args = self._make_lm_head_args(self.row_ids.data_ptr(), 0, 0, 0)
        self._tk_walk_args = self._make_lm_head_args(
            self._tk_ids.data_ptr(),
            self._tk_vals.data_ptr(),
            self._tk_drafts.data_ptr(),
            draft_ring,
        )
        if self.rank == 0:
            logger.info(
                "MuseV2VerifyHead bound: k_muse_lm_head + k_muse_lm_head_topk16 "
                "[%d->%d, 8192] TP8 (%d tiles); fused lm-head + verify-pub "
                "enabled (k_muse_lm_head_and_verify_pub, %d B)",
                self.vocab_shard,
                self.ntiles * 16,
                self.ntiles,
                ctypes.sizeof(abi.LmHeadVerifyPubArgs),
            )

    def _make_lm_head_args(
        self, out_ids: int, out_vals: int, draft_ids: int, pad1: int
    ) -> abi.LmHeadArgs:
        return abi.LmHeadArgs(
            rank=self.rank,
            nrank=8,
            vocab_shard=self.vocab_shard,
            ntiles=self.ntiles,
            weight=self._packed_w.data_ptr(),
            hidden=0,
            out_ids=out_ids,
            scratch=self.scratch.data_ptr(),
            arena_local=self.peers.local,
            arena_peer=(ctypes.c_uint64 * 8)(
                *(int(x) for x in self.peers.addresses.tolist())
            ),
            out_vals=out_vals,
            proj_weight=0,
            pred_cb=0,
            succ_cb=0,
            anchor_ids=0,
            draft_ids=draft_ids,
            mult=1.0,
            softcap=0.0,
            vocab_size=0,
            pad0=0,
            pad1=pad1,
        )

    def packed_proj(self, weight: torch.Tensor) -> torch.Tensor:
        if self._proj_src is not weight:
            self._proj_packed = _pack_rows(weight.detach().contiguous())
            self._proj_src = weight
        return self._proj_packed

    def run_topk16_walk(
        self,
        hidden: torch.Tensor,
        anchor_ids: torch.Tensor,
        selector,
        mult: float,
        softcap,
    ):
        """Optional fused tail: k_muse_lm_head_topk16 + hidden_projection + transform_logits + candidate_walk.

        Returns draft token ids [1, 7] int64 on success, or None when the inputs do not match the fused kernel contract (the caller then keeps the existing sharded_topk + greedy_path_fused path). ``anchor_ids`` may be int64 or int32.
        ``selector`` is the MuseSparkDFlash2 CandidateSelector (hidden_projection without bias, predecessor_codebook, successor_codebook; T=7, K=16, R=256, B=1).
        """
        if (
            not hidden.is_contiguous()
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (abi.WALK_T, 8192)
            or anchor_ids.dtype not in (torch.int64, torch.int32)
            or not anchor_ids.is_contiguous()
            or anchor_ids.device != hidden.device
            or anchor_ids.numel() != 1
        ):
            return None
        hproj = selector.hidden_projection
        pred_cb = selector.predecessor_codebook
        succ_cb = selector.successor_codebook
        if (
            hproj.bias is not None
            or tuple(hproj.weight.shape) != (abi.WALK_R, 8192)
            or hproj.weight.dtype != torch.bfloat16
            or not hproj.weight.is_contiguous()
            or hproj.weight.device != hidden.device
            or any(
                t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device != hidden.device
                for t in (pred_cb, succ_cb)
            )
            or pred_cb.dim() != 2
            or succ_cb.dim() != 2
            or pred_cb.shape[1] != abi.WALK_R
            or tuple(succ_cb.shape) != (pred_cb.shape[0], abi.WALK_R)
            or int(succ_cb.shape[0]) < self.tp * self.vocab_shard
            or int(selector.top_k) != abi.WALK_K
        ):
            return None
        packed_proj = self.packed_proj(hproj.weight)
        cap = 0.0 if softcap is None else float(softcap)
        self._tk_walk_args.hidden = hidden.data_ptr()
        self._tk_walk_args.anchor_ids = int(anchor_ids.data_ptr())
        self._tk_walk_args.pad0 = 1 if anchor_ids.dtype == torch.int32 else 0
        self._tk_walk_args.proj_weight = int(packed_proj.data_ptr())
        self._tk_walk_args.pred_cb = int(pred_cb.data_ptr())
        self._tk_walk_args.succ_cb = int(succ_cb.data_ptr())
        self._tk_walk_args.draft_ids = int(self._tk_drafts.data_ptr())
        self._tk_walk_args.mult = float(mult)
        self._tk_walk_args.softcap = cap
        self._tk_walk_args.vocab_size = int(succ_cb.shape[0])
        self.kernel_topk16.launch(
            self._tk_walk_args,
            (abi.NCTA, 1, 1),
            (abi.NTHR, 1, 1),
            stream=torch.cuda.current_stream().cuda_stream,
        )
        return self._tk_drafts

    def picks(self, rows: int) -> bool:
        return self._fallback.picks(rows)

    def draws_top_p(self, rows: int) -> bool:
        return bool(self._fallback.samples_top_p(rows))

    def samples_top_p(self, rows: int) -> bool:
        return self.draws_top_p(rows)

    def samples_step(self, batch, spec, rows: int) -> bool:
        if not self.samples:
            if spec is None or has_constraints(batch):
                return False
            if not _verify_alone_reads_logits(batch, spec):
                return False
            bs = batch.total_seqs_num
            if not is_greedy(batch.temperatures[:bs]).all():
                return False
            noise = batch.needs_independent_noise
            return not (noise is not None and noise.any())
        return self._fallback.samples_step(batch, spec, rows)

    def verify(self, rows: int):
        return self._fallback.verify(rows)

    @property
    def last_pub_seq(self):
        return self._last_pub_seq

    def clear_last_pub_seq(self) -> None:
        """Clear the last mapped-host verify publish seq."""
        self._last_pub_seq = None

    @property
    def pub_seq(self) -> int:
        return self._pub_seq

    @property
    def mapped_rings(self):
        return self._zero_sdma_rings

    @property
    def mapped_rings_enabled(self) -> bool:
        return self._zero_sdma_enabled

    @mapped_rings_enabled.setter
    def mapped_rings_enabled(self, enabled: bool) -> None:
        self._zero_sdma_enabled = bool(enabled)

    @property
    def draft_tokens_buffer(self) -> torch.Tensor:
        return self._tk_drafts

    def arm_draft_ring_publish(self, enabled: bool) -> None:
        """Set the arm flag carried by the next mapped-ring verify publish."""
        self._zero_sdma_draft_arm = bool(enabled)

    def next_ids_buffer(self, verifier) -> torch.Tensor:
        """This head's int32 next-id buffer for ``verifier`` ([batch_size]), owned here (never attached to the verifier)."""
        key = id(verifier)
        batch_size = _verifier_batch_size(verifier)
        buf = self._next_ids_bufs.get(key)
        if (
            buf is None
            or buf.dtype != torch.int32
            or int(buf.shape[0]) < batch_size
            or buf.device != verifier.out.device
        ):
            buf = torch.zeros(batch_size, dtype=torch.int32, device=verifier.out.device)
            self._next_ids_bufs[key] = buf
        return buf

    def mapped_draft_seq(self, draft_token):
        """seq for this step's mapped draft entry, or None when the static draft buffer was not produced by the fused walk."""
        if not self._zero_sdma_enabled or self._zero_sdma_rings is None:
            return None
        seq = self._last_pub_seq
        if seq is None or draft_token is None:
            return None
        try:
            if int(draft_token.data_ptr()) != int(self._tk_drafts.data_ptr()):
                return None
        except (AttributeError, RuntimeError, TypeError):
            return None
        return int(seq)

    def fused_verify_pub_ready(self, rows: int, verifier, input_ids) -> bool:
        """Whether the fused 1-CTA verify+pub kernel can stand in for the separate verify and publish launches (only requests == 1, num_tokens_per_req == ROWS; else verify() without a mapped publish)."""
        if self.kernel_verify_pub is None or not self._zero_sdma_enabled:
            return False
        rings = self._zero_sdma_rings
        if rings is None or rings.closed or not rings.verify_ring:
            return False
        if rows != ROWS or verifier is None:
            return False
        try:
            if (
                _verifier_batch_size(verifier) != 1
                or _verifier_num_tokens_per_req(verifier) != ROWS
            ):
                return False
            next_ids = self.next_ids_buffer(verifier)
            out, spec, launches = verifier.out, verifier.spec_status, verifier.launches
            cond = verifier.cond_rates
            if launches is None:
                return False
            if not all(t.dtype == torch.int32 for t in (out, spec, next_ids)) or (
                launches.dtype != torch.int64
            ):
                return False
            if (
                tuple(out.shape) != (1, ROWS)
                or tuple(spec.shape) != (3, 1)
                or tuple(next_ids.shape) != (1,)
                or int(launches.numel()) < 2
                or not all(t.is_contiguous() for t in (out, spec, next_ids, launches))
            ):
                return False
            dev = out.device
            if dev.type != "cuda":
                return False
            if any(
                t.device != dev
                for t in (
                    spec,
                    next_ids,
                    launches,
                    self.row_ids,
                    self.scratch,
                    input_ids,
                )
            ):
                return False
            if any(
                t.dtype != torch.int32 or int(t.numel()) < ROWS or not t.is_contiguous()
                for t in (self.row_ids, input_ids)
            ):
                return False
            if cond is not None and (
                cond.device != dev
                or cond.dtype != torch.float32
                or int(cond.numel()) < ROWS - 1
                or not cond.is_contiguous()
            ):
                return False
            seed_base = int(verifier.seed_base or 0)
            if seed_base < 0 or seed_base > 0xFFFFFFFFFFFFFFFF:
                return False
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False
        return True

    def _fill_fused_meta_args(self, m, meta_plan, verifier) -> bool:
        """Fill the LmHeadMetaArgs tail for the unified-step capture from a ``_muse_block_meta_kernel`` plan, or return False (caller leaves meta.flags == 0 and keeps the separate launches). Host-only; validates the fixed bs=1 / scheduled_bs=1 / T=8 layout and the row pointers produced by the lm-head launch."""
        if not isinstance(meta_plan, dict):
            return False
        if (
            int(meta_plan.get("running_bs", 0)) != 1
            or int(meta_plan.get("scheduled_bs", 0)) != 1
            or int(meta_plan.get("T", 0)) != 8
            or int(meta_plan.get("write_ctx_n", 0)) != 1
        ):
            return False
        need = [
            "anchor_positions",
            "block_tables",
            "alloc_dev",
            "next_ids",
            "positions",
            "rows",
            "ids_out",
            "block_positions",
            "slots",
            "ctx_lens",
            "ctx_n_tensor",
        ]
        t = {}
        for name in need:
            obj = meta_plan.get(name)
            if not isinstance(obj, torch.Tensor) or int(obj.data_ptr()) == 0:
                return False
            t[name] = obj
        # explicit dtype contract for every tensor (mirrors the fixed kernel signatures).
        i64_names = ("anchor_positions", "positions", "block_positions", "slots")
        if any(
            t[name].dtype != (torch.int64 if name in i64_names else torch.int32)
            for name in need
        ):
            return False
        bp, sl = t["block_positions"], t["slots"]
        if any(
            tuple(int(d) for d in x.shape) != (1, 8)
            or (int(x.stride(0)), int(x.stride(1))) != (8, 1)
            for x in (bp, sl)
        ):
            return False
        bt = t["block_tables"]
        bt_stride = int(meta_plan.get("block_tables_stride0", -1))
        cols = int(meta_plan.get("block_tables_cols", 0))
        entry_tokens = int(meta_plan.get("entry_tokens", 0))
        vocab_max = int(meta_plan.get("vocab_max", -1))
        pad_ctx_len = int(meta_plan.get("pad_ctx_len", 0))
        if (
            bt.dim() != 2
            or int(bt.shape[0]) < 1
            or int(bt.shape[1]) != cols
            or cols <= 0
            or int(bt.stride(0)) != bt_stride
            or bt_stride < cols
            or int(bt.stride(1)) != 1
            or entry_tokens <= 0
            or vocab_max < 0
        ):
            return False
        if (
            any(
                int(t[name].numel()) != 1
                for name in ("anchor_positions", "ctx_lens", "ids_out", "ctx_n_tensor")
            )
            or int(t["alloc_dev"].numel()) < 1
        ):
            return False
        if int(t["positions"].numel()) < 8 or int(t["next_ids"].numel()) < 1:
            return False
        # The fused verify tail writes num_acc at spec_status + 8 and next_id at
        # next_ids[0]; the original kernel reads rows[0] / next_ids[0] from these.
        if int(t["next_ids"].data_ptr()) != int(
            self.next_ids_buffer(verifier).data_ptr()
        ):
            return False
        if int(t["rows"].data_ptr()) != int(verifier.spec_status.data_ptr()) + 8:
            return False
        m.anchor_ptr = int(t["anchor_positions"].data_ptr())
        m.bt_ptr = int(bt.data_ptr())
        m.alloc_ptr = int(t["alloc_dev"].data_ptr())
        m.ids_out_ptr = int(t["ids_out"].data_ptr())
        m.pos_out_ptr = int(bp.data_ptr())
        m.slot_out_ptr = int(sl.data_ptr())
        m.ctx_out_ptr = int(t["ctx_lens"].data_ptr())
        m.ctx_n_ptr = int(t["ctx_n_tensor"].data_ptr())
        m.positions_ptr = int(t["positions"].data_ptr())
        m.bt_stride = bt_stride & 0xFFFFFFFF
        m.cols = cols & 0xFFFFFFFF
        m.entry_tokens = entry_tokens & 0xFFFFFFFF
        m.vocab_max = vocab_max & 0xFFFFFFFF
        m.pad_ctx_len = pad_ctx_len & 0xFFFFFFFF
        m.flags = abi.META_FLAG_ENABLE | abi.META_FLAG_WRITE_CTX_N
        m.scheduled_bs = 1
        return True

    def fused_lm_head_verify_pub_args(
        self, hidden, verifier, input_ids, *, draft_arm: bool, meta_plan=None
    ):
        """Build/update the cached fused args (400 B), or None when the mapped verify ring is not usable. Pure host work: never launches, never touches ``_pub_seq`` / ``_last_pub_seq``. ``meta_plan`` (optional, unified-step capture only) fills the LmHeadMetaArgs tail; absent or invalid leaves meta.flags == 0."""
        rings = self._zero_sdma_rings
        if rings is None or rings.closed or not rings.verify_ring:
            return None
        next_ids = self.next_ids_buffer(verifier)
        a = self._fused_pub_args
        if a is None or self._fused_pub_verifier is not verifier:
            a = abi.LmHeadVerifyPubArgs()
            a.rank = self.rank
            a.nrank = 8
            a.vocab_shard = self.vocab_shard
            a.ntiles = self.ntiles
            a.weight = int(self._packed_w.data_ptr())
            a.out_ids = int(self.row_ids.data_ptr())
            a.scratch = int(self.scratch.data_ptr())
            a.arena_local = self.peers.local
            a.arena_peer = (ctypes.c_uint64 * 8)(
                *(int(x) for x in self.peers.addresses.tolist())
            )
            a.mult = 1.0
            a.verify_ring = int(rings.verify_ring)
            a.v_scratch = int(self.scratch.data_ptr())
            a.head_ids = int(self.row_ids.data_ptr())
            a.v_out_ids = int(verifier.out.data_ptr())
            a.spec_status = int(verifier.spec_status.data_ptr())
            a.next_ids = int(next_ids.data_ptr())
            a.launches = int(verifier.launches.data_ptr())
            cond = verifier.cond_rates
            a.cond_rates = 0 if cond is None else int(cond.data_ptr())
            a.seed_base = int(verifier.seed_base or 0) & 0xFFFFFFFFFFFFFFFF
            self._fused_pub_args = a
            self._fused_pub_verifier = verifier
        a.hidden = int(hidden.data_ptr())
        a.out_ids = int(self.row_ids.data_ptr())
        a.head_ids = int(self.row_ids.data_ptr())
        a.input_ids = int(input_ids.data_ptr())
        a.next_ids = int(next_ids.data_ptr())
        a.draft_arm = 1 if draft_arm else 0
        # The meta tail is per-launch; clear on every call so a capture's fused
        # plan can never leak into a later eager launch.
        m = a.meta
        for field in [
            "anchor_ptr",
            "bt_ptr",
            "alloc_ptr",
            "ids_out_ptr",
            "pos_out_ptr",
            "slot_out_ptr",
            "ctx_out_ptr",
            "ctx_n_ptr",
            "positions_ptr",
            "bt_stride",
            "cols",
            "entry_tokens",
            "vocab_max",
            "pad_ctx_len",
            "flags",
            "scheduled_bs",
        ]:
            setattr(m, field, 0)
        if meta_plan is not None:
            self._fill_fused_meta_args(m, meta_plan, verifier)
        return a

    def _launch_verify_and_pub(
        self, verifier, input_ids, stream: int, *, draft_arm: bool | None = None
    ) -> None:
        """Launch k_muse_verify_and_pub_host (1 CTA, 64 threads) with static pointers; the device increments SC_PUB_SEQ, the host mirrors it in ``_pub_seq``. ``draft_arm`` pins the arm flag; None keeps the head's flag."""
        next_ids = self.next_ids_buffer(verifier)
        a = self._verify_pub_args
        if a is None or self._verify_pub_verifier is not verifier:
            a = abi.VerifyAndPubArgs()
            a.verify_ring = int(self._zero_sdma_rings.verify_ring)
            a.scratch = int(self.scratch.data_ptr())
            a.head_ids = int(self.row_ids.data_ptr())
            a.out_ids = int(verifier.out.data_ptr())
            a.spec_status = int(verifier.spec_status.data_ptr())
            a.next_ids = int(next_ids.data_ptr())
            a.launches = int(verifier.launches.data_ptr())
            cond = verifier.cond_rates
            a.cond_rates = 0 if cond is None else int(cond.data_ptr())
            a.seed_base = int(verifier.seed_base or 0) & 0xFFFFFFFFFFFFFFFF
            self._verify_pub_args = a
            self._verify_pub_verifier = verifier
        a.input_ids = int(input_ids.data_ptr())
        a.next_ids = int(next_ids.data_ptr())
        arm = self._zero_sdma_draft_arm if draft_arm is None else bool(draft_arm)
        a.draft_arm = 1 if arm else 0
        self.kernel_verify_pub.launch(a, (1, 1, 1), (abi.PUB_NTHR, 1, 1), stream=stream)

    def launch_lm_head_and_verify_pub(
        self,
        hidden: torch.Tensor,
        verifier,
        input_ids,
        stream: int | None = None,
        *,
        draft_arm: bool = True,
        meta_plan=None,
    ) -> bool:
        """Launch k_muse_lm_head and k_muse_verify_and_pub_host with static pointers, without touching the host publication counter. ``meta_plan`` (unified-step capture only) fills the fused LmHeadMetaArgs tail so the lm-head launch writes the block metadata; returns True only when the fused kernel launched with ``meta.flags & 1`` (False without meta)."""
        if (
            hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous()
            or tuple(hidden.shape) != (ROWS, 8192)
        ):
            raise ValueError(
                f"k_muse_lm_head expects contiguous bf16 (8, 8192), got "
                f"{hidden.dtype} {tuple(hidden.shape)}"
            )
        if not self.fused_verify_pub_ready(ROWS, verifier, input_ids):
            raise RuntimeError("fused verify publisher layout is not ready")
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        fused_args = self.fused_lm_head_verify_pub_args(
            hidden,
            verifier,
            input_ids,
            draft_arm=bool(draft_arm),
            meta_plan=meta_plan,
        )
        if fused_args is None:
            raise RuntimeError("fused lm-head verify-publish args unavailable")
        self.kernel_lm_head_verify_pub.launch(
            fused_args,
            (abi.NCTA, 1, 1),
            (abi.NTHR, 1, 1),
            stream=stream,
        )
        return bool(int(fused_args.meta.flags) & abi.META_FLAG_ENABLE)

    def bookkeeping_verify_pub(self, verifier) -> MuseVerifyOutput:
        """Host half of the fused verify+publish: advance the publish sequence
        once and return the static verify output."""
        next_ids = self.next_ids_buffer(verifier)
        if torch.cuda.is_current_stream_capturing():
            self._last_pub_seq = None
            return MuseVerifyOutput(verifier.out, verifier.spec_status, next_ids)
        self._pub_seq += 1
        self._last_pub_seq = self._pub_seq
        return MuseVerifyOutput(verifier.out, verifier.spec_status, next_ids)

    def sample_token_ids(self, hidden: torch.Tensor):
        self._last_pub_seq = None
        rows = hidden.shape[0]
        context = get_forward_context().context
        if context is None or context.is_prefill or not self.picks(rows):
            return None
        if (
            rows != ROWS
            or self.verifiers is None
            or _verifier_num_tokens_per_req(self.verifiers) != ROWS
            or not hidden.is_contiguous()
            or hidden.dtype != torch.bfloat16
        ):
            return self._fallback.sample_token_ids(hidden)
        capturing = torch.cuda.is_current_stream_capturing()
        self._args.hidden = hidden.data_ptr()
        self._args.out_ids = self.row_ids.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        self.kernel.launch(
            self._args,
            (abi.NCTA, 1, 1),
            (abi.NTHR, 1, 1),
            stream=stream,
        )
        rings = self._zero_sdma_rings
        if (
            rings is not None
            and self._zero_sdma_enabled
            and self.kernel_verify_pub is not None
        ):
            # Fused verify and mapped-host publish; SC_PUB_SEQ is device-side.
            verifier = self.verifiers.of(rows)
            input_ids = self.input_ids()
            spec = get_forward_context().spec_decode_metadata
            spec_ok = spec is None or int(spec.num_spec_steps) + 1 == (
                _verifier_num_tokens_per_req(verifier)
            )
            if (
                spec_ok
                and input_ids is not None
                and self.fused_verify_pub_ready(rows, verifier, input_ids)
            ):
                self._launch_verify_and_pub(verifier, input_ids, stream)
                # Capturing only records the launch; never advance the host counter here.
                return self.bookkeeping_verify_pub(verifier)
        out = self.verify(rows)
        if (
            out is not None
            and rings is not None
            and self._zero_sdma_enabled
            and self.kernel_verify_pub is None
            and not capturing
        ):
            tok, spec = out.token_ids, out.spec_status
            req = int(spec.shape[1])
            if (
                req == 1
                and int(tok.numel()) == ROWS
                and tok.dtype == torch.int32
                and spec.dtype == torch.int32
            ):
                self._pub_seq += 1
                seq = self._pub_seq
                a = self._pub_args
                a.verify_ring = rings.verify_ring
                a.out_ids = int(tok.data_ptr())
                a.spec_status = int(spec.data_ptr())
                a.seq = seq
                a.draft_seq = int(self.scratch.data_ptr()) + SC_MAP_SEQ
                a.spec_stride = req
                a.draft_arm = 1 if self._zero_sdma_draft_arm else 0
                self.kernel_pub.launch(
                    a, (1, 1, 1), (abi.PUB_NTHR, 1, 1), stream=stream
                )
                self._last_pub_seq = seq
        if out is not None and (
            not isinstance(out, MuseVerifyOutput) or out.next_token_ids is None
        ):
            verifier = self.verifiers.of(rows)
            if verifier is not None:
                from atom.models.muse_spark.mono.host.triton_ops import (
                    _muse_next_id_kernel,
                )

                next_ids = self.next_ids_buffer(verifier)
                batch_size = max(_verifier_batch_size(verifier), 1)
                num_tokens_per_req = max(_verifier_num_tokens_per_req(verifier), 1)
                _muse_next_id_kernel[(batch_size, 1, 1)](
                    out.token_ids,
                    out.spec_status,
                    next_ids,
                    num_tokens_per_req=num_tokens_per_req,
                    num_warps=NEXT_ID_NUM_WARPS,
                )
                out = MuseVerifyOutput(out.token_ids, out.spec_status, next_ids)
        return out
