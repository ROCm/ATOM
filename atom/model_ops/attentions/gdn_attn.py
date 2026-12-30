# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import functools
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
import triton
import triton.language as tl
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.triton.utils.fast_launch import fast_launch

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.prefix_hash import hash_block_size_for
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.state_cache import KEEP_NONE, KEEP_SETTLED, KEEP_SNAPSHOT
from atom.model_engine.state_runtime import (
    StateTransfer,
    midstep_checkpoint_targets,
    snapped_checkpoint_interval,
)
from atom.model_ops.attention_gdn import GatedDeltaNet
from atom.model_ops.fla_ops.chunk import CHUNK_SIZE
from atom.model_ops.fla_ops.index import prepare_chunk_offsets
from atom.model_ops.fla_ops.replayssm import (
    replayssm_buffer_shapes,
    replayssm_commit,
    replayssm_flush_wait,
    replayssm_materialize,
    resolve_replayssm_route,
)
from atom.model_ops.gdn_midstep_snapshots import interior_state_snapshots
from atom.model_ops.mamba_ops.causal_conv1d import (
    PAD_SLOT_ID,
    compute_causal_conv1d_metadata,
)
from atom.utils import CpuGpuBuffer, envs
from atom.utils.forward_context import (
    AttentionMetaData,
    Context,
    get_forward_context,
)

from .aiter_attention import (
    AiterAttentionMetadataBuilder,
    AiterBackend,
    _mtp_prepare_decode_metadata_kernel,
    kv_indices_generate_triton,
)
from .pool_layout.layer_major_page_unit_geometry import (
    layer_major_page_unit_bases,
    layer_major_page_unit_bytes,
    layer_major_page_unit_regions,
    layer_major_page_unit_segments,
    layer_major_page_unit_stream_sizes,
    layer_major_page_unit_views,
)
from .pool_layout.paged_state_copy import (
    SegmentedCopyPlan,
    launch_copy_descriptor,
    plan_segmented_copy,
)
from .pool_layout.pool_rows import PoolRowsMixin
from .pool_layout.sub_pool_spec import SubPoolSpec, page_pool, state_pool

if TYPE_CHECKING:
    from atom.kv_transfer.disaggregation.types import KVTransferRegion

logger = logging.getLogger("atom")

# The linear-attention state pool's row space -- one slot per recurrent layer,
# whether GDN calls it that or K3 calls it KDA. Shared so a hybrid that binds
# both kinds cannot number them into the same space.
LINEAR_STATE_ROWS = "linear_state"

# Spare state slots, so a full batch still has scratch to build decode images in.
DECODE_SNAPSHOT_SCRATCH_SLOTS = 4


@functools.cache
def _log_no_decode_checkpoints() -> None:
    logger.warning(
        "Decode-time state checkpoints are off: the PAGE image has planes "
        "beyond conv and SSM that a decode boundary's image does not rebuild."
    )


_GDN_SSM_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def slot_indexed_caches(runner, replayssm: bool) -> list[torch.Tensor]:
    """The `(layer, slot, ...)` caches that together hold one slot's state.

    `relocate_state_slots` moves exactly these, and `state_slot_regions`
    describes exactly these. Persistent slot state added to the pool belongs
    here so neither can be extended without the other. Per-launch scratch that
    is zero between launches is excluded.

    Takes the runner rather than the builder so that both callers reach it the
    same way whether or not they are bound: the state tests drive those two
    methods unbound, against a stub that has the caches but no methods.
    """
    caches = [runner.mamba_k_cache, runner.mamba_v_cache]
    if replayssm:
        caches += [
            runner.replayssm_buf_k,
            runner.replayssm_buf_u,
            runner.replayssm_buf_g,
        ]
    return caches


class GDNAttentionBackend(AiterBackend):
    @staticmethod
    def get_name() -> str:
        return "ROCM_GDN_ATTENTION"

    @staticmethod
    def get_builder_cls() -> type["GDNAttentionMetadataBuilder"]:
        return GDNAttentionMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["GatedDeltaNet"]:
        return GatedDeltaNet


@dataclass
class GDNAttentionMetadata:
    num_prefills: int
    num_prefill_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_spec_decodes: int
    num_spec_decode_tokens: int
    num_actual_tokens: int

    has_initial_state: torch.Tensor | None = None

    spec_query_start_loc: torch.Tensor | None = None  # shape: [num_spec_decodes + 1,]
    non_spec_query_start_loc: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes + 1,]
    )
    # A prefill's `non_spec_query_start_loc` on the host, for a kernel wrapper
    # that plans from it: reading the device copy waits for all queued work.
    # None unless ATOM_GDN_PREFILL_NO_WAIT is on.
    non_spec_query_start_loc_cpu: torch.Tensor | None = None

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    # Optional read-side mapping: a state fork's source in column 0 (or, in the
    # plugins, a different physical block for the first speculative token at a
    # block boundary). Same shape and strides as `spec_state_indices_tensor`.
    spec_state_indices_in_tensor: torch.Tensor | None = None
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    # Slots the incoming state is READ from, when a state fork makes that differ
    # from `non_spec_state_indices_tensor`. Same tensor otherwise; on the spec
    # path, set only when the step carries a fork.
    non_spec_state_indices_in_tensor: torch.Tensor | None = None
    # Prefill-path state bookkeeping built once per step instead of once per
    # GDN layer: `~has_initial_state`, and the write / read slots as int64 so
    # index_copy_ / index_select take them without a per-layer cast.
    no_initial_state: torch.Tensor | None = None
    non_spec_state_indices_i64: torch.Tensor | None = None
    non_spec_state_indices_in_i64: torch.Tensor | None = None
    # True if any sequence reads its state from a slot other than the one it
    # writes. Host-side so backends can skip fork handling without a device sync.
    has_state_fork: bool = False
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]

    # Recurrent-state checkpoints this step must write, as the device index
    # tensors `_checkpoint_targets` builds, or None when it reaches none. Built
    # once per step and read by every layer.
    ssm_checkpoints: dict | None = None
    # First chunk index of each sequence within this step's `h`, the same
    # mapping the chunk kernel builds internally. Only computed when there are
    # checkpoints to place against it.
    ssm_chunk_offsets: torch.Tensor | None = None
    # Conv tokens a checkpoint holds, `conv_kernel - 1`; see `_conv_state_len`.
    ssm_conv_state_len: int = 0
    # Keep the chunk kernel's per-chunk states for a caller that places its own
    # checkpoints after the forward (the SGLang plugin's mamba radix cache),
    # read back with `pop_last_intermediate_states`. `ssm_checkpoints` implies it.
    keep_intermediate_states: bool = False
    # Qwen4Exp-only optional AITER schedule, built once outside the layer loop.
    flydsl_prefill_metadata: object | None = None
    # --- ReplaySSM ---------------------------------------------------------
    # When enabled the recurrent state is NOT snapshotted per speculative
    # token, so `spec_state_indices_tensor` collapses to a single slot per
    # request and `slot_idx` (1-D) addresses both the checkpoint pool and the
    # record buffers.  `write_pos` is the per-slot committed-record cursor,
    # advanced once per forward by `replayssm_commit`, or by the fused spec
    # decode tail under ATOM_GDN_FUSED_SPEC_TAIL (never by a layer).
    replayssm: bool = False
    slot_idx: torch.Tensor | None = None  # shape: [batch,]
    write_pos: torch.Tensor | None = None  # shape: [num_slots,]
    replayssm_cache_len: int = 0
    replayssm_route: str = "auto"
    replayssm_max_query_len: int = 1
    # A state fork's (write slot, source slot) rows, int64 [2, F]; None unforked.
    replayssm_fork_slots: torch.Tensor | None = None

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None


def fork_read_table(write: torch.Tensor, read: torch.Tensor) -> torch.Tensor:
    """The spec read table: a forked row (its read slot differs from its
    committed one) reads the source in EVERY column, since the kernel resumes
    from column `num_accepted - 1`; other rows read what they write."""
    forked = (read != write[:, 0]).unsqueeze(1)
    return torch.where(forked, read.unsqueeze(1), write)


@triton.jit(do_not_specialize=["n", "T_MAX", "CAP"])
def _gdn_spec_decode_tail_kernel(
    masks,
    query_start_loc,
    cu_seqlens_q,
    accepted,
    num_accepted,
    write_pos,
    slot_idx,
    n,
    T_MAX,
    CAP,
    N_ROWS: tl.constexpr,
    REPLAY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """A spec decode's GDN tail over ``N_ROWS`` request rows, ``n`` of them
    live: ``masks`` True / False, ``query_start_loc`` the live prefix of
    ``cu_seqlens_q`` and then its last entry, ``num_accepted`` the live rows'
    ``accepted`` (which may be its own) and then 1, and under ``REPLAY`` the
    record cursor advance of `_replayssm_commit_kernel`."""
    i = tl.arange(0, BLOCK)
    rows = i < N_ROWS
    live = i < n
    tl.store(masks + i, live, mask=rows)
    loc = tl.load(cu_seqlens_q + tl.minimum(i, n), mask=i <= N_ROWS)
    tl.store(
        query_start_loc + i,
        loc.to(query_start_loc.dtype.element_ty),
        mask=i <= N_ROWS,
    )
    counts = tl.load(accepted + i, mask=live, other=1)
    tl.store(num_accepted + i, counts, mask=rows)
    if REPLAY:
        slot = tl.load(slot_idx + i, mask=live, other=-1).to(tl.int64)
        ok = live & (slot >= 0)
        h = tl.load(write_pos + slot, mask=ok, other=0)
        base = tl.where(h + 2 * T_MAX > CAP, 0, h)
        advanced = base + counts
        tl.store(write_pos + slot, tl.where(h < 0, 0, advanced), mask=ok)


@triton.jit(do_not_specialize=["n", "T_MAX", "CAP", "number"])
def _decode_tail_kernel(
    masks,
    query_start_loc,
    cu_seqlens_q,
    accepted,
    num_accepted,
    write_pos,
    slot_idx,
    n,
    T_MAX,
    CAP,
    block_tables,
    batch_ids,
    token_tables,
    word,
    number,
    COLS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    TELL: tl.constexpr,
    N_ROWS: tl.constexpr,
    REPLAY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program 0: `_gdn_spec_decode_tail_kernel`. Program ``1 + t``: query token
    ``t``'s row of ``token_tables``, its request's of ``block_tables`` (a
    padding token's, ``-1``, the first request's), as
    `_build_token_block_tables` gathers it. ``TELL``: the launch runs, so every upload
    before it is done: ``number`` into ``word`` (`host_words.StoredWord`)."""
    t = tl.program_id(0) - 1
    if t < 0:
        _gdn_spec_decode_tail_kernel(
            masks,
            query_start_loc,
            cu_seqlens_q,
            accepted,
            num_accepted,
            write_pos,
            slot_idx,
            n,
            T_MAX,
            CAP,
            N_ROWS=N_ROWS,
            REPLAY=REPLAY,
            BLOCK=BLOCK,
        )
        if TELL:
            tl.store(word, number)
    else:
        request = tl.maximum(tl.load(batch_ids + t), 0)
        c = tl.arange(0, BLOCK_COLS)
        row = tl.load(block_tables + request * COLS + c, mask=c < COLS, other=0)
        tl.store(token_tables + t * COLS + c, row, mask=c < COLS)


# A launch whose key Triton compiled before skips its per-call dispatch.
_decode_tail_launch = fast_launch(_decode_tail_kernel, by_specialization=True)


class GDNStateMixin(PoolRowsMixin):
    # The (requests, decodes, lengths) of the last speculative step, whose masks and
    # query offsets are still on the device, and whether this step is another of them
    # (``ATOM_K31_TAIL``, `prepare_gdn_metadata`).
    _spec_layout = None
    _spec_layout_kept = False
    _tail_one = False  # ``ATOM_DECODE_TAIL_ONE_LAUNCH``, `_takes_tail_one`

    def __init__(self, model_runner, **kwargs):
        super().__init__(model_runner=model_runner, **kwargs)
        self.replayssm_flush_wait = None
        self._init_gdn_state(model_runner)

    def _init_gdn_state(
        self,
        model_runner,
    ):
        # Which layers are full attention, for the hybrid PAGE transfer that
        # still names them globally. Not how MANY of either kind: those are the
        # modules, counted (`num_state_layers`), and a config list that
        # disagreed with what was built would size a pool the bind walk then
        # overruns.
        hf = model_runner.config.hf_config
        model_type = getattr(hf, "model_type", None)
        if model_type in ("kimi_linear", "glm5_next_text"):
            lin = getattr(hf, "linear_attn_config", {}) or {}
            # Kimi-Linear numbers these 1-based; GLM-5.3-Flash numbers them
            # 0-based (its layer_types[3] is the first full-attention layer, and
            # full_attn_layers correspondingly starts at 3).
            offset = 0 if model_type == "glm5_next_text" else 1
            if model_type == "glm5_next_text" and hasattr(hf, "glm5_full_attn_layers"):
                # The model normalizer derives these from layer_types when a
                # config revision omits the redundant linear-attn lists.
                model_runner.full_attention_layers = list(hf.glm5_full_attn_layers)
            else:
                model_runner.full_attention_layers = [
                    int(i) - offset for i in lin.get("full_attn_layers", [])
                ]
            hf.linear_num_key_heads = getattr(
                hf, "linear_num_key_heads", lin.get("num_heads", hf.num_attention_heads)
            )
            hf.linear_num_value_heads = getattr(
                hf,
                "linear_num_value_heads",
                lin.get("num_heads", hf.num_attention_heads),
            )
            hf.linear_key_head_dim = getattr(
                hf, "linear_key_head_dim", lin.get("head_dim", hf.qk_nope_head_dim)
            )
            hf.linear_value_head_dim = getattr(
                hf, "linear_value_head_dim", lin.get("head_dim", hf.v_head_dim)
            )
            hf.linear_conv_kernel_dim = getattr(
                hf,
                "linear_conv_kernel_dim",
                lin.get("short_conv_kernel_size", 4),
            )

        # Not the drafter's: under PP only the last stage has one, but every
        # stage runs the verify window over its own recurrent state.
        self.num_spec = model_runner.num_spec_tokens
        self.use_spec_decode = self.num_spec > 0

        # --- ReplaySSM ------------------------------------------------------
        # The verify window is mtp_k+1 tokens (anchor + drafts); the record
        # buffer has to hold two of them for the early-flush invariant.
        # Default to whatever speculative decoding is doing: ReplaySSM pays for
        # itself when there are drafts to roll back, and does not when there
        # are none.  `ATOM_ENABLE_REPLAYSSM` overrides in either direction.
        replayssm_override = envs.ATOM_ENABLE_REPLAYSSM
        self.replayssm = (
            self.use_spec_decode if replayssm_override is None else replayssm_override
        )
        self.replayssm_max_query_len = self.num_spec + 1
        self.replayssm_route = envs.ATOM_REPLAYSSM_ROUTE
        self.replayssm_cache_len = 0
        self._fused_spec_tail = self.use_spec_decode and (
            envs.ATOM_GDN_FUSED_SPEC_TAIL or envs.ATOM_DECODE_TAIL_ONE_LAUNCH
        )
        self._tail_one = self.use_spec_decode and envs.ATOM_DECODE_TAIL_ONE_LAUNCH
        if self.replayssm:
            requested_cache_len = envs.ATOM_REPLAYSSM_CACHE_LEN
            min_cache_len = 2 * self.replayssm_max_query_len
            self.replayssm_cache_len = max(requested_cache_len, min_cache_len)
            if self.replayssm_cache_len != requested_cache_len:
                logger.warning(
                    "ATOM_REPLAYSSM_CACHE_LEN=%d is below the required "
                    "2*(mtp_k+1)=%d; raising it to %d.",
                    requested_cache_len,
                    min_cache_len,
                    self.replayssm_cache_len,
                )
            logger.info(
                "ReplaySSM enabled for linear attention (%s): cache_len=%d, "
                "requested route=%s (fixed with the record pool), verify "
                "window=%d (1 state slot per request instead "
                "of %d).",
                (
                    "ATOM_ENABLE_REPLAYSSM=1"
                    if replayssm_override
                    else "default, speculative decoding is on"
                ),
                self.replayssm_cache_len,
                self.replayssm_route,
                self.replayssm_max_query_len,
                self.num_spec + 1,
            )
        else:
            logger.info(
                "ReplaySSM disabled for linear attention (%s).",
                (
                    "ATOM_ENABLE_REPLAYSSM=0"
                    if replayssm_override is not None
                    else "default, no speculative decoding"
                ),
            )

        # All host state indices belong to the selected runner slot. The
        # properties below follow PP rotation instead of retaining slot 0.
        self.model_runner.forward_vars.update(
            self._state_index_buffers(self.max_bs, self.num_spec, self.device)
        )
        self.spec_sequence_masks = torch.ones(
            (self.max_bs,),
            dtype=torch.bool,
            device=self.device,
        )
        self.spec_token_indx = torch.arange(
            (self.max_bs * (self.num_spec + 1)),
            dtype=torch.int32,
            device=self.device,
        )
        self.non_spec_token_indx = torch.empty(
            (self.max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=self.device,
        )
        self.spec_query_start_loc = torch.arange(
            start=0,
            end=(self.max_bs + 1) * (self.num_spec + 1),
            step=(self.num_spec + 1),
            dtype=torch.int32,
            device=self.device,
        )
        self.non_spec_query_start_loc = torch.arange(
            start=0,
            end=self.max_bs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.num_accepted_tokens = torch.ones(
            (self.max_bs,),
            dtype=torch.int32,
            device=self.device,
        )

        gdn_metadata = {
            "spec_sequence_masks": self.spec_sequence_masks,
            "spec_token_indx": self.spec_token_indx,
            "non_spec_token_indx": self.non_spec_token_indx,
            "spec_query_start_loc": self.spec_query_start_loc,
            "non_spec_query_start_loc": self.non_spec_query_start_loc,
            "num_accepted_tokens": self.num_accepted_tokens,
        }
        self.model_runner.forward_vars.update(gdn_metadata)

    @staticmethod
    def _state_index_buffers(max_bs, num_spec, device):
        kwargs = {
            "dtype": torch.int32,
            "device": device,
            "pin_memory": torch.device(device).type != "cpu",
            "publication_group": "gdn_state",
        }
        return {
            "spec_state_indices": CpuGpuBuffer(max_bs, num_spec + 1, **kwargs),
            "non_spec_state_indices": CpuGpuBuffer(max_bs, **kwargs),
            "non_spec_state_indices_in": CpuGpuBuffer(max_bs, **kwargs),
            **(
                {"staged_accepted_tokens": CpuGpuBuffer(max_bs, **kwargs)}
                if envs.ATOM_DECODE_TAIL_ONE_LAUNCH
                else {}
            ),
        }

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        # Published with the attention metadata of either phase
        # (`stage_prefill` / `stage_decode`).
        members = super().h2d_group_members()
        members["prefill_metadata"] = members.get("prefill_metadata", ()) + (
            "non_spec_state_indices",
            "non_spec_state_indices_in",
        )
        members["decode_metadata"] = members.get("decode_metadata", ()) + (
            "spec_state_indices",
            "non_spec_state_indices",
            "non_spec_state_indices_in",
        )
        if "staged_accepted_tokens" in self.model_runner.forward_vars:
            members["decode_metadata"] += ("staged_accepted_tokens",)
        return members

    @property
    def spec_state_indices_tensor(self):
        return self.model_runner.forward_vars["spec_state_indices"]

    @property
    def non_spec_state_indices_tensor(self):
        return self.model_runner.forward_vars["non_spec_state_indices"]

    @property
    def non_spec_state_indices_in_tensor(self):
        return self.model_runner.forward_vars["non_spec_state_indices_in"]

    def stage_prefill(self, batch, running_bs, running_tokens, group):
        """The attention metadata, and a prefill's state slots with it."""
        built = super().stage_prefill(batch, running_bs, running_tokens, group)
        self._stage_prefill_state_indices(batch, group)
        return built

    def stage_decode(self, batch, running_bs, running_tokens, max_seqlen_q, group):
        """The attention metadata, and the state slots with it."""
        built = super().stage_decode(
            batch, running_bs, running_tokens, max_seqlen_q, group
        )
        self._stage_decode_state_indices(batch, running_bs, group)
        return built

    def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
        super().finish_prefill(batch, attn_metadata, running_bs, running_tokens)
        if batch.block_tables == []:
            if any(batch.state_save_all):
                raise RuntimeError(
                    "midstep checkpoints reserved for a prefill with no GDN "
                    "metadata; nothing would write them"
                )
            attn_metadata.gdn_metadata = None
            return
        # `stage_prefill` has already marshalled them, and the early return
        # above is the only case where it would not have.
        gdn_metadata = self.prepare_gdn_metadata(
            batch,
            attn_metadata,
            is_prefill=True,
            prepare_block_tables=False,
            running_tokens=running_tokens,
        )

        gdn_metadata.ssm_checkpoints = ckpt = self._checkpoint_targets(batch)
        gdn_metadata.ssm_conv_state_len = self._conv_state_len()
        if ckpt is not None and self._needs_chunk_checkpoint_snapshots():
            # Same mapping the chunk kernel builds internally, computed once
            # per step rather than per layer.
            gdn_metadata.ssm_chunk_offsets = prepare_chunk_offsets(
                gdn_metadata.non_spec_query_start_loc, CHUNK_SIZE
            )
            # `h` holds the state narrowed to the activation dtype. A pool at
            # another dtype (Qwen4Exp's fp32) takes its interior targets from
            # snapshots the chunk kernel stores unnarrowed.
            if (
                any(ckpt["interior_host"])
                and self._state_dtypes()[1] != self.model_runner.config.torch_dtype
            ):
                lens = batch.num_scheduled_tokens
                ckpt["snap_idx"], ckpt["h_rows"], ckpt["num_snaps"] = (
                    interior_state_snapshots(
                        ckpt["rows"],
                        ckpt["offs"],
                        ckpt["interior_host"],
                        gdn_metadata.ssm_chunk_offsets,
                        int(sum(lens)) // CHUNK_SIZE + len(lens) + 1,
                        CHUNK_SIZE,
                    )
                )

        attn_metadata.gdn_metadata = gdn_metadata

    def finish_decode(
        self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
    ):
        super().finish_decode(
            batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        if batch.is_dummy_run:
            # Pre-KV warmup has no recurrent state or ReplaySSM buffers yet.
            attn_metadata.gdn_metadata = None
            return
        # The common decode builder already filled the block-table source.
        self._attach_gdn_decode_metadata(
            batch, attn_metadata, prepare_block_tables=False
        )

    def _stage_prefill_state_indices(self, batch, group) -> None:
        """A prefill's state slots, counted into ``group``."""
        self.prepare_state_indices(batch, with_spec=False)
        num_reqs = batch.total_seqs_num
        group.set_count(self.non_spec_state_indices_tensor, num_reqs)
        group.set_count(self.non_spec_state_indices_in_tensor, num_reqs)

    def _stage_decode_state_indices(self, batch, running_bs, group) -> None:
        """A decode's state slots, counted into ``group``. Every row past the
        state-holding seqs is PAD on the host, so the `running_bs` rows a
        replayed graph reads need no device-side fill."""
        spec = self.use_spec_decode
        self.prepare_state_indices(batch, with_spec=spec)
        group.set_count(self.spec_state_indices_tensor, running_bs if spec else None)
        # ReplaySSM mirrors a request's one slot into the 1-D tensor (`slot_idx`).
        group.set_count(
            self.non_spec_state_indices_tensor,
            running_bs if not spec or self.replayssm else None,
        )
        # A spec step reads it only to fork (`fork_read_table`).
        group.set_count(
            self.non_spec_state_indices_in_tensor,
            running_bs if not spec or self._has_state_fork else None,
        )
        if self._tail_one:
            # Goes up with the rest, not in a copy of its own
            # (`prepare_num_accepted_tokens`): the tail's launch puts it where the
            # graphs read it.
            staged = self.model_runner.forward_vars["staged_accepted_tokens"]
            taken = self._takes_tail_one(batch) and not self._counts_on_device()
            if taken:
                staged.np[:running_bs] = self._accepted_tokens(running_bs)
            group.set_count(staged, running_bs if taken else None)

    def _check_state_indices_writable(self):
        groups = getattr(self.model_runner, "h2d_groups", None)
        if groups is not None:
            groups["gdn_state"].check_writable()

    def _prepare_state_indices_for_capture(self, bs):
        """Give Qwen4's synthetic requests distinct slots before capture."""
        self._check_state_indices_writable()
        for indices in (
            self.non_spec_state_indices_tensor,
            self.non_spec_state_indices_in_tensor,
        ):
            indices.np[:bs] = np.arange(bs, dtype=np.int32)
            indices.copy_to_gpu(bs)
        if self.use_spec_decode:
            slots = self.spec_state_indices_tensor
            slots.np[:bs] = np.arange(bs * slots.np.shape[1]).reshape(bs, -1)
            if self.replayssm:
                slots.np[:bs] = np.arange(bs)[:, None]
            slots.copy_to_gpu(bs)

    # ------------------------------------------------------------------ #
    # Per-request cache hooks (called from ModelRunner via base class).  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _state_shape(
        tp_world_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        num_spec: int = 0,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """GDN per-layer state shape (conv_state, temporal_state).

        Moved from ModelRunner.gated_delta_net_state_shape() so that the
        GDN-specific tensor layout lives next to the GDN-specific code that
        consumes it. Identical math.
        """
        conv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads
        conv_state_shape = (
            conv_kernel_size - 1 + num_spec,
            conv_dim // tp_world_size,
        )
        temporal_state_shape = (
            num_v_heads // tp_world_size,
            head_v_dim,
            head_k_dim,
        )
        return conv_state_shape, temporal_state_shape

    def _state_dtypes(self) -> tuple[torch.dtype, torch.dtype]:
        # The KDA recurrence accumulates in fp32 whatever the pool stores, so
        # the KDA models pick their storage dtype; everyone else keeps the
        # state at the model dtype.
        if getattr(self.model_runner.config.hf_config, "model_type", None) in (
            "kimi_linear",
            "glm5_next_text",
        ):
            requested = envs.ATOM_GDN_SSM_DTYPE
            temporal_dtype = _GDN_SSM_DTYPES.get(requested)
            if temporal_dtype is None:
                raise ValueError(
                    f"ATOM_GDN_SSM_DTYPE={requested!r} is not one of "
                    f"{sorted(_GDN_SSM_DTYPES)}."
                )
            return (self.model_runner.config.torch_dtype, temporal_dtype)
        return (
            self.model_runner.config.torch_dtype,
            self.model_runner.config.torch_dtype,
        )

    def _record_dtype(self) -> torch.dtype:
        """Storage dtype of ReplaySSM's k and u records. They hold the newest
        tokens' share of the state until a flush, so at the model dtype every
        update of an fp32 state is rounded to it once. A KDA model keeps them in
        fp32 under `ATOM_REPLAYSSM_RECORD_DTYPE=fp32`."""
        requested = envs.ATOM_REPLAYSSM_RECORD_DTYPE
        if not requested or not self._is_kda():
            return self.model_runner.config.torch_dtype
        if requested not in ("bf16", "fp32"):
            raise ValueError(
                f"ATOM_REPLAYSSM_RECORD_DTYPE={requested!r} is not 'bf16' or 'fp32'."
            )
        return _GDN_SSM_DTYPES[requested]

    def _state_shape_for_runner(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        hf = self.model_runner.config.hf_config
        return self._state_shape(
            get_tp_group().world_size,
            hf.linear_num_key_heads,
            hf.linear_num_value_heads,
            hf.linear_key_head_dim,
            hf.linear_value_head_dim,
            hf.linear_conv_kernel_dim,
            self.model_runner.num_spec_tokens,
        )

    def _replayssm_buffer_shapes(self):
        """Per-slot (k, u, g) record buffer shapes, or None when disabled."""
        if not self.replayssm:
            return None
        hf = self.model_runner.config.hf_config
        tp = get_tp_group().world_size
        return replayssm_buffer_shapes(
            self.replayssm_cache_len,
            hf.linear_num_value_heads // tp,
            hf.linear_key_head_dim,
            hf.linear_value_head_dim,
            self._is_kda(),
        )

    def _is_kda(self) -> bool:
        # Both KDA models, matching the two sibling checks above. GLM-5.3-Flash
        # was added to those and missed here, which mattered because this one
        # feeds `_replayssm_buffer_shapes()`: answering "not KDA" for a KDA
        # model sizes the ReplaySSM record buffers for the wrong head geometry
        # and the recurrence writes past them.
        return getattr(self.model_runner.config.hf_config, "model_type", None) in (
            "kimi_linear",
            "glm5_next_text",
        )

    def _resolve_replayssm_route(self, ckpt_dtype: torch.dtype, cache_len: int) -> None:
        """Fix the verify kernel once the record pool is laid out:
        `ATOM_REPLAYSSM_ROUTE` through `resolve_replayssm_route` (the verify
        window, the per-rank head geometry, the pool dtypes and the record
        ring length do not change per step). The metadata carries the result
        to every layer call."""
        hf = self.model_runner.config.hf_config
        requested = envs.ATOM_REPLAYSSM_ROUTE
        self.replayssm_route = resolve_replayssm_route(
            requested,
            max_query_len=self.replayssm_max_query_len,
            num_v_heads=hf.linear_num_value_heads // get_tp_group().world_size,
            head_k_dim=hf.linear_key_head_dim,
            head_v_dim=hf.linear_value_head_dim,
            ckpt_dtype=ckpt_dtype,
            record_dtype=self._record_dtype(),
            cache_len=cache_len,
            is_kda=self._is_kda(),
        )
        if self.replayssm_route != requested:
            logger.info(
                "ReplaySSM verify route: %s (ATOM_REPLAYSSM_ROUTE=%s).",
                self.replayssm_route,
                requested,
            )

    def _replayssm_bytes_per_slot(self) -> int:
        """Record-buffer bytes per slot, summed over all linear-attn layers."""
        shapes = self._replayssm_buffer_shapes()
        if shapes is None:
            return 0
        rec_dtype = self._record_dtype()
        sk, su, sg = shapes
        per_layer = (
            math.prod(sk) * rec_dtype.itemsize
            + math.prod(su) * rec_dtype.itemsize
            + math.prod(sg) * 4  # g stays fp32: it is exponentiated on rebuild
            + sk[0] * 4  # one int32 flush arrival counter per value head
        )
        return self.num_state_layers() * per_layer

    def state_transfer(self) -> StateTransfer:
        """A fork whose successor forward need only carry one token.

        Both halves of the GDN state come out of a forward self-contained at any
        length. The recurrent state is rewritten whole, and every write path in
        `causal_conv1d` stores the full `state_len` window to the output slot —
        the short-chunk paths get there by loading the previous window from the
        *input* slot, shifting left and appending x — so the new slot stops
        depending on the old one the moment the forward returns. The layout
        alone would suggest `conv_kernel_dim - 1`; the kernel closes that gap.

        A fork rather than a copy because the state is two per-family tensors
        rather than one contiguous entry, so there is no single range to
        duplicate — and at one token the fork binds almost nothing anyway.

        Midstep-readable under `ATOM_GDN_STATE_MIDSTEP=1`, through the same
        write path as the PAGE transfer below. The chunk kernel materializes
        the recurrent state at every 64-token boundary of a forward, and
        `write_state_checkpoints` copies each reserved position out of it into
        an ordinary pool slot that `StateSlotPool.publish_midstep` files after
        the forward. What once kept this off is shared with the PAGE path and
        fixed there:
          * the scheduler and the runner agree on what is writable through
            `midstep_target_ok`, and a reservation the forward cannot write
            raises instead of publishing a hash over unwritten bytes;
          * rows go through `ScheduledBatch.state_rows`, not one index over
            three differently scoped lists;
          * positions are snapped onto the forward's own 64-token grid, and
            non-final chunks end on a hash block so the next grid stays on it;
          * the conv checkpoint is the `conv_kernel - 1` window the prefill
            conv kernel resumes from.
        `tests/test_gdn_midstep_checkpoints.py` covers the scheduler side on
        this fork transfer; `tests/gpu/test_gdn_midstep_state.py` shows a slice
        of `h` is bit-exact against a forward stopped there.

        Exact at any state dtype. The recurrence runs in fp32 and `h` narrows
        it to the activation dtype, which is exact for a pool of that dtype.
        A wider pool -- Qwen4Exp keeps its state in fp32 (`mamba_ssm_dtype`)
        -- has the chunk kernel store each interior target's boundary
        unnarrowed into a snapshot (`interior_state_snapshots`), so the
        checkpoint is the value a forward ending there would store. FlyDSL
        prefill, which takes no snapshots, steps aside for such a forward.
        """
        if not envs.ATOM_GDN_STATE_MIDSTEP:
            return StateTransfer.fork(1, readable_midstep=False)

        return StateTransfer.fork(
            1,
            readable_midstep=True,
            midstep_grid=CHUNK_SIZE,
            midstep_min_offset=self._midstep_min_offset(),
        )

    def _decode_keep(self) -> str:
        """`StateTransfer.decode_keep` for a PAGE copy: under MTP or ReplaySSM
        the slot is ahead of a decode boundary, so the step's image is built.
        That rebuilds conv and SSM alone; an image with more planes keeps none
        until its builder rebuilds them too."""
        if not (self.replayssm or self.num_spec):
            return KEEP_SETTLED
        if self._decode_image_is_conv_and_ssm():
            return KEEP_SNAPSHOT
        _log_no_decode_checkpoints()
        return KEEP_NONE

    def _decode_image_is_conv_and_ssm(self) -> bool:
        """Whether the image holds no other plane. Every PP stage must answer
        alike: the head files and sizes scratch for all of them."""
        return len(self._checkpoint_plane_shapes()) == 2

    def num_state_layers(self) -> int:
        """Layers holding a recurrent state, one slot each.

        The modules, counted -- so the pool sized here is the pool the bind
        walk fills. A shared draft's linear-attention layers are in the walk
        and were never in the config count they replace, which is a slot the
        walk used to hand out past the end of the pool.
        """
        return self.row_counts().get(LINEAR_STATE_ROWS, 0)

    def state_spec(self) -> SubPoolSpec:
        """The GDN state pool: conv_state + temporal_state over all GDN
        layers, with one extra slot per speculative token for rollback.

        Under ReplaySSM there is no per-draft fan-out: `slots_per_req()` drops
        to 1 and the (k, u, g) record buffers ride along in the same per-slot
        budget.

        Concrete builders splice this into their `sub_pool_specs()` alongside
        whatever paged KV pool they own.

        Sized for in-flight requests, plus the decode snapshot scratch and a
        P/D producer's transfer slots (`extra_entries`). A retained checkpoint
        sits in a slot `max_num_seqs` left spare, so how many can be kept is
        set by concurrency rather than by how much reuse the traffic has —
        which is why a *lower* max_num_seqs measures a *worse* hit rate on
        prefix-reusing traffic. Decoupling the two is what the PAGE path does,
        by keeping the image in KV blocks instead of a slot; a flat cushion
        here would buy the same thing for `fork` at the cost of a knob nobody
        can size without measuring, so it is not offered for that.
        """
        shape_k, shape_v = self._state_shape_for_runner()
        dt_k, dt_v = self._state_dtypes()
        per_layer = (
            math.prod(shape_k) * dt_k.itemsize + math.prod(shape_v) * dt_v.itemsize
        )
        cfg = self.model_runner.config
        # Decode images are built in scratch, which a full batch leaves none of.
        scratch = (
            self.state_transfer().decode_keep == KEEP_SNAPSHOT
            and cfg.enable_prefix_caching
            and self._checkpoint_interval() > 0
        )
        return state_pool(
            STATE_SLOT_CLASS,
            self.num_state_layers() * per_layer + self._replayssm_bytes_per_slot(),
            entries_per_req=self.slots_per_req(),
            extra_entries=(DECODE_SNAPSHOT_SCRATCH_SLOTS if scratch else 0)
            + self.state_transfer_slots(),
        )

    def _checkpoint_interval(self) -> int:
        cfg = self.model_runner.config
        return snapped_checkpoint_interval(
            cfg.state_checkpoint_interval_tokens,
            hash_block_size_for(
                cfg.kv_cache_block_size, cfg.decode_context_parallel_size
            ),
        )

    def state_transfer_slots(self) -> int:
        """Slots past the live ones where a MoRIIO producer parks a finished
        request's state until its push (kv-transfer `state_transfer_slots`)."""
        from atom.kv_transfer.disaggregation.factory import (
            KVConnectorFactory,
            requested_state_transfer_slots,
        )

        cfg = self.model_runner.config.kv_transfer_config or {}
        # Not under multi: another sub (an offload tier) may read the live slot.
        if (
            KVConnectorFactory.connector_name(cfg) != "moriio"
            or cfg.get("kv_role", "kv_producer") != "kv_producer"
        ):
            return 0
        return requested_state_transfer_slots(cfg)

    def slots_per_req(self) -> int:
        """Baseline GDN reserves one extra state slot per speculative token so
        a rejected draft can be rolled back by resuming from a different slot.

        ReplaySSM reconstructs the state from cached inputs instead, so one
        slot per request is enough regardless of the MTP window.  (This also
        drops the conv-state over-allocation that came along for the ride:
        `causal_conv1d_update` only ever addresses column 0, because it rolls
        the conv window back in place via `num_accepted_tokens`.)
        """
        return 1 if self.replayssm else 1 + self.num_spec

    def allocate_per_req_cache(
        self, entries: dict[str, int]
    ) -> dict[str, torch.Tensor]:
        """Allocate mamba_k_cache / mamba_v_cache (+ ReplaySSM buffers).

        Names preserved for backward compat with `attention_gdn.py` which
        accesses them as `model_runner.mamba_{k,v}_cache`.
        """
        num_slots = entries.get(STATE_SLOT_CLASS, 0)
        shape_k, shape_v = self._state_shape_for_runner()
        dt_k, dt_v = self._state_dtypes()
        n = self.num_state_layers()
        tensors = {
            "mamba_k_cache": torch.zeros(
                (n, num_slots) + shape_k, dtype=dt_k, device="cuda"
            ),
            "mamba_v_cache": torch.zeros(
                (n, num_slots) + shape_v, dtype=dt_v, device="cuda"
            ),
        }
        shapes = self._replayssm_buffer_shapes()
        if shapes is not None:
            sk, su, sg = shapes
            self._resolve_replayssm_route(dt_v, sk[1])
            self.replayssm_flush_wait = replayssm_flush_wait()
            tensors["replayssm_flush_arrivals"] = torch.zeros(
                (n, num_slots, sk[0]), dtype=torch.int32, device="cuda"
            )
            rec_dtype = self._record_dtype()
            logger.info(
                "ReplaySSM records: k and u in %s, log-decays in torch.float32, "
                "beside a state pool in %s; %d slots with %d B of records each.",
                rec_dtype,
                dt_v,
                num_slots,
                self._replayssm_bytes_per_slot(),
            )
            tensors["replayssm_buf_k"] = torch.zeros(
                (n, num_slots) + sk, dtype=rec_dtype, device="cuda"
            )
            tensors["replayssm_buf_u"] = torch.zeros(
                (n, num_slots) + su, dtype=rec_dtype, device="cuda"
            )
            tensors["replayssm_buf_g"] = torch.zeros(
                (n, num_slots) + sg, dtype=torch.float32, device="cuda"
            )
            # One cursor per slot, shared by every linear-attention layer:
            # the record index depends on the sequence's decode history, not
            # on which layer is running.
            tensors["replayssm_write_pos"] = torch.zeros(
                num_slots, dtype=torch.int32, device="cuda"
            )
        self._assert_checkpoint_geometry_still_holds()
        return tensors

    def _assert_checkpoint_geometry_still_holds(self) -> None:
        """The spec was built during sizing; check the pool agrees with it.

        `checkpoint_image_bytes` is asked once before these tensors exist and
        the answer travels to the scheduler as `PagedStateCheckpointSpec`. If
        the shapes moved in between, the scheduler would reserve PAGE units for
        one image while the worker scattered a different one — raw pointers, so
        the first sign would be corrupt state rather than an error.

        A no-op unless this run copies; a fork keeps no spec.
        """
        runtime = getattr(self.model_runner, "state_runtime", None)
        spec = None if runtime is None else runtime.checkpoint_spec
        if spec is None:
            return
        image = self.checkpoint_image_bytes()
        if image != spec.image_bytes:
            raise RuntimeError(
                f"the state pool holds a {image} B checkpoint image but the "
                f"scheduler reserved units for {spec.image_bytes} B"
            )
        if runtime.transfer.paged_layout_id != spec.layout_id:
            raise RuntimeError(
                f"state layout {runtime.transfer.paged_layout_id!r} does not "
                f"match the spec's {spec.layout_id!r}"
            )

    # ------------------------ PAGE-copy checkpoints ------------------------ #
    #
    # A checkpoint image is a byte copy of one Active Slot into
    # `ceil(image_bytes / page_unit_bytes)` ordinary KV blocks, run by
    # `PagedStateCheckpointCoordinator`. Everything below is the source side of
    # that copy: this class owns `mamba_{k,v}_cache`, so it can say where a
    # slot's bytes are, but not where a PAGE unit is -- that belongs to
    # whichever builder owns the paged pool (`_page_unit_regions`).
    #
    # Dormant under `StateTransfer.fork`: nothing produces a store op unless a
    # subclass declares `copy()`. `_KimiMLAGDNCommon` does, over its MLA pool.
    # `GDNAttentionMetadataBuilder` does for the Qwen GDN hybrids, over the MHA
    # pool, and `Qwen4ExpMetadataBuilder` (Qwen3.8) over its QSA arena.

    def _checkpoint_layer_ranges(self) -> list[list[tuple[int, int]]]:
        """Per plane, one `(offset, nbytes)` per layer for slot 0.

        Both caches are `(num_layers, num_slots, *state)` and contiguous, so
        layer L of slot S is the single range at `(L * num_slots + S) *
        per_layer_bytes`. This returns the S=0 column; a real slot adds
        `S * per_layer_bytes` to every offset, which `_checkpoint_slot_bases`
        does in one vectorised step.

        Plane order is conv (`mamba_k_cache`) then ssm (`mamba_v_cache`), all
        layers of one before any of the other -- stated in the layout id as
        `order=conv-all-layers,ssm-all-layers`, because shapes alone cannot say
        it and a reader assembling the image interleaved would get every layer
        but the first wrong.

        The whole slot is carried: unlike V4's compressor ring, no part of a
        KDA state is provably dead at a boundary.

        Sole owner of the segment order. `_checkpoint_segment_sizes` and
        `_checkpoint_slot_bases` both read it rather than each walking the
        planes themselves, which is how a plan's segment index and an address
        row stay talking about the same segment.
        """
        num_slots = self._checkpoint_num_slots()
        return [
            [(layer * num_slots * nbytes, nbytes) for layer in range(n_layers)]
            for nbytes, n_layers in self._checkpoint_plane_shapes()
        ]

    def _checkpoint_plane_shapes(self) -> list[tuple[int, int]]:
        """`(per_layer_bytes, num_layers)` per plane, conv first then ssm.

        Pure geometry from the state shapes, so it answers before the tensors
        exist -- which `checkpoint_image_bytes` needs, being called during
        sizing.
        """
        shape_k, shape_v = self._state_shape_for_runner()
        dt_k, dt_v = self._state_dtypes()
        n = self.num_state_layers()
        return [
            (math.prod(shape_k) * dt_k.itemsize, n),
            (math.prod(shape_v) * dt_v.itemsize, n),
        ]

    def _checkpoint_plane_tensors(self) -> list[torch.Tensor]:
        """Allocated source planes in the order `_checkpoint_plane_shapes` names.

        Kept separate from the pure geometry method because checkpoint sizing
        runs before these tensors exist. Hybrid backends may extend both lists
        with state that shares the same slot lifetime.
        """
        return [
            self.model_runner.mamba_k_cache,
            self.model_runner.mamba_v_cache,
        ]

    def _checkpoint_num_slots(self) -> int:
        """The slot axis of the state tensors, or 1 before they exist.

        Only the *offsets* scale with it; the image's size does not. So a
        pre-allocation caller (sizing) gets a consistent answer from the same
        code the post-allocation callers use.
        """
        cache = getattr(self.model_runner, "mamba_k_cache", None)
        return 1 if cache is None else int(cache.shape[1])

    def _checkpoint_segment_sizes(self) -> list[int]:
        """The image as the copy planner reads it: one size per source segment.

        The one place the per-plane ranges are flattened. Sizing wants their
        total and the planner wants the list, and the two answering from
        different comprehensions is how an image gets priced at one shape and
        cut at another.
        """
        return [
            nbytes for ranges in self._checkpoint_layer_ranges() for _, nbytes in ranges
        ]

    def checkpoint_image_bytes(self) -> int:
        """Bytes one checkpoint image holds. Priced before the pool exists.

        Independent of `num_slots`: a checkpoint is one slot, and the slot
        count only moves where slots sit, not how big one is.
        """
        return sum(nbytes * n for nbytes, n in self._checkpoint_plane_shapes())

    def _checkpoint_slot_bases(self) -> np.ndarray:
        """`[slot, segment]` start address of every source segment of a copy.

        Segments in the order `_checkpoint_layer_ranges` walks the planes,
        which is the order `_checkpoint_copy_plan` builds the source stream
        in -- so a plan's segment index addresses a row of this directly.

        Built as one vectorised expression rather than V4's per-slot tensor
        views: a K3 slot's offsets are affine in `(layer, slot)`, so `2 * S`
        materialised views would buy addresses that are one multiplication
        each.

        Keyed on the addresses and the slot count it was built from rather
        than cleared by a hook, so a pool that moves underneath invalidates
        this by disagreeing with its own key.
        """
        plane_tensors = getattr(self, "_checkpoint_plane_tensors", None)
        planes = (
            GDNStateMixin._checkpoint_plane_tensors(self)
            if plane_tensors is None
            else plane_tensors()
        )
        num_slots = int(planes[0].shape[1])
        key = tuple(cache.data_ptr() for cache in planes) + (num_slots,)
        cached = getattr(self, "_checkpoint_slot_base_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        slots = np.arange(num_slots, dtype=np.int64)[:, None]
        columns = []
        for cache, (nbytes, n_layers) in zip(
            planes, self._checkpoint_plane_shapes(), strict=True
        ):
            if not cache.is_contiguous():
                raise RuntimeError(
                    "a PAGE-copy state plane must be contiguous; "
                    f"{tuple(cache.shape)} stride {cache.stride()} is not"
                )
            if int(cache.shape[0]) != n_layers or int(cache.shape[1]) != num_slots:
                raise RuntimeError(
                    "a PAGE-copy state plane disagrees with its checkpoint "
                    f"geometry: tensor={tuple(cache.shape[:2])}, "
                    f"geometry=({n_layers}, {num_slots})"
                )
            layers = np.arange(n_layers, dtype=np.int64)[None, :]
            columns.append(cache.data_ptr() + (layers * num_slots + slots) * nbytes)
        bases = np.hstack(columns)
        self._checkpoint_slot_base_cache = (key, bases)
        return bases

    def _page_unit_regions(self) -> tuple[np.ndarray, np.ndarray]:
        """Base address and per-unit stride of every region a PAGE id owns.

        The destination side of the copy, which lives in whatever paged pool
        the concrete builder owns -- this class only knows about the state
        planes. `_KimiMLAGDNCommon` answers it for K3's MLA pool.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares PAGE-copy checkpoints but does "
            "not say where a PAGE unit is"
        )

    def _checkpoint_copy_plan(self) -> SegmentedCopyPlan:
        """Where a slot's segments meet a whole image's PAGE regions.

        Both streams are geometry. The state ranges come from the layout, and
        every image is `units_per_checkpoint` units of identical region sizes --
        `_validate_paged_state_op` refuses anything else. So the cut points are
        the same for every store and every restore this worker will ever do,
        and the walk that finds them runs once instead of once an op.
        """
        if getattr(self, "_checkpoint_plan_cache", None) is None:
            spec = self.model_runner.state_runtime.checkpoint_spec
            self._checkpoint_plan_cache = plan_segmented_copy(
                self._checkpoint_segment_sizes(),
                # Sizes from the same array `_page_unit_bases` takes addresses
                # from, tiled the way it ravels. Spelling the destination
                # stream out a second time here would let the two orders
                # diverge, and a plan cut against one order and addressed
                # through the other lands whole regions in the wrong unit.
                self._page_unit_stream_sizes(spec.units_per_checkpoint),
                spec.image_bytes,
            )
        return self._checkpoint_plan_cache

    def _checkpoint_descriptor_device(self) -> torch.device:
        return self.model_runner.mamba_k_cache.device

    def _validate_paged_state_op(self, op) -> None:
        """Refuse an op this worker cannot honour, before it addresses memory.

        `layout_id` is the cross-worker check: the scheduler priced the image
        against one geometry and this worker reassembles it against its own, so
        a mismatch would put every byte at the wrong offset rather than fail.

        Unit ids are checked against the **logical** block count, which is what
        `BlockPool` hands out and what `sub_pool_specs` priced. The tensor is
        shaped in physical blocks and K3's `block_ratio` is 128, so a check
        against the physical count would admit ids 128x out of range.
        """
        spec = self.model_runner.state_runtime.checkpoint_spec
        if spec is None:
            raise RuntimeError("a paged state copy arrived with no checkpoint spec")
        if op.layout_id != spec.layout_id:
            raise RuntimeError(
                f"state checkpoint layout mismatch: op {op.layout_id!r} "
                f"against this worker's {spec.layout_id!r}"
            )
        if op.total_bytes != spec.op_bytes:
            raise RuntimeError(
                f"a checkpoint image is {spec.op_bytes} B but the op names "
                f"{op.total_bytes}"
            )
        if len(op.unit_ids) != spec.units_per_checkpoint:
            raise RuntimeError(
                f"a checkpoint takes {spec.units_per_checkpoint} PAGE units but "
                f"the op names {len(op.unit_ids)}"
            )
        num_blocks = int(self.model_runner.config.num_kvcache_blocks)
        if any(unit < 0 or unit >= num_blocks for unit in op.unit_ids):
            raise RuntimeError("state checkpoint PAGE unit is out of range")

    def execute_paged_state_copies(
        self, store_ops, restore_ops, descriptor_slot: int = 0
    ) -> None:
        """Copy raw checkpoint bytes between slots and non-contiguous PAGEs.

        Every op of either direction goes into one descriptor and one launch.
        A store and a restore are the same intersection read opposite ways, so
        they share the plan too -- and each direction is described in a single
        vectorised pass, which is why they are batched apart rather than
        interleaved.
        """
        if not store_ops and not restore_ops:
            return
        for op in (*store_ops, *restore_ops):
            self._validate_paged_state_op(op)
        if not self.model_runner.state_runtime.checkpoint_spec.image_bytes:
            return  # a PP stage holding none of the state has no byte to copy
        builds = [op for op in store_ops if op.scratch_slot >= 0]
        if builds:
            self._build_decode_images(builds)

        plan = self._checkpoint_copy_plan()
        slot_bases = self._checkpoint_slot_bases()
        per_op = plan.num_spans
        total = (len(store_ops) + len(restore_ops)) * per_op
        staging = self._checkpoint_staging()
        rows = staging.rows(descriptor_slot)
        if total > rows.shape[0]:
            raise RuntimeError(
                f"a step asked to copy {total // per_op} checkpoints, more "
                f"than the {rows.shape[0] // per_op} its descriptor was "
                "sized for"
            )
        descriptor = rows[:total]
        at = 0
        for ops, storing in ((store_ops, True), (restore_ops, False)):
            if not ops:
                continue
            end = at + len(ops) * per_op
            slots = [
                (
                    (op.scratch_slot if op.scratch_slot >= 0 else op.src_slot)
                    if storing
                    else op.dst_slot
                )
                for op in ops
            ]
            plan.write_descriptor(
                descriptor[at:end],
                slot_bases[slots],
                self._page_unit_bases([op.unit_ids for op in ops]),
                forward=storing,
            )
            at = end
        launch_copy_descriptor(staging.upload(descriptor_slot, total), plan)

    def _build_decode_images(self, ops) -> None:
        """Build each op's image of its verify step `op.step` in its scratch slot.

        A decode leaves the slot ahead of that step in two ways: the conv window
        sits `step` columns into the slot, and the step's SSM state is the plane
        plus the records since the last flush under ReplaySSM, or else the slot
        the verify left it in (`op.step_slot`).
        """
        runner = self.model_runner
        conv, ssm = runner.mamba_k_cache, runner.mamba_v_cache
        dsts, srcs = [], []
        for op in ops:
            for p in self._checkpoint_plane_tensors():
                if p is conv and op.step:
                    # The tail is never read; filled from the same slot so the
                    # image holds this request's bytes alone.
                    cut = p.shape[2] - op.step
                    dsts += [p[:, op.scratch_slot, :cut], p[:, op.scratch_slot, cut:]]
                    srcs += [p[:, op.src_slot, op.step :], p[:, op.src_slot, cut:]]
                else:
                    src = (
                        op.step_slot if p is ssm and not self.replayssm else op.src_slot
                    )
                    dsts.append(p[:, op.scratch_slot])
                    srcs.append(p[:, src])
        torch._foreach_copy_(dsts, srcs)
        if not self.replayssm:
            return
        cols = torch.tensor(
            [[op.src_slot, op.scratch_slot, op.step] for op in ops],
            dtype=torch.int64,
            pin_memory=True,
        ).to(conv.device, non_blocking=True)
        src, dst, steps = cols.unbind(1)
        # A slot a prefill wrote whole parks its cursor at -1: nothing to fold.
        self._materialize(
            src, dst, torch.where(runner.replayssm_write_pos[src] >= 0, steps, -1)
        )

    def _materialize(self, src, dst, steps) -> None:
        """`replayssm_materialize` over every layer in one launch."""
        runner = self.model_runner
        layers, num_slots = runner.mamba_v_cache.shape[:2]
        # Layer-major caches flatten to one (layer, slot) row axis.
        base = torch.arange(layers, device=src.device)[:, None] * num_slots
        replayssm_materialize(
            *(
                c.view(layers * num_slots, *c.shape[2:])
                for c in (
                    runner.mamba_v_cache,
                    runner.replayssm_buf_k,
                    runner.replayssm_buf_u,
                    runner.replayssm_buf_g,
                )
            ),
            runner.replayssm_write_pos.repeat(layers),
            (base + src).flatten(),
            (base + dst).flatten(),
            steps.repeat(layers),
            self.replayssm_max_query_len,
        )

    def warmup_per_req_cache(self) -> None:
        """Warm the shared self-copy and ReplaySSM's decode-image fold."""
        super().warmup_per_req_cache()
        if (
            not self.replayssm
            or self.model_runner.state_runtime.checkpoint_spec is None
        ):
            return
        if not self._checkpoint_copy_plan().num_spans:
            return
        # Compile the decode-image fold too; step -1 writes nothing.
        idx = torch.zeros(
            1, dtype=torch.int64, device=self.model_runner.mamba_v_cache.device
        )
        self._materialize(idx, idx, idx - 1)

    def state_entry_views(self, slot: int) -> list[torch.Tensor]:
        """One contiguous slice per (cache, layer) — the slot's whole state.

        Both caches are layer-major with the slot on axis 1, so one slot's rows
        are strided and there is no single range covering them. Slicing per
        layer makes each piece contiguous, which is what the staging packer
        requires; `relocate_state_slots` keeps its own strided views because
        `_foreach_copy_` has no such constraint and one launch beats `LAYERS`.

        One slot, not a request's whole set: a checkpoint is exactly the
        committed state (#2045), and the speculation scratch beside it is this
        request's own and resumable by nobody.
        """
        # Reject an out-of-range slot in BOTH directions, for parity with the
        # DSV4 twin (`deepseek_v4_attn.py`), whose `self._slot_views()[slot]` is
        # a list index and raises `IndexError` on a stray -1 *or* an
        # out-of-range positive. Here `cache[layer, slot : slot + 1]` clamps
        # silently instead: a -1 (the "no slot" sentinel used elsewhere on this
        # path) gathers/scatters the last slot's state under this request's
        # identity, and a too-large slot yields a zero-element view
        # (`numel() == 0`, no error) that the staging packer moves as 0 bytes --
        # `StateByteCodec.get` then returns True on state never written and the
        # request resumes on whatever the slot already held. Either way: silent
        # cross-request corruption. The upstream invariant is a real, in-range
        # slot (`StateSlotPool.pop` never returns negative, and
        # `_attach_state_slots` pops before requesting the load), so this guards
        # the shape rather than a demonstrated path; fail loudly if it is ever
        # violated instead of corrupting silently.
        num_slots = self.model_runner.mamba_k_cache.shape[1]
        if not 0 <= slot < num_slots:
            raise IndexError(
                f"state_entry_views: slot {slot} out of range [0, {num_slots})"
            )
        views = []
        for cache in (
            self.model_runner.mamba_k_cache,
            self.model_runner.mamba_v_cache,
        ):
            for layer in range(cache.shape[0]):
                views.append(cache[layer, slot : slot + 1])
        return views

    def state_slot_regions(self) -> tuple[list["KVTransferRegion"], int]:
        """RDMA regions for the state pool, addressed by state slot.

        The third view of the bytes `relocate_state_slots` moves and
        `state_entry_views` names, for the one consumer that needs neither a
        copy nor a view but an address: a peer's NIC.

        One region per (cache, layer), not per cache. A region resolves an
        index as `base + slot * unit`, so a slot's bytes must be contiguous
        and evenly strided -- true within a layer, false across them, since
        every cache is `(layer, slot) + state_shape` and a slot's rows are a
        layer-stride apart.

        Returns the regions and the pool's slot count. The count is the
        allocated width, not the live request count: it is what makes a
        region's extent, and both ends compute addresses from it.
        """
        from atom.kv_transfer.disaggregation.types import KVTransferRegion

        caches = slot_indexed_caches(self.model_runner, self.replayssm)
        num_slots = caches[0].shape[1]
        regions: list[KVTransferRegion] = []
        for cache in caches:
            assert cache.is_contiguous(), (
                "slot-indexed state cache must be contiguous: a transfer "
                "region addresses a slot as base + slot * unit_bytes"
            )
            assert cache.shape[1] == num_slots, (
                f"state caches disagree on slot count: {cache.shape[1]} != "
                f"{num_slots}; one slot index has to address all of them"
            )
            slot_bytes = math.prod(cache.shape[2:]) * cache.element_size()
            layer_bytes = num_slots * slot_bytes
            for layer in range(cache.shape[0]):
                regions.append(
                    KVTransferRegion(
                        base_addr=cache.data_ptr() + layer * layer_bytes,
                        total_bytes=layer_bytes,
                        unit_bytes=slot_bytes,
                    )
                )

        if self.replayssm:
            # The cursor has no layer axis -- one int32 per slot, shared by
            # every layer -- so the whole tensor is a single region whose unit
            # is one element. Without it the records above are unreadable: the
            # reader cannot tell which of them the sequence has committed.
            pos = self.model_runner.replayssm_write_pos
            regions.append(
                KVTransferRegion(
                    base_addr=pos.data_ptr(),
                    total_bytes=pos.numel() * pos.element_size(),
                    unit_bytes=pos.element_size(),
                )
            )

        return regions, num_slots

    def relocate_state_slots(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Relocate a live GDN state slot between Active Slot positions.

        A slot is one complete recurrent state and moves on its own. A request
        holding several — a committed state plus `num_spec` rollback slots —
        is several such moves, and the caller names each one, because nothing
        about the set is contiguous.

        GDN checkpoints by forking, not by copying, so this is not on the
        checkpoint path: it exists because moving the pool's boundary has to be
        able to relocate a slot that is in the way, and relocation is a byte
        move whatever mechanism the class uses to checkpoint. A backend
        declaring `StateTransfer.fork` therefore still owes this method. A P/D
        producer also stages a finished request's state into its transfer slot
        through it (`ModelRunner._process_kvconnector_output_relocating`).

        Under ReplaySSM the records and the cursor travel with the slot. They
        are not an accelerator for the state, they are part of it: the
        checkpoint alone only describes the sequence up to the last flush, and
        a slot relocated without them resumes against whatever the destination
        slot's previous tenant left behind.

        Both caches are layer-major with the slot as the second axis, so one
        slot's rows are strided rather than contiguous and there is no single
        range to copy. `_foreach_copy_` keeps it to one launch for the batch.
        The cursor is the exception — one entry per slot, no layer axis.
        """
        runner = self.model_runner
        caches = slot_indexed_caches(runner, self.replayssm)
        cursor = None
        if self.replayssm:
            # One entry per slot, no layer axis -- moved alongside, not with
            # the layer-major caches above.
            cursor = runner.replayssm_write_pos
        destinations, sources = [], []
        for src, dst in pairs:
            for cache in caches:
                destinations.append(cache[:, dst])
                sources.append(cache[:, src])
            if cursor is not None:
                destinations.append(cursor[dst : dst + 1])
                sources.append(cursor[src : src + 1])
        if destinations:
            torch._foreach_copy_(destinations, sources)

    def _conv_state_len(self) -> int:
        """Conv history the prefill conv kernel reads and writes: `kernel - 1`.

        Not the pool's window, which is `kernel - 1 + num_spec` wide for the
        decode path's speculation. `causal_conv1d_fn` reads a resumed state
        from positions `[0, kernel - 1)` of the slot and nothing past them, so
        a checkpoint has to put exactly those tokens exactly there.
        """
        return self.model_runner.config.hf_config.linear_conv_kernel_dim - 1

    def _midstep_min_offset(self) -> int:
        """Tokens of a forward a midstep checkpoint needs before its position.

        Every window a checkpoint holds is sliced out of the forward's own
        tokens; here that is the conv window, the `midstep_min_offset`
        `state_transfer` hands the scheduler. `_midstep_targets` asserts
        reservations against this value, so a subclass whose state has longer
        windows widens both (`Qwen4ExpMetadataBuilder`).
        """
        return self._conv_state_len()

    def _midstep_targets(self, batch: ScheduledBatch, grid: int) -> list:
        """Validate this step's nonempty checkpoint reservations."""
        # Every reservation is checked against the predicate the scheduler
        # placed it with, and raises if it fails: `commit_midstep` publishes
        # its hash after this forward regardless, so a target dropped here is
        # a findable checkpoint over unwritten bytes.
        return midstep_checkpoint_targets(
            batch.state_rows,
            batch.num_cached_tokens,
            batch.num_scheduled_tokens,
            batch.state_slots_committed,
            batch.state_save_all,
            num_slots=self.model_runner.mamba_k_cache.shape[1],
            grid=grid,
            min_offset=self._midstep_min_offset(),
        )

    def _needs_chunk_checkpoint_snapshots(self) -> bool:
        return True

    def _checkpoint_targets(self, batch: ScheduledBatch) -> dict | None:
        """Checkpoints this step reaches, as device index tensors.

        Every reserved position this step covers, `cached < p <= cached +
        scheduled`, is a target — INCLUDING one at the step's end. That end
        case needs its own copy like any other: the chunk kernel leaves the
        final state in the sequence's RUNTIME slot, and a checkpoint slot is
        never the runtime slot. Assuming otherwise leaves the checkpoint
        unwritten while `commit_midstep` publishes it anyway, so a later
        request resumes from whatever the slot's previous tenant left behind.

        `is_end` marks those targets, because their source differs: the state
        at the end of a sequence's tokens is not in `h`, which holds chunk
        boundaries strictly before the end — `chunk_offsets[row] + T // 64` is
        already the NEXT sequence's first chunk. It exists only in the runtime
        slot, so the kernel reads `runtime_slots[i]` instead.

        Built once per step, not per layer: every GDN layer copies the same
        targets, so the H2D transfer is hoisted here and each layer just
        launches one kernel over it.

        Offsets are relative to the start of the sequence's slice OF THIS
        STEP. `h` and the conv input only ever hold this step's tokens, and
        `cu_seqlens` / `chunk_offsets` locate each sequence within them — so
        the kernel reconstructs an absolute index as `cu_seqlens[row] + off`
        (conv) or `chunk_offsets[row] + off // 64` (SSM). Both bases are
        per-sequence; a shared base silently captures one sequence's state into
        another's checkpoint whenever a batch holds two prefills.

        A target needs the conv window's worth of this step's tokens before it,
        and an interior one must sit on the step's 64-token grid, because that
        is where `h` holds a state. `BlockManager.midstep_positions` only
        reserves positions that satisfy both (`midstep_target_ok`); one that
        does not reach here raises. Both halves of a checkpoint must land
        together — an SSM state at P paired with a conv window from elsewhere
        is silently wrong, and worse than no checkpoint at all, because it is
        findable.

        Slots, not a separate checkpoint region: a checkpoint here IS an
        ordinary pool slot, indexed exactly as every other slot on this path
        is. One slot is the whole checkpoint — a resumed prefix has no
        speculation to roll back, so it needs no scratch beside it.
        """
        if not any(batch.state_save_all):
            return None
        found = self._midstep_targets(batch, CHUNK_SIZE)
        if not found:
            return None

        def mk(col):
            return torch.tensor(col, dtype=torch.int32, device=self.device)

        rows, slots, offs, is_end, runtime = zip(*found)
        return {
            "rows": mk(rows),
            "slots": mk(slots),
            "offs": mk(offs),
            "is_end": mk(is_end),
            "runtime": mk(runtime),
            # Host-side, so nothing downstream waits on the device for them.
            "interior_host": [not e for e in is_end],
        }

    def prepare_state_indices(self, batch: ScheduledBatch, with_spec: bool = False):
        """Fill the index tensors the GDN kernels gather their state through.

        The seq's own slot list is written straight in — no base, no stride.
        The pool hands out slots one at a time and a request's set is not
        adjacent; the kernels never assumed it was (the ssm kernel loads each
        index out of this tensor, and the conv path is handed column 0 alone),
        so this is where a contiguity assumption would have been *invented*
        rather than a place one has to be honoured.

        Every row past the state-holding seqs is reset to PAD_SLOT_ID, which
        every GDN/KDA kernel skips. A forward publishes its rows out to
        `running_bs`, while only the scheduled seqs holding a state slot (those
        in `batch.state_slots`) are written here, so any other row would
        otherwise keep whatever the previous batch wrote there. The DP-sync dummy
        (`ModelRunner.dummy_execution`: no request, every row padding) is that
        case. An idle DP rank runs it while its own requests sit unscheduled, for
        example between prefill chunks while the PrefillDelayer holds. With a
        stale index its decode updates the conv and recurrent state of the
        first request of the rank's last real batch in place. That request then
        continues from a corrupted state. A prefix-cache checkpoint pending
        from that slot stores the corrupted state for every later hit on the
        prefix. TP-only serving never runs the dummy, which is why this only
        shows under DP attention.
        """
        self._check_state_indices_writable()
        non_spec_state_indices = self.non_spec_state_indices_tensor.np
        non_spec_state_indices_in = self.non_spec_state_indices_in_tensor.np
        spec_state_indices = self.spec_state_indices_tensor.np
        fork_srcs = getattr(batch, "state_fork_srcs", None) or ()
        self._has_state_fork = any(s >= 0 for s in fork_srcs)
        assert not (
            with_spec and self._has_state_fork and not self.spec_honours_state_fork()
        ), "state fork on the spec-decode path, which this model does not read"
        # (write slot, source slot) of the forked rows, for ReplaySSM.
        self._fork_slots = [
            (slots[0], src)
            for slots, src in zip(batch.state_slots, fork_srcs)
            if src >= 0
        ]
        num_state_rows = len(batch.state_slots)
        non_spec_state_indices[num_state_rows:] = PAD_SLOT_ID
        non_spec_state_indices_in[num_state_rows:] = PAD_SLOT_ID
        spec_state_indices[num_state_rows:] = PAD_SLOT_ID
        for idx, slots in enumerate(batch.state_slots):
            non_spec_state_indices[idx] = 0
            non_spec_state_indices_in[idx] = 0
            spec_state_indices[idx] = 0
            committed = slots[0]

            if not with_spec:
                non_spec_state_indices[idx] = committed
                # A forked seq reads the slot it published (or resumed from)
                # and writes the fresh one for this forward only. The source is
                # a checkpoint, which is one slot, so it needs no translation.
                src = fork_srcs[idx] if idx < len(fork_srcs) else -1
                non_spec_state_indices_in[idx] = src if src >= 0 else committed
            else:
                spec_state_indices[idx, : len(slots)] = slots
                # Same fork contract as the non-spec branch above; the
                # builder turns it into `spec_state_indices_in_tensor`.
                src = fork_srcs[idx] if idx < len(fork_srcs) else -1
                non_spec_state_indices_in[idx] = src if src >= 0 else committed
                if self.replayssm:
                    # ReplaySSM holds one slot per request, and that same index
                    # addresses the checkpoint pool and the record buffers
                    # alike. Mirror it into the 1-D tensor so `slot_idx` has
                    # somewhere to read it from -- the spec path otherwise
                    # fills only the 2-D one.
                    non_spec_state_indices[idx] = committed

    def spec_honours_state_fork(self) -> bool:
        """Whether the model's spec path reads `spec_state_indices_in_tensor`,
        so a state fork may land on a verify step (pp>1). Opt in per backend."""
        return False

    def _takes_tail_one(self, batch: ScheduledBatch) -> bool:
        """Whether the step's tail runs in one launch with its token tables
        (``ATOM_DECODE_TAIL_ONE_LAUNCH``): a decode alone, without a state fork,
        whose indexer reads such tables."""
        return (
            self._tail_one
            and not batch.is_dummy_run
            and batch.total_seqs_num == batch.total_seqs_num_decode
            and not self._has_state_fork
            and batch.num_spec_step > 0
            and getattr(self, "indexes_by_token_table", False)
        )

    def _counts_on_device(self) -> bool:
        """Whether a launch behind the step's upload has stored its accepted counts in
        `num_accepted_tokens`, ahead of the tail; the host may not know them yet."""
        return False

    def _accepted_tokens(self, rows: int) -> np.ndarray:
        """``rows`` requests' `num_bonus + 1`, 1 past the ones that have it."""
        num_bonus = self.model_runner.tokenID_processor.num_bonus
        host = np.ones(rows, dtype=np.int32)
        if num_bonus is not None:
            counts = np.asarray(num_bonus, dtype=np.int32)[:rows]
            host[: len(counts)] = counts + 1
        return host

    def prepare_num_accepted_tokens(self, batch: ScheduledBatch):
        """Publish `num_bonus + 1` per request, 1 everywhere else, in one copy.

        The counts arrive on the host, and assigning them element by element
        made each one a blocking `hipMemcpyWithStream`: the first drained the
        stream, the rest cost ~13us each, so the decode prep grew with batch.

        One non-blocking copy of the whole row replaces the reset and the
        writes. The destination stays the same tensor -- a captured graph and
        `replayssm_commit` read it by address -- and a pageable source of this
        size (4 B x max_bs, far below `_PAGEABLE_H2D_LIMIT`) is staged by the
        driver and returns without waiting on queued work. A pinned
        `CpuGpuBuffer` is not used: its GPU half would be per PP ring slot,
        while this destination is one tensor shared by every slot.
        """
        num_bonus = self.model_runner.tokenID_processor.num_bonus
        if num_bonus is None:
            self.num_accepted_tokens.fill_(1)
            return
        num_bonus = np.asarray(num_bonus, dtype=np.int32)
        host = np.ones(self.num_accepted_tokens.shape, dtype=np.int32)
        host[: num_bonus.shape[0]] = num_bonus + 1
        self.num_accepted_tokens.copy_(torch.from_numpy(host), non_blocking=True)

    def prepare_gdn_metadata(
        self,
        batch: ScheduledBatch,
        attn_metadata: AttentionMetaData,
        is_prefill: bool = False,
        *,
        prepare_block_tables: bool = True,
        running_tokens: int = 0,
        fused_spec_tail: bool = False,
    ) -> GDNAttentionMetadata:
        """``fused_spec_tail``: the caller writes the spec masks and advances
        the record cursor itself (`_spec_decode_tail`)."""

        num_decodes = batch.total_seqs_num_decode
        num_prefills = batch.total_seqs_num_prefill
        num_decode_tokens = batch.total_tokens_num_decode
        num_prefill_tokens = batch.total_tokens_num_prefill
        num_reqs = batch.total_seqs_num
        if prepare_block_tables:
            self.prepare_block_tables(batch)

        # Prefill only: `stage_prefill` publishes this out to `running_bs`,
        # for a draft pass that follows. Decode's padding is older
        # than that and everything below is written for it.
        query_start_loc = attn_metadata.cu_seqlens_q
        if is_prefill:
            query_start_loc = query_start_loc[: num_prefills + 1]
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        query_start_loc_cpu = None

        def state_indices(buffer):
            # The slots went up with the attention metadata
            # (`stage_prefill` / `stage_decode`).
            return buffer.gpu[:num_reqs]

        if not self.use_spec_decode or is_prefill:
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = spec_state_indices_in_tensor = None
            non_spec_state_indices_tensor = state_indices(
                self.non_spec_state_indices_tensor
            )
            # Always its own buffer, never aliased to the write tensor: this
            # branch also serves non-spec decode, which runs from a captured
            # CUDAGraph where the argument address is baked in at capture.
            non_spec_state_indices_in_tensor = state_indices(
                self.non_spec_state_indices_in_tensor
            )
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            if is_prefill and envs.ATOM_GDN_PREFILL_NO_WAIT:
                query_start_loc_cpu = torch.tensor(
                    [0, *accumulate(batch.num_scheduled_tokens[:num_prefills])],
                    dtype=torch.int32,
                )
            num_accepted_tokens = None
            spec_sequence_masks = None
            num_spec_decodes = 0
            num_spec_decode_tokens = 0
        else:
            if not (fused_spec_tail and self._takes_tail_one(batch)):
                self.prepare_num_accepted_tokens(batch)
            # The published query prefix (including graph padding) ends at
            # the scheduled token count. Use its CPU value so ragged decode
            # does not synchronize the device just to size an index view.
            spec_token_size = min(
                num_decodes * (self.num_spec + 1), batch.total_tokens_num
            )
            # The token range is immutable. Masks must be restored when a
            # larger batch reuses entries padded False by a smaller batch.
            spec_token_indx = self.spec_token_indx[:spec_token_size]
            non_spec_token_indx = self.non_spec_token_indx[:0]
            spec_sequence_masks = self.spec_sequence_masks[:num_reqs]
            if envs.ATOM_K31_TAIL:
                # A step of the requests and lengths of the one before finds the
                # masks and query offsets as that one left them, whichever way it
                # wrote them.
                layout = (num_reqs, num_decodes, tuple(batch.num_scheduled_tokens))
                self._spec_layout_kept = layout == self._spec_layout
                self._spec_layout = layout
            if not (fused_spec_tail or self._spec_layout_kept):
                spec_sequence_masks.fill_(True)
            spec_state_indices_tensor = state_indices(self.spec_state_indices_tensor)
            non_spec_state_indices_tensor = None
            # Only when forked: every other spec step ships None, as before.
            # A fork runs eagerly (pp>1), so a fresh read-side table is fine.
            non_spec_state_indices_in_tensor = spec_state_indices_in_tensor = None
            if self._has_state_fork:
                non_spec_state_indices_in_tensor = state_indices(
                    self.non_spec_state_indices_in_tensor
                )
                spec_state_indices_in_tensor = fork_read_table(
                    spec_state_indices_tensor, non_spec_state_indices_in_tensor
                )
            spec_query_start_loc = query_start_loc
            non_spec_query_start_loc = None
            num_accepted_tokens = self.num_accepted_tokens[:num_reqs]
            num_spec_decodes = num_decodes
            num_prefills = 0
            num_decodes = 0
            num_spec_decode_tokens = num_decode_tokens
            num_decode_tokens = 0
            num_prefill_tokens = 0

        if num_prefills > 0:
            # Tokens already folded into each request's state before this
            # forward: earlier prefill chunks, or a resumed state checkpoint.
            # It has to be the chunk's START offset — `attn_metadata`'s
            # `context_lens` is the END (cached + scheduled) and would claim an
            # incoming state on a cold first chunk, making the recurrence start
            # from whatever the recycled state group still held. The backend
            # leaves `num_cached_tokens` None when no row has any, which is the
            # same all-False answer.
            cached = attn_metadata.num_cached_tokens
            has_initial_state = (
                cached[:num_prefills] > 0
                if cached is not None
                else torch.zeros(num_prefills, dtype=torch.bool, device=self.device)
            )
            # Sized for every row the conv is handed: a split KDA layer hands
            # it a token-graph bucket's (`_kda_recurrence`), and `causal_conv1d_fn`
            # rebuilds a map sized for fewer rows in every layer.
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc,
                    max(batch.total_tokens_num, running_tokens),
                )
            )
        else:
            has_initial_state = None

        no_initial_state = None
        non_spec_state_indices_i64 = non_spec_state_indices_in_i64 = None
        if has_initial_state is not None and non_spec_state_indices_tensor is not None:
            no_initial_state = ~has_initial_state
            non_spec_state_indices_i64 = non_spec_state_indices_tensor.long()
            non_spec_state_indices_in_i64 = non_spec_state_indices_in_tensor.long()

        gdn_attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=batch.total_tokens_num,
            has_initial_state=has_initial_state,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            non_spec_query_start_loc_cpu=query_start_loc_cpu,
            spec_state_indices_tensor=spec_state_indices_tensor,
            spec_state_indices_in_tensor=spec_state_indices_in_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            non_spec_state_indices_in_tensor=non_spec_state_indices_in_tensor,
            no_initial_state=no_initial_state,
            non_spec_state_indices_i64=non_spec_state_indices_i64,
            non_spec_state_indices_in_i64=non_spec_state_indices_in_i64,
            has_state_fork=self._has_state_fork,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
        )
        if self.replayssm:
            self._attach_replayssm(
                gdn_attn_metadata, num_reqs, is_prefill, commit=not fused_spec_tail
            )
        return gdn_attn_metadata

    def _attach_replayssm(
        self,
        md: GDNAttentionMetadata,
        num_reqs: int,
        is_prefill: bool,
        commit: bool = True,
    ) -> None:
        """Fill the ReplaySSM fields and move the record cursor exactly once;
        with ``commit`` false the caller moves it (`_spec_decode_tail`).

        The cursor advance is a *forward-level* action, not a layer-level one:
        every linear-attention layer in the step must see the same `write_pos`,
        so it happens here (metadata prep, outside any captured graph) rather
        than inside the layer kernel.
        """
        slot_idx = self.non_spec_state_indices_tensor.gpu[:num_reqs]
        write_pos = self.model_runner.replayssm_write_pos
        md.replayssm = True
        md.slot_idx = slot_idx
        md.write_pos = write_pos
        md.replayssm_cache_len = self.replayssm_cache_len
        md.replayssm_route = self.replayssm_route
        md.replayssm_max_query_len = self.replayssm_max_query_len

        if is_prefill:
            # A prefill (re)initialises the checkpoint wholesale via the
            # chunked prefill (Triton or FlyDSL) and writes NO records, so the
            # next forward must fold none.  Parking the cursor at -1 rather than 0
            # is what says that: `num_bonus` is 0 on the first decode after a
            # prefill, so the commit below would otherwise advance 0 -> 1 and
            # fold record 0 -- which this generation never wrote, and which on
            # a reused slot still holds the previous tenant's.  The sentinel is
            # also what makes slot reuse safe without a block-manager hook.
            # Drop any PAD before indexing. `per_req_cache_groups` is filtered
            # to non-negative groups, so it can be shorter than `num_reqs` and
            # leave stale tail entries in the slice -- and a stale tail from a
            # decode step is PAD_SLOT_ID. index_fill_ would read that as "from
            # the end" and park a live, unrelated slot's cursor.
            if not envs.ATOM_GDN_PREFILL_NO_WAIT:
                live = slot_idx[slot_idx >= 0].to(torch.int64)
                write_pos.index_fill_(0, live, -1)
                return
            # A minimum, not a masked index: the mask's row count would have to
            # come back to the host, which waits for everything queued before
            # it. -1 is the smallest cursor there is; a PAD minimizes slot 0
            # with a value that changes nothing.
            parked = torch.where(
                slot_idx >= 0, -1, torch.iinfo(write_pos.dtype).max
            ).to(write_pos.dtype)
            write_pos.scatter_reduce_(
                0, slot_idx.clamp(min=0).to(torch.int64), parked, reduce="amin"
            )
            return

        if self._fork_slots:
            # A fork's write slot starts from the source checkpoint alone (the
            # kernel wrapper seeds it), so park its cursor like a prefill's:
            # otherwise it folds the slot's previous tenant's records.
            # Pinned: a pageable H2D syncs the stream.
            fork = torch.tensor(list(zip(*self._fork_slots)), pin_memory=True)
            fork = fork.to(write_pos.device, non_blocking=True)
            write_pos.index_fill_(0, fork[0], -1)
            md.replayssm_fork_slots = fork

        # Decode: apply the PREVIOUS step's accepted counts.  For non-spec
        # decode `num_accepted_tokens` stays at its initialised value of 1,
        # which is exactly one committed token per step.
        if commit:
            replayssm_commit(
                write_pos,
                slot_idx,
                self.num_accepted_tokens[:num_reqs],
                self.replayssm_max_query_len,
                self.replayssm_cache_len,
            )

    def _attach_gdn_decode_metadata(
        self,
        batch,
        attn_metadata,
        *,
        prepare_block_tables: bool = True,
    ) -> None:
        num_decodes = batch.total_seqs_num_decode
        fused_spec_tail = (
            self._fused_spec_tail
            and batch.total_seqs_num == num_decodes
            and not self._has_state_fork
        )
        gdn_metadata = self.prepare_gdn_metadata(
            batch,
            attn_metadata,
            prepare_block_tables=prepare_block_tables,
            fused_spec_tail=fused_spec_tail,
        )

        # The state slots past `num_decodes` are PAD already: published from
        # the host with the attention metadata (`stage_decode`).
        if fused_spec_tail and self._takes_tail_one(batch):
            self._spec_decode_tail(gdn_metadata, num_decodes, attn_metadata)
        elif fused_spec_tail:
            self._spec_decode_tail(gdn_metadata, num_decodes)
        elif self.use_spec_decode:
            if not self._spec_layout_kept:
                self.spec_sequence_masks[num_decodes:].fill_(False)

                self.spec_query_start_loc[: num_decodes + 1].copy_(
                    gdn_metadata.spec_query_start_loc[: num_decodes + 1],
                    non_blocking=True,
                )
                # Broadcast the final prefix directly: fill_(GPU scalar) creates
                # a temporary device allocation on ROCm.
                self.spec_query_start_loc[num_decodes + 1 :].copy_(
                    self.spec_query_start_loc[num_decodes : num_decodes + 1],
                    non_blocking=True,
                )
            gdn_metadata.spec_query_start_loc = self.spec_query_start_loc[
                : num_decodes + 1
            ]

            self.num_accepted_tokens[num_decodes:].fill_(1)
            gdn_metadata.num_accepted_tokens = self.num_accepted_tokens[:num_decodes]
        else:
            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                gdn_metadata.non_spec_query_start_loc[: num_decodes + 1],
                non_blocking=True,
            )
            self.non_spec_query_start_loc[num_decodes + 1 :].copy_(
                self.non_spec_query_start_loc[num_decodes : num_decodes + 1],
                non_blocking=True,
            )
            gdn_metadata.non_spec_query_start_loc = self.non_spec_query_start_loc[
                : num_decodes + 1
            ]

        attn_metadata.gdn_metadata = gdn_metadata

    def _spec_decode_tail(
        self, gdn_metadata, num_decodes: int, attn_metadata=None
    ) -> None:
        """The spec branch above and the masks and cursor advance
        `prepare_gdn_metadata` left to it, in one launch
        (ATOM_GDN_FUSED_SPEC_TAIL). With ``attn_metadata``
        (ATOM_DECODE_TAIL_ONE_LAUNCH) its token block tables too, and the
        accepted counts from where the step's upload left them, where it had any."""
        replay = self.replayssm
        slot_idx = self.non_spec_state_indices_tensor.gpu
        accepted = self.num_accepted_tokens
        if attn_metadata is not None and not self._counts_on_device():
            accepted = self.model_runner.forward_vars["staged_accepted_tokens"].gpu
        args = (
            self.spec_sequence_masks,
            self.spec_query_start_loc,
            gdn_metadata.spec_query_start_loc,
            accepted,
            self.num_accepted_tokens,
            self.model_runner.replayssm_write_pos if replay else slot_idx,
            slot_idx,
            num_decodes,
            self.replayssm_max_query_len,
            self.replayssm_cache_len,
        )
        shape = {
            "N_ROWS": self.max_bs,
            "REPLAY": replay,
            "BLOCK": triton.next_power_of_2(self.max_bs + 1),
        }
        if attn_metadata is None:
            _gdn_spec_decode_tail_kernel[(1,)](*args, **shape, num_warps=1)
        else:
            rows = attn_metadata.token_block_tables
            owner = getattr(self.model_runner, "h2d_owner", None)
            promise = getattr(getattr(owner, "completion", None), "promise", None)
            word, number = (slot_idx, 0) if promise is None else promise()
            _decode_tail_launch[(1 + rows.shape[0],)](
                *args,
                attn_metadata.block_tables,
                self.model_runner.forward_vars["batch_id_per_q_token"].gpu,
                rows,
                word,
                number,
                COLS=rows.shape[1],
                BLOCK_COLS=triton.next_power_of_2(rows.shape[1]),
                TELL=promise is not None,
                **shape,
                num_warps=1,
            )
        gdn_metadata.spec_query_start_loc = self.spec_query_start_loc[: num_decodes + 1]
        gdn_metadata.num_accepted_tokens = self.num_accepted_tokens[:num_decodes]

    def _build_gdn_capture_metadata(self, bs: int):
        self._spec_layout = None  # a capture's forwards are of another layout
        if self.use_spec_decode:
            gdn_metadata = GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=0,
                num_decode_tokens=0,
                num_spec_decodes=bs,
                num_spec_decode_tokens=bs * (self.num_spec + 1),
                num_actual_tokens=bs * (self.num_spec + 1),
                has_initial_state=None,
                spec_query_start_loc=self.spec_query_start_loc[: bs + 1],
                non_spec_query_start_loc=None,
                spec_state_indices_tensor=self.spec_state_indices_tensor.gpu[:bs],
                non_spec_state_indices_tensor=None,
                spec_sequence_masks=self.spec_sequence_masks[:bs],
                spec_token_indx=self.spec_token_indx[: bs * (self.num_spec + 1)],
                non_spec_token_indx=self.non_spec_token_indx[:0],
                num_accepted_tokens=self.num_accepted_tokens[:bs],
                nums_dict=None,
                batch_ptr=None,
                token_chunk_offset_ptr=None,
            )
        else:
            gdn_metadata = GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=bs,
                num_decode_tokens=bs,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=bs,
                has_initial_state=None,
                spec_query_start_loc=None,
                non_spec_query_start_loc=self.non_spec_query_start_loc[: bs + 1],
                spec_state_indices_tensor=None,
                non_spec_state_indices_tensor=self.non_spec_state_indices_tensor.gpu[
                    :bs
                ],
                non_spec_state_indices_in_tensor=(
                    self.non_spec_state_indices_in_tensor.gpu[:bs]
                ),
                spec_sequence_masks=None,
                spec_token_indx=None,
                non_spec_token_indx=None,
                num_accepted_tokens=None,
                nums_dict=None,
                batch_ptr=None,
                token_chunk_offset_ptr=None,
            )
        if self.replayssm:
            # Capture-time only wires up the (address-stable) buffers; the
            # cursor is deliberately NOT advanced here.  Warmup and capture
            # replay dummy batches, and letting them commit would leave real
            # sequences resuming from records that were never written.
            gdn_metadata.replayssm = True
            gdn_metadata.slot_idx = self.non_spec_state_indices_tensor.gpu[:bs]
            gdn_metadata.write_pos = self.model_runner.replayssm_write_pos
            gdn_metadata.replayssm_cache_len = self.replayssm_cache_len
            gdn_metadata.replayssm_route = self.replayssm_route
            gdn_metadata.replayssm_max_query_len = self.replayssm_max_query_len
        return gdn_metadata


# ``GDNAttentionMetadataBuilder`` is shared, so the model name is the gate.
# Turning PAGE copies on for every subclass would aim the image at MHA
# regions. Subclasses answer `_wants_paged_checkpoints` themselves. The set is
# only the hybrids whose full attention is ordinary MHA: Qwen3-Next and Qwen3.5.
#
# These are text-config ``model_type`` values. A Qwen3.5 wrapper may report
# ``qwen3_5_moe``; ``get_hf_text_config`` peels that to ``qwen3_5_moe_text``
# before the membership test. Kimi needs no such set: its builder is only
# constructed for ``kimi_linear``.
GDN_PAGE_CHECKPOINT_MODEL_TYPES = frozenset(
    {"qwen3_next", "qwen3_next_mtp", "qwen3_5_text", "qwen3_5_moe_text"}
)


def paged_checkpoints_deployable(config) -> bool:
    """False under pipeline parallelism or RapidServe (`_uses_paged_checkpoints`)."""

    return not (config.pipeline_parallel_size > 1 or config.enable_rapidserve)


def draft_kv_write_slots(
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
    num_rows: int,
) -> torch.Tensor:
    """KV slot of each row's newest token, `context_lens - 1`, written to `out`.

    `block_tables[row, pos // block_size] * block_size + pos % block_size`,
    the slot the target's own `slot_mapping` gives that position. Rows from
    `num_rows` on are padding and get -1, which the cache kernels skip.

    On the GPU this is the MHA builder's one-launch kernel; elsewhere (CPU
    tests) the same arithmetic in torch.
    """
    rows = out.shape[0]
    if out.is_cuda:
        _mtp_prepare_decode_metadata_kernel[(max(1, triton.cdiv(rows, 128)),)](
            context_lens,
            block_tables,
            out,
            context_lens,  # positions_in: unread, update_positions is False
            context_lens,  # positions_out: unread
            out,  # last_token_indices: unread
            rows,
            num_rows,
            False,  # skip_update
            False,  # update_context_lens: the proposer already bumped them
            False,  # update_positions
            False,  # select_positions
            block_size,
            block_tables.stride(0),
            1,
            BLOCK=128,
        )
    else:
        pos = (context_lens[:num_rows].to(torch.int64) - 1).clamp(min=0)
        page = block_tables[:num_rows].gather(1, (pos // block_size).unsqueeze(1))
        out[:num_rows] = page.squeeze(1).to(torch.int64) * block_size + pos % block_size
        out[num_rows:] = -1
    return out


class GDNAttentionMetadataBuilder(GDNStateMixin, AiterAttentionMetadataBuilder):
    BACKEND: ClassVar[type[AiterBackend]] = GDNAttentionBackend
    reorder_batch_threshold: int = 1
    # `prepare_mtp_decode` below regenerates kv_indices and nothing else, so it
    # cannot absorb the position bump the fused path hands off to the backend.
    # Inherited as True from the MHA builder, which made `EagleProposer` pass
    # `update_context_lens` / `positions_out` into a signature that has neither.
    fuse_mtp_decode_position_update = False

    def _uses_paged_checkpoints(self) -> bool:
        """PAGE image for the Qwen GDN hybrids, whose pages are the MHA pool or,
        for Qwen3.8, the QSA arena; fork otherwise.

        Off under pipeline parallelism and RapidServe. ``get_num_blocks``
        raises when a copying transfer meets either, and answering yes there
        would turn "this model keeps fork-slot checkpoints" into "this model
        does not start". Kimi's ``_uses_paged_checkpoints`` has only the
        RapidServe switch, since its PAGE checkpoints span pipeline stages,
        and no model-type set, because that builder is Kimi-only.
        """

        config = self.model_runner.config
        if not paged_checkpoints_deployable(config):
            return False
        return self._wants_paged_checkpoints(config)

    def _wants_paged_checkpoints(self, config) -> bool:
        from atom.utils import get_hf_text_config

        text = get_hf_text_config(config.hf_config)
        return getattr(text, "model_type", None) in GDN_PAGE_CHECKPOINT_MODEL_TYPES

    def state_transfer(self) -> StateTransfer:
        """PAGE image for Qwen GDN hybrids; fork for everyone else.

        Pipeline parallelism and RapidServe stay on fork so sizing does not
        refuse to start.
        """

        if not self._uses_paged_checkpoints():
            return super().state_transfer()

        shape_k, shape_v = self._state_shape_for_runner()
        dtype_k, dtype_v = self._state_dtypes()
        # Same fields Kimi spells inline in ``state_transfer``. ``order`` is
        # the one fact the shapes cannot say. ``spec`` changes the conv
        # window. ``tp`` is in the id because the heads are sharded.
        layout_id = (
            "gdn-paged-state-v1"
            f":layers={self.num_state_layers()}"
            f":conv={tuple(shape_k)},{dtype_k}"
            f":ssm={tuple(shape_v)},{dtype_v}"
            ":order=conv-all-layers,ssm-all-layers"
            f":tp={get_tp_group().world_size}"
            f":spec={self.num_spec}"
            ":carry=all"
        )
        if not envs.ATOM_GDN_STATE_MIDSTEP:
            return StateTransfer.copy(layout_id, decode_keep=self._decode_keep())
        from atom.model_ops.fla_ops.chunk import CHUNK_SIZE

        # Midstep: positions inside a forward are snapshotted from the chunk
        # kernel's `h` into a scratch slot and stored from there, so prefill
        # is no longer cut onto rungs. The grid is the kernel's chunk, counted
        # from each forward's start; the offset is the conv window it slices.
        return StateTransfer.copy(
            layout_id,
            readable_midstep=True,
            midstep_grid=CHUNK_SIZE,
            midstep_min_offset=self._midstep_min_offset(),
            decode_keep=self._decode_keep(),
        )

    def checkpoint_page_unit_bytes(self) -> int | None:
        """Bytes of one PAGE block that a transfer actually publishes.

        ``ModelRunner`` sizes the checkpoint unit from this builder's own PAGE
        ``entry_bytes`` unless a backend returns a number here. ``None`` keeps
        that charged size. Kimi's MLA pool needs no override: its charged
        entry is exactly the rows the page geometry walks.

        Qwen's ``MhaKvPool`` does not work that way. The pool is one
        allocation ATOM lays out itself. Each field (K, V, scale) is rounded
        up to 256 bytes so a kernel sees aligned rows, and ``entry_bytes``
        bills those gaps. ``region_tensors()`` publishes only the real fields,
        so the gaps are not a region. ``lmcache_mp`` requires the checkpoint
        unit to equal the sum of the published regions; leaving the spec at
        ``entry_bytes`` makes ``_page_unit_regions`` reject the mismatch.
        BF16 fields are often already aligned, so the two sizes coincide.
        Narrow dtypes (FP8, INT8) are where the padding dominates and the
        sizes diverge.

        The vLLM plugin never consults this. It is handed the tensors to move
        and sums ``numel * element_size``, which is already the published
        bytes. There is no second, padded charge to reconcile.
        """

        if not self._uses_paged_checkpoints():
            return None
        published = self._published_page_unit_bytes()
        if published <= 0:
            raise RuntimeError("GDN PAGE checkpoint has no published PAGE bytes")
        return published

    def _published_page_unit_bytes(self) -> int:
        """Bytes one block publishes; asked at sizing, before any pool exists."""
        return layer_major_page_unit_bytes(self._declare_kv_pools().values())

    def _page_unit_pools(self) -> list:
        """Pools holding the PAGE image, in published order. A builder that
        keeps its pages elsewhere overrides this and
        ``_published_page_unit_bytes``."""
        return list(self.kv_pools.values())

    def release_kv_pools(self) -> None:
        # The region cache is keyed on the pool objects.
        self._page_unit_region_cache = None
        super().release_kv_pools()

    def _page_unit_regions(self) -> tuple[np.ndarray, np.ndarray]:
        """Where a scheduler block sits in the pools `_page_unit_pools` names.

        The mixin raises: it knows the state planes, not this pool. The
        addresses have to match ``get_kv_transfer_tensors`` or the copy and
        ``lmcache_mp`` would name different bytes.
        """
        pools = self._page_unit_pools()
        # Keyed on the pool objects, whose regions do not move while they are
        # allocated (`release_kv_pools` drops it).
        cached = getattr(self, "_page_unit_region_cache", None)
        if (
            cached is not None
            and len(cached[0]) == len(pools)
            and all(a is b for a, b in zip(cached[0], pools))
        ):
            return cached[1]
        key = tuple(pools)
        regions = layer_major_page_unit_regions(pools)
        runtime = getattr(self.model_runner, "state_runtime", None)
        spec = None if runtime is None else runtime.checkpoint_spec
        owned = int(regions[1].sum())
        if spec is not None and owned != spec.page_unit_bytes:
            raise RuntimeError(
                f"a PAGE unit is {spec.page_unit_bytes} B but the published regions "
                f"cover {owned} B"
            )
        self._page_unit_region_cache = (key, regions)
        return regions

    def _page_unit_bases(self, unit_ids):
        return layer_major_page_unit_bases(self._page_unit_regions(), unit_ids)

    def _page_unit_stream_sizes(self, units: int):
        return layer_major_page_unit_stream_sizes(self._page_unit_regions(), units)

    def page_unit_views(self, unit_ids):
        """Views of one checkpoint image, for the in-process state tier.

        The tier packs these bytes and unpacks them into ``state_entry_views``.
        The copy plan already wrote the slot stream across these regions, so
        the two orders are the same byte sequence once the tail is trimmed to
        ``image_bytes``.
        """
        self._page_unit_regions()
        runtime = getattr(self.model_runner, "state_runtime", None)
        spec = None if runtime is None else runtime.checkpoint_spec
        image_bytes = int(getattr(spec, "image_bytes", 0) or 0) if spec else 0
        return layer_major_page_unit_views(
            self._page_unit_pools(), unit_ids, image_bytes=image_bytes
        )

    def page_unit_segments(self, unit_ids):
        """``page_unit_views`` as raw addresses and sizes, for the store's gather."""
        regions = self._page_unit_regions()
        spec = self.model_runner.state_runtime.checkpoint_spec
        return layer_major_page_unit_segments(
            regions,
            unit_ids,
            entries=self._page_unit_pools()[0].entries,
            image_bytes=int(spec.image_bytes),
        )

    def get_kv_transfer_tensors(self):
        """MHA PAGE regions, plus the native checkpoint contract for lmcache_mp."""

        return self._with_paged_state_contract(super().get_kv_transfer_tensors())

    def _with_paged_state_contract(self, transfer):
        """Attach the checkpoint contract to `transfer`'s PAGE regions, checked
        against the pools' declared offsets (``region_layout``): the published
        views and ``_page_unit_regions`` would move together."""

        if transfer is None or not self._uses_paged_checkpoints():
            return transfer
        spec = self.model_runner.state_runtime.checkpoint_spec
        if spec is None:
            return transfer
        bases, _ = self._page_unit_regions()
        count = len(bases)
        published = [
            (page.region.base_addr, page.region.unit_bytes)
            for page in transfer.pages[:count]
        ]
        expected = [
            region
            for pool in self._page_unit_pools()
            for region in pool.region_layout()
        ]
        if published != expected:
            raise RuntimeError(
                "GDN transfer regions do not match its checkpoint PAGE unit: "
                f"{len(transfer.pages)} published, {count} in a unit"
            )
        transfer.paged_state_checkpoint_spec = spec
        transfer.execute_paged_state_copies = self.execute_paged_state_copies
        transfer.paged_state_region_count = count
        transfer.native_state_tp_replication_factor = 1
        return transfer

    def _module_kinds(self, module) -> tuple:
        """The MHA row spaces, plus a slot for every linear-attention layer."""
        if hasattr(module, "base_linear_attention"):
            return (LINEAR_STATE_ROWS,)
        return super()._module_kinds(module)

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """GDN hybrid: a paged KV pool holding ONLY the full-attention layer
        slots, plus the per-request state pool for the linear-attention
        layers (`GDNStateMixin.state_spec`).

        The parent prices and allocates that pool unchanged: a linear-attention
        layer is not a module it owns, so counting the modules leaves it out
        without this class saying which layers those are.
        """
        return [page_pool(self._paged_entry_bytes()), self.state_spec()]

    def build_kv_cache_tensor(self, module):
        """Dispatch by module type:

        - `base_linear_attention` (GDN linear attention) → wrap the slot
          slice of mamba_k_cache / mamba_v_cache
        - everything else → defer to
          AiterAttentionMetadataBuilder.build_kv_cache_tensor
        """
        if hasattr(module, "base_linear_attention"):
            from atom.config import KVCacheTensor

            runner = self.model_runner
            # This module's slot: the mamba pool holds one per
            # linear-attention layer, and its rows are those modules.
            gdn_idx = self.pool_rows[LINEAR_STATE_ROWS][module]
            return KVCacheTensor(
                layer_num=module.layer_num,
                k_cache=runner.mamba_k_cache[gdn_idx],
                v_cache=runner.mamba_v_cache[gdn_idx],
                k_scale=None,
                v_scale=None,
                replay_buf_k=(
                    runner.replayssm_buf_k[gdn_idx] if self.replayssm else None
                ),
                replay_buf_u=(
                    runner.replayssm_buf_u[gdn_idx] if self.replayssm else None
                ),
                replay_buf_g=(
                    runner.replayssm_buf_g[gdn_idx] if self.replayssm else None
                ),
                replay_flush_arrivals=(
                    runner.replayssm_flush_arrivals[gdn_idx] if self.replayssm else None
                ),
                replay_flush_wait=(
                    self.replayssm_flush_wait if self.replayssm else None
                ),
                # Slot-addressed recurrent state, not paged KV. It has to be
                # registered (the linear-attention forward reads its state out
                # of `kv_cache_data`), but no block-addressed mover may touch it.
                per_request_state=True,
            )
        return super().build_kv_cache_tensor(module)

    def prepare_mtp_decode(
        self,
        bs: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        positions: torch.Tensor,  # [total_tokens] int32
        only_update: bool = False,
        num_reject_tokens=None,
    ):
        running_bs = int(positions.shape[-1])  # rows; see the base contract
        var = self.model_runner.forward_vars

        # GDN hybrid models use paged KV cache for full-attention layers.
        # Regenerate kv_indices for the new max_seqlen_k after adding a
        # draft token; kv_indptr stays unchanged (block count is stable).
        # Note: only_update and num_reject_tokens are unused here — GDN's
        # paged attention does not use persistent worker buffers that need
        # incremental updates (unlike MLA). The full kv_indices regeneration
        # is always correct regardless of the update mode.
        kv_indptr = var["kv_indptr"].gpu[: running_bs + 1]
        kv_indices_generate_triton(
            var["block_tables"].gpu[:running_bs],
            var["kv_indices"].gpu,
            kv_indptr,
            self.block_ratio,
            max_seqlen_k,
        )

        result = {}
        if self.block_size == 1024:
            result = self.set_aiter_persistent_worker_buffers(
                running_bs, var["max_qlen"]
            )
        # The draft advanced context_lens, and the planner bakes per-task tile
        # ranges from it. Inheriting prepare_decode's plan would attend over the
        # pre-bump context -- a wrong answer, and one the op cannot detect: the
        # shape guard only compares batch and kv-head count.
        result["flydsl_work_plan"] = self.refresh_flydsl_plan(
            var["context_lens"].gpu[:running_bs]
        )
        # Where the draft token this step writes goes. Returned, because a
        # builder that returns no `slot_mapping` sends `EagleProposer` down its
        # MLA branch, `kv_indices[kv_indptr[1:] - 1]`: a token slot at page
        # size 1, but here a PAGE id, which the draft's KV write then treats as
        # a token slot. That lands the MTP layer's K/V in block `id //
        # block_size` -- some other request's KV, or the units of a PAGE state
        # checkpoint, whose image then restores corrupted.
        # A warmup's fabricated context_lens can point past block_tables, and
        # an idle rank's draft writes nowhere anyway: every row is padding.
        dummy = get_forward_context().context.is_dummy_run
        result["slot_mapping"] = draft_kv_write_slots(
            var["context_lens"].gpu[:running_bs],
            var["block_tables"].gpu,
            self.model_runner.block_size,
            var["slot_mapping"].gpu[:running_bs],
            0 if dummy else bs,
        )
        return result

    def build_for_cudagraph_capture(self, bs: int, *, decode_ubatch_slices=None):
        if decode_ubatch_slices is not None:
            raise ValueError(
                "GDN builds no micro-batch metadata; TBO is refused for its "
                "models (`Config._check_tbo_support`)"
            )
        var = self.model_runner.forward_vars
        if self.block_size == 1024:
            ctx_pa_ps = self.set_aiter_persistent_worker_buffers(bs, var["max_qlen"])
        else:
            ctx_pa_ps = {}
        attn_metadata = AttentionMetaData(
            slot_mapping=var["slot_mapping"].gpu[:bs],
            context_lens=var["context_lens"].gpu[:bs],
            block_tables=var["block_tables"].gpu[:bs],
            max_seqlen_q=var["max_qlen"],
            cu_seqlens_q=var["cu_seqlens_q"].gpu[: bs + 1],
            kv_indptr=var["kv_indptr"].gpu[: bs + 1],
            kv_indices=var["kv_indices"].gpu[:],
            max_seqlen_k=self.model_runner.config.max_model_len,
            **ctx_pa_ps,
        )

        attn_metadata.gdn_metadata = self._build_gdn_capture_metadata(bs)

        # Decode replays this graph, so the op must see a plan HERE: absent at
        # capture time, the graph records a per-call runtime-plan refresh
        # instead of this builder's shared plan.
        attn_metadata.flydsl_work_plan = self.refresh_flydsl_plan(
            attn_metadata.context_lens, create=True
        )

        # A capture runs a full synthetic batch, so nothing is padded and the
        # scheduled shape is the running one.
        capture_tokens = bs * int(var["max_qlen"])
        positions = var["positions"].copy_to_gpu(capture_tokens)
        context = Context(
            positions=positions,
            is_prefill=False,
            scheduled_bs=bs,
            running_bs=bs,
            scheduled_tokens=capture_tokens,
            running_tokens=capture_tokens,
        )
        return attn_metadata, context
