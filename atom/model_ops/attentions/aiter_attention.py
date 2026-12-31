# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
from typing import ClassVar, NamedTuple

import aiter
import numpy as np
import torch
import triton
import triton.language as tl

from atom.config import _is_minimax_m3_config, kv_cache_torch_dtype
from atom.distributed.ulysses_sp import local_num_kv_heads
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    checkpoint_copy_ops_per_batch,
)
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.swa_window import (
    SWA_POOL_CLASS,
    swa_hybrid_reason,
    swa_pool_plan,
    swa_window_of,
)
from atom.model_ops.attention_mha import PagedAttentionImpl, use_pa_decode_bf16_asm
from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers
from atom.model_ops.minimax_m3.sparse_attn import (
    ASM_PAGE_SIZE,
    make_sparse_decode_metadata,
    make_sparse_prefill_metadata,
)
from atom.utils import CpuGpuBuffer, envs
from atom.utils.block_convert import (
    block_table_convert_triton,
    kv_indices_generate_triton,
)
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import AttentionMetaData, Context, get_forward_context
from atom.utils.h2d import h2d_producer
from atom.utils.tbo import UBatchSlice

from .backends import (
    PERSISTENT_WORK_BUFFERS,
    AttentionBackend,
    CommonAttentionBuilder,
)
from .mha_kv_pool import MhaKvPool
from .pool_layout.entry_arena import EntryField, carve
from .pool_layout.layer_major_page_unit_geometry import layer_major_page_unit_bytes
from .pool_layout.pool_rows import KvGeometry
from .pool_layout.sub_pool_spec import SubPoolSpec, page_pool, state_pool
from .swa_window_copy import SwaWindowCopier
from .token_layout.batch_ids import build_cu_seqlens
from .token_layout.decode import (
    decode_positions,
    query_is_uniform,
    ragged_decode_refusal,
)
from .token_layout.slots import slot_mapping

logger = logging.getLogger("atom")


def _dense_decode_metadata_read(model_runner) -> bool:
    """Whether a decode step's dense-attention metadata, `kv_indices` and the
    FlyDSL work plan, has a reader.

    The model and its drafter each say (`reads_dense_decode_metadata`): a model
    whose attention layers all find their pages another way, or a drafter that
    builds its own, says no. One that does not say reads them.
    """
    model = getattr(model_runner, "model", None)
    drafter = getattr(model_runner, "drafter", None)
    return getattr(model, "reads_dense_decode_metadata", True) or (
        drafter is not None and getattr(drafter, "reads_dense_decode_metadata", True)
    )


def cdiv(a, b):
    return (a + b - 1) // b


class _IndexCacheSpec(NamedTuple):
    """MiniMax-M3's indexer key cache on `rows` of this stage's layers: what one
    entry's field holds, and the view the impl reads it through."""

    rows: int
    field_shape: tuple[int, ...]  # bytes of one entry's row (uint8)
    view_dtype: torch.dtype
    view_shape: tuple[int, ...]


# The indexer keys' row space: a second numbering over the same modules, not a
# pool of its own.
INDEX_ROWS = "index"


def _is_indexed_sparse_attention(module) -> bool:
    """True only for the MiniMax-M3 sparse ``Attention`` layer (the one that owns
    the sparse impl), so binding reads ``module.impl``.

    ``model.modules()`` walks both the outer ``MiniMaxM3SparseAttention`` wrapper
    AND its child ``Attention`` layer. Only the child carries ``.impl`` (a
    ``SparseMHAPagedAttentionImpl``) and the KV-cache slot; the wrapper must be
    skipped (return None from build_kv_cache_tensor). So key off the impl flag,
    NOT the wrapper's own ``is_indexed_sparse_attention`` class attribute."""
    impl = getattr(module, "impl", None)
    return bool(getattr(impl, "is_indexed_sparse_attention", False))


@triton.jit
def _mtp_prepare_decode_metadata_kernel(
    context_lens_ptr,
    block_tables_ptr,
    slot_mapping_ptr,
    positions_in_ptr,
    positions_out_ptr,
    last_token_indices_ptr,
    bs,
    scheduled_bs,
    skip_update: tl.constexpr,
    update_context_lens: tl.constexpr,
    update_positions: tl.constexpr,
    select_positions: tl.constexpr,
    block_size: tl.constexpr,
    block_table_stride: tl.constexpr,
    position_stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if not skip_update:
        seq = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = seq < bs

        ctx = tl.load(context_lens_ptr + seq, mask=mask, other=1).to(tl.int64)
        if update_context_lens:
            ctx += 1
            tl.store(context_lens_ptr + seq, ctx, mask=mask)

        if update_positions:
            pos_idx = seq
            if select_positions:
                pos_idx = tl.load(last_token_indices_ptr + seq, mask=mask, other=0)
            pos = tl.load(positions_in_ptr + pos_idx, mask=mask, other=0)
            tl.store(positions_out_ptr + seq * position_stride, pos + 1, mask=mask)

        last_pos = tl.maximum(ctx - 1, 0)
        block_col = last_pos // block_size
        within_block = last_pos - block_col * block_size

        # Rows past scheduled_bs write no KV, so read no block table either.
        scheduled = seq < scheduled_bs
        phys_block = tl.load(
            block_tables_ptr + seq * block_table_stride + block_col,
            mask=mask & scheduled,
            other=0,
        ).to(tl.int64)
        slot = tl.where(scheduled, phys_block * block_size + within_block, -1)
        tl.store(slot_mapping_ptr + seq, slot, mask=mask)
    else:
        # A dummy run reads nothing and writes no KV: every row's slot is -1.
        seq = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        no_write = tl.full((BLOCK,), -1, tl.int64)
        tl.store(slot_mapping_ptr + seq, no_write, mask=seq < bs)


@triton.jit
def _swa_assign_kernel(
    smap_ptr,
    ids_ptr,
    pages_ptr,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(ids_ptr + offs, mask=mask, other=0)
    pages = tl.load(pages_ptr + offs, mask=mask, other=0)
    tl.store(smap_ptr + ids, pages, mask=mask)


@triton.jit
def _muse_expand_pages_kernel(
    blocks_ptr,
    out_ptr,
    out_swa_ptr,
    smap_ptr,
    rows,
    cols,
    block_stride,
    out_stride,
    swa_stride,
    RATIO: tl.constexpr,
    HAS_SWA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < cols
    block = tl.load(blocks_ptr + row * block_stride + col, mask=mask, other=0)
    base = row * out_stride + col * RATIO
    for j in tl.static_range(RATIO):
        tl.store(out_ptr + base + j, block * RATIO + j, mask=mask)
    if HAS_SWA:
        page = tl.load(smap_ptr + block, mask=mask, other=0)
        base_swa = row * swa_stride + col * RATIO
        for j in tl.static_range(RATIO):
            tl.store(out_swa_ptr + base_swa + j, page * RATIO + j, mask=mask)


@triton.jit
def _swa_slot_mapping_kernel(
    slot_ptr,
    out_ptr,
    smap_ptr,
    n,
    block_size,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    s = tl.load(slot_ptr + offs, mask=mask, other=-1)
    valid = mask & (s >= 0)
    blk = tl.where(valid, s // block_size, 0)
    page = tl.load(smap_ptr + blk, mask=valid, other=0)
    mapped = page.to(tl.int64) * block_size + s % block_size
    tl.store(out_ptr + offs, tl.where(valid, mapped, -1), mask=mask)


class AiterBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "ATOM_ATTENTION"

    @staticmethod
    def get_builder_cls() -> type["AiterAttentionMetadataBuilder"]:
        return AiterAttentionMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return PagedAttentionImpl

    @staticmethod
    def attn_block_size(hf_config, scheduler_block_size: int) -> int:
        """Tokens in the block this backend's kernels index.

        Two different things, tied only by the scheduler's being a whole number
        of these: the scheduler's is what prefix caching and the block manager
        work in, one for the whole process, while this one is a kernel detail
        each backend picks for itself. A target's, only: a draft takes the
        target builder's answer instead, for the reason in
        `DraftKvBuilder.kv_pool`.
        """
        if envs.ATOM_USE_UNIFIED_ATTN:
            # SHUFFLE cache read straight through, so the two coincide and
            # `unified_attention`'s block table needs no conversion.
            return scheduler_block_size
        # MiniMax-M3's sparse kernels index the block its config names.
        text_config = getattr(hf_config, "text_config", hf_config)
        sparse_cfg = getattr(text_config, "sparse_attention_config", None)
        sparse_block_size = sparse_cfg.get("sparse_block_size") if sparse_cfg else None
        if sparse_block_size and _is_minimax_m3_config(hf_config):
            return sparse_block_size
        return scheduler_block_size if scheduler_block_size in (256, 1024) else 16

    @staticmethod
    def make_kv_pool(
        hf_config,
        *,
        world_size: int,
        target_block_size: int,
        layers: int,
        kv_dtype,
        **pool_kwargs,
    ):
        """An MHA pool, which is the one this backend's kernels read."""
        return MhaKvPool.from_hf_config(
            hf_config,
            world_size=world_size,
            block_size=target_block_size,
            layers=layers,
            kv_dtype=kv_dtype,
            **pool_kwargs,
        )


class AiterAttentionMetadataBuilder(CommonAttentionBuilder):
    # Whose kernels this builder feeds. Read for `attn_block_size` below, so a
    # subclass that names another backend gets that backend's rule -- naming
    # this one outright would size the pool at one block and index it at
    # another the day the two stop agreeing.
    BACKEND: ClassVar[type[AiterBackend]] = AiterBackend
    BLOCK_TABLE_EXTENDER: ClassVar[list[list[int]]] = [[]]
    # The device side of the window checkpoint (`swa_window_copy.py`), built when the pools exist
    _swa_window_copier: SwaWindowCopier | None = None
    # EagleProposer fuses the per-draft-step position bump into
    # prepare_mtp_decode's kernel when this is set (block-paged MHA draft).
    fuse_mtp_decode_position_update = True
    # 1: the index cache is whole on every rank; `__init__` sets the split
    # (`Config.kv_block_residue_classes`).
    _index_cache_splits = 1

    def __init__(
        self,
        kv_cache_spec=None,
        layer_names=None,
        config=None,
        device=None,
        model_runner=None,
    ):
        hf_config = model_runner.config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        sparse_cfg = getattr(text_config, "sparse_attention_config", None)
        self._has_sparse_attention = bool(sparse_cfg) and _is_minimax_m3_config(
            hf_config
        )
        self._dense_decode_metadata_read = _dense_decode_metadata_read(model_runner)
        if not self._dense_decode_metadata_read:
            logger.info(
                "decode steps build no kv_indices / FlyDSL work plan: neither "
                "the model nor its drafter reads them"
            )
        # The backend's own, from the one rule `make_kv_pool` also reads, so a
        # draft resolving here gets it from its own config the same way.
        # `CommonAttentionBuilder` holds it to dividing the scheduler's.
        self.block_size = type(self).BACKEND.attn_block_size(
            hf_config, model_runner.block_size
        )
        if envs.ATOM_USE_UNIFIED_ATTN:
            # The two coincide there, and only one scheduler block reads well:
            # fp8 packs x=16 -> 128, bf16 x=8 -> 64, both a 128 B physical page.
            expected = 128 if model_runner.kv_cache_dtype in ("fp8",) else 64
            if model_runner.block_size != expected:
                logger.warning(
                    "ATOM_USE_UNIFIED_ATTN=1 expects --block-size %s for %s KV "
                    "cache, got --block-size %s. Continuing with the requested "
                    "block size.",
                    expected,
                    model_runner.kv_cache_dtype,
                    model_runner.block_size,
                )
        super().__init__(model_runner)
        # Muse FP8 reads the cache through unified_attention, whose block table is in kernel pages (block_size // block_ratio
        # tokens each): keep a persistent expansion of block_tables, refreshed outside the CUDA graph like kv_indices.
        self._muse_page_tables = None
        if self.block_ratio > 1 and self._muse_fp8_cache():
            self._muse_page_tables = torch.zeros(
                (self.max_bs, self.block_table_cols * self.block_ratio),
                dtype=torch.int32,
                device=self.device,
            )
            self._muse_page_offsets = torch.arange(
                self.block_ratio, dtype=torch.int32, device=self.device
            )
        # Hybrid KV (atom/model_engine/swa_window.py): the SWA layers read a second, small pool through swa_map, a per-block indirection the
        # scheduler's `ScheduledBatch.swa_assign` keeps current. Persistent like `_muse_page_tables`: refreshed outside the CUDA graph.
        self._swa_hybrid = False
        self._swa_map = None
        self._muse_page_tables_swa = None
        self._swa_slots = None
        if self._muse_page_tables is not None:
            reason = swa_hybrid_reason(model_runner.config)
            self._swa_hybrid = reason is None
            if getattr(model_runner, "rank", 0) == 0:
                connector = getattr(model_runner.config, "kv_transfer_config", None)
                if self._swa_hybrid:
                    together = (
                        f" together with the {connector.get('kv_connector')} offload connector"
                        if connector
                        else ""
                    )
                    layout = "ON" + together
                else:
                    layout = f"off: {reason}"
                logger.info("[SWA-HYBRID] hybrid KV layout %s", layout)
            if self._swa_hybrid:
                self._muse_page_tables_swa = torch.zeros_like(self._muse_page_tables)
                # Persistent pinned staging for this step's (block id, SWA page)
                # pairs: uploaded in the phase's packed H2D beside the rest of
                # the metadata instead of a fresh pin_memory + copy every step.
                # The scheduler's window covering pairs (whole window plus
                # lookahead per request) are not bounded by the step's token
                # budget, so size for running_bs x window blocks as well.
                window = int(swa_window_of(model_runner.config))
                window_blocks = -(-max(window - 1, 0) // max(self.block_size, 1))
                self._swa_assign_capacity = max(
                    self.max_num_batched_tokens,
                    self.max_bs * (window_blocks + 4),
                )
                self.model_runner.forward_vars.update(
                    {
                        "swa_assign_ids": CpuGpuBuffer(
                            self._swa_assign_capacity,
                            dtype=torch.int32,
                            device=self.device,
                            publication_group="seq_metadata",
                        ),
                        "swa_assign_pages": CpuGpuBuffer(
                            self._swa_assign_capacity,
                            dtype=torch.int32,
                            device=self.device,
                            publication_group="seq_metadata",
                        ),
                    }
                )
        self._swa_assign_capacity = getattr(
            self, "_swa_assign_capacity", max(self.max_num_batched_tokens, 1)
        )
        self._staged_swa_n = None
        # Keyed by `KvGeometry` and filled by
        # `allocate_kv_cache_tensors`, which runs long after construction --
        # on the P/D decode side too, over the imported pool.
        self.kv_pools: dict[KvGeometry, MhaKvPool] = {}
        config = model_runner.config
        hf_config = config.hf_config
        # `self.num_attention_heads` set by CommonAttentionBuilder.__init__.
        # For speculative decode (MTP), max_qlen = num_speculative_tokens + 1
        if (
            config.speculative_config is not None
            and config.speculative_config.num_speculative_tokens is not None
        ):
            max_qlen = config.speculative_config.num_speculative_tokens + 1
        else:
            max_qlen = 1

        num_head_k = local_num_kv_heads(hf_config.num_key_value_heads)
        # Kept flydsl work plan here and refreshed once per prepare_*.
        self._flydsl_kv_heads = num_head_k
        self._flydsl_plans: dict[tuple, object] = {}
        self._flydsl_plan_unplanned = False
        (
            (work_meta_data_size, work_meta_data_type),
            (work_indptr_size, work_indptr_type),
            (work_info_set_size, work_info_set_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = aiter.get_pa_metadata_info_v1(
            self.max_bs,
            num_head_k,
        )

        i32_kwargs = {"dtype": torch.int32, "device": self.device}
        if self._has_sparse_attention and self.block_ratio > 1:
            self.model_runner.forward_vars["sparse_attention_block_tables"] = (
                CpuGpuBuffer(
                    self.max_bs,
                    self.max_num_blocks_per_seq,
                    **i32_kwargs,
                )
            )
        # MiniMax-M3's index selector reads one row per (index head, query
        # token); `num_head_k` is that head count, the same TP-local division
        # the sparse layers construct with.
        self._num_idx_heads = num_head_k if self._has_sparse_attention else 0
        if self._has_sparse_attention:
            # Decode only, and persistent because `make_sparse_decode_metadata`
            # refills it every step outside the graph while the captured
            # selector reads the pointer baked in at capture. Prefill is not
            # captured and allocates its own.
            self.model_runner.forward_vars[
                "sparse_attention_n_valid_column_per_row"
            ] = torch.empty(
                num_head_k * self.max_bs * max_qlen,
                **i32_kwargs,
            )
        # A split index cache's decode scorer reads `block_table // splits`
        # (`Config.kv_block_residue_classes`); persistent for the same reason as
        # the buffer above: `make_sparse_decode_metadata` fills it every step
        # outside the graph, and a captured scorer reads the pointer baked in at
        # capture.
        self._index_cache_splits = (
            self.model_runner.config.kv_block_residue_classes
            if self._has_sparse_attention
            else 1
        )
        if self._index_cache_splits > 1:
            self.model_runner.forward_vars["sparse_attention_index_block_tables"] = (
                torch.empty(self.max_bs, self.max_num_blocks_per_seq, **i32_kwargs)
            )
            # this rank's index slots, as wide as the step's `slot_mapping`; not
            # named `*slot_mapping`, which `cache_write_targets` takes for a
            # CpuGpuBuffer (the builder derives it from the blanked slot mapping)
            self.model_runner.forward_vars["sparse_attention_index_slots"] = (
                torch.empty(
                    self.max_num_batched_tokens, dtype=torch.int64, device=self.device
                )
            )
        self._index_scorers = (
            allocate_index_scorers(
                self.model_runner.config,
                self.device,
                max_bs=self.max_bs,
                max_qlen=max_qlen,
                num_idx_heads=self._num_idx_heads,
                cp=self._index_cp_shard(),
            )
            if self._has_sparse_attention
            else {}
        )
        self._pa_decode_bf16_asm_enabled = (
            use_pa_decode_bf16_asm() and model_runner.block_size == 256
        )

        pa_persistent_metadata = {
            "max_qlen": max_qlen,
            "work_meta_data": torch.empty(
                work_meta_data_size, dtype=work_meta_data_type, device=self.device
            ),
            "work_indptr": torch.empty(
                work_indptr_size, dtype=work_indptr_type, device=self.device
            ),
            "work_info_set": torch.empty(
                work_info_set_size, dtype=work_info_set_type, device=self.device
            ),
            "reduce_indptr": torch.empty(
                reduce_indptr_size, dtype=reduce_indptr_type, device=self.device
            ),
            "reduce_final_map": torch.empty(
                reduce_final_map_size, dtype=reduce_final_map_type, device=self.device
            ),
            "reduce_partial_map": torch.empty(
                reduce_partial_map_size,
                dtype=reduce_partial_map_type,
                device=self.device,
            ),
            "kv_indptr": CpuGpuBuffer(
                self.max_bs + 1, publication_group="mha_csr", **i32_kwargs
            ),
            "kv_indices": CpuGpuBuffer(
                self.max_bs * self.max_num_blocks_per_seq,
                **i32_kwargs,
            ),
        }
        self.model_runner.forward_vars.update(pa_persistent_metadata)
        if model_runner.config.enable_tbo:
            self._allocate_ubatch_buffers(max_qlen)

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        # Ready together before the CSR kernel, sharing prefill destinations
        # without changing their addresses or padded publication counts.
        members = super().h2d_group_members()
        members["decode_metadata"] = members.get("decode_metadata", ()) + (
            "slot_mapping",
            "context_lens",
            "block_tables",
            "kv_indptr",
            "positions",
        )
        if getattr(self, "_swa_hybrid", False):
            swa_members = ("swa_assign_ids", "swa_assign_pages")
            members["decode_metadata"] = members["decode_metadata"] + swa_members
            members["prefill_metadata"] = (
                members.get("prefill_metadata", ()) + swa_members
            )
        return members

    def _ubatch_buffer_shapes(self) -> dict[str, tuple[int, ...]]:
        var = self.model_runner.forward_vars
        shapes = super()._ubatch_buffer_shapes()
        if self._has_sparse_attention:
            # Both micro-batches' sparse metadata are alive at once.
            shapes["sparse_attention_n_valid_column_per_row"] = (
                self._num_idx_heads * self._ubatch_share(self.max_bs * var["max_qlen"]),
            )
            if self.block_ratio > 1:
                shapes["sparse_attention_block_tables"] = (
                    self.max_bs,
                    self.max_num_blocks_per_seq,
                )
            if self._index_cache_splits > 1:
                shapes["sparse_attention_index_block_tables"] = (
                    self.max_bs,
                    self.max_num_blocks_per_seq,
                )
                shapes["sparse_attention_index_slots"] = (self.max_num_batched_tokens,)
        return shapes

    def set_aiter_persistent_worker_buffers(
        self, bs: int, max_qlen: int, prefix: str = ""
    ) -> dict[str, torch.Tensor]:
        """Plan the persistent PA kernel's work over the ``prefix`` buffers
        (``ub{i}_`` for a micro-batch); return the plan's buffers by name."""
        num_kv_heads = local_num_kv_heads(
            self.model_runner.config.hf_config.num_key_value_heads
        )
        var = self.model_runner.forward_vars
        work = {name: var[f"{prefix}{name}"] for name in PERSISTENT_WORK_BUFFERS}
        aiter.get_pa_metadata_v1(
            var[f"{prefix}cu_seqlens_q"].gpu[: bs + 1],
            var[f"{prefix}kv_indptr"].gpu[: bs + 1],
            var[f"{prefix}context_lens"].gpu[:bs],
            self.num_attention_heads // num_kv_heads,
            num_kv_heads,
            True,
            *work.values(),
            kv_granularity=max(self.block_size, 16),
            block_size=self.block_size,
            max_seqlen_qo=int(max_qlen),
            uni_seqlen_qo=max_qlen,
            fast_mode=True,
            max_split_per_batch=-1,
        )
        return work

    @staticmethod
    def _is_swa_geometry(geometry) -> bool:
        return bool(getattr(getattr(geometry, "layout", None), "swa_pool", False))

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """One paged KV pool, priced by the declaration it is built from; with the hybrid layout the SWA layers' pool is a second,
        fixed-size STATE class (window pages of the running requests + a few retained tails), not part of the per-block price.
        """
        specs = [page_pool(self._paged_entry_bytes())]
        swa = [
            p for g, p in self._declare_kv_pools().items() if self._is_swa_geometry(g)
        ]
        if swa:
            cfg = self.model_runner.config
            per_req, extra = swa_pool_plan(
                cfg.max_num_seqs,
                cfg.max_num_batched_tokens,
                swa_window_of(cfg),
                self.model_runner.block_size,
                checkpoint=self._swa_checkpoint_on(),
                tail_from_image=self._swa_tail_from_image(),
            )
            specs.append(
                state_pool(
                    SWA_POOL_CLASS,
                    sum(p.entry_bytes for p in swa),
                    entries_per_req=per_req,
                    extra_entries=extra,
                )
            )
        return specs

    def _swa_checkpoint_on(self) -> bool:
        """Whether the windows a finished request leaves are kept as checkpoints in the paged pool (`swa_window_checkpoint.py`) rather than as
        tails the SWA pool is sized for: the unified pool, with the hybrid layout and prefix caching to resume from.
        """
        # Builders constructed without __init__ (lightweight CPU test stubs) have no model_runner/config or SWA attributes.
        config = getattr(getattr(self, "model_runner", None), "config", None)
        if config is None:
            return False
        return bool(
            getattr(self, "_swa_hybrid", False)
            and getattr(config, "swa_window_checkpoint", False)
            and getattr(config, "enable_prefix_caching", False)
        )

    def _swa_tail_from_image(self) -> bool:
        """Whether the offload tier reads its SWA tails out of the window images (`muse_swa.py`), so that no save pins a window of the SWA pool and the pool
        reserves nothing for holds (`swa_pool_plan`): with the checkpoint on, unless `--no-swa-tail-from-image`.
        """
        return self._swa_checkpoint_on() and bool(
            getattr(self.model_runner.config, "swa_tail_from_image", True)
        )

    def _swa_window_pools(self) -> list[MhaKvPool]:
        return [
            pool
            for geometry, pool in self._declare_kv_pools().items()
            if self._is_swa_geometry(geometry)
        ]

    def swa_window_blocks(self) -> int:
        """Blocks of the window behind a boundary (`SwaWindowManager.back_blocks`), in scheduler blocks."""
        return -(
            -(swa_window_of(self.model_runner.config) - 1)
            // self.model_runner.block_size
        )

    def swa_window_checkpoint_spec(self) -> PagedStateCheckpointSpec | None:
        """Geometry of a window checkpoint: the bytes of `swa_window_blocks()` window pages, in units of the paged pool's published bytes a
        block; None when the engine keeps tails instead (`_swa_checkpoint_on`).  Everything follows the block size: Muse at block 64 is
        32 pages x 1,507,328 B = 92 units of 524,288 B, at block 256 8 pages x 6,029,312 B = 23 units of 2,097,152 B.
        """
        if not self._swa_checkpoint_on():
            return None
        blocks = self.swa_window_blocks()
        page_bytes = layer_major_page_unit_bytes(self._swa_window_pools())
        unit_bytes = self.checkpoint_page_unit_bytes()
        image = blocks * page_bytes
        return PagedStateCheckpointSpec(
            page_unit_bytes=unit_bytes,
            slot_bytes=image,
            image_bytes=image,
            layout_id=f"swa-window-v1:b{blocks}:s{page_bytes}:u{unit_bytes}",
        )

    def _window_copier(self) -> SwaWindowCopier:
        copier = self._swa_window_copier
        if copier is None:
            config = self.model_runner.config
            spec = config.swa_window_checkpoint_spec
            window_pools = [
                pool
                for geometry, pool in self.kv_pools.items()
                if self._is_swa_geometry(geometry)
            ]
            page_pools = [
                pool
                for geometry, pool in self.kv_pools.items()
                if not self._is_swa_geometry(geometry)
            ]
            copier = self._swa_window_copier = SwaWindowCopier(
                window_pools,
                page_pools,
                spec,
                self.swa_window_blocks(),
                checkpoint_copy_ops_per_batch(config.max_num_seqs),
                self.device,
                num_window_pages=int(config.pool_entries[SWA_POOL_CLASS]),
                num_units=int(config.num_kvcache_blocks),
            )
        return copier

    def execute_swa_window_copies(self, store_ops, restore_ops) -> None:
        """Scatter windows into PAGE units and gather them back (the stores of a batch first), on the compute stream before the forward."""
        if store_ops or restore_ops:
            self._window_copier().execute(store_ops, restore_ops)

    def paged_pool_bytes(self, blocks: int) -> int:
        """The same declaration, times the blocks the budget bought."""
        return self._paged_entry_bytes() * blocks

    def _paged_entry_bytes(self) -> int:
        """What one scheduler block costs, over every pool this model needs."""
        return sum(
            pool.entry_bytes
            for g, pool in self._declare_kv_pools().items()
            if not self._is_swa_geometry(g)
        )

    def checkpoint_page_unit_bytes(self) -> int:
        """Bytes one block publishes, its fields without their alignment: the
        unit a draft's per-request state stores its checkpoints in.

        A split index field (`Config.kv_block_residue_classes`) holds this rank's pages
        only, at row `p // splits`, so no unit owns index bytes of its own:
        images keep to the other fields, and the draft window skips the split
        regions (`DraftWindowState._target_regions`)."""
        # The hybrid layout's SWA pool is no part of a block: its pages are not addressed by block id
        pools = [
            pool
            for g, pool in self._declare_kv_pools().items()
            if not self._is_swa_geometry(g)
        ]
        if self._index_cache_splits == 1:
            return layer_major_page_unit_bytes(pools)
        return sum(
            field.bytes_per_entry
            for pool in pools
            for group in pool.field_groups
            for field in group
            if field.name != "index"
        )

    def _module_kinds(self, module) -> tuple:
        """A KV row keyed by the module's own geometry, and an indexer row.

        Two row spaces over one module on MiniMax-M3: the indexer keys are a
        field of their own, so a sparse layer numbers separately there. The
        geometry is the key rather than a name because a hybrid can carry two
        head counts in one block-id space, and each needs its own pool.
        """
        kinds = []
        if _is_indexed_sparse_attention(module):
            kinds.append(INDEX_ROWS)
        if (
            hasattr(module, "base_attention")
            and hasattr(module, "use_mla")
            and not module.use_mla
        ):
            kinds.append(
                KvGeometry(module.num_kv_heads, module.head_dim, module.impl.kv_layout)
            )
        return tuple(kinds)

    def _declare_kv_pools(self) -> dict[KvGeometry, MhaKvPool]:
        """One pool per KV-head geometry, keyed by it, declared not allocated.

        A module says what it caches, so the pools are the rows the walk
        assigned per geometry: one pool for almost every model, and two for
        MiMo-V2-Flash, whose sliding-window layers carry a second head count --
        a second geometry sharing one block-id space, which is what sizing
        summed for it all along. Nothing here asks which model it is.
        """
        runner = self.model_runner
        # `INDEX_ROWS` is a row space, not a pool: the indexer keys ride the
        # first geometry's pool, since declaring them per pool would charge for
        # the cache once per geometry. Insertion order is the walk's, so
        # "first" is the same pool every run.
        # One expression, handed to both: the field is priced per entry and the
        # pool is built per entry, and the two are a byte apart if they each
        # multiply it out.
        entry_tokens = self.block_size * self.block_ratio
        extra_fields = self._index_cache_fields(entry_tokens)
        pools = {}
        for geometry, count in self.row_counts().items():
            if not isinstance(geometry, KvGeometry):
                continue
            pools[geometry] = MhaKvPool(
                layers=count,
                # This backend's block, which is the only one its kernels
                # index: the block tables they read were expanded by
                # `block_ratio`, so their ids run over `blocks * ratio`. The
                # scheduler's block is `block_ratio` of ours and reaches the
                # pool only as the count `page_pool` charges per.
                block_size=self.block_size,
                blocks_per_entry=self.block_ratio,
                num_kv_heads=geometry.num_kv_heads,
                head_dim=geometry.head_dim,
                # An FP4 (MXFP4 / NVFP4) layout declares its own bytes (uint8 pages);
                # the dtype is read only by the dtype-wide cache, which FP4 is not.
                kv_dtype=kv_cache_torch_dtype(runner.config.kv_cache_dtype),
                extra_fields=extra_fields,
                layout=geometry.layout,
            )
            extra_fields = ()
        return pools

    def _index_cache_spec(self, entry_tokens: int) -> _IndexCacheSpec | None:
        """MiniMax-M3's indexer key cache as this rank holds it, or None.

        Under ATOM_M3_INDEX_CACHE_SPLIT a rank holds 1/P of the pages
        (`Config.kv_block_residue_classes`): each entry is charged a 1/P share of a page, so
        one layer's region is `entries / P` whole pages, read through the same
        page-shaped view. The runner keeps the entry count a multiple of P for
        that.

        aiter's fused QK-norm / index writer checks that the index cache it is
        handed holds a page for every KV page, so a layer is bound to a span of
        P layers' regions from its own (`_bind_index_cache`): P - 1 spare rows
        past the last layer keep every span inside the field. Its index slots
        only ever reach the layer's own first `entries / P` pages.
        """
        spec = self._replicated_index_cache_spec(entry_tokens)
        if spec is None:
            return None
        splits = self._index_cache_splits
        if splits == 1:
            return spec
        (entry_row_bytes,) = spec.field_shape
        if entry_row_bytes % splits:
            raise ValueError(
                f"an index page of {entry_row_bytes} B does not split {splits} ways"
            )
        return spec._replace(
            rows=spec.rows + splits - 1, field_shape=(entry_row_bytes // splits,)
        )

    def _bind_index_cache(self, pool, spec: _IndexCacheSpec, row: int):
        """One sparse layer's index cache view: its own row, or under a split
        cache the span of `_index_cache_splits` rows from it (see
        `_index_cache_spec`)."""
        splits = self._index_cache_splits
        if splits == 1:
            return pool.field_view("index", row, spec.view_dtype, spec.view_shape)
        return pool.field_span("index", row, splits, spec.view_dtype, spec.view_shape)

    def _replicated_index_cache_spec(self, entry_tokens: int) -> _IndexCacheSpec | None:
        """MiniMax-M3's indexer key cache, whole on every rank, or None where
        there is none.

        Keyed off `_has_sparse_attention` -- the same answer the block size and
        the metadata buffers use -- not a second reading of the config. MiMo-V2
        declares two pools and sums them, so a second predicate would have to
        be kept from double-charging; this one is false for it by construction.
        """
        if not self._has_sparse_attention:
            return None

        config = self.model_runner.config
        text_config = getattr(config.hf_config, "text_config", config.hf_config)
        dim = text_config.sparse_attention_config["sparse_index_dim"]
        # The walk, like every other count here. The config's
        # `sparse_attention_freq` says how many layers the *model* has an
        # indexer on; the rows are how many this stage holds, and on PP > 1
        # those differ -- the pool would be charged for the model's and
        # addressed by the stage's.
        rows = self.row_counts().get(INDEX_ROWS, 0)
        index_dtype = config.index_cache_dtype
        if index_dtype == "fp4":
            from atom.model_ops.minimax_m3.mxfp4_pages import (
                PAGE_BYTES,
                Mxfp4KvLayout,
            )

            # the one geometry check of an MXFP4 page, as the K / V layout makes it
            Mxfp4KvLayout().check(self.block_size, dim, entry_tokens // self.block_size)
            return _IndexCacheSpec(rows, (PAGE_BYTES,), torch.uint8, (-1, PAGE_BYTES))
        if index_dtype == "nvfp4":
            from atom.model_ops.minimax_m3.nvfp4_pages import (
                HEAD_DIM,
                INDEX_PAGE_BYTES,
            )

            if dim != HEAD_DIM or entry_tokens != self.block_size:
                raise ValueError(
                    "the NVFP4 index cache is 128-wide keys, one block an entry; "
                    f"got dim {dim}, {entry_tokens} tokens an entry"
                )
            return _IndexCacheSpec(
                rows, (INDEX_PAGE_BYTES,), torch.uint8, (-1, INDEX_PAGE_BYTES)
            )
        if index_dtype not in ("bf16", "fp8"):
            raise ValueError(
                "index_cache_dtype must be 'bf16', 'fp8', 'fp4' or 'nvfp4', got "
                f"{index_dtype!r}"
            )
        dtype = kv_cache_torch_dtype(index_dtype)
        return _IndexCacheSpec(
            rows,
            (entry_tokens * dim * dtype.itemsize,),
            dtype,
            (-1, self.block_size, dim),
        )

    def _index_cache_fields(self, entry_tokens: int) -> tuple[EntryField, ...]:
        """The indexer cache as a field of the KV entry, priced in bytes.

        Declared here and not in `MhaKvPool` because what it holds is this
        backend's subject; the pool is told how many bytes ride along, and
        gives them back through `field_view` in the shape `build_kv_cache_
        tensor` asks for.
        """
        spec = self._index_cache_spec(entry_tokens)
        if spec is None:
            return ()
        split = None
        if self._index_cache_splits > 1:
            from atom.distributed.indexer_cp import get_indexer_cp_rank

            split = (self._index_cache_splits, get_indexer_cp_rank())
        return (
            EntryField("index", spec.rows, spec.field_shape, torch.uint8, split=split),
        )

    def release_kv_pools(self) -> None:
        for pool in self.kv_pools.values():
            pool.release()

    def _allocate_kv_pools(self, blocks: int, buf) -> None:
        """Back every declared pool, side by side in this builder's region.

        Same `carve` the runner placed that region with, so a model with two
        geometries is laid out by the rule one with a single geometry already
        was.
        """
        self.kv_pools = self._declare_kv_pools()
        pools = [p for g, p in self.kv_pools.items() if not self._is_swa_geometry(g)]
        regions = carve(buf, [pool.pool_bytes(blocks) for pool in pools])
        for pool, region in zip(pools, regions):
            pool.allocate(blocks, self.model_runner.device, buf=region)
        self.num_blocks = blocks * self.block_ratio
        if self._swa_hybrid:
            # block id -> SWA page; 0 = the scratch page (padded rows, dummy runs). Entries of blocks outside every window are stale on purpose.
            self._swa_map = torch.zeros(blocks, dtype=torch.int32, device=self.device)
            if "slot_mapping" in self.model_runner.forward_vars:
                self._swa_slot_buffer(None)  # persistent before any graph capture

    def allocate_per_req_cache(self, entries):
        swa = [p for g, p in self.kv_pools.items() if self._is_swa_geometry(g)]
        if swa:
            n = int(entries.get(SWA_POOL_CLASS, 0))
            if n < 8:
                raise ValueError(f"hybrid KV layout was sized with {n} SWA pages")
            for pool in swa:
                # zeros, not empty: a first-use page must not hold NaN-pattern bytes a masked tail could read
                pool.allocate(
                    n,
                    self.device,
                    buf=torch.zeros(
                        pool.pool_bytes(n), dtype=torch.uint8, device=self.device
                    ),
                )
            self.swa_num_pages = n
            logger.info(
                "[SWA-HYBRID] SWA pool: %d pages x %d B = %.2f GiB per rank (%d layers)",
                n,
                sum(p.entry_bytes for p in swa),
                n * sum(p.entry_bytes for p in swa) / (1 << 30),
                sum(
                    len(self.pool_rows[g])
                    for g in self.kv_pools
                    if self._is_swa_geometry(g)
                ),
            )
        per_req = super().allocate_per_req_cache(entries)
        if swa and getattr(
            self.model_runner.config, "swa_window_checkpoint_spec", None
        ):
            # Both pools exist now: compile the copy kernel and allocate its staging before a request needs them
            self._window_copier().warm()
        return per_req

    def allocate_kv_cache_tensors(self, *, blocks: int, buf) -> dict:
        """Allocate this model's MHA pools inside the runner's paged region.

        Nothing shaped goes back to the runner: the cache, the scales and the
        indexer keys were three named attributes and are three regions of the
        one buffer it holds. So the only reference that can outlive a rollout
        sleep is a pool's, and `MhaKvPool.release` is what drops it.
        """
        runner = self.model_runner
        hf_config = runner.config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        self._allocate_kv_pools(blocks, buf)
        tensors: dict = {}
        # Not under the indexer cache: this is a per-run memo dict, keyed off
        # `use_index_cache` alone. Its one reader is in the sparse branch of
        # `build_kv_cache_tensor`, so gating it on the pool as well would only
        # claim a dependency that is not there.
        if getattr(text_config, "use_index_cache", False) or getattr(
            hf_config, "use_index_cache", False
        ):
            tensors["_sparse_attention_topk_cache_state"] = {}
        return tensors

    def build_kv_cache_tensor(self, module):
        """Bind one MHA (non-MLA) attention module to its KV slice.

        Its row is the next one of its geometry -- a hybrid's linear layers and
        a draft's stack are simply not modules this builder owns, so nothing
        here has to know where they sit.

        Returns the KVCacheTensor to register, or None if the module is not
        an MHA attention this builder owns. Side effects: sets module
        `k_cache`, `v_cache`, `k_scale`, `v_scale`, `max_model_len`.
        """

        from atom.config import KVCacheTensor

        if _is_indexed_sparse_attention(module):
            # MiniMax-M3 sparse attention. K/V use the SAME allocation and binding as
            # standard MHA (the standard branch below binds them, and the scales where
            # the layout has scale planes): page-128 SHUFFLE, which
            # SparseMHAPagedAttentionImpl.rope_cache re-views as page-16 at attention
            # time; under `--kv-cache-dtype fp4`, scale-less MXFP4 pages (8704 B a page
            # and kv head), under `nvfp4` NVFP4 pages (data and scales in one buffer,
            # 18432 B a page and kv head), used as they are. Only the separate
            # indexer-key cache is
            # bound here; each sparse layer has its own row in that second space.
            runner = self.model_runner
            pool = next(p for p in self.kv_pools.values() if p.extra_fields)
            spec = self._index_cache_spec(self.block_size * self.block_ratio)
            row = self.pool_rows[INDEX_ROWS][module]
            module.impl.index_cache = self._bind_index_cache(pool, spec, row)
            module.impl.max_model_len = runner.config.max_model_len
            module.impl.index_topk_cache_state = getattr(
                runner, "_sparse_attention_topk_cache_state", None
            )
            # NOTE: no return — fall through to the standard MHA binding below.

        geometry = next(
            (k for k in self._module_kinds(module) if isinstance(k, KvGeometry)), None
        )
        if geometry is None:
            return None

        config = self.model_runner.config
        # The module's own geometry picks its pool, and the walk that sized
        # that pool says which of its rows this module got. Both are what the
        # module declared.
        pool = self.kv_pools[geometry]
        row = self.pool_rows[geometry][module]

        k_cache, v_cache = pool.kv_views(row)
        # A layout with scale planes hands them over; an FP4 (MXFP4 / NVFP4) pool has
        # none, its pages carry their own (the sparse impl takes the (data, scale)
        # views of them, mxfp4_pages.page_views).
        if pool.scale_fields:
            module.k_scale, module.v_scale = pool.scale_views(row)

        if config.kv_cache_dtype == "nvfp4" and _is_indexed_sparse_attention(module):
            # The layer's fp32 global K / V scale, one element each, outside the
            # page. 1.0: the M3.1 checkpoint carries no k_scale / v_scale and vLLM's
            # default is the same; the kernels take whatever value is here.
            module.impl.nvfp4_k_scale = torch.ones(
                1, dtype=torch.float32, device=k_cache.device
            )
            module.impl.nvfp4_v_scale = torch.ones(
                1, dtype=torch.float32, device=k_cache.device
            )

        module.max_model_len = config.max_model_len
        module.k_cache = k_cache
        module.v_cache = v_cache
        return KVCacheTensor(
            layer_num=module.layer_num,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=module.k_scale,
            v_scale=module.v_scale,
        )

    def _split_index_kwargs(self, prefix: str = "") -> dict:
        """`make_sparse_decode_metadata`'s split-index-cache arguments: the
        ``prefix`` ubatch's persistent buffers, the split count and this rank,
        or none."""
        if self._index_cache_splits == 1:
            return {}
        from atom.distributed.indexer_cp import get_indexer_cp_rank

        var = self.model_runner.forward_vars
        return {
            "index_block_table_out": var[
                f"{prefix}sparse_attention_index_block_tables"
            ],
            "index_slot_mapping_out": var[f"{prefix}sparse_attention_index_slots"],
            "index_cache_splits": self._index_cache_splits,
            "index_cache_rank": get_indexer_cp_rank(),
        }

    def _n_valid_column_per_row_buffer(self, prefix: str = "") -> torch.Tensor:
        """The decode buffer `make_sparse_decode_metadata` refills each step.

        `prefix` selects the ubatch's, on the same `ub<i>_` convention as every
        other decode buffer here. Prefill passes no buffer at all: it is not
        captured, so a per-forward allocation is safe there and the two prefill
        ubatches then cannot collide.
        """
        return self.model_runner.forward_vars[
            f"{prefix}sparse_attention_n_valid_column_per_row"
        ]

    @staticmethod
    def _index_cp_shard() -> tuple[int, int]:
        """This rank's indexer-CP ``(world, rank)``, ``(1, 0)`` without CP: under it the
        FP4 decode scorer runs every index head over the rank's 1/P of the blocks."""
        from atom.distributed.indexer_cp import (
            get_indexer_cp_rank,
            get_indexer_cp_world_size,
            indexer_cp_enabled,
        )

        if not indexer_cp_enabled():
            return 1, 0
        return get_indexer_cp_world_size(), get_indexer_cp_rank()

    def _get_sparse_attention_block_tables(
        self,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        bs: int,
        prefix: str = "",
    ) -> torch.Tensor:
        """Return MiniMax-M3 sparse-kernel block tables, into the ``prefix``
        set's buffer.

        `block_tables` is produced by the scheduler at `model_runner.block_size`
        granularity. MiniMax-M3 sparse attention indexes blocks at
        `sparse_block_size` granularity, so when the scheduler block is larger
        we expand each scheduler page id into its logical sparse pages.
        """
        if self.block_ratio == 1:
            return block_tables
        sparse_block_tables = self.model_runner.forward_vars[
            f"{prefix}sparse_attention_block_tables"
        ].gpu[:bs]
        return block_table_convert_triton(
            block_tables,
            sparse_block_tables,
            seq_lens,
            self.block_ratio,
        )

    def get_kv_transfer_tensors(self):
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        if not self.kv_pools:
            return None
        # A split index field publishes each layer's span of pages, tagged with
        # this rank's split, as the field declares it (`EntryField.split`).
        index = self._index_cache_spec(self.block_size * self.block_ratio)
        index_rows = self.pool_rows.get(INDEX_ROWS, {})
        pages = []
        is_swa_geometry = getattr(self, "_is_swa_geometry", None)
        for geometry, pool in self.kv_pools.items():
            if is_swa_geometry is not None and is_swa_geometry(geometry):
                continue  # hybrid layout: not addressable by scheduler block id (the Mooncake Store offload moves it through its own codec: kv_transfer/offload/muse_swa.py)
            # Each unit names its layer, so a PP stage's match the unsplit
            # model's; M3's sparse layers view their cache in page-16 SHUFFLE.
            modules = sorted(self.pool_rows[geometry], key=self.pool_rows[geometry].get)
            extra = {}
            if pool.extra_fields:
                layers = sorted(index_rows, key=index_rows.get)
                extra["index"] = (
                    [m.layer_num for m in layers],
                    index.view_shape[-1],
                    index.view_dtype,
                )
            pages += pool.transfer_pages(
                "mha",
                f"mha.{geometry}",
                [m.layer_num for m in modules],
                [
                    (
                        ASM_PAGE_SIZE
                        if _is_indexed_sparse_attention(m)
                        else pool.block_size
                    )
                    for m in modules
                ],
                extra,
            )
        swa_tail_from_image = getattr(self, "_swa_tail_from_image", None)
        window_copier = getattr(self, "_window_copier", None)
        window_export = None
        if (
            swa_tail_from_image is not None
            and window_copier is not None
            and swa_tail_from_image()
            and getattr(
                getattr(getattr(self, "model_runner", None), "config", None),
                "swa_window_checkpoint_spec",
                None,
            )
        ):
            window_export = window_copier().export()
        return KVTransferTensors(
            pages=pages,
            # GQA/MQA KV heads are sharded or only partially replicated across
            # TP. In particular MiniMax-M3 must keep one stored shard per rank;
            # whole-object TP collapse is unsafe for this PAGE layout.
            tp_replication_factor=1,
            # the window images' reader for the Store offload's tails (None unless the tails are read out of the images)
            window_export=window_export,
        )

    def refresh_flydsl_plan(self, context_lens, *, create=False):
        """Build or refresh aiter's FlyDSL work plan for this forward.

        Depends only on context_lens, which every layer of one forward shares,
        so it is built here rather than per pa_decode call. Decode replays a
        captured graph, so the plan must be visible to the op at capture time
        (see build_for_cudagraph_capture) and its tensors must never be
        reallocated afterwards -- hence one entry per batch, kept forever, and
        refreshed in place before each replay. The refresh is a GPU kernel with
        no readback. None when FlyDSL is off, or when the batch is out of range.
        """
        # The plan only feeds FlyDSL; building one with FlyDSL off is a
        # refresh kernel per step that nothing reads.
        if not envs.ATOM_PA_FLYDSL:
            return None
        # From base_attention, not duplicated: the op checks the same bound.
        from aiter.ops.flydsl.pa_decode import plan_pa_decode

        from atom.model_ops.base_attention import (
            _FLYDSL_PLAN_MAX_BATCH,
            flydsl_plan_shape,
        )

        n = int(context_lens.shape[0])
        if not 1 <= n <= _FLYDSL_PLAN_MAX_BATCH:
            return None
        # plan_pa_decode rejects anything else. This builder serves several
        # models; one of them handing int64 lengths would raise on the first step.
        if (
            context_lens.dtype is not torch.int32
            or not context_lens.is_cuda
            or context_lens.ndim != 1
            or not context_lens.is_contiguous()
        ):
            return None

        # `max_partitions` is never the static split count: that clamps every
        # request alike and removes the planner's mechanism -- this tree did
        # that once. It takes plan_pa_decode's own default, except at head_dim
        # 256, where `flydsl_plan_shape` caps it at 64 with a 256-workgroup
        # budget to keep aiter's reducer off its slow serial path; remove that
        # once aiter #5949 is in the image. The shape is fixed per builder (its
        # KV pools are), so the key needs no part of it; the op's runtime plans
        # take the same shape from the call's own head size.
        key = (n, self._flydsl_kv_heads, context_lens.device.index)
        plan = self._flydsl_plans.get(key)
        if plan is None and not create:
            # This builder mints plans only during cudagraph capture, where the
            # batch is a ladder rung and the cost lands at startup. aiter's
            # planner takes batch as a tl.constexpr, so a new value is a kernel
            # specialization -- 65-72 ms cold -- and a plan that is never freed
            # because some captured graph may have baked its pointers in. A
            # runtime batch with no capture-owned plan gets a runtime plan in
            # run_pa_decode.
            # Only once a capture has happened: before the first one every
            # call lands here (profile run, eager warmup), and logging then
            # burns the one shot on a step that says nothing.
            if self._flydsl_plans and not self._flydsl_plan_unplanned:
                self._flydsl_plan_unplanned = True
                logger.info(
                    "flydsl: batch %d has no capture-owned plan; an explicit "
                    "runtime plan will be used; "
                    "captured batches are %s",
                    n,
                    sorted({k[0] for k in self._flydsl_plans}),
                )
            return None
        if plan is None:
            # One head size across this builder's pools, or aiter's defaults.
            head_dims = {geometry.head_dim for geometry in self.kv_pools}
            plan = plan_pa_decode(
                context_lens,
                self._flydsl_kv_heads,
                query_length=1,
                **flydsl_plan_shape(head_dims.pop() if len(head_dims) == 1 else None),
            )
            self._flydsl_plans[key] = plan
            logger.info(
                "flydsl work plan: num_seqs=%d kv_heads=%d max_partitions=%d "
                "capacity=%d",
                n,
                self._flydsl_kv_heads,
                int(plan.max_partitions),
                int(plan.capacity),
            )
        else:
            plan_pa_decode(
                context_lens,
                self._flydsl_kv_heads,
                query_length=1,
                plan=plan,
            )
        return plan

    def prepare_mtp_decode(
        self,
        bs: int,
        max_seqlen_q: int,
        max_seqlen_k: int,
        positions: torch.Tensor,
        only_update: bool = False,
        num_reject_tokens: torch.Tensor = None,
        *,
        update_context_lens: bool = False,
        positions_out: torch.Tensor | None = None,
        last_token_indices: torch.Tensor | None = None,
    ):
        """Per-draft-step metadata for a block-paged MHA Eagle3 draft.

        Called by EagleProposer._propose at mid-step iters. The draft's decode
        kernels (``paged_attention_{asm,triton}``) read ``block_tables`` +
        ``context_lens``. Eagle can pre-bump ``context_lens`` before this call,
        or ask this fused kernel to update it in place. The block_size==1024
        persistent path is the only one consuming ``kv_indptr``/``kv_indices``;
        MiniMax-M3 runs at ``--block-size 128`` so the kernel never reads them -
        no rebuild.

        The one value we must (re)compute is the write slot for the new draft
        token in the draft's own block-paged KV cache:

            slot = block_tables[seq, (ctx-1)//B] * B + (ctx-1) % B,   B = block_size

        Returned under ``slot_mapping``, -1 on every row from ``bs`` on (on
        every row of a dummy run); EagleProposer writes the draft's KV at
        exactly these slots.

        ``only_update`` / ``num_reject_tokens`` are MLA/V4-specific knobs and are
        unused here: there are no persistent worker buffers to roll over for
        ``block_size != 1024``.
        """
        running_bs = int(positions.shape[-1])  # rows; see the base contract
        var = self.model_runner.forward_vars
        slot_mapping = var["slot_mapping"].gpu[:running_bs]
        block_tables = var["block_tables"].gpu
        context_lens = var["context_lens"].gpu
        update_positions = positions_out is not None
        select_positions = update_positions and last_token_indices is not None
        if positions_out is None:
            positions_out = positions
        if last_token_indices is None:
            last_token_indices = slot_mapping
        # A warmup skips the draft attention, so this launch only blanks the
        # slots: its fabricated context_lens can point past block_tables.
        skip_update = get_forward_context().context.is_dummy_run
        _mtp_prepare_decode_metadata_kernel[(max(1, triton.cdiv(running_bs, 128)),)](
            context_lens,
            block_tables,
            slot_mapping,
            positions,
            positions_out,
            last_token_indices,
            running_bs,
            bs,
            skip_update,
            update_context_lens,
            update_positions,
            select_positions,
            self.model_runner.block_size,
            block_tables.stride(0),
            positions_out.stride(0) if update_positions else 1,
            BLOCK=128,
        )
        workinfos = {"slot_mapping": slot_mapping}
        if self._has_sparse_attention:
            # `attention_mha` picks this up off the shared metadata with a plain
            # `getattr`; the one `prepare_decode` built is the verify forward's,
            # with its query width and slot mapping, not this step's.
            workinfos["sparse_attention_metadata"] = make_sparse_decode_metadata(
                seq_lens=context_lens[:running_bs],
                block_table=self._get_sparse_attention_block_tables(
                    block_tables[:running_bs], context_lens[:running_bs], running_bs
                ),
                slot_mapping=slot_mapping,  # this step's, not the verify fwd's
                max_seq_len=max_seqlen_k,
                # A mid-step is one row per sequence. Not the `max_seqlen_q`
                # argument: on the `only_update` path that carries the verify
                # forward's width.
                max_query_len=1,
                num_idx_heads=self._num_idx_heads,
                n_valid_column_per_row_out=self._n_valid_column_per_row_buffer(),
                **self._split_index_kwargs(),
                index_scorer=self._index_scorers.get(""),
                # a warmup's attention is skipped: nothing would consume the codes
                qkv_chain=not skip_update,
            )
        # Same short-circuit as the metadata launch above. A dummy step would
        # refresh the live work_info from synthetic lengths, but every real
        # decode refreshes before it replays, so this is wasted work rather
        # than a wrong answer. Free here because skip_update is already
        # computed; the GDN and Qwen4 overrides would have to reach for the
        # forward context to save the same kernel.
        workinfos["flydsl_work_plan"] = (
            None if skip_update else self.refresh_flydsl_plan(context_lens[:running_bs])
        )
        return workinfos

    def _muse_fp8_cache(self):
        cfg = self.model_runner.config
        return cfg.kv_cache_dtype == "fp8" and (
            getattr(cfg.hf_config, "model_type", "")
            in ("muse_spark", "muse_spark_text")
            or "MuseSparkForConditionalGeneration"
            in getattr(cfg.hf_config, "architectures", ())
        )

    def _muse_page_table_buffers(self, prefix: str = ""):
        table = getattr(self, "_muse_page_tables", None)
        pages_table = getattr(self, "_muse_page_tables_swa", None)
        if table is None or not prefix:
            return table, pages_table
        cache = getattr(self, "_muse_ubatch_page_tables", None)
        if cache is None:
            cache = {}
            self._muse_ubatch_page_tables = cache
        pair = cache.get(prefix)
        if pair is None:
            pair = (
                torch.zeros_like(table),
                torch.zeros_like(pages_table) if pages_table is not None else None,
            )
            cache[prefix] = pair
        return pair

    def _muse_expand_pages(self, attn_metadata, prefix: str = ""):
        """block_tables (scheduler blocks) -> page_tables (kernel pages), into the persistent buffers.

        One Triton launch expands both the full-attention page table and the SWA
        page table (through ``swa_map``); one more maps the step's slot_mapping
        into the SWA pool. Replaces the torch ``.long()`` / gather / remainder /
        mul / add / full_like / where / per-table ``copy_`` chain that issued
        ~20 tiny int64 kernels and DtoD copies per decode step in prepare_model.
        ``prefix`` isolates TBO micro-batches (``ub0_`` / ``ub1_``) so later
        ubatches never overwrite an earlier ubatch's page tables or SWA slots
        before forward runs.
        """
        table, pages_table = self._muse_page_table_buffers(prefix)
        blocks = getattr(attn_metadata, "block_tables", None)
        if table is None or blocks is None:
            return
        rows, cols = blocks.shape
        ratio = self.block_ratio
        out = table[:rows, : cols * ratio]
        smap = getattr(self, "_swa_map", None)
        has_swa = smap is not None and pages_table is not None
        out_swa = pages_table[:rows, : cols * ratio] if has_swa else out
        if rows > 0 and cols > 0:
            _muse_expand_pages_kernel[(rows, triton.cdiv(cols, 256))](
                blocks,
                out,
                out_swa,
                smap if has_swa else blocks,
                rows,
                cols,
                blocks.stride(0),
                out.stride(0),
                out_swa.stride(0),
                RATIO=ratio,
                HAS_SWA=has_swa,
                BLOCK=256,
                num_warps=4,
            )
        attn_metadata.page_tables = table[:rows]
        if not has_swa:
            return
        attn_metadata.page_tables_swa = pages_table[:rows]
        slot = getattr(attn_metadata, "slot_mapping", None)
        if slot is not None:
            n = slot.numel()
            buf = self._swa_slot_buffer(slot, prefix)
            if n > 0:
                _swa_slot_mapping_kernel[(triton.cdiv(n, 256),)](
                    slot,
                    buf,
                    smap,
                    n,
                    self.model_runner.block_size,
                    BLOCK=256,
                    num_warps=4,
                )
            attn_metadata.slot_mapping_swa = buf[:n]

    def _swa_slot_buffer(self, like, prefix: str = "") -> torch.Tensor:
        if not prefix:
            slots = getattr(self, "_swa_slots", None)
            if slots is None:
                full = self.model_runner.forward_vars["slot_mapping"].gpu
                slots = torch.zeros(full.numel(), dtype=full.dtype, device=self.device)
                self._swa_slots = slots
            return slots
        cache = getattr(self, "_swa_ubatch_slots", None)
        if cache is None:
            cache = {}
            self._swa_ubatch_slots = cache
        slots = cache.get(prefix)
        if slots is None or slots.numel() < like.numel():
            full = self.model_runner.forward_vars["slot_mapping"].gpu
            size = max(full.numel(), like.numel())
            slots = torch.zeros(size, dtype=like.dtype, device=like.device)
            cache[prefix] = slots
        return slots

    def _stage_swa_assign(self, batch, group):
        """Write this step's (block id, SWA page) pairs into the persistent
        pinned staging buffers and count them into the phase publication.

        A step whose window pairs exceed the staging capacity falls back to
        ``_swa_apply_assign``'s dynamic host upload instead of failing."""
        if not getattr(self, "_swa_hybrid", False):
            self._staged_swa_n = None
            return
        assign = getattr(batch, "swa_assign", None)
        if assign is None:
            self._staged_swa_n = 0
            return
        ids, pages = assign
        n = int(ids.shape[0])
        capacity = getattr(self, "_swa_assign_capacity", self.max_num_batched_tokens)
        if n > capacity:
            self._staged_swa_n = None
            return
        if n:
            var = self.model_runner.forward_vars
            var["swa_assign_ids"].np[:n] = ids
            var["swa_assign_pages"].np[:n] = pages
            group.set_counts({"swa_assign_ids": n, "swa_assign_pages": n})
        self._staged_swa_n = n

    @h2d_producer("seq_metadata", "positions", runner="model_runner")
    def stage_prefill(self, batch, running_bs, running_tokens, group):
        self._stage_swa_assign(batch, group)
        return super().stage_prefill(batch, running_bs, running_tokens, group)

    def _swa_apply_assign(self, batch):
        """Scatter this step's (block id, SWA page) pairs into swa_map, before the tables are derived from it."""
        smap = getattr(self, "_swa_map", None)
        assign = getattr(batch, "swa_assign", None)
        n = getattr(self, "_staged_swa_n", None)
        self._staged_swa_n = None
        if smap is None or assign is None:
            return
        if n is not None:
            if n == 0:
                return
            var = self.model_runner.forward_vars
            ids = var["swa_assign_ids"].gpu[:n]
            pages = var["swa_assign_pages"].gpu[:n]
            _swa_assign_kernel[(triton.cdiv(n, 256),)](
                smap, ids, pages, n, BLOCK=256, num_warps=4
            )
            return
        # Direct caller outside prepare_prefill/prepare_decode (tests, fused
        # metadata routes): stay self-contained.
        ids, pages = assign
        both = (
            torch.from_numpy(np.concatenate([ids, pages]).astype(np.int32))
            .pin_memory()
            .to(self.device, non_blocking=True)
        )
        n = ids.shape[0]
        smap[both[:n].long()] = both[n:]

    def _prefill_block_table_rows(self, batch, running_bs, has_cached):
        # Sparse attention and `prefill_attention_triton` read the paged KV
        # cache, so they need the block tables even with no cached tokens.
        if self._has_sparse_attention or (
            (
                envs.ATOM_USE_UNIFIED_ATTN
                or (
                    self.model_runner.config.kv_cache_dtype == "fp8"
                    and (
                        getattr(self.model_runner.config.hf_config, "model_type", "")
                        in ("muse_spark", "muse_spark_text")
                        or "MuseSparkForConditionalGeneration"
                        in getattr(
                            self.model_runner.config.hf_config, "architectures", ()
                        )
                    )
                )
            )
            and batch.block_tables
        ):
            return running_bs
        return super()._prefill_block_table_rows(batch, running_bs, has_cached)

    def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
        self._swa_apply_assign(
            batch
        )  # before the tables are derived from swa_map (`_finish_prefill_batch`)
        super().finish_prefill(batch, attn_metadata, running_bs, running_tokens)

    def _finish_prefill_batch(self, batch, attn_metadata, prefix=""):
        super()._finish_prefill_batch(batch, attn_metadata, prefix)
        self._muse_expand_pages(attn_metadata, prefix)
        if self._has_sparse_attention:
            bs = batch.scheduled_bs
            sparse_block_tables = self._get_sparse_attention_block_tables(
                attn_metadata.block_tables[:bs],
                attn_metadata.context_lens[:bs],
                bs,
                prefix,
            )
            # Sliced like the block tables above -- `num_prefills` counts
            # requests, and these two are padded past it.
            attn_metadata.sparse_attention_metadata = make_sparse_prefill_metadata(
                cu_seqlens_q=attn_metadata.cu_seqlens_q[: bs + 1],
                seq_lens=attn_metadata.context_lens[:bs],
                block_table=sparse_block_tables,
                slot_mapping=attn_metadata.slot_mapping,
                max_query_len=attn_metadata.max_seqlen_q,
                max_seq_len=attn_metadata.max_seqlen_k,
                num_prefills=bs,
                num_prefill_tokens=batch.scheduled_tokens,
                num_idx_heads=self._num_idx_heads,
                index_scorer=self._index_scorers.get(""),
                nvfp4_kv=self.model_runner.config.kv_cache_dtype == "nvfp4",
            )

    def _refuse_ragged_on_rectangular_layers(
        self, lengths: np.ndarray, max_seqlen_q: int
    ) -> None:
        """Refuse a ragged decode step if any MHA layer's decode kernel lays
        each sequence out ``max_seqlen_q`` rows apart
        (`PagedAttentionImpl.decode_reads_ragged_queries`): run, it would read
        the wrong rows."""
        sfc = self.model_runner.config.compilation_config.static_forward_context
        rectangular = [
            name
            for name, module in sfc.items()
            if isinstance(impl := getattr(module, "impl", None), PagedAttentionImpl)
            and not impl.decode_reads_ragged_queries(max_seqlen_q)
        ]
        if rectangular:
            raise ragged_decode_refusal(
                f"{rectangular[0]} (and {len(rectangular) - 1} more layers)",
                lengths,
                max_seqlen_q,
            )

    def stage_decode(
        self,
        batch: ScheduledBatch,
        running_bs: int,
        running_tokens: int,
        max_seqlen_q: int,
        group,
    ):
        self._check_metadata_writable("mha_csr", "seq_metadata", "positions", "mrope")
        scheduled_bs = batch.total_seqs_num_decode
        self.total_blocks = 0
        dropout_p = 0.0
        min_seqlen_q = 0

        context_lens = np.asarray(batch.context_lens, dtype=np.int32)

        if max_seqlen_q > 1:
            context_lens = self.model_runner.tokenID_processor.verify_ctx_lens(
                context_lens
            )
        _, lengths, cu_seqlens_q = self.decode_spans(batch)
        if not query_is_uniform(lengths, max_seqlen_q):
            self._refuse_ragged_on_rectangular_layers(lengths, max_seqlen_q)
        positions = decode_positions(context_lens, lengths, cu_seqlens_q)
        max_seqlen_k = int(context_lens.max(initial=0))

        # Before the slots, not after: `slot_mapping` reads this packed table.
        self.prepare_block_tables(batch, running_bs)
        self._stage_swa_assign(batch, group)

        var = self.model_runner.forward_vars
        scheduled_tokens = batch.total_tokens_num_decode
        var["slot_mapping"].np[:scheduled_tokens] = slot_mapping(
            positions,
            lengths,
            var["block_tables"].np,
            self.model_runner.block_size,
            scratch=self.token_axis_scratch,
        )
        var["positions"].np[:scheduled_tokens] = positions
        self._pad_tokens(scheduled_tokens, running_tokens)
        var["context_lens"].np[:scheduled_bs] = context_lens
        var["context_lens"].np[scheduled_bs:running_bs] = 0

        # Prepare kv_indptr and kv_indices for persistent attention
        build_cu_seqlens(
            cdiv(context_lens, self.block_size), running_bs, out=var["kv_indptr"].np
        )

        vars_used = [
            ("slot_mapping", running_tokens),
            ("context_lens", running_bs),
            ("kv_indptr", running_bs + 1),
        ]

        counts = dict(vars_used)
        if not self.model_runner.use_mrope:
            counts["positions"] = running_tokens
        group.set_counts(counts)
        ctx = {el: var[el].gpu[:num] for el, num in vars_used}
        ctx["block_tables"] = block_table_state(var["block_tables"]).stage(
            running_bs, group
        )
        # A view: `prepare_query_metadata` already staged it this step, and
        # nothing here writes the host copy.
        ctx["cu_seqlens_q"] = var["cu_seqlens_q"].gpu[: running_bs + 1]
        ctx["kv_indices"] = var["kv_indices"].gpu
        attn_metadata = AttentionMetaData(
            dropout_p=dropout_p,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            min_seqlen_q=min_seqlen_q,
            **ctx,
        )
        mrope_positions = self._build_mrope_decode_positions(
            batch, context_lens, group, running_tokens=running_tokens
        )
        if mrope_positions is not None:
            positions = mrope_positions
        else:
            positions = var["positions"].gpu[:running_tokens]
        return attn_metadata, positions

    def finish_decode(
        self,
        batch: ScheduledBatch,
        attn_metadata: AttentionMetaData,
        running_bs: int,
        running_tokens: int,
        max_seqlen_q: int,
    ) -> None:
        super().finish_decode(
            batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        max_seqlen_k = attn_metadata.max_seqlen_k
        if self.block_size in (256, 1024):
            for name, value in self.set_aiter_persistent_worker_buffers(
                running_bs, self.model_runner.forward_vars["max_qlen"]
            ).items():
                setattr(attn_metadata, name, value)
        if self._dense_decode_metadata_read:
            kv_indices_generate_triton(
                attn_metadata.block_tables,
                attn_metadata.kv_indices,
                attn_metadata.kv_indptr,
                self.block_ratio,
                max_seqlen_k,
            )
        self._swa_apply_assign(batch)
        self._muse_expand_pages(attn_metadata)
        if self._dense_decode_metadata_read:
            attn_metadata.flydsl_work_plan = self.refresh_flydsl_plan(
                attn_metadata.context_lens
            )
        if self._has_sparse_attention:
            # Plain decode (q==1) and eagle3 spec-verify (q==num_spec+1) both run
            # the DECODE sparse path; the decode kernels handle q>1 per-token
            # causal internally via max_query_len.
            # A DP or packed (DSpark token-bucket) step can hand this rank more or
            # fewer rows than `running_bs * q` (`ForwardMode`): for every index cache
            # the decode metadata is the requests the rows cover, and `_sparse_decode`
            # slices q / idx_q to it.
            index_bs = min(running_bs, running_tokens // max_seqlen_q)
            if index_bs < batch.total_seqs_num_decode:
                raise ValueError(
                    f"sparse index decode: {running_tokens} rows of {max_seqlen_q} "
                    f"query tokens do not cover the {batch.total_seqs_num_decode} "
                    "scheduled requests"
                )
            sparse_block_tables = self._get_sparse_attention_block_tables(
                attn_metadata.block_tables[:index_bs],
                attn_metadata.context_lens[:index_bs],
                index_bs,
            )
            attn_metadata.sparse_attention_metadata = make_sparse_decode_metadata(
                seq_lens=attn_metadata.context_lens[:index_bs],
                block_table=sparse_block_tables,
                slot_mapping=attn_metadata.slot_mapping,
                max_seq_len=int(max_seqlen_k),
                max_query_len=int(max_seqlen_q),
                num_idx_heads=self._num_idx_heads,
                n_valid_column_per_row_out=self._n_valid_column_per_row_buffer(),
                **self._split_index_kwargs(),
                # a split decode (cut before the builder runs, `_cut_ubatches`) runs only its
                # micro-batches' metadata, each with the map of its own (`finish_ubatch`):
                # the whole batch's would be a launch nobody reads
                index_scorer=(
                    None
                    if attn_metadata.ubatches is not None
                    else self._index_scorers.get("")
                ),
            )

    def finish_ubatch(
        self,
        ubatch_idx: int,
        ub: UBatchSlice,
        ub_attn: AttentionMetaData,
        max_seqlen_q: int,
    ) -> None:
        # The base's work is the micro-batch's kv_indices, built only for a
        # reader (`_dense_decode_metadata_read`).
        if self._dense_decode_metadata_read:
            super().finish_ubatch(ubatch_idx, ub, ub_attn, max_seqlen_q)
        running_bs = ub.running_bs
        if self.block_size in (256, 1024):
            self.set_aiter_persistent_worker_buffers(
                running_bs, max_seqlen_q, f"ub{ubatch_idx}_"
            )
        self._muse_expand_pages(ub_attn, f"ub{ubatch_idx}_")
        if self._has_sparse_attention:
            if max_seqlen_q > 1:
                raise NotImplementedError(
                    "MiniMax M3 sparse TBO decode with max_q_len > 1 is not "
                    "implemented."
                )
            sparse_block_tables = self._get_sparse_attention_block_tables(
                ub_attn.block_tables,
                ub_attn.context_lens,
                running_bs,
                f"ub{ubatch_idx}_",
            )
            ub_attn.sparse_attention_metadata = make_sparse_decode_metadata(
                seq_lens=ub_attn.context_lens,
                block_table=sparse_block_tables,
                slot_mapping=ub_attn.slot_mapping,
                max_seq_len=ub_attn.max_seqlen_k,
                num_idx_heads=self._num_idx_heads,
                n_valid_column_per_row_out=self._n_valid_column_per_row_buffer(
                    f"ub{ubatch_idx}_"
                ),
                **self._split_index_kwargs(f"ub{ubatch_idx}_"),
                # both ubatches' metadata are alive at once on one stream: a shared map
                # would be overwritten by the second before the first one's layers ran
                index_scorer=self._index_scorers.get(f"ub{ubatch_idx}_"),
            )

    @property
    def supports_token_graph(self) -> bool:
        """MiniMax-M3 sizes every launch outside its attention by the token
        count alone, so its prefill may pad to a recorded token-graph bucket;
        its attention impls keep to the step's rows themselves. Their cache
        writes take the bucket's rows and skip the pads' -1 slots; the sparse
        one runs its index top-k and attention on the rows the prefill
        metadata covers (`SparseMHAPagedAttentionImpl._metadata_rows`), a
        dense layer's attends the scheduled rows
        (`MiniMaxM3DenseAttentionImpl`).
        Only a MiniMax-M3 config with its sparse attention sets
        `_has_sparse_attention`, so the other models this builder serves keep
        eager prefills.

        Not under DP: a decoding or idle rank would replay the prefill
        recording (`ForwardMode._pad_to_token_graph`), whose regions serve a
        prefill alone. Nor under Ulysses SP, whose attention records inline
        into the decode token graphs on the premise that no prefill one is
        recorded (`sp_attention`). Nor under PCP: a bucket is recorded on a
        dummy step, whose MoE skips the PCP all-reduce a live prefill needs."""
        config = self.model_runner.config
        return (
            self._has_sparse_attention
            and config.parallel_config.data_parallel_size == 1
            and config.sequence_parallel_size == 1
            and config.prefill_context_parallel_size == 1
        )

    def step_needs_eager(self, batch: ScheduledBatch) -> bool:
        # the batch's own fields first: only a prefill carrying images
        # evaluates `supports_token_graph`
        if (
            batch.multimodal_data
            and batch.total_tokens_num_prefill > 0
            and self.supports_token_graph
        ):
            return True
        return super().step_needs_eager(batch)

    def build_for_cudagraph_capture(
        self, bs: int, *, decode_ubatch_slices=None
    ) -> AttentionMetaData:
        var = self.model_runner.forward_vars
        max_seqlen_k = self.model_runner.config.max_model_len
        max_q_len = int(var["max_qlen"])
        self.publish_capture_layout(bs, max_q_len)

        if self.block_size in (256, 1024):
            ctx_pa_ps = self.set_aiter_persistent_worker_buffers(bs, max_q_len)
        else:
            ctx_pa_ps = {}
        scheduled_tokens = bs * max_q_len
        attn_metadata = AttentionMetaData(
            slot_mapping=var["slot_mapping"].gpu[:scheduled_tokens],
            context_lens=var["context_lens"].gpu[:bs],
            block_tables=var["block_tables"].gpu[:bs],
            max_seqlen_q=max_q_len,
            cu_seqlens_q=var["cu_seqlens_q"].gpu[: bs + 1],
            kv_indptr=var["kv_indptr"].gpu[: bs + 1],
            kv_indices=var["kv_indices"].gpu,
            max_seqlen_k=max_seqlen_k,
            **ctx_pa_ps,
        )
        if self._muse_page_tables is not None:
            attn_metadata.page_tables = self._muse_page_tables[:bs]
        if self._muse_page_tables_swa is not None:
            attn_metadata.page_tables_swa = self._muse_page_tables_swa[:bs]
            attn_metadata.slot_mapping_swa = self._swa_slot_buffer(None)[
                :scheduled_tokens
            ]
        if self._has_sparse_attention:
            seq_lens = attn_metadata.context_lens
            # Both plain decode (q==1) and eagle3 spec-verify (q==num_spec+1) use
            # the DECODE sparse path; the decode kernels handle q>1 per-token causal
            # internally (max_query_len), so no separate prefill graph is needed.
            sparse_block_tables = self._get_sparse_attention_block_tables(
                attn_metadata.block_tables,
                seq_lens,
                bs,
            )
            # the buffer every replay's query metadata publishes into
            # (`prepare_query_metadata`); the capture's own staged by `ModelRunner`
            attn_metadata.batch_id_per_q_token = var["batch_id_per_q_token"].gpu[
                :scheduled_tokens
            ]
            attn_metadata.sparse_attention_metadata = make_sparse_decode_metadata(
                seq_lens=seq_lens,
                block_table=sparse_block_tables,
                slot_mapping=attn_metadata.slot_mapping,
                max_seq_len=attn_metadata.max_seqlen_k,
                max_query_len=max_q_len,
                num_idx_heads=self._num_idx_heads,
                n_valid_column_per_row_out=self._n_valid_column_per_row_buffer(),
                **self._split_index_kwargs(),
                # a split bucket runs on its micro-batches' maps, as in `finish_decode`
                index_scorer=(
                    None if decode_ubatch_slices else self._index_scorers.get("")
                ),
            )

        positions = var["positions"].copy_to_gpu(scheduled_tokens)
        # Decode replays a captured graph, so the op must see a plan HERE
        attn_metadata.flydsl_work_plan = self.refresh_flydsl_plan(
            attn_metadata.context_lens, create=True
        )
        if decode_ubatch_slices:
            self.capture_ubatch_decode(
                attn_metadata, bs, decode_ubatch_slices, max_q_len
            )
        context = Context(
            positions=positions,
            is_prefill=False,
            scheduled_bs=bs,
            running_bs=bs,
            # A capture runs a full synthetic batch: nothing is padded.
            scheduled_tokens=scheduled_tokens,
            running_tokens=scheduled_tokens,
        )
        return attn_metadata, context
