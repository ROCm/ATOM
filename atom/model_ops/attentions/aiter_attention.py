# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
from typing import ClassVar, NamedTuple

import aiter
import numpy as np
import torch
import triton
import triton.language as tl

from atom.config import M3_V4G_INDEX_DTYPE, _is_minimax_m3_config, kv_cache_torch_dtype
from atom.distributed.ulysses_sp import local_num_kv_heads
from atom.model_engine.scheduler import ScheduledBatch
from atom.model_ops.attention_mha import PagedAttentionImpl, use_pa_decode_bf16_asm
from atom.model_ops.minimax_m3.index_buffers import allocate_index_scorers
from atom.model_ops.minimax_m3.score_plan import score_planner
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
from .pool_layout.sub_pool_spec import SubPoolSpec, page_pool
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
    return _model_or_drafter(model_runner, "reads_dense_decode_metadata")


def _dense_prefill_metadata_read(model_runner) -> bool:
    """Whether a prefill's `batch_id_per_k_token` has a reader: the gather of a
    cached prefix into dense K/V (`PagedAttentionImpl.prefill_attention`), in the
    model or in a draft that prefills under the target's metadata. Each says
    (`reads_dense_prefill_metadata`), as for a decode step's.
    """
    return _model_or_drafter(model_runner, "reads_dense_prefill_metadata")


def _model_or_drafter(model_runner, reads: str) -> bool:
    model = getattr(model_runner, "model", None)
    drafter = getattr(model_runner, "drafter", None)
    return getattr(model, reads, True) or (
        drafter is not None and getattr(drafter, reads, True)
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
    # The gfx1250 NVFP4 index (`--index-cache-dtype v4g_fp4`, index_fp4): a
    # second uint8 plane of E4M3 scales beside the payload above.
    scale_field_shape: tuple[int, ...] | None = None
    scale_view_shape: tuple[int, ...] | None = None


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
    # EagleProposer fuses the per-draft-step position bump into
    # prepare_mtp_decode's kernel when this is set (block-paged MHA draft).
    fuse_mtp_decode_position_update = True
    # MiniMax-M3.1's sharded index cache (`Config.index_cache_shards`); set in
    # `__init__`, unsharded for a builder made without it.
    _index_shards = 1
    _index_shard_rank = 0
    # The planner of a prefill's index scores (`score_plan.score_planner`); set in
    # `__init__`, none for a builder made without it.
    _plan_scores = None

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
        # MiniMax-M3.1's DCP (`Config.index_cache_shards`): the index key cache is
        # sharded over the TP ranks, a sparse block per owner (`index_shards`).
        self._index_shards = int(
            getattr(model_runner.config, "index_cache_shards", 1) or 1
        )
        self._dense_decode_metadata_read = _dense_decode_metadata_read(model_runner)
        if not self._dense_decode_metadata_read:
            logger.info(
                "decode steps build no kv_indices / FlyDSL work plan: neither "
                "the model nor its drafter reads them"
            )
        self._dense_prefill_metadata_read = _dense_prefill_metadata_read(model_runner)
        if not self._dense_prefill_metadata_read:
            logger.info(
                "prefill steps build no batch_id_per_k_token: neither the model "
                "nor its drafter reads it"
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
        self._plan_scores = (
            score_planner(config.index_cache_dtype, self._num_idx_heads, self.device)
            if self._has_sparse_attention
            else None
        )
        self._index_shard_rank = 0
        if self._index_shards > 1:
            self._init_index_shards(i32_kwargs)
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

    @property
    def draft_entry_pages(self) -> int:
        """Pages of this builder one entry of an own-pool draft spans
        (`DraftKvBuilder.kv_pool`). MiniMax-M3's DSpark draft reads its pool by
        the scheduler's entries (a page-16 table of ``entry_tokens / 16`` pages an
        entry, `MiniMaxM3DSpark.prepare_paged_block` / `_block_meta_kernel`), so
        its entry is the whole block ratio; any other draft's is one page, and a
        scheduler block of several of them stays refused there."""
        return self.block_ratio if self._has_sparse_attention else 1

    def _init_index_shards(self, i32_kwargs: dict) -> None:
        """A sharded index cache's rank and its decode buffers: persistent,
        because the captured decode reads the pointers baked in at capture and
        `_shard_index` refills them every step outside the graph."""
        if not self._has_sparse_attention or self.block_ratio != self._index_shards:
            # `fold_m3_index_dcp` makes the scheduler block 128 x shards, which
            # this backend pages at 128: one sub-block a shard.
            raise ValueError(
                f"a sharded index cache ({self._index_shards} shards) needs "
                "MiniMax-M3 sparse attention with one 128-token sub-block a shard "
                f"per scheduler block, got block ratio {self.block_ratio}"
            )
        from atom.distributed.indexer_cp import get_indexer_cp_rank

        self._index_shard_rank = get_indexer_cp_rank()
        var = self.model_runner.forward_vars
        var["sparse_attention_index_block_tables"] = torch.empty(
            (self.max_bs, self.max_num_blocks_per_seq), **i32_kwargs
        )
        # Not named "*slot_mapping": `cache_write_targets` takes every forward
        # var with that suffix as a host-published `CpuGpuBuffer` to blank. This
        # one is a GPU tensor derived from `slot_mapping` at each metadata build
        # (the capture's too), so blanking its source blanks it.
        var["sparse_attention_index_slots"] = torch.empty(
            self.max_num_batched_tokens, dtype=torch.int64, device=self.device
        )

    def _shard_index(self, sparse_metadata, sparse_block_tables):
        """Under a sharded index cache: the decode step's index slots (the
        writers') and each block's index page (the CP scorer's), into the
        persistent buffers. Nothing without one."""
        if getattr(self, "_index_shards", 1) == 1:
            return sparse_metadata
        from atom.model_ops.minimax_m3.index_shards import (
            index_block_table,
            index_slot_mapping,
        )

        var = self.model_runner.forward_vars
        sparse_metadata.index_slot_mapping = index_slot_mapping(
            sparse_metadata.slot_mapping,
            self._index_shards,
            self._index_shard_rank,
            out=var["sparse_attention_index_slots"],
        )
        sparse_metadata.decode.index_block_table = index_block_table(
            sparse_block_tables,
            self._index_shards,
            out=var["sparse_attention_index_block_tables"],
        )
        return sparse_metadata

    def _shard_prefill_index(self, sparse_metadata, batch, prefix: str):
        """Under a sharded index cache: the prefill's index slots (a fresh
        tensor: an eager step, and two TBO micro-batches' are alive at once) and
        the plan that gathers the owners' pages of its requests for the TP
        scorer (`index_shards.IndexGatherPlan`). Nothing without one."""
        if getattr(self, "_index_shards", 1) == 1:
            return sparse_metadata
        from atom.model_ops.minimax_m3.index_shards import (
            index_slot_mapping,
            make_index_gather_plan,
        )

        var = self.model_runner.forward_vars
        bs = sparse_metadata.num_prefills
        sparse_metadata.index_slot_mapping = index_slot_mapping(
            sparse_metadata.slot_mapping, self._index_shards, self._index_shard_rank
        )
        sparse_metadata.prefill.index_gather = make_index_gather_plan(
            var[f"{prefix}block_tables"].np[:bs],
            np.asarray(batch.context_lens[:bs], dtype=np.int64),
            self._index_shards,
            self._index_shard_rank,
            self.device,
        )
        return sparse_metadata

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

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """One paged KV pool, priced by the declaration it is built from."""
        return [page_pool(self._paged_entry_bytes())]

    def paged_pool_bytes(self, blocks: int) -> int:
        """The same declaration, times the blocks the budget bought."""
        return self._paged_entry_bytes() * blocks

    def _paged_entry_bytes(self) -> int:
        """What one scheduler block costs, over every pool this model needs."""
        return sum(pool.entry_bytes for pool in self._declare_kv_pools().values())

    def checkpoint_page_unit_bytes(self) -> int:
        """Bytes one block publishes, its fields without their alignment: the
        unit a draft's per-request state stores its checkpoints in."""
        return layer_major_page_unit_bytes(self._declare_kv_pools().values())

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
            # The format the sparse impl declared at construction
            # (`SparseMHAPagedAttentionImpl.kv_format`: "nvfp4" is the gfx1250
            # NVFP4 pool, `TokenNvfp4Layout`): the model's traced forward
            # branches on that same declaration.
            kv_format = (
                module.impl.kv_format if _is_indexed_sparse_attention(module) else ""
            )
            kinds.append(
                KvGeometry(
                    module.num_kv_heads,
                    module.head_dim,
                    module.impl.kv_layout,
                    kv_format,
                )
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
                kv_format=geometry.kv_format,
            )
            extra_fields = ()
        return pools

    def _index_cache_spec(self, entry_tokens: int) -> _IndexCacheSpec | None:
        """MiniMax-M3's indexer key cache, or None where there is none.

        Keyed off `_has_sparse_attention` -- the same answer the block size and
        the metadata buffers use -- not a second reading of the config. MiMo-V2
        declares two pools and sums them, so a second predicate would have to
        be kept from double-charging; this one is false for it by construction.
        """
        if not self._has_sparse_attention:
            return None
        if getattr(self, "_index_shards", 1) > 1:
            # A sharded index: an entry keeps the index of the one sub-block this
            # rank owns (`index_shards`), its K/V all of them.
            entry_tokens //= self._index_shards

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
        if index_dtype == M3_V4G_INDEX_DTYPE:
            from atom.model_ops.minimax_m3.index_fp4 import fp4_index_row_bytes

            payload_bytes, scale_bytes = fp4_index_row_bytes(dim)
            return _IndexCacheSpec(
                rows,
                (entry_tokens * payload_bytes,),
                torch.uint8,
                (-1, self.block_size, payload_bytes),
                (entry_tokens * scale_bytes,),
                (-1, self.block_size, scale_bytes),
            )
        if index_dtype not in ("bf16", "fp8"):
            raise ValueError(
                "index_cache_dtype must be 'bf16', 'fp8', 'fp4', 'nvfp4' or "
                f"'{M3_V4G_INDEX_DTYPE}', got "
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
        fields = (EntryField("index", spec.rows, spec.field_shape, torch.uint8),)
        if spec.scale_field_shape is not None:
            fields += (
                EntryField(
                    "index_scale", spec.rows, spec.scale_field_shape, torch.uint8
                ),
            )
        return fields

    def _quant_stage(
        self, name: str, inner: tuple
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A step's rows, in the model dtype the fused qk-norm/rope/cache writer
        emits, before FP4/NVFP4 quantization. Shared by every sparse layer (each
        quantizes its rows out before the next layer writes):
        token-major page-128 ``[rows // 128, *inner]`` with the identity slot
        mapping beside it. Sized for the largest step any forward can run:
        ``max_num_batched_tokens`` rows. Prefill chunks and decode steps are
        scheduled under it, warmup stays within it, and CUDA graph capture drops
        decode buckets above ``max_schedulable_decode_bs`` (which charges every
        sequence ``mtp_k + 1`` rows). One buffer per ``name``: the index-key
        stage of an FP4 index (NVFP4 K/V is written into its pool directly)."""
        stages = getattr(self, "_quant_stages", None)
        if stages is None:
            stages = self._quant_stages = {}
        if name not in stages:
            config = self.model_runner.config
            tokens = int(config.max_num_batched_tokens)
            rows = -(-tokens // self.block_size) * self.block_size
            device = torch.device("cuda", torch.cuda.current_device())
            stages[name] = (
                torch.zeros(
                    (rows // self.block_size, *inner),
                    dtype=config.torch_dtype,
                    device=device,
                ),
                torch.arange(rows, dtype=torch.int64, device=device),
            )
        return stages[name]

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
        pools = list(self.kv_pools.values())
        regions = carve(buf, [pool.pool_bytes(blocks) for pool in pools])
        for pool, region in zip(pools, regions):
            pool.allocate(blocks, self.model_runner.device, buf=region)
        self.num_blocks = blocks * self.block_ratio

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
            module.impl.index_cache = pool.field_view(
                "index", row, spec.view_dtype, spec.view_shape
            )
            if spec.scale_view_shape is not None:
                module.impl.index_scale = pool.field_view(
                    "index_scale", row, torch.uint8, spec.scale_view_shape
                )
                # With NVFP4 K/V the fused qk-norm/rope/cache write quantizes the
                # index key into these planes too; only an FP8/BF16 K/V layer
                # stages it for index_fp4_store.
                kv_nvfp4 = any(
                    isinstance(k, KvGeometry) and k.kv_format == "nvfp4"
                    for k in self._module_kinds(module)
                )
                if not kv_nvfp4:
                    text_config = getattr(
                        runner.config.hf_config, "text_config", runner.config.hf_config
                    )
                    dim = text_config.sparse_attention_config["sparse_index_dim"]
                    (
                        module.impl.index_stage,
                        module.impl.index_stage_slots,
                    ) = self._quant_stage("index", (self.block_size, dim))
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
        if pool.kv_format == "nvfp4":
            # The gfx1250 NVFP4 pool: the fused qk-norm/rope/cache write quantizes
            # K/V straight into these planes, no staging buffer.
            module.k_scale, module.v_scale = pool.scale_views(row)
            module.impl.kv_nvfp4 = True
        # A layout with scale planes hands them over; an FP4 (MXFP4 / NVFP4) pool has
        # none, its pages carry their own (the sparse impl takes the (data, scale)
        # views of them, mxfp4_pages.page_views).
        elif pool.scale_fields:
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

    def warm_up_prefill_attention(self) -> None:
        """What short steps launch with ``ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS``
        (`minimax_m3/short_steps.py`), on the first layer that selects its own blocks. Not
        with a sharded index cache or index heads: those layers score another way."""
        if (
            envs.ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS <= 0
            or not self._has_sparse_attention
            or self._index_shards > 1
        ):
            return
        for module in self.pool_rows.get(INDEX_ROWS, ()):
            impl = module.impl
            if impl.kv_nvfp4 and not impl.skip_index_topk:
                if impl.indexer_cp_group is None:
                    from atom.model_ops.minimax_m3.short_steps import warm_up

                    warm_up(
                        module, self._plan_scores, envs.ATOM_MINIMAX_M3_PA_MXFP8_OUT
                    )
                return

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
        # A sharded index cache (M3.1 DCP) publishes the same fields: an entry's
        # index rows are then the `block_size` rows of the sub-block this rank
        # owns (`_index_cache_spec`), so its unit is a rank's own shard like the
        # K/V's. Offload tiers store one shard per rank and load it back into the
        # same rank (`minimax_m3.config.INDEX_DCP_OFFLOAD`, the only transfers it
        # runs under); the namespace carries the shard count (`build_page_namespace`).
        index = self._index_cache_spec(self.block_size * self.block_ratio)
        index_rows = self.pool_rows.get(INDEX_ROWS, {})
        pages = []
        for geometry, pool in self.kv_pools.items():
            # Each unit names its layer, so a PP stage's match the unsplit
            # model's. M3's sparse layers view an FP8/BF16 cache in page-16
            # SHUFFLE (`rope_cache`), and an NVFP4 one in the pool's own
            # 128-token page (`sparse_attn_nvfp4`: "sparse block == cache page").
            modules = sorted(self.pool_rows[geometry], key=self.pool_rows[geometry].get)
            extra = {}
            if pool.extra_fields:
                layers = [m.layer_num for m in sorted(index_rows, key=index_rows.get)]
                if index.scale_view_shape is not None:
                    # the v4g_fp4 index: an e2m1 payload plane and an E4M3
                    # scale plane, one scale per FP4_GROUP elements
                    from atom.model_ops.minimax_m3.index_fp4 import FP4_GROUP

                    dim = index.scale_view_shape[-1] * FP4_GROUP
                    extra["index"] = (layers, dim, "fp4")
                    extra["index_scale"] = (layers, dim // FP4_GROUP, "e4m3")
                else:
                    extra["index"] = (layers, index.view_shape[-1], index.view_dtype)
            pages += pool.transfer_pages(
                "mha",
                f"mha.{geometry}",
                [m.layer_num for m in modules],
                [
                    (
                        ASM_PAGE_SIZE
                        if _is_indexed_sparse_attention(m) and pool.kv_format != "nvfp4"
                        else pool.block_size
                    )
                    for m in modules
                ],
                extra,
            )
        return KVTransferTensors(
            pages=pages,
            # GQA/MQA KV heads are sharded or only partially replicated across
            # TP. In particular MiniMax-M3 must keep one stored shard per rank;
            # whole-object TP collapse is unsafe for this PAGE layout.
            tp_replication_factor=1,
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

        Returned under ``slot_mapping`` so EagleProposer skips its token-granular
        (MLA physical block_size==1) flat-kv slot derivation, which would yield
        a bare block id for ``B > 1``.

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
        # A warmup skips the draft attention, so keep this launch as a no-op:
        # its fabricated context_lens can point past block_tables.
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

    def _prefill_block_table_rows(self, batch, running_bs, has_cached):
        # Sparse attention and `prefill_attention_triton` read the paged KV
        # cache, so they need the block tables even with no cached tokens.
        if self._has_sparse_attention or (
            envs.ATOM_USE_UNIFIED_ATTN and batch.block_tables
        ):
            return running_bs
        return super()._prefill_block_table_rows(batch, running_bs, has_cached)

    def _finish_prefill_batch(self, batch, attn_metadata, prefix=""):
        super()._finish_prefill_batch(batch, attn_metadata, prefix)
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
                score_plan=(
                    self._plan_scores(batch.seqlens_q, batch.context_lens)
                    if self._plan_scores
                    else None
                ),
            )
            self._shard_prefill_index(
                attn_metadata.sparse_attention_metadata, batch, prefix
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

    # Whether this step's decode metadata is laid out at the reservation and
    # shifted on the device (`consumes_device_verdict`, asked once a step before
    # the metadata; read and cleared by `finish_decode`).
    _device_verdict_step = False
    # The step's MiniMax-M3 indexer mode (`ForwardMode.index_local`), which the
    # runner sets before the step's metadata and each capture build while the
    # indexer-CP gate is on; `finish_decode` and the capture build carry it.
    index_local = False

    def consumes_device_verdict(self, batch: ScheduledBatch, max_seqlen_q: int) -> bool:
        """A verify window (``max_seqlen_q`` > 1) on a step the runner allows
        (`ModelRunner._device_verdict_eligible`, `ATOM_M3_DEVICE_VERDICT`), with
        this class's own decode metadata: everything `stage_decode` derives
        from the verdict -- context lengths, positions, slot mapping,
        ``kv_indptr`` -- `spec_decode_shift` redoes on the device. A subclass
        with its own decode metadata (or M-RoPE positions) keeps the host-side
        wait, and so does a step whose per-request state another builder
        stages from the host positions (`state_owner`: a draft window kept as
        state, `DraftWindowStateBuilder.stage_step`), which would read them at
        the reservation."""
        cls = type(self)
        consumes = bool(
            max_seqlen_q > 1
            and getattr(self.model_runner, "device_verdict_eligible", False)
            and cls.stage_decode is AiterAttentionMetadataBuilder.stage_decode
            and cls.finish_decode is AiterAttentionMetadataBuilder.finish_decode
            and not self.model_runner.use_mrope
            and self.state_owner is None
        )
        self._device_verdict_step = consumes
        return consumes

    # the valid-column map `_shift_to_device_verdict`'s launch wrote (ATOM_M3_STEP_PROLOGUE), taken once
    _n_valid_ready = None

    def _shift_to_device_verdict(
        self, attn_metadata, scheduled_bs: int, running_bs: int, max_seqlen_q: int
    ) -> None:
        """The previous verdict's rejected counts, taken off the uploaded
        metadata on the device before anything below reads it."""
        tp = self.model_runner.tokenID_processor
        locs = tp._status_locs
        if not tp.spec_status_owed or locs is None or len(locs.deferred_curr) == 0:
            return
        var = self.model_runner.forward_vars
        fill = tp.pending_fill
        if (
            fill is not None
            and scheduled_bs == running_bs == 1
            and self._has_sparse_attention
        ):
            # ATOM_M3_STEP_PROLOGUE: the ids' fill, this shift and the valid-column map in one launch
            from atom.model_ops.minimax_m3.index_topk import SPARSE_BLOCK_SIZE
            from atom.model_ops.step_prologue import step_prologue

            tp.pending_fill = None
            self._n_valid_ready = step_prologue(
                fill=fill,
                rejected=tp.prev_spec_counts_gpu[1],
                block_tables=attn_metadata.block_tables,
                context_lens=attn_metadata.context_lens,
                positions=var["positions"].gpu,
                slot_mapping=attn_metadata.slot_mapping,
                kv_indptr=attn_metadata.kv_indptr,
                n_valid=self._n_valid_column_per_row_buffer(),
                num_q=max_seqlen_q,
                num_idx_heads=self._num_idx_heads,
                page_size=self.model_runner.block_size,
                kv_block_size=self.block_size,
                sparse_block=SPARSE_BLOCK_SIZE,
            )
            return
        from atom.model_ops.spec_decode_shift import shift_decode_metadata

        shift_decode_metadata(
            decode_src=tp.decode_src.gpu,
            rejected=tp.prev_spec_counts_gpu[1],
            cu_seqlens_q=var["cu_seqlens_q"].gpu,
            block_tables=attn_metadata.block_tables,
            context_lens=attn_metadata.context_lens,
            positions=var["positions"].gpu,
            slot_mapping=attn_metadata.slot_mapping,
            kv_indptr=attn_metadata.kv_indptr,
            bs=scheduled_bs,
            running_bs=running_bs,
            # The builder's widest verify, not this step's: one compiled tile
            # for every DSpark q bucket.
            max_q=max(max_seqlen_q, int(var["max_qlen"])),
            max_bs=self.max_bs,
            page_size=self.model_runner.block_size,
            kv_block_size=self.block_size,
        )

    def finish_decode(
        self,
        batch: ScheduledBatch,
        attn_metadata: AttentionMetaData,
        running_bs: int,
        running_tokens: int,
        max_seqlen_q: int,
    ) -> None:
        if self._device_verdict_step:
            # Device verdict (`consumes_device_verdict`): the lengths were laid
            # out at the reservation. One step's answer, taken once.
            self._device_verdict_step = False
            self._shift_to_device_verdict(
                attn_metadata, batch.total_seqs_num_decode, running_bs, max_seqlen_q
            )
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
            n_valid_ready, self._n_valid_ready = self._n_valid_ready, None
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
                # a split decode (cut before the builder runs, `_cut_ubatches`) runs only its
                # micro-batches' metadata, each with the map of its own (`finish_ubatch`):
                # the whole batch's would be a launch nobody reads
                index_scorer=(
                    None
                    if attn_metadata.ubatches is not None
                    else self._index_scorers.get("")
                ),
                index_local=self.index_local,
                n_valid_ready=n_valid_ready,
            )
            self._shard_index(
                attn_metadata.sparse_attention_metadata, sparse_block_tables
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
                # a split bucket runs on its micro-batches' maps, as in `finish_decode`
                index_scorer=(
                    None if decode_ubatch_slices else self._index_scorers.get("")
                ),
                index_local=self.index_local,
            )
            self._shard_index(
                attn_metadata.sparse_attention_metadata, sparse_block_tables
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
