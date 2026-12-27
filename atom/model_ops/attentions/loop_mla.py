# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sparse MLA for a decoder that runs a range of its layers twice
(`loop_layout.LoopLayout`).

A looped layer has two paged attentions over one set of weights, and so two
rows of the KV pool, bound next to each other:

* `FirstCycleMLAAttention` is ordinary sparse MLA. Where the layer runs an
  indexer it also saves the selection, which the shared selection buffer keeps
  only until the next indexer runs, with the window's slots appended.
* `SecondCycleMLAAttention` writes its own KV row and attends over both rows in
  one sparse MLA call: the pool's two rows are one contiguous KV to the kernel,
  and the saved slot list addresses the pair.

The second cycle's rows are longer than the first's, so the step carries a
second CSR and work plan (`AttentionMetaData.second_cycle`), built by
`LoopMLAMetadataBuilder` beside the first's. Each is one more launch a step,
not one a layer.
"""

import copy
import logging

import numpy as np
import torch
from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1
from torch import nn

from atom.model_ops.attention_mla import _MLA_SPLIT_BUDGET_AUTO, MLAAttention
from atom.model_ops.attentions.loop_layout import LoopLayout, second_cycle_row_lengths
from atom.model_ops.attentions.sparse_mla_head_groups import (
    sparse_prefill_kv_granularity,
)
from atom.model_ops.attentions.window_append import append_window_slots
from atom.utils import CpuGpuBuffer
from atom.utils.forward_context import AttentionMetaData, get_forward_context

from .aiter_mla import MLA_ROWS, AiterMLABackend, AiterMLAMetadataBuilder
from .backends import PERSISTENT_WORK_BUFFERS

logger = logging.getLogger("atom")

_INDPTR = "second_cycle_kv_indptr"


class FirstCycleMLAAttention(MLAAttention):
    """A looped layer's first cycle: sparse MLA that keeps its selection for
    the second."""

    def __init__(
        self, *args, loop_window: int, saves_selection: int | None, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.loop_window = loop_window
        # Which of the loop's selections this layer makes; None where it
        # reuses an earlier layer's.
        self.saves_selection = saves_selection

    def forward_impl(self, q, k_nope, k_rope, positions=None, q_scale=None):
        output = super().forward_impl(q, k_nope, k_rope, positions, q_scale)
        fwd_ctx = get_forward_context()
        if self.saves_selection is not None and not fwd_ctx.context.is_dummy_run:
            step = fwd_ctx.attn_metadata
            second = step.second_cycle[self.saves_selection]
            kv_cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"].k_cache
            append_window_slots(
                step.sparse_kv_indices,
                step.sparse_kv_indptr,
                positions,
                # Set where a request has several query rows.
                step.batch_id_per_q_token,
                step.block_tables,
                second.sparse_kv_indices,
                second.sparse_kv_indptr,
                rows=second.sparse_kv_indptr.shape[0] - 1,
                topk=self.topk_tokens,
                window=self.loop_window,
                block_size=self.kv_cache_block_size,
                bank_rows=kv_cache.shape[0],
            )
        return output


class SecondCycleMLAAttention(nn.Module):
    """A looped layer's second cycle, run by its first cycle's impl: the same
    weights, KV scales and kernels, writing one KV row and reading two."""

    def __init__(self, *, layer_num: int, first_cycle, selection: int, **_) -> None:
        super().__init__()
        self.layer_num = layer_num
        self.selection = selection
        # Not a submodule: the layer owns it, and its weights load and are
        # processed once.
        self.__dict__["first_cycle"] = first_cycle
        self.kv_banks: torch.Tensor | None = None

    def forward(
        self, query, k_nope, k_rope, positions=None, q_scale=None, **_
    ) -> torch.Tensor:
        first = self.first_cycle.impl
        fwd_ctx = get_forward_context()
        if fwd_ctx.context.is_dummy_run:
            return first.forward_impl(query, k_nope, k_rope, positions, q_scale)
        step = fwd_ctx.attn_metadata
        q_out = first.decode_q_out(
            query,
            q_scale,
            k_nope,
            k_rope,
            positions,
            fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"].k_cache,
            step,
        )
        attend = (
            first._forward_prefill_mla
            if fwd_ctx.context.is_prefill
            else first._forward_decode
        )
        return attend(
            q_out,
            self.kv_banks,
            step.second_cycle[self.selection],
            q_prepadded=first._fused_q_head_pad,
        )


class LoopMLABackend(AiterMLABackend):
    @staticmethod
    def get_name() -> str:
        return "ROCM_LOOP_MLA"

    @staticmethod
    def get_builder_cls() -> type["LoopMLAMetadataBuilder"]:
        return LoopMLAMetadataBuilder


class LoopMLAMetadataBuilder(AiterMLAMetadataBuilder):
    """The sparse MLA step's metadata, and the second cycle's beside it."""

    def __init__(self, model_runner):
        super().__init__(model_runner)
        self._refuse_unsupported()
        self.loop = LoopLayout.from_config(model_runner.config.hf_config)
        self._second_width = self.index_topk + self.loop.window
        decode_rows = self.max_bs * (getattr(model_runner, "num_spec_tokens", 0) + 1)
        prefill_rows = self.max_num_batched_tokens
        i32 = {"dtype": torch.int32, "device": self.device}
        buffers = {
            _INDPTR: CpuGpuBuffer(
                max(prefill_rows, decode_rows) + 1,
                publication_group="mla_sparse",
                **i32,
            )
        }
        for phase, rows in (("prefill", prefill_rows), ("decode", decode_rows)):
            sizes = get_mla_metadata_info_v1(
                rows,
                1,  # every second-cycle row is one query token
                self.padded_num_attention_heads,
                self.dtype_q,
                self.dtype_kv,
                is_sparse=True,
                fast_mode=True,
            )
            for name, (size, dtype) in zip(PERSISTENT_WORK_BUFFERS, sizes, strict=True):
                buffers[f"second_cycle_{phase}_{name}"] = torch.empty(
                    size, dtype=dtype, device=self.device
                )
        model_runner.forward_vars.update(buffers)
        # One a selection: the second cycle reads them all after the first
        # cycle has made the last.
        self._second_cycle_slots = [
            torch.zeros(max(prefill_rows, decode_rows) * self._second_width, **i32)
            for _ in range(self.loop.num_selections)
        ]
        logger.info(
            "Looped MLA: layers %d-%d run twice, %d saved selections of up to "
            "%d + %d slots a row, %.2f GiB",
            self.loop.prelude,
            self.loop.loop_end - 1,
            self.loop.num_selections,
            self.index_topk,
            self.loop.window,
            sum(slots.nbytes for slots in self._second_cycle_slots) / 2**30,
        )

    def _refuse_unsupported(self) -> None:
        """KV layouts the two-row read is not written for."""
        refused = {
            "a model without a sparse indexer": not self.is_sparse,
            "a pooled indexer": self.index_kpool > 1,
            "ATOM_MLA_PAGE_SIZE > 1": self.block_size != 1,
            "ATOM_MLA_KV_SHUFFLED": self.kv_shuffled,
            "--kv-cache-dtype nvfp4": self.kv_format is not None,
            "decode context parallel": self.dcp_world_size > 1,
        }
        found = [name for name, hit in refused.items() if hit]
        if found:
            raise ValueError(f"looped MLA does not support {', '.join(found)}")

    def _run_sparse(self, max_seqlen_k: int) -> bool:
        """Always: the second cycle reads the first's selection at any length,
        and a dense prefill makes none."""
        return True

    def h2d_group_members(self) -> dict[str, tuple[str, ...]]:
        members = super().h2d_group_members()
        for phase in ("prefill_metadata", "decode_metadata"):
            members[phase] = (*members[phase], _INDPTR)
        return members

    # ---- the second cycle's CSR, plan and per-selection views

    def _stage_second_cycle(self, row_ends: np.ndarray, rows: int, group) -> None:
        """The CSR over `rows` rows, of which the first see `row_ends` tokens
        and the rest are padding."""
        indptr = self.model_runner.forward_vars[_INDPTR].np
        filled = len(row_ends)
        indptr[0] = 0
        np.cumsum(
            second_cycle_row_lengths(row_ends, self.index_topk, self.loop.window),
            out=indptr[1 : filled + 1],
        )
        indptr[filled + 1 : rows + 1] = indptr[filled]
        group.set_counts({_INDPTR: rows + 1})

    def _finish_second_cycle(
        self,
        attn_metadata: AttentionMetaData,
        *,
        phase: str,
        rows: int,
        planned_rows: int,
        cu_seqlens_q: torch.Tensor,
        plan_prefix: str,
        kv_granularity: int,
    ) -> None:
        """Plan the first `planned_rows` of the staged CSR's `rows`, and give
        the step one second-cycle view a selection. `plan_prefix`: the names
        `MLAAttention` reads this phase's plan by."""
        var = self.model_runner.forward_vars
        indptr = var[_INDPTR].gpu[: rows + 1]
        work = {
            name: var[f"second_cycle_{phase}_{name}"]
            for name in PERSISTENT_WORK_BUFFERS
        }
        get_mla_metadata_v1(
            cu_seqlens_q[: planned_rows + 1],
            indptr[: planned_rows + 1],
            var["sparse_kv_last_page_lens"].gpu[:planned_rows],
            self.padded_num_attention_heads,
            1,  # nhead_kv
            True,
            # Not the order `get_mla_metadata_info_v1` sizes them in.
            work["work_meta_data"],
            work["work_info_set"],
            work["work_indptr"],
            work["reduce_indptr"],
            work["reduce_final_map"],
            work["reduce_partial_map"],
            page_size=1,
            dtype_q=self.dtype_q,
            dtype_kv=self.dtype_kv,
            kv_granularity=kv_granularity,
            max_seqlen_qo=1,
            uni_seqlen_qo=1,
            fast_mode=1,
            max_split_per_batch=_MLA_SPLIT_BUDGET_AUTO,
        )
        views = []
        for slots in self._second_cycle_slots:
            view = copy.copy(attn_metadata)
            view.sparse_kv_indptr = indptr
            view.sparse_kv_indices = slots
            for name, buffer in work.items():
                setattr(view, plan_prefix + name, buffer)
            views.append(view)
        attn_metadata.second_cycle = tuple(views)

    def _stage_prefill_batch(
        self, batch, positions, running_bs, running_tokens, group, prefix=""
    ):
        attn_metadata = super()._stage_prefill_batch(
            batch, positions, running_bs, running_tokens, group, prefix
        )
        assert not prefix, "looped MLA has no micro-batches (Config refuses TBO)"
        row_ends = self._sparse_prefill_staged[prefix].sparse_counts
        self._stage_second_cycle(row_ends, len(row_ends), group)
        return attn_metadata

    def _finish_prefill_batch(self, batch, attn_metadata, prefix=""):
        super()._finish_prefill_batch(batch, attn_metadata, prefix)
        rows = batch.scheduled_tokens
        self._finish_second_cycle(
            attn_metadata,
            phase="prefill",
            rows=rows,
            planned_rows=rows,
            cu_seqlens_q=attn_metadata.sparse_cu_seqlens_q,
            plan_prefix="sparse_prefill_",
            kv_granularity=sparse_prefill_kv_granularity(
                self.dtype_q, self.dtype_kv, self._second_width
            ),
        )

    def stage_decode(self, batch, running_bs, running_tokens, max_seqlen_q, group):
        attn_metadata, positions = super().stage_decode(
            batch, running_bs, running_tokens, max_seqlen_q, group
        )
        staged = self.model_runner.forward_vars["positions"].np
        self._stage_second_cycle(
            staged[: batch.total_tokens_num_decode] + 1, running_tokens, group
        )
        return attn_metadata, positions

    def finish_decode(
        self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
    ) -> None:
        super().finish_decode(
            batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        self._finish_second_cycle_decode(
            attn_metadata, running_tokens, batch.total_tokens_num_decode, max_seqlen_q
        )

    def _finish_second_cycle_decode(
        self, attn_metadata, rows: int, scheduled_rows: int, max_seqlen_q: int
    ) -> None:
        """A verify plans its scheduled rows alone and reads the plan as the
        per-token `sparse_mtp_*`, as the first cycle's does (`finish_decode`)."""
        verify = max_seqlen_q > 1
        var = self.model_runner.forward_vars
        self._finish_second_cycle(
            attn_metadata,
            phase="decode",
            rows=rows,
            planned_rows=scheduled_rows if verify else rows,
            cu_seqlens_q=(
                var["sparse_cu_seqlens_q"].gpu if verify else attn_metadata.cu_seqlens_q
            ),
            plan_prefix="sparse_mtp_" if verify else "",
            kv_granularity=16,
        )

    # ---- graph capture

    def _capture_layout_counts(self, bs: int, max_seqlen_q: int) -> dict[str, int]:
        counts = super()._capture_layout_counts(bs, max_seqlen_q)
        rows = bs * max_seqlen_q
        # One slot in each cycle's KV a row.
        self.model_runner.forward_vars[_INDPTR].np[: rows + 1] = 2 * np.arange(
            rows + 1, dtype=np.int32
        )
        counts[_INDPTR] = rows + 1
        return counts

    def publish_capture_layout(self, bs: int, max_seqlen_q: int) -> None:
        super().publish_capture_layout(bs, max_seqlen_q)
        for slots in self._second_cycle_slots:
            slots[: 2 * bs * max_seqlen_q].zero_()

    def build_for_cudagraph_capture(self, bs: int, *, decode_ubatch_slices=None):
        attn_metadata, context = super().build_for_cudagraph_capture(
            bs, decode_ubatch_slices=decode_ubatch_slices
        )
        rows = context.running_tokens
        self._finish_second_cycle_decode(
            attn_metadata, rows, rows, attn_metadata.max_seqlen_q
        )
        return attn_metadata, context

    # ---- the KV pool

    def build_kv_cache_tensor(self, module):
        tensor = super().build_kv_cache_tensor(module)
        impl = getattr(module, "impl", None)
        if tensor is not None and isinstance(impl, SecondCycleMLAAttention):
            pool_rows = self.pool_rows[MLA_ROWS]
            first, second = pool_rows[impl.first_cycle], pool_rows[module]
            if second != first + 1:
                raise RuntimeError(
                    f"looped layer {impl.first_cycle.layer_num}'s two cycles hold KV "
                    f"pool rows {first} and {second}; one kernel call reads both "
                    "only where they are adjacent"
                )
            impl.kv_banks = self.kv_pool.field("kv")[first : second + 1].view(
                -1, 1, self.kv_pool.entry_dim
            )
        return tensor

    def get_kv_transfer_tensors(self):
        """Every row of the pool, for a transport that copies whole blocks of
        whatever is published (`lmcache_mp`). None for `lmcache_offload`, whose
        dense codec stores a block of every row in `kv_cache_data`. The P/D
        layouts number one KV row a layer; `Config` refuses them."""
        from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
        from atom.kv_transfer.disaggregation.types import KVTransferTensors

        if (
            self.kv_pool is None
            or not KVConnectorFactory.topology_region_readers_copy_whole_blocks(
                self.model_runner.config
            )
        ):
            return None
        pages, _ = self._pool_pages()
        return KVTransferTensors(
            pages=pages, tp_replication_factor=self._page_tp_replication()
        )
