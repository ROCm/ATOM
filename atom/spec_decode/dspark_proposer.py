# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import logging
from functools import partial

import torch
import triton
import triton.language as tl
from torch import nn
from torch.profiler import record_function

from atom.distributed.dcp_utils import get_dcp_rank, get_dcp_world_size
from atom.spec_decode.draft_graph import DraftGraph, StagedInput
from atom.spec_decode.drafter import (
    AuxCaptureSpec,
    Drafter,
    _resolve_decoder_layers,
    aux_blocks,
    pcp_aux_rows,
)
from atom.spec_decode.dspark_lossless import DSparkLossless, _sampling_buffer
from atom.spec_decode.dspark_verify import VerifyScheduler
from atom.utils import envs
from atom.utils.block_convert import kv_indices_generate_triton
from atom.utils.block_tables import block_table_state
from atom.utils.forward_context import get_forward_context, set_forward_context
from atom.utils.region_graph import FixedGraph

logger = logging.getLogger("atom")


@triton.jit
def stage_anchor_row(
    ids_out, positions_out, next_token_ids, positions, rows, i, real, vocab_max
):
    """Stage row ``i``'s anchor token and position (token 0 at position 0 on a
    row that is not ``real``) and return the position. Shared by
    `_stage_anchors_kernel` and a draft's fused block-metadata kernel."""
    # Seatbelt: markov_w1 is a raw nn.Embedding, so a -1 anchor traps it.
    token = tl.load(next_token_ids + i, mask=real, other=0)
    tl.store(ids_out + i, tl.minimum(tl.maximum(token, 0), vocab_max))
    row = tl.load(rows + i, mask=real, other=0)
    anchor = tl.load(positions + row, mask=real, other=0)
    tl.store(positions_out + i, anchor)
    return anchor


@triton.jit(do_not_specialize=["scheduled_bs", "vocab_max"])
def _stage_anchors_kernel(
    ids_out,
    positions_out,
    next_token_ids,
    positions,
    rows,
    scheduled_bs,
    vocab_max,
):
    """One of the `running_bs` rows; one past `scheduled_bs` is token 0 at
    position 0."""
    i = tl.program_id(0)
    stage_anchor_row(
        ids_out,
        positions_out,
        next_token_ids,
        positions,
        rows,
        i,
        i < scheduled_bs,
        vocab_max,
    )


@triton.jit(do_not_specialize=["scheduled_bs", "entry_tokens", "ncols", "pad_ctx_len"])
def _stage_block_kernel(
    slots_out,  # [running_bs, T] int64
    ctx_lens_out,  # [running_bs] int32
    block_positions,  # [running_bs, T] int64, already anchor + 1..T
    anchor_positions,  # [running_bs] int64, padded (pad rows anchor at 0)
    block_tables,  # [running_bs, ncols] page ids
    scheduled_bs,
    entry_tokens,
    ncols,
    pad_ctx_len,
    T: tl.constexpr,
):
    """The paged block's device-side staging after the position ramp, in one
    launch: every block row's slot from the page table, and each request's
    context length. Rows past `scheduled_bs` (the padded batch) get the
    warmup-shaped tail: slot -1, `pad_ctx_len`.

    Pure integer arithmetic -- bit-identical to the torch chain it replaces
    (`div` / `gather` / `remainder` / `mul` / `add` / `masked_fill` / `copy_`,
    plus the tail `fill_`s), but ~a dozen eager launches become one.
    """
    i = tl.program_id(0)
    real = i < scheduled_bs
    anchor = tl.load(anchor_positions + i)
    if real:
        # Each request's KV spans [0, anchor] (context) ++ the T block rows.
        tl.store(ctx_lens_out + i, (anchor + (1 + T)).to(tl.int32))
    else:
        tl.store(ctx_lens_out + i, pad_ctx_len)
    base = i * T
    for t in tl.static_range(T):
        pos = tl.load(block_positions + base + t)
        page = pos // entry_tokens
        in_table = real & (page < ncols)
        # Positions the table cannot address are dropped, not clamped: the
        # clamp only keeps the gather in bounds (see `_block_page_idx`).
        page = tl.minimum(page, ncols - 1)
        entry = tl.load(block_tables + i * ncols + page)
        slot = entry.to(tl.int64) * entry_tokens + (pos % entry_tokens)
        tl.store(slots_out + base + t, tl.where(in_table, slot, -1))


@triton.jit(
    do_not_specialize=[
        "bt_stride",
        "cols",
        "write_ctx_n",
        "scheduled_bs",
        "entry_tokens",
        "pad_ctx_len",
        "vocab_max",
    ],
)
def _stage_block_fused_kernel(
    anchor_ptr,  # [running_bs] int64 out: each row's anchor position
    bt_ptr,  # [running_bs, cols] int32 page ids, row stride bt_stride
    bt_stride,
    cols,
    alloc_ptr,  # [running_bs] int32 device pages each row holds (pad: 1)
    next_ids_ptr,  # [scheduled_bs] int32 verified anchor tokens
    positions_ptr,  # the target step's positions
    rows_ptr,  # [scheduled_bs] each anchor's row in them
    ids_out_ptr,  # [running_bs] int32 out: the block's anchor ids (0 on pad)
    pos_ptr,  # [running_bs, T] int64 out: the block's absolute positions
    slot_ptr,  # [running_bs, T] int64 out: its KV slots, -1 dropped
    ctx_ptr,  # [running_bs] int32 out: context length capped by allocation
    ctx_n_ptr,  # [>=1] int32: receives T when write_ctx_n != 0
    write_ctx_n,  # 0 = no write, 1 = program 0 stores T
    scheduled_bs,
    entry_tokens,
    pad_ctx_len,
    vocab_max,
    T: tl.constexpr,
    TP: tl.constexpr,
):
    """One-launch fused block staging, bit-identical to ``_stage_anchors_kernel``
    + ``anchor + 1..T`` ramp + ``_stage_block_kernel`` + ``AllocationCap.apply``.
    Reads allocated page counts from ``alloc_ptr`` on the device so a whole-step
    graph never syncs on the host."""
    i = tl.program_id(0)
    real = i < scheduled_bs
    anchor = stage_anchor_row(
        ids_out_ptr,
        anchor_ptr,
        next_ids_ptr,
        positions_ptr,
        rows_ptr,
        i,
        real,
        vocab_max,
    ).to(tl.int64)
    pages = tl.load(alloc_ptr + i, mask=real, other=1)
    pages = tl.where(real, tl.maximum(pages, 1), 1).to(tl.int32)
    alloc_tok = (pages * entry_tokens).to(tl.int32)
    j = tl.arange(0, TP)
    jm = j < T
    pos = anchor + 1 + j.to(tl.int64)
    tl.store(pos_ptr + i * T + j, pos, mask=jm)
    page = pos // entry_tokens
    in_table = real & (page < cols)
    safe_page = tl.minimum(page, cols - 1)
    entry = tl.load(
        bt_ptr + i.to(tl.int64) * bt_stride + safe_page, mask=jm, other=0
    ).to(tl.int64)
    slot = entry * entry_tokens + (pos % entry_tokens)
    slot = tl.where(jm & in_table & (pos < alloc_tok.to(tl.int64)), slot, -1)
    tl.store(slot_ptr + i * T + j, slot, mask=jm)
    ctx = tl.where(real, (anchor + (1 + T)).to(tl.int32), pad_ctx_len)
    ctx = tl.minimum(ctx, alloc_tok)
    tl.store(ctx_ptr + i, ctx)
    if write_ctx_n != 0 and i == 0:
        tl.store(ctx_n_ptr, T)


class DSparkProposer(Drafter):
    """DSpark block-parallel drafter (sibling of ``EagleProposer``).

    Unlike the serial Eagle/MTP loop (the draft model run ``mtp_k`` times),
    DSpark generates the whole block in a single ``forward_spec`` backbone
    pass; the sequential dependency lives in the lightweight Markov head. The
    verify length defaults to the checkpoint's ``dspark_block_size`` and may be
    driven by a confidence schedule (variable-length, Level B) verification.
    """

    #: The block pass with the greedy head, declared beside ``block`` only
    #: when lossless sampling arms without DP; see `_declare_draft_graphs`.
    block_greedy: DraftGraph | None = None
    # The block builds its own attention metadata (`_build_paged_block_metadata`).
    reads_dense_decode_metadata = False

    def __init__(self, atom_config, device: torch.device, runner):
        super().__init__(atom_config, device, runner)
        # Confidence-scheduled verification (Level B, variable-length verify) is
        # DSpark-only. The ell (per-request verify length) machinery lives in a
        # reusable VerifyScheduler; propose() feeds it the confidence head and
        # the next step's calc_spec_decode_metadata consumes the ell map.
        # Private on purpose: the public surface is the base's
        # `uses_confidence_schedule`. A public `dspark_*` attribute is what let
        # `getattr(drafter, "dspark_*", False)` probes keep silently working.
        self._confidence_schedule = bool(self.config.dspark.confidence_schedule)
        self._verify_scheduler = (
            VerifyScheduler(runner) if self._confidence_schedule else None
        )
        # The draft rides the target's block tables. An MLA draft shares the
        # target's pool and so its DCP sharding, addressing in LOCAL (per-rank)
        # terms; a draft that declares a `kv_pool_spec` owns a pool outside
        # the DCP group, which is not (`_draft_is_dcp_sharded`). 1 when -dcp is
        # unset.
        self.dcp_world_size = get_dcp_world_size()
        self.dcp_rank = get_dcp_rank()
        if self._with_draft:
            self._init_draft_block_buffers()
        # A draft that builds its block metadata in one kernel reads each
        # request's allocated pages from the step's batched `sampling` upload
        # (`stage_sampling` fills it), not a copy of its own.
        self._fused_meta = (
            self._with_draft
            and not self.model.block_attention_is_mla
            and self.model.fused_block_metadata_ok()
        )
        if self._fused_meta:
            self.metadata_buffers["draft_alloc_pages"] = _sampling_buffer(
                self.config.max_num_seqs, self.device
            )
        # Requests whose `draft_alloc_pages` this step's `stage_sampling`
        # published (0: none); consumed, and reset, by the fused branch of
        # `_build_paged_block_metadata`.
        self._alloc_published = 0
        # Per-request-bucket recordings of the post-target context-KV write;
        # None until `warmup_context_kv_graphs` runs for a capable model.
        self._context_kv_graphs: FixedGraph | None = None

    def stage_sampling(self, batch, bs: int, group) -> None:
        """A fused-metadata draft's allocated pages: each request's block-table
        length, which is what the table staged for this step holds, published
        with the step's `sampling` inputs. Only where every request of the batch
        has a table (`ScheduledBatch.block_tables` skips those without one), so
        the rows line up with the scheduled requests in order. Written through
        the runner's `forward_vars`, the slot `group` uploads and the fused
        branch reads: under PP each ring slot holds its own copy of the buffer
        (`ModelRunner._init_forward_vars_ring`)."""
        if not self._fused_meta:
            return
        tables = batch.block_tables
        published = bs if len(tables) == bs else 0
        if published:
            self.runner.forward_vars["draft_alloc_pages"].np[:bs] = [
                len(table) for table in tables
            ]
        group.set_counts({"draft_alloc_pages": published or None})
        self._alloc_published = published

    def _fused_block(self, forward_context) -> bool:
        """Whether the block's metadata comes from `build_block_metadata`."""
        return (
            self._fused_meta
            and not self._draft_is_dcp_sharded
            and self._bound_draft_k_cache(forward_context) is not None
        )

    def _arm_lossless_draft(self) -> DSparkLossless | None:
        """Allocates only; the runner binds the loaded draft model
        (`bind_target`, which allocates the sampled op's work for the head
        the draft shares) before any warmup or capture, since ``block``'s
        sampler branches on that binding in python and whichever side is
        bound is recorded."""
        return DSparkLossless.arm(self)

    def _declare_draft_graphs(self):
        """The block pass, in whichever flavor this drafter is.

        ``block`` is the only paddable pass either drafter has: the target
        context it reads was absorbed by ``compute_draft_kv``, and the only KV
        it writes is its own T draft rows, so a pad row is one whose every
        effect can be aimed at nowhere -- what V4's ``mask_pad_tail`` and K3's
        ``_build_paged_block_metadata`` each do with it.

        That target-KV write is NOT declared: warming it needs a prefill-shaped
        synthetic context the capture builder cannot produce, and a stub forward
        would claim a pass is warmable when it is not.

        Both flavors declare the same two-part pass -- backbone, then LM head
        plus Markov sampler, captured together -- with the same bindings. What
        differs lives behind ``DSparkDraftModel``'s two halves, not here; the
        one exception is which positions the backbone gets, and
        ``_block_positions`` is the only place that knows.

        No ``mtp_k`` floor, unlike eagle's: the whole width drafts in ONE pass.

        Lossless armed, ``block`` records the sampled head, and
        ``block_greedy`` is the same pass with the greedy head, which a step
        no row of which samples a q replays instead (`_block_pass`). A second
        pass rather than a term in the graph key: replay is decided by
        `DraftGraph.is_captured` on the DP-agreed batch alone, while which
        head a step needs is a per-rank fact. So ``block_greedy`` is declared
        only without DP, where every rank stages the same batch.
        """
        self.block = self._declare_block(self._block_head)
        if self.lossless is None or self.config.parallel_config.data_parallel_size > 1:
            return (self.block,)
        self.block_greedy = self._declare_block(
            self._block_head_greedy, variant="greedy"
        )
        return (self.block, self.block_greedy)

    def _declare_block(self, epilogue, variant: str = "") -> DraftGraph:
        """The block pass with ``epilogue`` as its head."""
        return DraftGraph(
            forward=self._block_backbone,
            epilogue=epilogue,
            capture_epilogue=True,
            capture_supported=self.model.supports_block_graph,
            inputs={
                "anchor_ids": StagedInput(dtype=torch.int32),
                "anchor_positions": StagedInput(dtype=torch.int64),
            },
            warmup_inputs=self._block_warmup_inputs,
            variant=variant,
        )

    def _block_pass(self) -> DraftGraph:
        """The pass this step replays: ``block_greedy`` when it is declared
        and no row of the staged step samples a q, else ``block``."""
        if self.block_greedy is not None and not self.lossless.staging.samples_q:
            return self.block_greedy
        return self.block

    def _block_warmup_inputs(self, running_bs, *, anchor_ids, anchor_positions, **_):
        """A plausible warmup batch, in whichever terms the context is addressed.

        Both flavors want the anchor that leaves the whole block reachable and
        reach it from opposite ends: on the rolling window position ``window``
        leaves every slot valid, where 0 would mask all but the last; on the
        paged pool block 0 is the only page a synthetic batch can be sure this
        rank owns, so anchors sit at 0 to stay inside it.

        The paged metadata build runs HERE, once per size, because everything
        host-side about the batch must stay outside a recording. That makes the
        recording a ``1 + T`` context replayed against thousand-token ones --
        argued, and asserted, in `_init_block_persistent_buffers`.
        """
        fc = get_forward_context()
        assert not fc.context.is_dummy_run or not self.model.supports_block_graph, (
            "warmup needs a real forward context; a dummy one has neither a "
            "populated rolling window nor any paged state"
        )
        if not self._with_draft:
            anchor_positions.fill_(int(self.model.window_size))
            return
        anchor_positions.zero_()
        stage = None
        if self._fused_block(fc):
            # The fused route always stages the anchors in the metadata kernel
            # (`propose` does): stage them here the same way, with the dtypes
            # serving hands over (int32 token ids and anchor rows, int64
            # positions), so a served step compiles nothing. Token 0 at row 0
            # of zero positions stages the same anchors at 0.
            ids = torch.zeros(running_bs, dtype=torch.int32, device=self.device)
            positions = torch.zeros(1, dtype=torch.int64, device=self.device)
            stage = (ids, positions, ids, anchor_ids)
        self._build_paged_block_metadata(
            fc,
            fc.attn_metadata,
            anchor_positions,
            scheduled_bs=running_bs,
            # Anchors at 0, so every row's context is exactly the block.
            max_seqlen_k=1 + self.draft_tokens_per_seq,
            stage=stage,
        )

    def _block_head(self, out, running_bs, *, anchor_ids, **_):
        """The block's epilogue: LM head, then the sequential Markov sampler.

        Nothing here resists capture -- the sampler is a fixed-trip loop over
        the draft width, and the LM head's one data-dependent step (its
        prefill last-token slice) is already suppressed for a draft. Under TP
        it does all_gather the vocab shard; ``capture_epilogue`` says whether
        that one collective is captured with the rest.

        Its ids are what `DraftGraph.run` copies out of the pool where the
        recording allocated them (a mono head writes its own buffers, none):
        deferred output feeds them back as the next step's `input_ids`, so
        they are the one thing here that outlives the pass.

        It must be WARMED regardless: the head has its own per-shape flydsl
        builder, and leaving it out of the warm is exactly how
        `hipModuleLoadData` went 0 -> 4 on the reproducer once.
        """
        return self.model.head_and_sample(out, anchor_ids, self.draft_tokens_per_seq)

    def _block_head_greedy(self, out, running_bs, *, anchor_ids, **_):
        """``_block_head`` with the greedy Markov sampler, whatever the
        model's ``draft_sampling`` binding."""
        return self.model.head_and_sample(
            out, anchor_ids, self.draft_tokens_per_seq, greedy=True
        )

    def _block_backbone(self, running_bs, *, anchor_ids, anchor_positions):
        """The block's forward: the parallel backbone over the whole draft width.

        Nothing of the target's metadata is installed. Whatever addressing the
        model reads off the forward context is already this length, published
        at the padded batch by `prepare_decode` or `_build_paged_block_metadata`.
        """
        return self.model.block_backbone(
            anchor_ids,
            self._block_positions(running_bs, anchor_positions),
            self.draft_tokens_per_seq,
        )

    def _stage_anchors(self, pass_, running_bs, next_token_ids, positions, rows):
        """Each request's anchor token and position, written straight into
        ``pass_``'s fixed inputs at the padded batch, so `stage` copies
        nothing."""
        ids = pass_.buffer("anchor_ids", running_bs)
        anchor_positions = pass_.buffer("anchor_positions", running_bs)
        scheduled_bs = next_token_ids.shape[0]
        vocab_max = int(self.model.vocab_size) - 1
        if ids.is_cuda:
            _stage_anchors_kernel[(running_bs,)](
                ids,
                anchor_positions,
                next_token_ids,
                positions,
                rows,
                scheduled_bs,
                vocab_max,
                num_warps=1,
            )
        else:
            ids.zero_()
            anchor_positions.zero_()
            ids[:scheduled_bs] = next_token_ids.clamp(0, vocab_max)
            anchor_positions[:scheduled_bs] = positions[rows[:scheduled_bs]]
        return pass_.stage(
            running_bs, {"anchor_ids": ids, "anchor_positions": anchor_positions}
        )

    def _block_positions(self, running_bs, anchor_positions):
        """The ``positions`` this drafter's backbone takes; see
        `DSparkDraftModel.block_backbone` for why the flavors disagree.

        The paged flavor reads `_blk_positions` rather than the staged anchors
        they derive from: the slot mapping was built from those exact numbers,
        so the block's two descriptions of itself stay one tensor.
        """
        if not self._with_draft:
            return anchor_positions
        return self._blk_positions[:running_bs].view(-1)

    def _init_draft_block_buffers(self) -> None:
        """Preallocate the block-pass metadata the separate-draft path rebinds."""
        max_bs = self.config.max_num_seqs
        t = self.draft_tokens_per_seq
        i64 = {"dtype": torch.int64, "device": self.device}
        i32 = {"dtype": torch.int32, "device": self.device}
        # Block absolute positions, [max_bs, T]; passed into forward_spec.
        self._blk_positions = torch.zeros(max_bs, t, **i64)
        # Flat slot mapping for the block rows, [max_bs * T].
        self._blk_slots = torch.zeros(max_bs * t, **i64)
        # Per-request KV length = anchor + 1 + T.
        self._blk_ctx_lens = torch.zeros(max_bs, **i32)
        # Every request contributes exactly T query rows, so cu_seqlens_q is a
        # constant ramp — build it once and only ever slice it.
        self._blk_cu_seqlens_q = torch.arange(0, (max_bs + 1) * t, step=t, **i32)
        # Constant 1..T ramp used to expand anchors into block positions.
        self._blk_offsets = torch.arange(1, t + 1, **i64)
        if self.model.block_attention_is_mla:
            # The MLA block plan's CSR. A draft that attends its block another
            # way builds what it reads itself: in `build_block_metadata` where
            # `fused_block_metadata_ok()`, else in `prepare_paged_block`.
            self._blk_last_page_lens = torch.ones(max_bs, **i32)
            self._blk_kv_indptr = torch.zeros(max_bs + 1, **i32)
            # Holds the pad tail's own first page ids while it borrows block 0
            # -- see `_build_paged_block_metadata`.
            self._blk_saved_page0 = torch.zeros(max_bs, **i32)
            # kv_indptr[-1] = sum(ctx_lens) = sum(anchor + 1 + T). An anchor can
            # sit at max_model_len - 1, so each request contributes up to
            # max_model_len + T entries -- pad by max_bs * T so the unchecked
            # kv_indices_generate_triton write can never run past the buffer.
            self._blk_kv_indices = torch.zeros(
                max_bs * (self.config.max_model_len + t), **i32
            )

        self._blk_dtype_q = None

        # Persistent (ps=1) MLA-decode metadata for the block pass.
        self._blk_ps_bufs = None

    def _init_block_persistent_buffers(self, dtype_q, dtype_kv):
        """Allocate the block-pass persistent MLA metadata buffers once.

        Mirrors MLAAttentionBackend's constructor (aiter_mla.py:150-197): the
        buffer sizes come from get_mla_metadata_info_v1 for this draft's head
        count / dtypes / block width, and get_mla_metadata_v1 fills them in
        place each step."""
        if self._blk_ps_bufs is not None:
            return self._blk_ps_bufs
        from aiter.dist.parallel_state import get_dp_group

        from atom.model_ops.attention_mla import should_use_persistent_mode
        from atom.model_ops.attentions.aiter_mla import (
            _MLA_META_SUPPORTS_MAX_SPLIT,
            _MLA_SPLIT_BUDGET_AUTO,
            get_mla_metadata_info_v1,
        )

        max_bs = self.config.max_num_seqs
        # padded_num_heads lives on the draft MLA module (see
        # mla_min_query_heads), matching the gqa ratio the asm kernel dispatches
        # on -- read it rather than recomputing, so the work descriptors planned
        # here describe the kernel that will actually run. The ModelRunner itself
        # has no such attribute.
        impl = self.model.layers[0].self_attn.mla_attn.impl
        if self.dcp_world_size > 1:
            # DCP decode all-gathers on the head dim, so the descriptors must be
            # planned for the padded GATHERED width.
            self._blk_padded_heads = impl.dcp_kernel_num_heads
        else:
            self._blk_padded_heads = impl.padded_num_heads
        # These buffers ARE the block's answer to "how does a recording made on
        # a 1 + T context stay right against a 100k one" (see
        # `_block_warmup_inputs`): the capture bakes their addresses,
        # `get_mla_metadata_v1` re-plans their contents every step from the real
        # lengths, and their capacity below is a function of batch, block width
        # and head count -- never of context length.
        #
        # The split-KV fallback has no such re-plan. It decides its split count
        # HOST-side, from `kv_indices.shape[0]` and the fp8 min-block cap
        # (aiter/mla.py `get_meta_param`, reached only when the work descriptors
        # are None), and a capture freezes host decisions by value -- so a
        # recording made at the warmup context would carry that context's split
        # plan into every replay. Refuse the configuration rather than record
        # against it: today it dies as a `KeyError` in that same cap
        # (`get_block_n_fp8` has no key at this block's gqa x T), which says
        # nothing about the reason. Read off the draft's own impl so the check
        # describes the kernel that will actually run, as the head count above.
        assert should_use_persistent_mode(
            dp_size=get_dp_group().world_size,
            dpa_persistent_supported=impl._dpa_persistent_supported,
            page_size=envs.ATOM_MLA_PAGE_SIZE,
            dcp_world_size=impl.dcp_world_size,
            dcp_persistent_supported=impl.dcp_persistent_supported,
        ), (
            "the Kimi-K3 draft block records its MLA decode at a 1 + T context, "
            "which only the persistent (ps=1) kernel makes safe; this "
            "configuration resolves to the split-KV fallback "
            f"(ATOM_MLA_PAGE_SIZE={envs.ATOM_MLA_PAGE_SIZE}, "
            f"dcp_world_size={impl.dcp_world_size}, "
            f"dcp_persistent_supported={impl.dcp_persistent_supported})"
        )
        # max_split_per_batch only exists in newer aiter builds; feature-detect
        # it (as aiter_mla does) so old builds don't hit a TypeError. Cache the
        # kwargs so the sizing (info) and fill (get_mla_metadata_v1) calls agree.
        # The block pass is a bs=1, non-causal (msk0) decode over the FULL target
        # context, so a hardcoded 16 pins it to 16 of the machine's clusters and
        # starves it at long ctx (~392us at 256k). Take the budget from the
        # machine like the rest of the decode path (_MLA_SPLIT_BUDGET_AUTO=-1).
        self._blk_split_kwargs = (
            {"max_split_per_batch": _MLA_SPLIT_BUDGET_AUTO}
            if _MLA_META_SUPPORTS_MAX_SPLIT
            else {}
        )
        (
            (wmd_sz, wmd_ty),
            (wip_sz, wip_ty),
            (wis_sz, wis_ty),
            (rip_sz, rip_ty),
            (rfm_sz, rfm_ty),
            (rpm_sz, rpm_ty),
        ) = get_mla_metadata_info_v1(
            max_bs,
            self.mtp_k,  # max_seqlen_qo = block width T
            self._blk_padded_heads,
            dtype_q,
            dtype_kv,
            is_sparse=False,
            fast_mode=True,
            **self._blk_split_kwargs,
        )
        dev = self.device
        self._blk_ps_bufs = {
            "work_meta_data": torch.empty(wmd_sz, dtype=wmd_ty, device=dev),
            "work_indptr": torch.empty(wip_sz, dtype=wip_ty, device=dev),
            "work_info_set": torch.empty(wis_sz, dtype=wis_ty, device=dev),
            "reduce_indptr": torch.empty(rip_sz, dtype=rip_ty, device=dev),
            "reduce_final_map": torch.empty(rfm_sz, dtype=rfm_ty, device=dev),
            "reduce_partial_map": torch.empty(rpm_sz, dtype=rpm_ty, device=dev),
        }
        return self._blk_ps_bufs

    @property
    def _with_draft(self) -> bool:
        """DSpark given a separate --draft-model, vs the V4 draft that ships
        inside the target checkpoint.

        The two agree on everything the block algorithm cares about -- block
        width, Markov sampling, confidence, verification -- and differ only in
        where the draft weights come from and how the target context reaches
        them (paged dual-source KV vs a private rolling window).
        """
        return self.speculative_config.use_dspark_with_draft()

    def _build_draft_model(self, model_class) -> nn.Module:
        if not self._with_draft:
            # V4: the draft is part of the target checkpoint and shares its
            # config wholesale, so it inherits the target's compilation level
            # and its `_DSparkInner` is compiled (see deepseek_v4_dspark.py).
            # The backbone's side stream, not one of the draft's own: the two
            # never run at once, so a second handle would buy nothing. A draft
            # whose layers do not fork simply ignores it.
            model = model_class(
                self.config, alt_stream=getattr(self.runner.model, "alt_stream", None)
            )
            if envs.ATOM_DSPARK_DISABLE_COMPILE:
                # Flip the decorator's own bypass rather than handing the draft a
                # cloned config with NO_COMPILATION (what the with-draft branch
                # below does). A cloned compilation_config would no longer be the
                # object get_current_atom_config() returns, splitting the shared
                # static_forward_context registry. This flag is read at the top of
                # the decorator's __call__ (decorators.py:505), so it degrades to
                # a plain self.forward(...) with no other side effects.
                getattr(model, "model", model).do_not_compile = True
                logger.info("DSpark draft: torch.compile disabled by env.")
            return model

        # Standalone draft: build from the DRAFT's own hf_config, exactly as
        # EagleProposer does for eagle3. Shallow-copy rather than deepcopy --
        # atom_config can hold non-picklable cuda.Stream objects, and only
        # hf_config / kv_cache_dtype / compilation_config are mutated here.
        import copy

        from atom.config import CompilationLevel

        draft_hf = self.speculative_config.draft_model_hf_config
        draft_atom_config = copy.copy(self.config)
        draft_atom_config.hf_config = draft_hf
        # Before the model is built: its attention reads this at construction.
        draft_atom_config.kv_cache_dtype = self.speculative_config.draft_kv_dtype
        draft_atom_config.compilation_config = copy.copy(self.config.compilation_config)
        draft_atom_config.compilation_config.level = CompilationLevel.NO_COMPILATION
        model = model_class(
            draft_atom_config,
            layer_offset=self.config.hf_config.num_hidden_layers,
        )
        from atom.spec_decode.draft_kv import draft_kv_builder

        # Whether this draft needs a pool of its own is decided by its attention
        # family (`selector.DRAFT_POOL_FAMILIES`) -- a draft whose rows are the
        # target's latent binds into the target's pool and answers None. ModelRunner
        # keys its draft-pool allocation and per-module binding off the
        # presence of this attribute, so None simply never sets it.
        builder = draft_kv_builder(self.runner, draft_hf, model)
        if builder is not None:
            self.runner.draft_kv_builder = builder
        self._bind_kv_writers(builder, model)
        return model

    def _bind_kv_writers(self, builder, model) -> None:
        """Where the draft's context rows and block go, decided once by its KV
        builder: the KDA-slot window ring (`DraftRingKvBuilder`), a window kept
        as the draft's own state (`DraftWindowStateBuilder`), or slots of a
        pool (the class defaults)."""
        from atom.spec_decode.draft_kv import DraftRingKvBuilder
        from atom.spec_decode.draft_window_state import DraftWindowStateBuilder

        if isinstance(builder, DraftRingKvBuilder):
            # The window ring writes and reads the requests' rings, not slots.
            self._ring_kv = builder
            self._write_context = partial(builder.write_context, model)
            self._block_tail = self._ring_block_tail
        elif isinstance(builder, DraftWindowStateBuilder):
            # Its context rows go to the ring's slots; the block reads the
            # ring's table, then prepares it like a pool's.
            self._write_context = self._write_window_state_context
            self._block_tables = self._window_state_block_tables

    @property
    def draft_tokens_per_seq(self) -> int:
        """The whole block, in one pass -- capped at the rolling window, where
        there is one, so the `[window ++ draft]` KV stays bounded.

        The separate-draft flavor has no window to cap against: its context
        lives in the paged pool addressed by absolute position, so what bounds
        `[context ++ draft]` is the request's own length, not a ring.
        """
        window = getattr(self.model, "window_size", None)
        if getattr(self.model, "draft_block_has_anchor", False):
            return self.mtp_k + 1
        return self.mtp_k if window is None else min(self.mtp_k, int(window))

    def _resolve_mtp_k(self) -> int:
        draft_cfg = self.speculative_config.draft_model_hf_config
        num_spec = self.speculative_config.num_speculative_tokens
        # V4-Pro-DSpark records its training block width in the config;
        # Kimi-K3-DSpark does not (the draft is width-agnostic in its weights),
        # so there the block IS whatever --num-speculative-tokens says.
        block_size = getattr(draft_cfg, "dspark_block_size", None)
        if not block_size and not num_spec:
            raise ValueError(
                "DSpark needs a draft block width: this draft config carries no "
                "`dspark_block_size`, so pass --num-speculative-tokens "
                "(7 for Kimi-K3-DSpark)."
            )
        self.dspark_block_size = int(block_size or num_spec)
        # num_speculative_tokens may be unset when the config supplies the
        # width; default to the full block (a static verify length == block).
        return num_spec or self.dspark_block_size

    @property
    def _draft_is_dcp_sharded(self) -> bool:
        """Whether the DRAFT's KV is split across the DCP group, like the target's.

        True for the MLA DSpark draft, which binds into the target's latent
        rows and so addresses in LOCAL per-rank terms. False for a draft that
        declares a `kv_pool_spec`, whatever `-dcp` says: that pool is outside
        the DCP group, so every rank holds the whole token axis.
        """
        return self.dcp_world_size > 1 and self.model.kv_pool_spec is None

    @property
    def _draft_entry_tokens(self) -> int:
        """Token span of ONE entry of the draft's pool, i.e. of one block id.

        Under DCP one target block id covers `block_size * dcp_world_size`
        global positions; a draft whose declared pool stores all of them has
        that pool's `entry_tokens` as its span. Any other draft addresses in
        local terms, one `block_size` per id. Not readable from `__init__`: the pool
        is built later.
        """
        if self.model.kv_pool_spec is not None:
            return self.runner.draft_kv_builder.kv_pool.entry_tokens
        return self.runner.block_size

    def fused_block_staging_plan(
        self,
        *,
        running_bs: int,
        next_ids: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        block_tables: torch.Tensor,
        alloc_pages: torch.Tensor,
        ctx_n_tensor: torch.Tensor,
        vocab_max: int,
    ) -> dict | None:
        """Build the persistent-buffer plan for one-launch fused paged block
        staging into this proposer's block pass, or ``None`` when this proposer
        does not run a captured paged window-state block pass."""
        if (
            not self._with_draft
            or self._draft_is_dcp_sharded
            or self._write_context != self._write_window_state_context
            or self.block is None
            or not self.block.capture_epilogue
            or not self.block.is_captured(running_bs)
        ):
            return None
        num_tokens = int(self.draft_tokens_per_seq)
        anchor_ids = self.block.buffer("anchor_ids", running_bs)
        anchor_positions = self.block.buffer("anchor_positions", running_bs)
        block_positions = self._blk_positions[:running_bs]
        slots = self._blk_slots[: running_bs * num_tokens].view(running_bs, num_tokens)
        ctx_lens = self._blk_ctx_lens[:running_bs]
        return {
            "running_bs": int(running_bs),
            "T": num_tokens,
            "anchor_positions": anchor_positions,
            "block_tables": block_tables,
            "block_tables_stride0": int(block_tables.stride(0)),
            "block_tables_cols": int(block_tables.shape[1]),
            "alloc_dev": alloc_pages,
            "next_ids": next_ids,
            "positions": positions,
            "rows": rows,
            "ids_out": anchor_ids,
            "block_positions": block_positions,
            "slots": slots,
            "ctx_lens": ctx_lens,
            "ctx_n_tensor": ctx_n_tensor,
            "write_ctx_n": 1,
            "scheduled_bs": int(running_bs),
            "entry_tokens": int(self._draft_entry_tokens),
            "pad_ctx_len": int(self._paged_pad_ctx_len),
            "vocab_max": int(vocab_max),
        }

    @staticmethod
    def stage_block_fused(plan: dict) -> None:
        """Launch ``_stage_block_fused_kernel`` for a plan returned by
        ``fused_block_staging_plan``."""
        _stage_block_fused_kernel[(plan["running_bs"],)](
            plan["anchor_positions"],
            plan["block_tables"],
            plan["block_tables_stride0"],
            plan["block_tables_cols"],
            plan["alloc_dev"],
            plan["next_ids"],
            plan["positions"],
            plan["rows"],
            plan["ids_out"],
            plan["block_positions"],
            plan["slots"],
            plan["ctx_lens"],
            plan["ctx_n_tensor"],
            plan["write_ctx_n"],
            plan["scheduled_bs"],
            plan["entry_tokens"],
            plan["pad_ctx_len"],
            plan["vocab_max"],
            T=plan["T"],
            TP=triton.next_power_of_2(plan["T"]),
            num_warps=1,
        )

    def _bound_draft_k_cache(self, forward_context) -> "torch.Tensor | None":
        """The draft's own paged K cache, or None while the pool is unallocated.

        Whether there is paged state to describe is a property of the POOL, not
        of ``is_dummy_run``. Two passes carry that flag and only one of them
        lacks a pool: ``warmup_model()`` runs before ``allocate_kv_cache()``,
        while a dynamic-chunking profile runs after it, its pool fully bound.
        Gating on the flag would let the second one through describing
        whatever the previous real step left behind.
        """
        layer_num = self.model.first_attention_layer_num
        cache_data = forward_context.kv_cache_data or {}
        entry = cache_data.get(f"layer_{layer_num}")
        bound = getattr(entry, "k_cache", None) if entry is not None else None
        return None if bound is None or bound.numel() == 0 else bound

    def _resolve_dtype_q(self, forward_context) -> "tuple[torch.dtype, bool]":
        """q_out dtype for the draft's MLA decode, read from its bound cache.

        Returns ``(dtype, final)``; ``final`` is False when the pool is not
        allocated yet, so the caller uses the answer for this step without
        caching it.

        `attention_mla.forward_impl` allocates q_out with this and then hands
        both it and `kv_cache_data[f"layer_{layer_num}"].k_cache` to
        `fused_qk_rope_concat_and_cache_mla`, whose kernel derives the KV dtype
        from the tensor and rejects a bf16 cache paired with an fp8 q_out
        (cache_kernels.cu:4209). Taking q_out's dtype from that same tensor
        makes the pair agree by construction, whatever the tensor turns out
        to be.
        """
        from aiter import dtypes

        # d_dtypes maps the "auto" cache dtype to None, and torch.empty would
        # silently read that as float32 rather than the model dtype.
        kv_cache_dtype = self.speculative_config.draft_kv_dtype
        from_config = dtypes.d_dtypes.get(kv_cache_dtype) or self.dtype

        bound = self._bound_draft_k_cache(forward_context)
        if bound is None:
            # warmup_model() runs before allocate_kv_cache(), so on that pass
            # there is no pool to read. Answer from the config and return None
            # for `final` so the caller does not cache a warmup-time guess.
            return from_config, False
        if bound.dtype != from_config:
            layer_num = self.model.first_attention_layer_num
            logger.warning(
                "DSpark draft layer_%d is bound to a %s KV cache, but the draft's "
                "KV dtype (speculative_config.draft_kv_dtype, resolved once by "
                "Config from the target's --kv-cache-dtype) is %s, implying %s. "
                "Using the bound tensor's dtype for q_out so the fused write agrees "
                "-- but the pool the draft binds into is allocated at that same "
                "resolved dtype, so the two should not be able to differ. Check that "
                "layer_%d resolved to a draft row and not to a target layer.",
                layer_num,
                bound.dtype,
                kv_cache_dtype,
                from_config,
                layer_num,
            )
        return bound.dtype, True

    # ---- Drafter capability surface ----
    @property
    def is_block_drafter(self) -> bool:
        return True

    @property
    def uses_confidence_schedule(self) -> bool:
        return self._confidence_schedule

    @property
    def verify_scheduler(self):
        return self._verify_scheduler

    # ---- aux-hidden-state ownership (declarative; base owns the hook machinery) ----
    @classmethod
    def aux_capture_spec(cls, config) -> AuxCaptureSpec | None:
        """Default DSpark aux-capture spec, from config alone (None if no DSpark)."""
        spec_cfg = getattr(config, "speculative_config", None)
        if spec_cfg is None or not spec_cfg.use_dspark():
            return None
        draft_cfg = spec_cfg.draft_model_hf_config
        layer_ids = tuple(
            int(i) for i in (getattr(draft_cfg, "dspark_target_layer_ids", None) or ())
        )
        if not layer_ids:
            raise ValueError(
                "DSpark requires dspark_target_layer_ids on the draft config."
            )
        return AuxCaptureSpec(
            layer_ids=layer_ids,
            hidden_size=config.hf_config.hidden_size,
            extract=cls._extract_layer_hidden,
        )

    def _aux_capture_spec(self) -> AuxCaptureSpec:
        """Resolve the draft's feature contract; the base owns capture buffers."""
        spec = self.aux_capture_spec(self.config)
        own = getattr(self.model, "target_aux_capture_spec", None)
        if own is None:
            return spec
        if int(getattr(self.config, "pipeline_parallel_size", 1) or 1) > 1:
            # Drafterless PP stages can only rebuild the default spec; relaying
            # it to a draft with its own contract would be silently wrong.
            raise NotImplementedError(
                f"{type(self.model).__name__} declares its own "
                "target_aux_capture_spec, which pipeline parallelism cannot "
                "reconstruct on a drafterless stage."
            )
        # A draft's feature can need more of the target than the tapped
        # layer's return (Kimi-K3's aggregate is scored by the next layer).
        return own(
            spec.layer_ids,
            spec.hidden_size,
            _resolve_decoder_layers(self.runner.model),
        )

    @staticmethod
    def _extract_layer_hidden(output, block: nn.Module):
        """Reconstruct a target layer's post-layer hidden state ``[N, dim]``.

        Drafters using output capture are trained on the reference HF model's
        ``output.hidden_states[layer_id + 1]`` -- the plain residual stream after
        layer ``layer_id``. ATOM's targets do not hand that tensor back directly:
        each optimizes its residual bookkeeping differently, so the layer's
        return value is a different shape per family. Dispatch on that return
        rather than on the drafter flavor -- the reconstruction is a property of
        the TARGET's layer protocol, and a standalone draft could in principle be
        trained against a V4 target or vice versa.

        Returning ``None`` skips the capture for this call (the base hook
        treats it as "nothing to record").
        """
        # A target that bookkeeps its residual stream in a non-obvious way can
        # own the reconstruction itself; preferred, since it then changes in
        # lockstep with that layer's forward(). Kimi-K3 does this.
        own = getattr(block, "aux_hidden_state", None)
        if own is not None:
            return own(output)

        # DeepSeek-V4: an HCState carrying the multi-hidden-connection residual
        # [N, hc, dim]; the aux tensor is its mean over the hc axis.
        if hasattr(output, "residual"):
            residual = output.residual
            if residual is None:
                return None
            x_prev = getattr(output, "x_prev", None)
            post = getattr(output, "post_mix", None)
            comb = getattr(output, "comb_mix", None)
            if x_prev is not None and post is not None and comb is not None:
                residual = block.hc_post(x_prev, residual, post, comb)
            return residual.mean(dim=1)

        # A tuple means the layer carries residual bookkeeping we cannot
        # interpret from here -- which component is the residual stream, and
        # which are deferred addends, is that layer's private convention (K3
        # returns four tensors, three of which must be summed). Guessing would
        # feed the draft a silently wrong aux tensor, so require the target to
        # say. Fail loudly instead.
        if isinstance(output, tuple):
            raise TypeError(
                f"{type(block).__name__}.forward returns a "
                f"{len(output)}-tuple but the layer defines no "
                "`aux_hidden_state(output)`. A drafter cannot reconstruct the "
                "post-layer hidden state from an unknown tuple convention -- "
                "add that method to the layer (see KimiDecoderLayer)."
            )

        # Plain residual stream (no special bookkeeping).
        return output

    def compute_draft_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: list[int] | None,
    ) -> None:
        """Absorb the target context into the draft's KV, for EVERY DSpark flavor.

        Called once by the runner right after each target forward, while the
        forward context still holds the TARGET's slot mapping / cu_seqlens.
        The model gets the taps as ``aux_for`` serves them (under PP the
        leading ones may come joined) and joins them only if its projection
        needs to. ``model.write_context_kv`` fans the projected context out to
        the draft's context layers, each of which writes its own storage:
          * V4 / V4.1 (inline drafts): a private rolling target-KV window,
            addressed by position off the live forward context.
          * Kimi-K3 and MiniMax-M3.1 (standalone drafts): a paged pool, at the
            ``slot_mapping`` passed here -- the slots the target's builder
            uploaded for a draft with a pool of its own (``kv_pool_spec``),
            else the target forward's own.

        Under TR_HYBRID the target ran ``running_tokens`` rows but
        ``positions`` covers only the scheduled ones; the aux rows and slots
        are trimmed to ``positions``' length, since the padded tail has
        nowhere to land.

        Every scheduled row is written, prefill and decode alike: the read side
        gathers by absolute position without checking what was written, so
        anything left unwritten shows the slot's previous occupant. Rejected
        rows are harmless -- they land on future positions, unread until the
        step that accepts them rewrites them.

        After a PCP row-split prefill the aux hooks hold this rank's stripe of
        each tap; the stripes go to the model as they are, and it gathers what
        it needs.

        `next_token_ids` is unused: DSpark drafts from aux hidden states.
        """
        del next_token_ids
        # A step the model's decode round served wrote its context rows inside
        # the target forward (`AttentionMetaData.served_by_round`).
        metadata = get_forward_context().attn_metadata
        if metadata is not None and metadata.served_by_round:
            return
        graphs = getattr(self, "_context_kv_graphs", None)
        if graphs is not None and self._replay_context_kv(positions, hidden_states):
            return
        forward_context = get_forward_context()
        num_rows = positions.shape[0]
        n = hidden_states.shape[0]
        n_local = pcp_aux_rows(n)
        if n_local is None:
            taps, kw = self.aux_for(hidden_states), {}
            if taps is not None:
                taps = [h[:num_rows] for h in taps]
        else:
            # PCP row-split prefill: hand the model this rank's stripe of each
            # tap, ungathered.
            taps = (
                [b[:n_local] for b in aux_blocks(self)] if self._captures_aux else None
            )
            kw = {"pcp_num_tokens": min(n, num_rows)}
        if taps is None:
            return
        self._write_context(taps, positions, kw, forward_context, n)

    def _context_kv_graph_capable(self) -> bool:
        """Whether this drafter's context-KV write is a fixed-shape pass the
        capture can record and replay (Muse DFlash2 on either context-writer
        path the target actually uses)."""
        model = getattr(self, "model", None)
        if (
            model is None
            or not getattr(self, "_with_draft", False)
            or not getattr(model, "supports_context_kv_graph", False)
        ):
            return False
        if (
            not getattr(self, "_captures_aux", False)
            or getattr(self, "_relayed_aux", None) is not None
        ):
            return False
        config = getattr(self, "config", None)
        runner = getattr(self, "runner", None)
        if (
            config is None
            or runner is None
            or getattr(config, "pipeline_parallel_size", 1) != 1
        ):
            return False
        spec = getattr(model, "kv_pool_spec", None)
        if spec is not None and spec.needs_own_ctx_slots(config):
            return False
        write = getattr(self, "_write_context", None)
        func = getattr(write, "__func__", None)
        if func is DSparkProposer._write_pooled_context:
            return True
        if func is DSparkProposer._write_window_state_context:
            # Muse c28's production layout (dspark-window-v1) writes its
            # context rows at `draft_ring_slots`, staged by
            # DraftWindowStateBuilder before every step.
            fv = getattr(runner, "forward_vars", None)
            return fv is not None and "draft_ring_slots" in fv
        return False

    def _replay_context_kv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> bool:
        graphs = getattr(self, "_context_kv_graphs", None)
        runner = getattr(self, "runner", None)
        if (
            graphs is None
            or runner is None
            or getattr(runner, "enforce_eager", False)
            or not self._context_kv_graph_capable()
        ):
            return False
        fp = get_forward_context()
        context = fp.context
        metadata = fp.attn_metadata
        if (
            context is None
            or metadata is None
            or context.is_prefill
            or context.is_dummy_run
            or getattr(metadata, "served_by_round", False)
        ):
            return False
        n = positions.shape[0]
        full_q = self.draft_tokens_per_seq
        if n == 0 or n % full_q or hidden_states.shape[0] != n:
            return False
        if pcp_aux_rows(n) is not None:
            return False
        bs = n // full_q
        if bs not in graphs:
            return False
        fv = runner.forward_vars
        if (
            positions.data_ptr() != fv["positions"].gpu.data_ptr()
            or hidden_states.data_ptr() != fv["outputs"].data_ptr()
        ):
            return False
        func = getattr(getattr(self, "_write_context", None), "__func__", None)
        if func is DSparkProposer._write_window_state_context:
            ring = fv.get("draft_ring_slots")
            if ring is None or ring.gpu.shape[0] < n:
                return False
        else:
            sm = getattr(metadata, "slot_mapping", None)
            if sm is None or sm.data_ptr() != fv["slot_mapping"].gpu.data_ptr():
                return False
        graphs.replay(key=bs)
        return True

    def warmup_context_kv_graphs(self, build_context, end_trace=None) -> None:
        """Warm and record the decode-shape `write_context_kv` per request
        bucket, alongside the target's request graphs.

        Called inside ``graph_capture()`` after ``allocate_kv_cache``. For the
        pooled writer the capture builder's synthetic metadata publishes
        PAD_SLOT_ID (-1) in ``slot_mapping``; for the window-state writer
        (Muse c28's policy) ``draft_ring_slots`` is filled with -1 before the
        warm-up and recording. Both aim every cache store at nowhere. The
        recorded graph bakes the fixed addresses of the forward_vars
        position/slot buffers and of the drafter's aux capture buffers; a real
        step stages into those same buffers before replaying the target graph.
        All buckets record into a local store, published only once every
        bucket succeeds.
        """
        self._context_kv_graphs = None
        if not self._context_kv_graph_capable() or not envs.ATOM_DRAFT_CUDAGRAPH:
            return
        runner = self.runner
        sizes = sorted(getattr(runner, "capture_sizes", ()))
        if not sizes:
            return
        full_q = self.draft_tokens_per_seq
        window_state = (
            getattr(self._write_context, "__func__", None)
            is DSparkProposer._write_window_state_context
        )
        graphs = FixedGraph()
        try:
            for bs in sizes:
                attn_metadata, context = build_context(bs=bs)
                tokens = bs * full_q
                if context.running_tokens != tokens:
                    continue
                context.is_prefill = False
                context.is_draft = False
                context.is_dummy_run = False
                context.running_tokens_are_unified = True
                runner.running_tokens_per_dp_rank.fill(tokens)
                set_forward_context(
                    attn_metadata=attn_metadata,
                    atom_config=self.config,
                    context=context,
                    running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
                    in_hipgraph=True,
                )
                # Synthetic taps must be finite; the target hook overwrites them
                # inside the target graph on every real step.
                for buf in aux_blocks(self):
                    buf[:tokens].zero_()

                def run_kv(attn_metadata=attn_metadata, tokens=tokens):
                    fp = get_forward_context()
                    taps = [b[:tokens] for b in aux_blocks(self)]
                    positions = fp.context.positions[:tokens]
                    if window_state:
                        slot_mapping = self.runner.forward_vars["draft_ring_slots"].gpu[
                            :tokens
                        ]
                    else:
                        sm = getattr(attn_metadata, "slot_mapping", None)
                        slot_mapping = sm[:tokens] if sm is not None else None
                    self.model.write_context_kv(taps, positions, slot_mapping)

                if window_state:
                    runner.forward_vars["draft_ring_slots"].gpu[:tokens].fill_(-1)
                run_kv()
                if window_state:
                    runner.forward_vars["draft_ring_slots"].gpu[:tokens].fill_(-1)
                graphs.record(run_kv, key=bs)
                if end_trace is not None:
                    end_trace(f"draft_context_kv_bs_{bs}")
        except Exception:
            graphs.release_graphs()
            raise
        self._context_kv_graphs = graphs

    def release_context_kv_graphs(self) -> int:
        graphs = getattr(self, "_context_kv_graphs", None)
        if graphs is None:
            return 0
        dropped = graphs.release_graphs()
        self._context_kv_graphs = None
        return dropped

    def _write_window_state_context(
        self, taps, positions, kw, forward_context, n
    ) -> None:
        """`compute_draft_kv`'s write for a draft window kept as per-request
        state (`DraftWindowStateBuilder`): its rows go to the ring's slots,
        which the builder staged (`draft_ring_slots`)."""
        num_rows = positions.shape[0]
        slot_mapping = self.runner.forward_vars["draft_ring_slots"].gpu[:num_rows]
        scheduled_bs = forward_context.context.scheduled_bs
        with record_function(f"draft_kv[bs={scheduled_bs} tok={min(n, num_rows)}]"):
            self.model.write_context_kv(taps, positions, slot_mapping, **kw)

    def _write_pooled_context(self, taps, positions, kw, forward_context, n) -> None:
        """`compute_draft_kv`'s write for a draft whose context rows go to slots
        of a pool: the draft's own pages, or the target's. A draft window's
        writer replaces this at load (`_build_draft_model`):
        `_write_window_state_context` for a ring kept as the draft's own state,
        `DraftRingKvBuilder.write_context` for the KDA-slot ring."""
        scheduled_bs = forward_context.context.scheduled_bs
        num_rows = positions.shape[0]
        spec = self.model.kv_pool_spec
        if spec is not None and spec.needs_own_ctx_slots(self.config):
            ctx_slots = self.runner.forward_vars.get("draft_ctx_slots")
            if ctx_slots is None:
                raise RuntimeError(
                    f"{type(self.model).__name__} declares a kv_pool_spec the "
                    "target's slots can't address (DCP > 1), so the target's "
                    "attention metadata builder must publish its context "
                    "slots as forward_vars['draft_ctx_slots'] (the Kimi MLA/GDN "
                    "builders in kimi_mla_gdn_attn.py do); this target's does not."
                )
            slot_mapping = ctx_slots.gpu[:num_rows]
        else:
            # A pooled draft at DCP 1 too: the target's slots address its pool.
            # None on a target whose metadata addresses KV another way (V4.1);
            # its draft addresses by position too.
            slot_mapping = forward_context.attn_metadata.slot_mapping
            if slot_mapping is not None:
                slot_mapping = slot_mapping[:num_rows]
        with record_function(f"draft_kv[bs={scheduled_bs} tok={min(n, num_rows)}]"):
            self.model.write_context_kv(taps, positions, slot_mapping, **kw)

    def _propose(
        self,
        # [num_tokens] (unused: DSpark seeds from the verified anchor, not the
        # full target token stream)
        target_token_ids: torch.Tensor,
        # [num_tokens]
        target_positions: torch.Tensor,
        # [num_tokens, hidden_size] (unused: DSpark reads aux_hidden_states)
        target_hidden_states: torch.Tensor,
        # [batch] (unused on this path)
        num_reject_tokens: torch.Tensor,
        next_token_ids: torch.Tensor,  # [batch] verified anchor token x0
        last_token_indices: torch.Tensor,  # [batch] flat index of each anchor row
    ) -> torch.Tensor:
        """DSpark block drafting: ONE parallel backbone pass + Markov sampling.

        Unlike the serial Eagle/MTP path (a python loop running the draft model
        mtp_k times), DSpark generates the whole block in a single forward_spec
        call. The sequential dependency lives inside the lightweight Markov head,
        not in repeated heavyweight backbone passes.

        GPU-VERIFY: this path needs an MI3xx run against the reference DSpark to
        confirm (a) the rolling target-KV window is populated correctly across
        prefix-cache hits, and (b) the sampled block matches the reference.
        """
        forward_context = get_forward_context()
        context = forward_context.context
        attn_metadata = forward_context.attn_metadata
        context.is_draft = True

        # Drafter-owned aux: our own forward-hook capture buffers. Checked, not
        # read: `aux_for` would all_gather them again under a PCP prefill.
        if not self._captures_aux:
            raise RuntimeError(
                "DSpark requires target auxiliary hidden states from "
                "dspark_target_layer_ids; none were captured."
            )
        # aux is validated here (drafting requires it) but the target context is
        # already in the draft's KV: `compute_draft_kv` absorbed it right
        # after the target forward, uniformly for every flavor. propose() only
        # needs the anchor to seed the block.

        # The block is sized off the anchors. context.scheduled_bs counts only
        # one half of a mixed prefill+decode step, so it is not that B.
        scheduled_bs = next_token_ids.shape[0]
        # Agreed first, and on EVERY step. The batch a pass runs at has to be
        # one number for the whole DP group, or half of it replays a recorded
        # collective while the rest issue a differently sized one. Not
        # conditioned on prefill-vs-decode either: which of the two a rank is
        # doing is its own business, so a rank that skipped this would leave
        # the others waiting in the exchange.
        running_bs = context.running_bs
        # The target's own padding does not reach here: its pad rows end at the
        # graph boundary, and the anchors come from the sampler, which runs
        # after the graph over real rows only. So the block pads its own inputs.
        # `state_slot_out` needs no help though: `prepare_decode` and
        # `prepare_prefill` publish it at this same number, so the block's
        # `[:B]` covers every row it runs. It stopped covering them the moment
        # the draft ran at a batch the target had not published to -- a Python
        # slice past the end truncates rather than raising, so the kernels got
        # a slot table shorter than their own grid and read past it.
        pass_ = self._block_pass()
        if self._fused_block(forward_context):
            # The anchors are staged by the block-metadata kernel itself.
            ids = pass_.buffer("anchor_ids", running_bs)
            anchor_positions = pass_.buffer("anchor_positions", running_bs)
            stage = (next_token_ids, target_positions, last_token_indices, ids)
            staged = pass_.stage(
                running_bs, {"anchor_ids": ids, "anchor_positions": anchor_positions}
            )
            return self._propose_with_draft(
                pass_, forward_context, attn_metadata, staged, scheduled_bs, stage
            )
        staged = self._stage_anchors(
            pass_, running_bs, next_token_ids, target_positions, last_token_indices
        )

        if self._with_draft:
            return self._propose_with_draft(
                pass_, forward_context, attn_metadata, staged, scheduled_bs
            )

        # The rolling target-KV window is filled by `compute_draft_kv`,
        # which the runner calls after every target forward.
        #
        # Draft width = the verify horizon mtp_k (num_speculative_tokens). This
        # may exceed dspark_block_size (the training default); the DSpark weights
        # carry no per-width parameters, so the wider block is drafted in one
        # pass with positions past block_size RoPE-extrapolated. Capped at the
        # rolling window so [window ++ draft] KV stays bounded.
        #
        # Width-agnostic in the WEIGHTS, not in the OUTPUT: block attention is
        # bidirectional, so every draft token depends on T. Acceptance rates and
        # confidence calibration are not comparable across K.
        num_draft = self.draft_tokens_per_seq
        # The fabricated pad rows must not scatter their draft KV. Their ring
        # slot is the 0 `prepare_decode` fills that tail with, which is a real
        # position, so the write would land in another request's window. Here
        # and not inside the block: `run` may REPLAY, and then nothing in the
        # block's Python runs at all.
        self.model.prepare_block(
            self.runner.attn_metadata_builder, num_draft, scheduled_bs, running_bs
        )
        # The block pass is `[bs, T]` however the target ran, and
        # `pad_for_all_gather` reads `is_prefill` to pick which count below to
        # check its rows against -- left True it checks the scheduled one and
        # asserts as soon as the batch is widened.
        context.is_prefill = False
        self._publish_draft_shape(
            forward_context,
            scheduled_tokens=scheduled_bs * num_draft,
            running_tokens=running_bs * num_draft,
            # `running_bs` is `decide`'s reduction and `num_draft` config, so
            # every rank reaches this height on its own.
            running_tokens_are_unified=True,
            scheduled_tokens_gpu=self.runner.forward_vars["batch_info"].gpu[2:3],
        )
        label = pass_.label(scheduled_bs, running_bs)
        with record_function(f"propose_dspark[{label} T={num_draft}]"):
            draft_token_ids, confidence = pass_.run(running_bs, **staged)
        draft_token_ids = draft_token_ids[:scheduled_bs, : self.mtp_k]
        # Confidence-scheduled verification. The hardware-aware prefix scheduler
        # consumes the confidence head to pick a per-request verify length
        # ell_r. We compute ell here and stash it; the actual variable-length
        # verification (Level B) is applied downstream by truncating each
        # request's scheduled spec tokens to ell_r, which frees batch capacity
        # instead of the no-op in-block masking of Level A.
        if self.verify_scheduler is not None and confidence is not None:
            with record_function(f"dspark_sched[bs={scheduled_bs}]"):
                self._set_verify_lengths(
                    confidence, attn_metadata, scheduled_bs, self.mtp_k
                )
        elif self.verify_scheduler is not None:
            self.verify_scheduler.set_last_ell(None)
        return draft_token_ids

    def _set_verify_lengths(self, confidence, attn_metadata, scheduled_bs, width):
        # The global throughput budget must only include rows whose drafts
        # will be verified. A mixed step's prefill rows, including final chunks,
        # keep full-width drafts until they produce a decode proposal.
        first = attn_metadata.num_prefill_seqs if attn_metadata.is_mixed else 0
        confidence = confidence[first:scheduled_bs, :width]
        self.verify_scheduler.set_last_ell(
            self.verify_scheduler.compute_ell(confidence)
        )

    # ---- separate-draft-model path (Kimi-K3) --------------------------------

    def _pooled_block_tables(self, running_bs: int) -> torch.Tensor:
        """The page table the block reads, fused route or not: the target's."""
        return self.runner.forward_vars["block_tables"].gpu[:running_bs]

    def _window_state_block_tables(self, running_bs: int) -> torch.Tensor:
        """A draft window kept as per-request state reads its ring through a
        device table of the target's shape, built each step
        (`DraftWindowStateBuilder.stage_step`); bound at load
        (`_bind_kv_writers`)."""
        return self.runner.forward_vars["draft_block_tables"][:running_bs]

    _block_tables = _pooled_block_tables

    def _build_paged_block_metadata(
        self,
        forward_context,
        attn_metadata,
        anchor_positions: torch.Tensor,  # [running_bs], already padded
        *,
        scheduled_bs: int,
        max_seqlen_k: int,
        stage=None,  # fused metadata only: stage the anchors in the same launch
    ) -> None:
        """Retarget `attn_metadata` from the target's step to this draft block.

        Runs OUTSIDE any recording, which is what lets the block be captured:
        every host-side decision about this batch is made here, and only the
        ADDRESS of each buffer filled here crosses into the graph -- all
        preallocated at `max_num_seqs` and only ever sliced -- so a replay reads
        this step's numbers out of the storage the capture saw.

        How many rows are padding is the caller's to say; the total comes from
        `anchor_positions`, which is the padded batch itself.

        The `[scheduled_bs, running_bs)` tail is aimed at NOWHERE, but shaped
        like a WARMUP ROW rather than like an absence -- block 0, a context of
        exactly the block, slot -1 -- and both halves of that are load-bearing.

        Slot -1 is the cache-store kernel's drop value. Unlike V4's, this block
        WRITES the KV it attends, and a row past `scheduled_bs` anchors
        (`_stage_anchors`) at position 0, a real position, so one addressing
        normally would scribble draft KV into a live page.

        The non-empty CONTEXT is why this tail may NOT follow `prepare_decode`,
        which zeroes both `context_lens` and `kv_last_page_lens`. A pad row
        still carries T QUERY rows, and queries against zero PAGES is a shape
        the split-KV stage1 asm kernel cannot run: it derives
        `full_pages = page_count - (tail_len != 0)`, underflowing to a ~2^32
        loop bound. `build_for_cudagraph_capture` answers that same arithmetic
        the same way. The target survives zeroes only because its decode ALWAYS
        replays a graph recorded on such a batch; a drafted block reaches the
        kernel eagerly at any `running_bs` the startup sweep did not capture.
        """
        T = self.draft_tokens_per_seq
        running_bs = anchor_positions.shape[0]

        # The block is bidirectional -- every draft position attends the whole
        # block -- so the MLA decode runs non-causal. The target rebuilds its
        # own metadata (causal defaults True), so this never leaks back.
        attn_metadata.causal = False

        fused = self._fused_block(forward_context)
        # Warmup and serving both stage the anchors in the fused launch, into
        # the same buffers the capture reads.
        assert fused == (stage is not None), "the fused route always stages"
        if fused:
            # Everything below for a non-MLA block, in one launch (MiniMax-M3.1).
            published, self._alloc_published = self._alloc_published, 0
            fv = self.runner.forward_vars
            block_tables = self._block_tables(running_bs)
            slots = self._blk_slots[: running_bs * T].view(running_bs, T)
            ctx_lens = self._blk_ctx_lens[:running_bs]
            # `stage_sampling` publishes one step's pages per propose, for the
            # scheduled requests in order.
            # A count that does not match this step's requests is not used: the
            # lengths of the block table stand in.
            published = published if published == scheduled_bs else 0
            self.model.build_block_metadata(
                attn_metadata,
                block_tables,
                anchor_positions,
                self._blk_positions[:running_bs],
                slots,
                ctx_lens,
                (
                    fv["draft_alloc_pages"].gpu[:running_bs]
                    if published
                    else block_table_state(fv["block_tables"]).lengths
                ),
                scheduled_bs,
                self._draft_entry_tokens,
                self._paged_pad_ctx_len,
                stage=stage,
            )
            attn_metadata.slot_mapping = slots.view(-1)
            attn_metadata.block_tables = block_tables
            attn_metadata.cu_seqlens_q = self._blk_cu_seqlens_q[: running_bs + 1]
            attn_metadata.context_lens = ctx_lens
            attn_metadata.max_seqlen_q = T
            attn_metadata.max_seqlen_k = max_seqlen_k
            return

        # Filled for the PADDED batch: the backbone runs the pad rows too, so
        # they need positions to embed and rotate.
        block_positions = self._blk_positions[:running_bs]
        torch.add(
            anchor_positions.view(running_bs, 1),
            self._blk_offsets.view(1, T),
            out=block_positions,
        )

        # q_out dtype for the draft's MLA decode, ahead of the dummy return
        # below because that pass needs it just as much: MLA allocates q_out
        # with this and hands it plus the bound k_cache to the fused
        # rope-concat-and-cache write, whose kernel derives the KV dtype from
        # the tensor it was given and rejects a mismatched pair. Left unset, the
        # pass inherits whatever the TARGET's metadata was carrying.
        dtype_q = self._blk_dtype_q
        if dtype_q is None:
            dtype_q, final = self._resolve_dtype_q(forward_context)
            if final:
                self._blk_dtype_q = dtype_q
        attn_metadata.dtype_q = dtype_q

        if self._bound_draft_k_cache(forward_context) is None:
            # warmup_model() runs before allocate_kv_cache(), so there is no
            # paged state to describe. The block forward still runs on that
            # pass -- it doubles as memory profiling, and omitting the draft
            # would leave its activations out of the KV budget.
            #
            # Keyed on the POOL and not on `is_dummy_run`: a replay reads the
            # buffers filled below at the addresses the capture saw, so a pass
            # that returns here while the pool IS bound leaves the block
            # writing its KV through the last real step's slots. See
            # `_bound_draft_k_cache`.
            return

        block_tables = self._block_tables(running_bs)
        slots = self._blk_slots[: running_bs * T].view(running_bs, T)  # stable
        self._block_tail(
            attn_metadata,
            anchor_positions,
            block_positions,
            block_tables,
            slots,
            dtype_q,
            scheduled_bs=scheduled_bs,
            max_seqlen_k=max_seqlen_k,
        )

    def _pooled_block_tail(
        self,
        attn_metadata,
        anchor_positions: torch.Tensor,  # [running_bs]
        block_positions: torch.Tensor,  # [running_bs, T]
        block_tables: torch.Tensor,  # [running_bs, C]
        slots: torch.Tensor,  # [running_bs, T] out: the block rows' slots
        dtype_q,
        *,
        scheduled_bs: int,
        max_seqlen_k: int,
    ) -> None:
        """`_build_paged_block_metadata` for a draft whose block reads a pool
        through `block_tables`. The window ring's replaces this at load
        (`_build_draft_model`, `_ring_block_tail`)."""
        T = self.draft_tokens_per_seq
        block_size = self.runner.block_size
        running_bs = anchor_positions.shape[0]
        # Each request's KV spans [0, anchor] (context) ++ the T block rows.
        ctx_lens = self._blk_ctx_lens[:running_bs]  # stable
        entry_tokens = self._draft_entry_tokens
        use_triton = False
        if self._draft_is_dcp_sharded:
            global_lens = anchor_positions + (1 + T)
            # DCP shards KV token-wise round-robin: one block table entry covers
            # block_size*dcp_world_size GLOBAL tokens, and rank r holds the
            # positions p with p % dcp_world_size == r, packed densely into its
            # page. Rows this rank does not own go to -1 (dropped).
            virtual_block = block_size * self.dcp_world_size
            page_idx, in_table = self._block_page_idx(
                block_positions, virtual_block, block_tables
            )
            local_off = torch.div(
                torch.remainder(block_positions, virtual_block),
                self.dcp_world_size,
                rounding_mode="floor",
            )
            slots.copy_(
                torch.where(
                    in_table
                    & (
                        torch.remainder(block_positions, self.dcp_world_size)
                        == self.dcp_rank
                    ),
                    torch.gather(block_tables, 1, page_idx) * block_size + local_off,
                    -1,
                )
            )
            # Of L global tokens this rank stores ceil((L - r) / dcp_world_size).
            ctx_lens.copy_(
                torch.div(
                    global_lens + (self.dcp_world_size - 1 - self.dcp_rank),
                    self.dcp_world_size,
                    rounding_mode="floor",
                )
            )
        elif (
            slots.is_cuda
            and ctx_lens.is_cuda
            and block_positions.is_cuda
            and anchor_positions.is_cuda
            and block_tables.is_cuda
        ):
            # Unfiltered: this rank holds the whole token axis, so `ctx_lens`
            # is the global length. slot = page_id * entry_tokens +
            # offset_in_entry, derived on-device from the block table so there
            # is no host sync. One launch covers the pad tail too (slot -1 and
            # the warmup-shaped `_paged_pad_ctx_len`), replacing the torch
            # elementwise/gather chain this used to run each step.
            use_triton = True
            _stage_block_kernel[(running_bs,)](
                slots,
                ctx_lens,
                block_positions,
                anchor_positions,
                block_tables,
                scheduled_bs,
                entry_tokens,
                block_tables.shape[1],
                int(self._paged_pad_ctx_len),
                T=T,
                num_warps=1,
            )
        else:
            global_lens = anchor_positions + (1 + T)
            page_idx, in_table = self._block_page_idx(
                block_positions, entry_tokens, block_tables
            )
            slots.copy_(torch.gather(block_tables, 1, page_idx))
            slots.mul_(entry_tokens)
            slots.add_(torch.remainder(block_positions, entry_tokens))
            slots.masked_fill_(~in_table, -1)
            ctx_lens.copy_(global_lens)

        if running_bs > scheduled_bs and (self._draft_is_dcp_sharded or not use_triton):
            # See the docstring for why this tail reads a page rather than
            # nothing.
            slots[scheduled_bs:].fill_(-1)
            ctx_lens[scheduled_bs:].fill_(self._paged_pad_ctx_len)

        attn_metadata.slot_mapping = slots.view(-1)
        attn_metadata.block_tables = block_tables
        attn_metadata.cu_seqlens_q = self._blk_cu_seqlens_q[: running_bs + 1]
        attn_metadata.context_lens = ctx_lens
        attn_metadata.max_seqlen_q = T
        attn_metadata.max_seqlen_k = max_seqlen_k
        if not self.model.block_attention_is_mla:
            # A non-MLA block read builds what it reads itself, so no CSR or
            # MLA plan is built.
            self.model.prepare_paged_block(
                attn_metadata,
                block_tables,
                block_positions,
                slots,
                ctx_lens,
                block_table_state(self.runner.forward_vars["block_tables"]).lengths,
                scheduled_bs,
                entry_tokens,
            )
            return
        # `kv_indptr` is a cumsum of these, and it must not promise more
        # indices than the generator writes: `kv_indices_generate_kernel` masks
        # its store with `block_cols < n_cols` (block_convert.py), so entries
        # past the block table's width are simply skipped and the decode would
        # read whatever the previous step left in `_blk_kv_indices`. The bound
        # is the same in either branch's units -- one entry holds `block_size`
        # of THIS rank's tokens under DCP too, since a rank packs its
        # round-robin share of a virtual block densely into one page. A pad
        # row's `_paged_pad_ctx_len` is at most one entry, so it is already
        # within the bound.
        ctx_lens.clamp_(max=block_tables.shape[1] * block_size)
        kv_indptr = self._blk_kv_indptr[: running_bs + 1]
        # kv_indptr[0] stays 0 (zero-init, never written). cumsum promotes
        # integers to int64, so land it through copy_ rather than out=.
        kv_indptr[1:].copy_(torch.cumsum(ctx_lens, dim=0))
        # The generator walks block_tables up to this bound, and under DCP those
        # rows are LOCAL while max_seqlen_k stays global, so handing it over
        # unscaled would run dcp_world_size times past each row's valid entries
        # and emit slots from unmapped pages. Overestimating is fine --
        # kv_indptr caps the real per-seq count.
        index_max_k = (
            max_seqlen_k // self.dcp_world_size + 1
            if self.dcp_world_size > 1
            else max_seqlen_k
        )
        # The pad tail borrows block 0 for this one call, then gives its own
        # page ids back. Only the FIRST column, and only it has to be: the
        # generator stops at each row's `ctx_lens`, so a tail row whose context
        # fits one page never reads a second (which `_paged_pad_ctx_len` ensures).
        # These rows belong to the target, which never reads past
        # `[:scheduled_bs]` -- but a row that is padding now may be real next
        # step, and would come back blanked if overwritten outright.
        # The give-back is a `finally` because the borrowed column is another
        # component's live state: anything raising out of the generator (a
        # first-seen grid failing to JIT, an allocation) would otherwise leave
        # those target rows permanently pointing at page 0, and the request that
        # lands on one next step would read page 0 as its own first page.
        n_pad = running_bs - scheduled_bs
        if n_pad:
            borrowed = block_tables[scheduled_bs:, 0]
            saved_page0 = self._blk_saved_page0[:n_pad]
            saved_page0.copy_(borrowed)
            borrowed.zero_()
        try:
            kv_indices_generate_triton(
                block_tables,
                self._blk_kv_indices,
                kv_indptr,
                block_size,
                index_max_k,
            )
        finally:
            if n_pad:
                block_tables[scheduled_bs:, 0].copy_(saved_page0)
        attn_metadata.kv_indptr = kv_indptr
        attn_metadata.kv_indices = self._blk_kv_indices
        # The pad tail needs no `_blk_last_page_lens` of its own: they are all
        # ones already, which is what one page holding one token means.
        attn_metadata.kv_last_page_lens = self._blk_last_page_lens[:running_bs]
        # Build persistent (ps=1) MLA-decode metadata
        from atom.model_ops.attentions.aiter_mla import get_mla_metadata_v1

        dtype_kv = dtype_q
        ps = self._init_block_persistent_buffers(dtype_q, dtype_kv)
        get_mla_metadata_v1(
            attn_metadata.cu_seqlens_q,  # seqlens_qo_indptr
            kv_indptr,  # seqlens_kv_indptr
            attn_metadata.kv_last_page_lens,  # kv_last_page_lens
            self._blk_padded_heads,
            1,  # nhead_kv
            False,  # is_causal (non-causal block)
            ps["work_meta_data"],
            ps["work_info_set"],
            ps["work_indptr"],
            ps["reduce_indptr"],
            ps["reduce_final_map"],
            ps["reduce_partial_map"],
            page_size=block_size,
            kv_granularity=max(block_size, 16),
            max_seqlen_qo=T,
            uni_seqlen_qo=T,
            fast_mode=True,
            dtype_q=dtype_q,
            dtype_kv=dtype_kv,
            **self._blk_split_kwargs,
        )
        attn_metadata.work_meta_data = ps["work_meta_data"]
        attn_metadata.work_indptr = ps["work_indptr"]
        attn_metadata.work_info_set = ps["work_info_set"]
        attn_metadata.reduce_indptr = ps["reduce_indptr"]
        attn_metadata.reduce_final_map = ps["reduce_final_map"]
        attn_metadata.reduce_partial_map = ps["reduce_partial_map"]

    def _ring_block_tail(
        self,
        attn_metadata,
        anchor_positions: torch.Tensor,
        block_positions: torch.Tensor,
        block_tables: torch.Tensor,
        slots: torch.Tensor,
        dtype_q,
        *,
        scheduled_bs: int,
        max_seqlen_k: int,
    ) -> None:
        """`_pooled_block_tail` for a draft whose KV lives in the window ring:
        the block reads and writes the requests' rings, not the table
        (`DraftRingKvBuilder.prepare_block`)."""
        del dtype_q
        T = self.draft_tokens_per_seq
        running_bs = anchor_positions.shape[0]
        ctx_lens = self._blk_ctx_lens[:running_bs]
        ctx_lens.copy_(anchor_positions + (1 + T))
        self._ring_kv.prepare_block(
            self.model, anchor_positions, block_positions, slots, scheduled_bs
        )
        attn_metadata.slot_mapping = slots.view(-1)
        attn_metadata.block_tables = block_tables
        attn_metadata.cu_seqlens_q = self._blk_cu_seqlens_q[: running_bs + 1]
        attn_metadata.context_lens = ctx_lens
        attn_metadata.max_seqlen_q = T
        attn_metadata.max_seqlen_k = max_seqlen_k

    # Where the draft's context rows and block go, bound once: a pool's slots by
    # default, the window ring's once `_build_draft_model` finds its builder.
    _write_context = _write_pooled_context
    _block_tail = _pooled_block_tail

    @property
    def _paged_pad_ctx_len(self) -> int:
        """A pad row's KV length, in this rank's own units.

        The block anchored at position 0 -- the row `_block_warmup_inputs`
        builds, and so the row every recording was captured on. A DCP-sharded
        draft holds its round-robin share of those `1 + T` tokens.

        Both bounds are load-bearing: at least 1, because a zero-page row is
        the shape this tail exists to avoid; at most one ENTRY, because that is
        what lets the build borrow only the first column of the tail's block
        table.
        """
        block = 1 + self.draft_tokens_per_seq
        if self._draft_is_dcp_sharded:
            block = (
                block + self.dcp_world_size - 1 - self.dcp_rank
            ) // self.dcp_world_size
        return min(max(block, 1), self._draft_entry_tokens)

    @staticmethod
    def _block_page_idx(
        block_positions: torch.Tensor,
        tokens_per_entry: int,
        block_tables: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Block-table column per block position, and which columns exist.

        The block drafts T positions PAST the anchor, so a request whose anchor
        sits in its final page addresses a column the table does not have. The
        index is clamped to keep the gather in bounds, but the clamp is not an
        answer: it names the row's LAST column, which this request may never
        have been given, and the slot derived from it keeps the original
        position's in-page offset. Writing that would carry this block's KV
        into whatever request owns the page that column points at.

        So the mask is the real return value. Those rows want the same `-1` the
        pad tail uses -- their draft tokens sit past the model length and cannot
        survive verification anyway, so dropping them costs nothing.
        """
        page_idx = torch.div(block_positions, tokens_per_entry, rounding_mode="floor")
        in_table = page_idx < block_tables.shape[1]
        return page_idx.clamp_(max=block_tables.shape[1] - 1), in_table

    def _propose_with_draft(
        self,
        pass_: DraftGraph,  # `_block_pass`'s choice for this step
        forward_context,
        attn_metadata,
        staged: dict[str, torch.Tensor],  # the anchors, at `running_bs`
        scheduled_bs: int,
        stage=None,  # the fused metadata kernel stages the anchors from these
    ) -> torch.Tensor:
        """Kimi-K3 DSpark: one non-causal block pass over the paged latent cache.

        The target context is already in the draft's latent cache (absorbed by
        `compute_draft_kv`); this builds the block's own metadata and runs it.
        Same shape as the V4 block pass -- T queries per request against a paged
        KV cache -- and now the same machinery: staged into fixed buffers,
        widened to the agreed batch, and replayed where a recording exists.
        """
        T = self.draft_tokens_per_seq
        context = forward_context.context
        running_bs = context.running_bs
        self._build_paged_block_metadata(
            forward_context,
            attn_metadata,
            staged["anchor_positions"],
            scheduled_bs=scheduled_bs,
            # Upper bound rather than a .max() host sync: every context_len is
            # at most the target pass's longest sequence plus the block.
            max_seqlen_k=int(attn_metadata.max_seqlen_k) + T,
            stage=stage,
        )

        # `[bs, T]` against a paged KV cache however the target just ran. Left
        # True, every MLA layer takes its prefill branch, which reads
        # cu_seqlens_k / chunk_meta / _gather_cached_kv_b_proj -- none of which
        # the retarget above describes. `pad_for_all_gather` reads it too, to
        # pick which count to check its rows against, and left True it checks
        # the scheduled one and asserts as soon as the batch is widened.
        # Not restored: the Context is rebuilt per forward, like `is_draft`.
        context.is_prefill = False
        self._publish_draft_shape(
            forward_context,
            scheduled_tokens=scheduled_bs * T,
            running_tokens=running_bs * T,
            # `running_bs` is `decide`'s reduction and T is config, so every
            # rank reaches this height on its own, none has to discover it.
            running_tokens_are_unified=True,
            scheduled_tokens_gpu=self.runner.forward_vars["batch_info"].gpu[2:3],
        )

        # ---- 3. Block pass + Markov sampling ---------------------------------
        label = pass_.label(scheduled_bs, running_bs)
        with record_function(f"propose_dspark[{label} T={T}]"):
            draft_token_ids, confidence = pass_.run(running_bs, **staged)

        if self.verify_scheduler is not None:
            if confidence is not None:
                self._set_verify_lengths(confidence, attn_metadata, scheduled_bs, T)
            else:
                self.verify_scheduler.set_last_ell(None)
        return draft_token_ids[:scheduled_bs, : self.mtp_k]
