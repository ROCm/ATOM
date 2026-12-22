# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import threading
from collections.abc import Container
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Any, Union

import numpy as np
import torch

from atom.config import Config, KVCacheTensor, ParallelConfig

# Modules, not their names: `region_graph` reads this one back at call time,
# and `envs` reads a variable each time it is asked.
from atom.utils import envs, region_graph
from atom.utils.tbo.ubatch_splitting import UBatchSlice, decode_bucket_splits
from atom.utils.tbo.ubatching import sync_dp_metadata

if TYPE_CHECKING:
    from atom.distributed.pcp_utils import PcpBalGroup
    from atom.model_ops.dcp_ops import DcpSparsePrefillKV
    from atom.model_ops.indexer import IndexRows


class AttnState(Enum):
    """Attention dispatch state — controls which kv-indices buffers are built
    and which forward branch fires.

    Backends that distinguish only "decode vs prefill" can treat any
    ``PREFILL_*`` value as prefill. Backends with chunked-prefill awareness
    (e.g. V4) further distinguish ``PREFILL_NATIVE`` from ``PREFILL_PREFIX``.

    - ``DECODE``: 1+K tokens/seq uniformly (decode + spec). Per-token decode
      kv-indices buffers are valid; prefill prefix buffers may be stale.
    - ``PREFILL_NATIVE``: fresh prefill — every seq starts at position 0 in
      this fwd. No prior-chunk KV history to read; the prefix region is
      empty per token.
    - ``PREFILL_PREFIX``: chunked prefill — at least one seq has
      ``chunk_start > 0`` and therefore reads its prior chunk's KV from
      the paged history (e.g. V4 SWA ring via ``kv_indices_prefix_swa``).
    """

    DECODE = "decode"
    PREFILL_NATIVE = "prefill_native"
    PREFILL_PREFIX = "prefill_prefix"


class RoundService(IntEnum):
    """How much of a step the model's decode round takes over
    (``model_engine.model_hooks.DecodeRound``, the attention builder's):
    ``AttentionMetaData.served_by_round``, decided once a step by the attention
    builder (``DecodeRound.service``). Each level includes the ones below it;
    ``NONE`` (falsy) is every other step.

    - ``FORWARD``: the model's own forward path runs every layer of the step,
      looks its Engram rows up itself (no staging lookup) and writes the
      DSpark draft's context KV.
    - ``LEAN``: nothing the step runs reads its compress plans or step
      planners: the builder lays it out without them.
    - ``DEVICE``: its positions are advanced on the device from the previous
      verdict: no state probe, and the host builds it as if no draft had been
      rejected (``AttentionMetadataBuilder.consumes_device_verdict``).
    """

    NONE = 0
    FORWARD = 1
    LEAN = 2
    DEVICE = 3


@dataclass(frozen=True)
class DPMetadata:
    """The sizes the MoE DP collectives read off every rank's running tokens
    -- the rows each rank's forward runs."""

    running_tokens_per_dp_rank: np.ndarray

    @property
    def max_tokens_across_dp(self) -> int:
        return int(self.running_tokens_per_dp_rank.max())

    @staticmethod
    def gather_running_tokens(
        parallel_config: ParallelConfig, running_tokens: int
    ) -> np.ndarray:
        """Every DP rank's running tokens, from each rank's own, by one CPU
        all_reduce that a group of one skips. For a caller that knows only its
        own count; one that knows every rank's builds the table itself."""
        table = np.zeros(parallel_config.data_parallel_size, dtype=np.int32)
        table[parallel_config.data_parallel_rank] = running_tokens
        if parallel_config.data_parallel_size > 1:
            import torch.distributed as dist
            from aiter.dist.parallel_state import get_dp_group

            dist.all_reduce(torch.from_numpy(table), group=get_dp_group().cpu_group)
        return table

    def get_sizes_across_dp(self) -> list[int]:
        return self.running_tokens_per_dp_rank.tolist()


@dataclass
class SpecDecodeMetadata:
    # The step's input ids. Draft r is input_ids[target_logits_indices[r] + 1]:
    # logits row t verifies the token that follows it. Read in place by the
    # rejection sampler, on the forward stream the next step publishes its
    # input ids on, so they cannot be overwritten under it.
    input_ids: torch.Tensor
    num_spec_steps: int
    num_draft_tokens_np: np.ndarray
    cu_num_draft_tokens: torch.Tensor
    target_logits_indices: torch.Tensor
    bonus_logits_indices: torch.Tensor
    # Optional host mirrors for CPU grammar matching. GPU input_ids remain the
    # authority for deferred tokens; their CPU staging mirror can be stale.
    target_logits_indices_np: np.ndarray | None = None
    bonus_logits_indices_np: np.ndarray | None = None


_uncaptured_decode_shape_warned = False


def _warn_uncaptured_decode_shape(running_bs: int, max_seqlen_q: int) -> None:
    global _uncaptured_decode_shape_warned
    if _uncaptured_decode_shape_warned:
        return
    _uncaptured_decode_shape_warned = True
    _logger.warning(
        "No CUDA graph recorded at (bs=%d, q=%d): decode steps at an uncaptured "
        "shape run eagerly. Expected only on a P/D producer that keeps a drafter.",
        running_bs,
        max_seqlen_q,
    )


@dataclass(frozen=True)
class ForwardMode:
    """One step's shape, settled once, in the only two units ATOM has.

    ``running_bs`` sizes everything per-sequence (attention above all);
    ``running_tokens`` everything per-row (MoE above all). ``scheduled_*`` is
    this rank's own, and what a result slices back to.

    They are agreed across DP to different extents, and the difference is the
    point. ``running_bs`` is agreed on EVERY step -- it is the reduction on a
    ladder every rank shares -- because a captured graph holds its collective
    at that batch and a rank arriving with another one hangs the group.
    ``running_tokens`` is agreed exactly when ``running_tokens_are_unified``:
    off it, MoE takes the variable-length gather, whose contract is that the
    rows it was handed are the rows THIS rank scheduled, so a group height
    there would claim rows nobody allocated. An over-wide per-sequence array
    costs a few sentinel rows; an over-wide height is a contract break.

    Nothing downstream recomputes a width. ``running_bs * q`` is NOT
    ``running_tokens`` on a ragged step, and every site that rederived one from
    the other is a site where the two came to disagree.

    ``decide`` owns the whole chain -- the collective, adopting its reductions
    onto the batch, the ladder, both widths -- because the steps are not
    separable: the reduced query length rewrites the batch, and everything else
    is read off it afterwards.
    """

    use_cudagraph: bool
    is_prefill: bool
    scheduled_bs: int
    scheduled_tokens: int
    running_bs: int
    # EVERY rank's `running_bs`, on a ragged step; None off one. Settled by
    # arithmetic each rank repeats over the one reduction's
    # `scheduled_bs_per_dp_rank`, so holding the whole table costs no second
    # collective. A pass that is NOT the target's -- the block draft -- runs at
    # its own rank's entry and states the group's shape from the rest.
    running_bs_per_dp_rank: "np.ndarray | None"
    # A graph-safe ceiling on `sum(running_tokens_across_dp)` for a ragged
    # step, 0 off one. The MoE's dispatch trim slices host-side, so a replay
    # needs a bound that does not vary with peers' batches.
    ragged_trim_bound: int
    running_tokens: int
    running_tokens_are_unified: bool
    # Query rows per sequence this step. `num_spec_step + 1` unless a DSpark
    # shrink cut it, then DP-MAX'd -- so it is the group's, like the widths.
    max_seqlen_q: int
    # TBO's cross-DP AND -- on one rank its own answer, no peer vetoing it.
    tbo_collective_active: bool
    # What else the one per-step exchange returned (`DPSyncResult`): every
    # rank's row, a group of one's included -- per-rank token counts, the
    # DSpark shape max. Not shape.
    sync: Any
    # The step runs a recorded token-graph bucket (`running_tokens`), so its
    # model's `TokenGraph` replays (`atom/utils/region_graph.py`).
    token_graph: bool = False
    # The bucket it replays is a prefill one, on every rank of the group: a
    # rank decoding beside a prefilling peer replays the prefill recording too
    # (`_pad_to_token_graph`, `region_graph._phase`).
    prefill_token_graph: bool = False
    # The DP group replays request graphs as one this step: a decode's whole
    # forward (`use_cudagraph`), a prefill's decoder (`DecoderGraph`).
    req_graphs: bool = False
    # The step's TBO micro-batches, cut once on the settled shape
    # (`ModelRunner._cut_ubatches`): the attention backends lay each
    # micro-batch's metadata out from it and the wrapper runs it. None when
    # the step does not split.
    ubatch_slices: "tuple[UBatchSlice, ...] | None" = None
    # A PCP prefill's request groups, one a micro-batch of `ubatch_slices`,
    # each striped and reindexed on its own. None unless a PCP prefill splits.
    pcp_groups: "tuple[PcpBalGroup, ...] | None" = None

    @property
    def decode_ubatch_slices(self) -> "tuple[UBatchSlice, ...] | None":
        """`ubatch_slices` on a decode, whose micro-batches each run their
        requests' tokens in their own half (`decode_ubatch_token_order`)."""
        return None if self.is_prefill else self.ubatch_slices

    @classmethod
    def decide(
        cls,
        *,
        batch,
        dp_size: int,
        dp_group,
        enforce_eager: bool,
        step_needs_eager: bool,
        capture_sizes: list[int],
        is_block_drafter: bool,
        tbo_on: bool,
        local_tbo: tuple[bool, bool, int, int],
        max_seqlen_q: int,
        running_tokens_per_dp_rank: np.ndarray,
        graph_shapes: Container[tuple[int, int]] | None = None,
        tbo_decode: bool = False,
        tbo_decode_graphs: bool = False,
        ragged_decode: bool = False,
    ) -> "ForwardMode":
        """Run the step's DP collective and settle its shape from the result.

        ``ragged_decode``: this rank may size a pure-decode step on its OWN
        batch instead of the group's maximum (ATOM_DP_RAGGED_DECODE; the
        caller also proves the transport is MoRI, since only MoRI's
        count-driven all-to-all tolerates per-rank heights inside a graph).
        The caller's answer is config-and-env derived, so it is the same on
        every rank; this method still conjoins the per-step conditions below,
        each read off the one reduction, so the verdict stays DP-agreed.

        ``tbo_decode``: a decode every rank runs splits into TBO micro-batches
        where its bucket does (`decode_bucket_splits`); it casts no vote.
        ``tbo_decode_graphs``: every decode bucket that splits
        (`decode_bucket_splits`) was recorded as a TBO graph, so a decode the
        group splits replays like any other.

        ``running_tokens_per_dp_rank`` is the caller's [dp_size] buffer, which
        every step settles in place from the group's scheduled tokens.

        Any new force-eager condition belongs here, not in a caller-side check.
        `step_needs_eager` is this rank's attention backend refusing a graph for
        the step (`AttentionMetadataBuilder.step_needs_eager`); the DP group
        agrees on it.
        """
        is_prefill = batch.has_prefill
        scheduled_tokens = batch.total_tokens_num
        # The whole batch, including both regions when prefill and decode
        # share a step. A per-kind count would under-size mixed metadata.
        scheduled_bs = batch.total_seqs_num
        meets_min, can_split, ub0, ub1 = local_tbo
        # Every rank's row of the step, a group of one's included (its own
        # row, with nothing exchanged).
        sync = sync_dp_metadata(
            dp_group=dp_group,
            dp_size=dp_size,
            scheduled_tokens=scheduled_tokens,
            scheduled_bs=scheduled_bs,
            is_prefill=is_prefill,
            tbo_on=tbo_on,
            running_tokens_per_dp_rank=running_tokens_per_dp_rank,
            needs_eager=step_needs_eager,
            final_requests=batch.final_prefill_requests(),
            local_meets_min_tokens=meets_min,
            local_can_split=can_split,
            local_ub_tokens=(ub0, ub1),
            # Only a block drafter needs the group to agree on it; every other
            # flavor keeps its own and the extra wire row is not sent.
            max_seqlen_q=max_seqlen_q if is_block_drafter else None,
        )
        # The group's query length, taken BEFORE the rows are read off it: a
        # rank still on its local q settles on a different `running_tokens`
        # than its peers.
        if sync.max_seqlen_q_across_dp is not None:
            max_seqlen_q = sync.max_seqlen_q_across_dp
        # A rank with no request has no phase of its own: it runs the group's.
        if not scheduled_bs:
            is_prefill = sync.any_rank_has_prefill
        # A group with no request still forwards one padding request.
        unified_bs = max(sync.max_bs_across_dp, 1)
        tbo_collective_active = sync.tbo_collective_active
        # One meaning and only one: every rank runs one height. Every rank
        # decoding, the group max pads them level and `scheduled_tokens`
        # reduces to a decode count on every rank; a prefilling peer makes the
        # step ragged, and each rank runs its own count through the
        # variable-length gather. A group of one has one height whatever it runs.
        unified = dp_size == 1 or not sync.any_rank_has_prefill
        # Size this rank on its OWN batch rather than the group's maximum.
        # Every conjunct is DP-agreed -- `ragged_decode` is config/env derived,
        # the rest come off the one reduction -- so the group takes this branch
        # together or not at all, which is what keeps a replayed collective
        # meeting its peers.
        #
        # Excluded while TBO is on: a split cuts `running_bs` into ubatches and
        # assumes every rank's halves line up, which per-rank batches break.
        # `unified` below stays the LITERAL "every rank runs one height" -- it
        # is False here, and every reader of it wants exactly that (the M_eff
        # trim under-counts the cluster, the DP-sharded LM head pads to a
        # common height, MegaMoE's MTPR picks a wire format that must agree).
        # Only the graph decision changes, and it changes here.
        ragged_bs = (
            ragged_decode
            and dp_size > 1
            and not is_prefill
            and not sync.any_rank_has_prefill
            and not tbo_on
            # Needed to settle the peers' heights below; absent only from a
            # hand-built `DPSyncResult`, never from `sync_dp_metadata`.
            and sync.scheduled_bs_per_dp_rank is not None
        )
        if ragged_bs:
            unified = False
        # A graph replays its collectives: the group replays or runs eagerly as
        # one.
        step_needs_eager = sync.any_rank_needs_eager

        # ---- the batch: one rule, every step ---------------------------
        # `unified_bs` is the reduction's own answer and the ladder is a rule
        # every rank shares, so this is DP-agreed by construction -- not by a
        # case analysis a future branch could get wrong. That is the whole
        # property: a graph key, a draft pass and an attention plan all read
        # this one field and cannot end up holding two widths.
        #
        # One lookup answers both of the step's questions. `capture_sizes` is
        # ascending int32 (`ModelRunner.capture_sizes_np`, sorted where it is
        # built and never mutated), so the insertion point IS the smallest size
        # that holds the batch, and running off the end IS "no recording can".
        # Ragged: this rank's own batch, floored so a rank with no request
        # still forwards one padding request. The rung comes off the SAME
        # shared ladder either way, which is why per-rank shapes need no graph
        # capture the group did not already record.
        #
        step_bs = max(scheduled_bs, 1) if ragged_bs else unified_bs
        rung = int(np.searchsorted(capture_sizes, step_bs))
        on_ladder = rung < len(capture_sizes)
        running_bs = int(capture_sizes[rung]) if on_ladder else step_bs
        # The widest height any rank can reach on this ladder, times the
        # group: an upper bound on `sum(running_tokens_across_dp)` that does
        # not move step to step. A ragged step needs one, because the MoE's
        # dispatch trim is a HOST-side slice and a captured graph bakes it --
        # and off a uniform step that sum is `dp_size * running_tokens`, a
        # constant per graph, which is the only reason the baked slice was
        # ever safe. Under ragged it depends on PEERS' batches and changes
        # under a fixed graph key, so the slice must be taken at a bound that
        # cannot.
        # Gated on the FEATURE, not on this step being ragged. The buffers the
        # bound protects are allocated inside the recorded region, so they are
        # sized when the graph is CAPTURED -- and capture happens at warmup,
        # where every rank is uniform and `ragged_bs` is False. Sizing them
        # from that step's small `sum(across_dp)` and then replaying it on a
        # step where peers send far more rows is the fault: a rank at bs=2
        # captured for ~8*2*q received rows, then replays while peers hold
        # bs=4..9 and `expert_num_tokens` drives the sort past buffers baked
        # at capture (MEMORY_VIOLATION in `opus_moe_sorting_entry`). The
        # ceiling has to be in force at capture for a replay to be safe.
        ragged_trim_bound = (
            dp_size * int(capture_sizes[-1]) * max(int(max_seqlen_q), 1)
            if ragged_decode and dp_size > 1 and len(capture_sizes)
            else 0
        )
        # A decode splits the group's `running_bs`, on every rank alike, when
        # every rank decodes.
        if not is_prefill:
            if tbo_decode and not on_ladder:
                # Even, as every rung is under decode TBO (`Config.capture_sizes`).
                running_bs += running_bs % 2
            tbo_collective_active = (
                tbo_decode
                and not sync.any_rank_has_prefill
                and decode_bucket_splits(running_bs)
            )

        # ---- dispatch: a different question, asked separately ----------
        # Whether the TARGET replays. It no longer decides how wide anything
        # is; when the batch answered four ways depending on this, `running_bs`
        # was per-rank on two of them and every consumer had to know which.
        #
        # The ladder answers the batch question alone, but a recording is keyed
        # by its request bucket (`request_bucket`). Only a P/D producer passes
        # `graph_shapes`: it keeps its drafter, so capture holds the
        # draft_num=mtp_k buckets, while the scheduler never speculates for it
        # and every decode it runs has no draft. That holds on every rank, its DP dummy included, and
        # `running_bs` is the group's, so the lookup is DP-agreed: the group
        # replays or runs eagerly as one.
        # A step the group splits into TBO microbatches has no recording of its
        # own, and `tbo_collective_active` is the group's: it runs eagerly as
        # one -- unless it is a decode and the buckets were recorded split
        # (`tbo_decode_graphs`), where the bucket's recording is the split.
        tbo_eager = tbo_collective_active and (is_prefill or not tbo_decode_graphs)
        graphable = not (enforce_eager or step_needs_eager or tbo_eager)
        # A recording holds every rank's rows in its collectives, so the group
        # replays request graphs as one, on a step every rank runs alike: all
        # decoding (`unified`) or all prefilling.
        # `ragged_bs` joins the two step kinds that replay. A recording pins
        # the SHAPES it launches, not the counts a count-driven collective
        # moves: MoRI's dispatch takes its received counts from device memory
        # (`dispatch_recv_token_num`) into buffers pre-sized at
        # `max_tokens_per_rank`, so a per-rank height is data to it. That is
        # the whole reason a non-size-specific all-to-all is worth having, and
        # the caller only sets `ragged_decode` once it has proven that
        # transport.
        #
        # Every pass of the step runs at THIS rank's rung, the block draft
        # included (`running_bs_per_dp_rank` states the group's shape to it
        # without a second collective). Widening one pass and not the other
        # was tried and is wrong twice over: the draft then reads per-request
        # tables for rows the target never staged, and the two passes replay
        # mismatched buckets out of one graph pool, whose storage is only
        # safe to re-issue because `TokenGraph`'s recordings never overlap.
        # Measured: without the drafter ragged + graphs ran 2166 steps clean;
        # with the draft widened to the group's rung it faulted every run.
        req_graphs = graphable and (
            unified
            or (ragged_bs and envs.ATOM_DP_RAGGED_DECODE_GRAPHS)
            or all(sync.prefill_across_dp)
        )
        replayable = req_graphs and not is_prefill and on_ladder
        shape_captured = (
            graph_shapes is None
            or request_bucket(running_bs, max_seqlen_q) in graph_shapes
        )
        if replayable and not shape_captured:
            _warn_uncaptured_decode_shape(running_bs, max_seqlen_q)
        use_cudagraph = replayable and shape_captured
        # A replayed bucket that splits was recorded split at the bucket, and
        # an eager split cuts the same bucket: on every rank alike, whatever
        # each rank scheduled into it.
        splits_decode = tbo_collective_active and not is_prefill

        running_tokens, decode_recorded = cls._running_tokens(
            is_prefill=is_prefill,
            # A ragged decode is rectangular on its own rung, not the group's.
            rectangular=unified or ragged_bs,
            running_bs=running_bs,
            scheduled_tokens=scheduled_tokens,
            running_tokens_per_dp_rank=running_tokens_per_dp_rank,
            # A split decode's micro-batches are cut by request, each
            # `max_seqlen_q` running tokens a request wide.
            packed_decode=is_block_drafter and not splits_decode,
            max_seqlen_q=max_seqlen_q,
        )
        token_graph = cls._pad_to_token_graph(
            graphable, sync, running_tokens_per_dp_rank
        )
        if token_graph:
            running_tokens = token_graph
        running_bs_per_dp_rank = None
        if unified:
            # Every rank runs the group's height.
            running_tokens_per_dp_rank.fill(running_tokens)
        elif ragged_bs:
            # Each rank runs its own rung of the shared ladder. Settle the
            # whole table the same way this rank settled its own -- the batches
            # rode the same reduction (`scheduled_bs_per_dp_rank`), so this is
            # arithmetic every rank repeats identically, not a second guess.
            #
            # Truthfulness matters even though MoRI reads none of it: the table
            # is what `DPMetadata.get_sizes_across_dp` publishes, and leaving
            # the pre-ladder scheduled counts there would have it describe rows
            # nobody runs.
            #
            # Kept in BATCH units as well (`running_bs_per_dp_rank`), because a
            # pass that is not the target's runs a different number of rows per
            # request and cannot divide the token table back: the block draft
            # runs `T` draft rows a request, not `max_seqlen_q` verify rows.
            bs = np.maximum(sync.scheduled_bs_per_dp_rank, 1)
            rungs = np.searchsorted(capture_sizes, bs)
            heights = np.where(
                rungs < len(capture_sizes),
                np.asarray(capture_sizes)[np.minimum(rungs, len(capture_sizes) - 1)],
                bs,
            )
            running_bs_per_dp_rank = heights.astype(np.int64)
            np.copyto(running_tokens_per_dp_rank, heights * max_seqlen_q)
        return cls(
            use_cudagraph=use_cudagraph,
            is_prefill=is_prefill,
            scheduled_bs=scheduled_bs,
            scheduled_tokens=scheduled_tokens,
            running_bs=running_bs,
            running_bs_per_dp_rank=running_bs_per_dp_rank,
            ragged_trim_bound=ragged_trim_bound,
            running_tokens=running_tokens,
            running_tokens_are_unified=unified,
            max_seqlen_q=max_seqlen_q,
            tbo_collective_active=tbo_collective_active,
            sync=sync,
            token_graph=bool(token_graph) or (decode_recorded and graphable),
            prefill_token_graph=bool(token_graph),
            req_graphs=req_graphs,
        )

    @staticmethod
    def _pad_to_token_graph(graphable, sync, running_tokens_per_dp_rank) -> int:
        """On a step some rank prefills, raise every rank's running tokens in
        ``running_tokens_per_dp_rank`` to the prefill bucket holding the
        group's largest (`TokenGraph.bucket`) and return that bucket, 0 for
        none.

        One bucket for every rank, a decoding one and an idle rank's dummy step
        included: a recording's collectives are sized by its bucket and hold
        the peer buffers the group recorded it with, so a rank replaying
        another bucket, or running eagerly beside a replay, hangs the group. A
        decoding rank replays the prefill recording on its decode rows
        (`ForwardMode.prefill_token_graph`); its attention, an eager region,
        still runs the decode it scheduled.
        """
        running = running_tokens_per_dp_rank
        if not graphable or not any(sync.prefill_across_dp):
            return 0
        group = region_graph.TokenGraph.bucket(int(running.max()), "prefill")
        if group is None:
            return 0
        running.fill(group)
        return group

    @staticmethod
    def _running_tokens(
        *,
        is_prefill: bool,
        rectangular: bool,
        running_bs: int,
        scheduled_tokens: int,
        running_tokens_per_dp_rank,
        packed_decode: bool,
        max_seqlen_q: int,
    ) -> tuple[int, bool]:
        """``(running_tokens, recorded)``: the decode's width, and whether a
        decode token graph is recorded at it (`TokenGraph.captured_sizes`).

        `pad_for_all_gather` asserts the first equals the rows the tensor really
        has, so it is not "the biggest count anyone reported": it is what THIS
        forward will produce.

        ``rectangular`` asks whether this rank's height is the ladder rectangle
        ``running_bs * max_seqlen_q``, NOT whether the group shares one height.
        The two came apart with ATOM_DP_RAGGED_DECODE: a ragged decode runs its
        OWN rung of the shared ladder, so its height is still the rectangle --
        and has to be, since that is the shape its graph was captured at --
        while the group's heights differ.
        """
        if not rectangular or is_prefill:
            # The varlen gather sends each rank its own count, and a prompt is
            # ragged, so no product recovers it: this rank's own count is the
            # whole answer -- its scheduled tokens, or with none the running
            # tokens `sync_dp_metadata` gave it, which is the table's minimum.
            return scheduled_tokens or int(running_tokens_per_dp_rank.min()), False

        # The batch was rounded onto the ladder AFTER the sync, so this runs rows
        # no rank reported; group-agreed all the same, both factors having come
        # out of the reduction.
        q = max_seqlen_q
        running_tokens = running_bs * q
        captured = region_graph.TokenGraph.captured_sizes("decode")
        if not captured:
            return running_tokens, False
        if not packed_decode:
            # One row per (seq, query), which every per-token buffer spans and
            # `slot_mapping[i * q + j]` addresses through. Anything under the
            # product would leave rows of it unwritten.
            return running_tokens, running_tokens in captured

        # Marker-driven layout: the rows are one flat run, so the width is the
        # smallest recorded one that holds it, not a product -- q-divisible
        # because the per-seq structures tile the run at that stride. Every rank
        # is decoding here, so every rank's count is a decode count and the
        # table's maximum is the group's run.
        run = int(running_tokens_per_dp_rank.max())
        recorded = region_graph.TokenGraph.bucket(run, "decode", multiple_of=q)
        if recorded is None:
            # Nothing recorded holds the run, so forward it eagerly rather than
            # claim a graph nobody made at this width.
            return max(run, running_tokens), False
        return recorded, True

    def assert_shape_contract(
        self,
        input_ids: "torch.Tensor",
        attn_metadata: "AttentionMetaData",
    ) -> None:
        """Tie what the builder published to what this step settled.

        Covers the PADDED step, which is the only one that can be wrong: a
        width is either both units' or neither's, and every way they have come
        apart -- a builder on a stale batch, a per-seq array widened while the
        per-token ones were not -- shows up as one of the equalities below. The
        version that skipped whenever ``running_bs != scheduled_bs`` exempted
        exactly that case, so a mismatch reached the model and surfaced as lost
        accuracy rather than as a failure here.

        Shapes only, never values: reading a device tensor's contents on this
        path is a D2H sync per step.

        Prefill is still out. Its rows are the prompt's, so no product of a
        batch and a query length describes them, and its per-seq tail is padded
        for a following draft pass rather than for anything this step runs.
        """
        if self.is_prefill or input_ids is None or attn_metadata is None:
            return

        def _rows(name):
            t = getattr(attn_metadata, name, None)
            return None if t is None else int(t.shape[0])

        # `input_ids` is the scheduled prefix at the runner boundary. Uniform
        # decode exposes `running_tokens` to the model in both eager and graph
        # execution; a mixed prefill/decode step keeps its local token count.
        assert input_ids.shape[0] == self.scheduled_tokens, (
            f"input_ids length {input_ids.shape[0]} != scheduled_tokens="
            f"{self.scheduled_tokens} ({self})"
        )
        assert self.scheduled_tokens <= self.running_tokens, (
            f"running_tokens={self.running_tokens} is below the rows this rank "
            f"scheduled ({self.scheduled_tokens}) ({self})"
        )
        # Per-token: sized by `running_tokens`, the height everything per-row runs.
        slot_rows = _rows("slot_mapping")
        assert slot_rows in (None, self.running_tokens), (
            f"slot_mapping length {slot_rows} != running_tokens="
            f"{self.running_tokens} ({self}); the builder used another width"
        )
        # Per-sequence: sized by `running_bs`. `cu_seqlens_q` carries the extra
        # boundary entry; the state slots are V4's and absent elsewhere.
        cu_rows = _rows("cu_seqlens_q")
        assert cu_rows in (None, self.running_bs + 1), (
            f"cu_seqlens_q length {cu_rows} != running_bs+1="
            f"{self.running_bs + 1} ({self})"
        )
        slot_out_rows = _rows("state_slot_out")
        assert slot_out_rows in (None, self.running_bs), (
            f"state_slot_out length {slot_out_rows} != running_bs="
            f"{self.running_bs} ({self})"
        )
        # No rectangle assertion: `_running_tokens` deliberately returns a
        # height ABOVE `running_bs * max_seqlen_q` when nothing recorded holds
        # the run.


def running_tokens_from_bs(bs: int, *, is_prefill: bool, attn_metadata) -> int:
    """``running_tokens`` for a BRIDGE that only knows a request count.

    Native ATOM never calls this -- it reads `ForwardMode.running_tokens`. A
    plugin bridge has no ForwardMode, so it reconstructs the rectangle here and
    nowhere else.

    Prefill returns the count verbatim, which is NOT a height: prompt lengths
    are ragged, so no multiplier recovers one, and a number below the real
    height just leaves the batch unpadded -- correct there, since a prefill
    all_gather is variable-length.
    """
    if is_prefill or attn_metadata is None:
        return bs
    return bs * int(attn_metadata.max_seqlen_q)


@dataclass
class Context:
    # This context is used to store the basic context of the forward.
    positions: torch.Tensor
    is_prefill: bool = False
    is_dummy_run: bool = False
    # What this rank was handed. Duplicated from `forward_mode` because a
    # capture context has none; `scheduled_tokens` counts this rank's real rows.
    scheduled_bs: int = 0
    scheduled_tokens: int = 0
    # The step's DP-unified padded shape. `running_bs` counts SEQUENCES (graph
    # identity, the draft's pad width), `running_tokens` the hidden_states rows
    # MoE pads to. Both stored, because the ratio is not always max_seqlen_q --
    # a DSpark ragged step runs a packed width no rectangular bs*q recovers.
    running_bs: int = 0
    running_tokens: int = 0
    is_draft: bool = False
    # Every rank of the group is decoding, so `running_tokens` above is the
    # group's number and not this rank's own. That is what picks MoE's
    # fixed-size all_gather over the variable-length one, and so what makes a
    # captured graph usable at all. One meaning, deliberately: it once also
    # stood for "dp-attention is off", and readers needing the strong claim --
    # `_can_use_dp_sharded_head` above all -- silently got the weak one.
    running_tokens_are_unified: bool = True
    # `running_tokens` for every rank, unreduced, as Python ints
    # (`set_forward_context`'s table); this rank's entry IS `running_tokens`.
    # Consumers reduce it, because they want different reductions: padding
    # each rank up to the group is a MAX, an all2all's receive width holds what
    # every rank sent and is a SUM. None on a TBO ubatch whose counts were not
    # exchanged.
    running_tokens_across_dp: tuple[int, ...] | None = None
    # The step's whole shape decision. Set by `prepare_model` via
    # `ForwardMode.decide`; None only on a capture context, which declares its
    # shape rather than reading one.
    forward_mode: ForwardMode | None = None
    # Optional flat token ids for the current forward. Read by callbacks
    # invoked inside Dynamo-opaque custom ops (e.g. V4 MoE hash routing)
    # that need the token ids but cannot receive them as a function arg
    # (the op signature is fixed by the consumer's plugin contract).
    input_ids: torch.Tensor | None = None
    # Where this TBO micro-batch's running tokens start with the step's laid
    # end to end, none overlapping (`UBatchSlice.token_slice`); 0 outside one.
    # Whole-forward scratch is addressed here. Read per-thread (the context is
    # thread-local).
    ubatch_token_offset: int = 0
    # A split decode micro-batch's tokens at their packed positions in the
    # step (`decode_ubatch_token_order`); None otherwise, where its tokens are
    # the step's from `ubatch_token_offset` on.
    ubatch_token_order: torch.Tensor | None = None
    # This pass's rows are this rank's 1/pcp shard of the tokens: round-robin
    # under PCP, a contiguous range under SP. Set where the split is made;
    # FusedMoE reads it to gather its routed rows across the PCP group
    # (`ATOM_PCP_MOE_MERGE`, or SP).
    pcp_split: bool = False
    # The step's rows, set where the forward runs a shard of them (SP): the
    # token-graph bucket a recording is listed under (`TokenGraph.captured_sizes`).
    step_rows: int = 0
    # Whether this step's TARGET forward row-split, fixed by ModelRunner right
    # after it. Unlike `pcp_split` it survives drafting, which clears that per
    # pass; the drafter's aux gather and draft prefill split read this one.
    target_pcp_split: bool = False
    # `scheduled_tokens` on the device (`[1]` int32), an entry of the step's
    # `forward_vars["batch_info"]` read in place, so a replay reads its own
    # step whatever shape it was recorded at. A draft re-points it with
    # `scheduled_tokens` (`Drafter._publish_draft_shape`).
    scheduled_tokens_gpu: torch.Tensor | None = None

    # Optional speculative-decoding inputs staged alongside the target
    # forward's other host-to-device copies. Keeping these on the per-forward
    # context avoids launching pinned-buffer H2Ds later from postprocess.
    draft_anchor_overrides: torch.Tensor | None = None

    def __init__(
        self,
        positions: torch.Tensor,
        is_prefill: bool = False,
        is_dummy_run: bool = False,
        scheduled_bs: int = 0,
        scheduled_tokens: int = 0,
        running_bs: int = 0,
        running_tokens: int = 0,
        is_draft: bool = False,
        running_tokens_are_unified: bool = True,
        running_tokens_across_dp: tuple[int, ...] | None = None,
        forward_mode: ForwardMode | None = None,
        input_ids: torch.Tensor | None = None,
        ubatch_token_offset: int = 0,
        ubatch_token_order: torch.Tensor | None = None,
        draft_anchor_overrides: torch.Tensor | None = None,
        pcp_split: bool = False,
        target_pcp_split: bool = False,
        scheduled_tokens_gpu: torch.Tensor | None = None,
    ):
        self.positions = positions
        self.is_prefill = is_prefill
        self.is_dummy_run = is_dummy_run
        self.scheduled_bs = scheduled_bs
        self.scheduled_tokens = scheduled_tokens
        self.running_bs = running_bs
        self.running_tokens = running_tokens
        self.is_draft = is_draft
        self.running_tokens_are_unified = running_tokens_are_unified
        self.running_tokens_across_dp = running_tokens_across_dp
        self.forward_mode = forward_mode
        self.input_ids = input_ids
        self.ubatch_token_offset = ubatch_token_offset
        self.ubatch_token_order = ubatch_token_order
        self.draft_anchor_overrides = draft_anchor_overrides
        self.pcp_split = pcp_split
        self.target_pcp_split = target_pcp_split
        self.scheduled_tokens_gpu = scheduled_tokens_gpu


@dataclass
class AttentionMetaData:
    """Attention metadata for prefill and decode batched together."""

    is_mixed = False

    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    min_seqlen_q: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    dropout_p: float = 0.0
    # True for standard causal attention; False only for DSpark's bidirectional
    # draft block. The MLA asm decode kernel selects a different .co by this flag.
    causal: bool = True
    # The MLA KV format's per-step metadata when it is not the FP8 pool's
    # (`Nvfp4Step` under `--kv-cache-dtype nvfp4`).
    kv_format_step: object | None = None

    state: AttnState = AttnState.PREFILL_NATIVE
    """One of `DECODE / PREFILL_NATIVE / PREFILL_PREFIX` — controls which
    kv-indices buffers downstream forward branches read. Default is
    `PREFILL_NATIVE`; every `prepare_*` path overrides explicitly.
    Backends that don't need the NATIVE/PREFIX distinction can treat
    `any PREFILL_*` as prefill. See ``AttnState`` for full semantics."""

    kv_indptr: torch.Tensor | None = None
    kv_indices: torch.Tensor | None = None
    qo_indptr: torch.Tensor | None = None
    kv_last_page_lens: torch.Tensor | None = None
    cu_seqlen_ks: torch.Tensor | None = None
    cu_seqlen_ke: torch.Tensor | None = None
    sparse_kv_indptr: torch.Tensor | None = None
    # Last-page lens for sparse (DSA) attention: all 1s, one per query token in
    # prefill/MTP-verify and per seq in decode. Separate from kv_last_page_lens
    # (the dense per-seq buffer) so the two never clobber each other.
    sparse_kv_last_page_lens: torch.Tensor | None = None
    # Per-rank KV length of each query token's causal window, for the sparse
    # DSA + DCP indexer: MTP verify gives each draft position its own window.
    # The padded running-width buffer is shared by eager, graph and TBO paths.
    dcp_local_context_lens: torch.Tensor | None = None
    # Where this forward's sparse (DSA) selection lives: the selected KV slots
    # at `sparse_kv_indptr`, and under DCP decode or a "q" DCP prefill each
    # query token's compacted offsets and owned counts (a "kv" step writes
    # gathered-KV rows at `sparse_kv_indptr` and uses neither). The indexer
    # writes them and every sparse MLA layer reads them, a layer reusing an
    # earlier layer's selection (IndexShare) included, so a forward's share is
    # never another's.
    sparse_kv_indices: torch.Tensor | None = None
    dcp_sparse_kv_indptr: torch.Tensor | None = None
    dcp_owned_counts: torch.Tensor | None = None
    # Recorded when a "q" prefill's indexer writes the three above on a side
    # stream; the layer's sparse MLA waits on it and clears it.
    index_exchange_done: torch.cuda.Event | None = None
    # A DCP sparse prefill taking the "kv" transport: the step's gathered-KV
    # layout; None takes "q".
    dcp_sparse_prefill_kv: "DcpSparsePrefillKV | None" = None
    # Whether this prefill runs sparse (DSA) MLA, decided once a step by the
    # attention builder: the indexer, MLA and PCP all follow it.
    run_sparse: bool = False
    # The step's index query rows as `score_topk` scores them, published once
    # a step by the attention builder for every indexer layer.
    index_rows: "IndexRows | None" = None
    # The same rows for a pooled indexer's MTP layer, whose positions run one
    # behind the step's, so its rows close their pools a token later.
    mtp_index_rows: "IndexRows | None" = None
    # Block-table row per query token, for an indexer that reads its keys a
    # query row at a time (DCP decode, a pooled indexer's verify). Aliases
    # block_tables at one query per sequence.
    # Every producer that rewrites block_tables must rewrite this too: a stale
    # one has the right length and the wrong rows.
    token_block_tables: torch.Tensor | None = None

    work_meta_data: torch.Tensor | None = None
    work_indptr: torch.Tensor | None = None
    work_info_set: torch.Tensor | None = None
    reduce_indptr: torch.Tensor | None = None
    reduce_final_map: torch.Tensor | None = None
    reduce_partial_map: torch.Tensor | None = None
    # The step's native whole-row sparse DCP decode or verify template:
    # (rows, heads, dtype_q, dtype_kv, fallback work buffers), else None.
    sparse_dcp_decode_plan: tuple | None = None

    # The model's decode round's share of this step (`RoundService`): set once
    # by the attention builder; the builder, its cache, Engram staging, the
    # DSpark proposer and the model's forward read it.
    served_by_round: RoundService = RoundService.NONE

    # for prefix cache
    has_cached: bool = False
    total_kv: int | None = None
    num_cached_tokens: torch.Tensor | None = None
    seq_starts: torch.Tensor | None = None

    # A TBO step's micro-batches' metadata, one per `ForwardMode.ubatch_slices`
    # slice, built with the step's (`finish_ubatch_decode` /
    # `finish_ubatch_prefill`). None when the step does not split.
    ubatches: "list[AttentionMetaData] | None" = None
    # A split decode's packed tokens in its micro-batches' order
    # (`decode_ubatch_token_order`), which the TBO wrapper gathers its inputs
    # by and scatters its outputs back through; None otherwise.
    ubatch_token_order: torch.Tensor | None = None
    # A decode micro-batch's own scheduled tokens on the device (`[1]`
    # int32); None on a step's metadata and a prefill micro-batch's.
    scheduled_tokens_gpu: torch.Tensor | None = None

    def __init__(
        self,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int = 0,
        max_seqlen_k: int = 0,
        min_seqlen_q: int = 0,
        slot_mapping: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        causal: bool = True,
        state: AttnState = AttnState.PREFILL_NATIVE,
        kv_indptr: torch.Tensor | None = None,
        kv_indices: torch.Tensor | None = None,
        qo_indptr: torch.Tensor | None = None,
        kv_last_page_lens: torch.Tensor | None = None,
        cu_seqlen_ks: torch.Tensor | None = None,
        cu_seqlen_ke: torch.Tensor | None = None,
        sparse_kv_indptr: torch.Tensor | None = None,
        sparse_kv_last_page_lens: torch.Tensor | None = None,
        dcp_local_context_lens: torch.Tensor | None = None,
        work_meta_data: torch.Tensor | None = None,
        work_indptr: torch.Tensor | None = None,
        work_info_set: torch.Tensor | None = None,
        reduce_indptr: torch.Tensor | None = None,
        reduce_final_map: torch.Tensor | None = None,
        reduce_partial_map: torch.Tensor | None = None,
        sparse_cu_seqlens_q: torch.Tensor | None = None,
        batch_id_per_q_token: torch.Tensor | None = None,
        batch_id_per_k_token: torch.Tensor | None = None,
        has_cached: bool = False,
        total_kv: int | None = None,
        num_cached_tokens: torch.Tensor | None = None,
        seq_starts: torch.Tensor | None = None,
        sparse_dcp_decode_plan: tuple | None = None,
    ):
        self.has_cached = has_cached
        self.total_kv = total_kv
        self.num_cached_tokens = num_cached_tokens
        self.seq_starts = seq_starts
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_k = cu_seqlens_k
        self.max_seqlen_q = max_seqlen_q
        self.max_seqlen_k = max_seqlen_k
        self.min_seqlen_q = min_seqlen_q
        self.slot_mapping = slot_mapping
        self.context_lens = context_lens
        self.block_tables = block_tables
        self.dropout_p = dropout_p
        self.causal = causal
        self.state = state
        self.kv_indptr = kv_indptr
        self.kv_indices = kv_indices
        self.qo_indptr = qo_indptr
        self.kv_last_page_lens = kv_last_page_lens
        self.cu_seqlen_ks = cu_seqlen_ks
        self.cu_seqlen_ke = cu_seqlen_ke
        self.sparse_kv_indptr = sparse_kv_indptr
        self.sparse_kv_last_page_lens = sparse_kv_last_page_lens
        self.dcp_local_context_lens = dcp_local_context_lens
        self.work_meta_data = work_meta_data
        self.work_indptr = work_indptr
        self.work_info_set = work_info_set
        self.reduce_indptr = reduce_indptr
        self.reduce_final_map = reduce_final_map
        self.reduce_partial_map = reduce_partial_map
        self.sparse_dcp_decode_plan = sparse_dcp_decode_plan
        self.sparse_cu_seqlens_q = sparse_cu_seqlens_q
        self.batch_id_per_q_token = batch_id_per_q_token
        # [total_kv] int32 — the KV-axis twin, over the gathered cached+new KV.
        # Layer-invariant, so the prefill builder makes it once per fwd.
        self.batch_id_per_k_token = batch_id_per_k_token


def get_published_dcp_local_context_lens(
    attn_metadata: AttentionMetaData, num_rows: int
) -> torch.Tensor | None:
    """Return the valid prefix of a published sparse-DCP local-length buffer.

    Metadata is allocated at the engine's padded running width while TR_HYBRID
    eager execution may score only the scheduled rows. The real requests are
    always the prefix and the producer zero-fills the padded tail.
    """
    local_ctx = attn_metadata.dcp_local_context_lens
    if local_ctx is None or local_ctx.shape[0] < num_rows:
        return None
    if local_ctx.shape[0] == num_rows:
        return local_ctx
    return local_ctx[:num_rows]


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

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None


@dataclass(frozen=True)
class DPStage:
    """MoE layers a forward runs on other rows than its step: every DP rank's
    token count for them and the `DPMetadata` the variable-length gather
    reads while they run (`ForwardContext.use_dp_stage`)."""

    tokens_across_dp: tuple[int, ...]
    local_tokens: int
    dp_metadata: DPMetadata

    @classmethod
    def make(cls, parallel_config, tokens_across_dp) -> "DPStage":
        tokens = tuple(int(n) for n in tokens_across_dp)
        return cls(
            tokens,
            tokens[parallel_config.data_parallel_rank],
            DPMetadata(np.array(tokens, dtype=np.int32)),
        )


def request_bucket(running_bs: int, max_seqlen_q: int) -> tuple[int, int]:
    """A request bucket (`ReqGraph`): the requests a step runs, and the draft
    tokens each verifies -- its query rows less the one it decodes."""
    return running_bs, max_seqlen_q - 1


@dataclass
class ForwardContext:
    # copy from vllm_config.compilation_config.static_forward_context
    no_compile_layers: dict[int, Any] = field(default_factory=dict)

    attn_metadata: Union["AttentionMetaData", dict[str, "AttentionMetaData"]] | None = (
        None
    )

    kv_cache_data: dict[str, KVCacheTensor] = None

    context: Context | None = None

    dp_metadata: DPMetadata | None = None

    spec_decode_metadata: SpecDecodeMetadata | None = None

    ubatch_slices: list[Any] | None = None

    # Cross-DP MAX of per-ubatch token counts, set by the SGLang plugin's TBO
    # path. Shape: tuple of length N == len(ubatch_slices). None when TBO is
    # not active this step.
    ub_max_tokens_across_dp: tuple | None = None
    # The same counts UNREDUCED: per ubatch, every rank's. The MAX above is one
    # reduction of it and an all2all's receive width wants the SUM, so consumers
    # take their own. Same None conditions as the MAX.
    ub_tokens_across_dp: tuple | None = None

    # Cached current_stream() captured at set_forward_context() time, so
    # downstream code (V4 attention / MoE / metadata builder) doesn't have
    # to query torch.cuda.current_stream() repeatedly during a forward —
    # multiple call sites caching independent Stream handles was widening
    # the hipStream handle pool and complicating reasoning about which
    # logical stream each wait_stream() refers to. CG capture / TBO
    # threads each call set_forward_context() inside their own stream
    # context, so the cached value is correct for the captured graph or
    # active thread.
    main_stream: torch.cuda.Stream | None = None

    # True only while the model forward runs inside a CUDAGraph capture
    # block (model_runner.capture_model loop). Components that gate
    # multi-stream side-launches (V4 main Compressor on alt_stream,
    # indexer.compressor on indexer_stream) check this flag: side-stream
    # work is safe to emit inside a captured graph (graph records the
    # fork-join edges and replay re-uses the same stream layout) but
    # racy in eager mode where launches accumulate across layers and
    # deadlock the hipStream queue. Replay does not re-execute Python
    # forward, so it ignores the flag entirely.
    in_hipgraph: bool = False

    # TR graphs (`atom/utils/region_graph.py`): "record" while the runner
    # records a token bucket, "record_req" while it records a prefill's request
    # bucket (`ModelRunner._record_prefill_req_graphs`), "replay" while a step
    # replays a token bucket, None everywhere else -- a module with no
    # recording for its rows then runs as it always did.
    tr_graph: str | None = None

    def __post_init__(self):
        if not hasattr(self, "no_compile_layers") or self.no_compile_layers is None:
            self.no_compile_layers = {}
        if self.attn_metadata is None:
            self.attn_metadata = {}

    @contextmanager
    def use_dp_stage(self, stage: DPStage | None):
        """Size the DP MoE collectives for ``stage`` while this block runs.

        The variable-length gather reads every rank's count from
        ``dp_metadata`` and this rank's own from ``context.scheduled_tokens``;
        both are switched to the stage's and restored on exit. A no-op for
        None, so a caller outside DP runs unchanged.
        """
        if stage is None:
            yield
            return
        context = self.context
        outer = (
            self.dp_metadata,
            context.scheduled_tokens,
            context.running_tokens_across_dp,
        )
        self.dp_metadata = stage.dp_metadata
        context.scheduled_tokens = stage.local_tokens
        context.running_tokens_across_dp = stage.tokens_across_dp
        try:
            yield
        finally:
            (
                self.dp_metadata,
                context.scheduled_tokens,
                context.running_tokens_across_dp,
            ) = outer

    @contextmanager
    def use_pass_rows(
        self, running_tokens: int, scheduled_tokens_gpu: torch.Tensor | None
    ):
        """Run this block as a pass of its own over other rows than its step's
        -- a decoder over the step's tails: ``running_tokens`` rows, the
        leading ``scheduled_tokens_gpu`` of them real
        (`pass_scheduled_tokens_gpu`). Both are restored on exit."""
        context = self.context
        outer = context.running_tokens, context.scheduled_tokens_gpu
        context.running_tokens = running_tokens
        context.scheduled_tokens_gpu = scheduled_tokens_gpu
        try:
            yield
        finally:
            context.running_tokens, context.scheduled_tokens_gpu = outer


_forward_context: ForwardContext | None = ForwardContext()
_forward_kv_cache_context: ForwardContext | None = ForwardContext()

# Cached once at module import — CUDA availability does not change at
# runtime, so we don't pay torch.cuda.is_available() per set_forward_context().
_CUDA_AVAILABLE: bool = torch.cuda.is_available()


# Thread-local storage for TBO dual-thread execution

_forward_context_local = threading.local()


def get_forward_context() -> ForwardContext:
    """Get the current forward context."""
    # Check thread-local first (used by TBO threads)
    ctx = getattr(_forward_context_local, "ctx", None)
    if ctx is not None:
        return ctx

    assert _forward_context is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context."
    )
    return _forward_context


def pass_scheduled_tokens_gpu(rows: int) -> torch.Tensor | None:
    """`Context.scheduled_tokens_gpu` for a consumer of `rows` rows, or None.
    Only the pass's whole rows (`running_tokens`) are counted by it; rows of
    another pass declare it (`ForwardContext.use_pass_rows`, as a decoder over
    the step's tails does), and any other subset -- a PCP shard -- gets None
    and runs every row, as the MoE sort reads the count as its row count and
    would run past a subset's rows. None too outside an ATOM forward."""
    context = get_forward_context().context
    if context is None or rows != context.running_tokens:
        return None
    return context.scheduled_tokens_gpu


def graph_records_single_stream() -> bool:
    """Whether this forward is in a graph window that ATOM_GRAPH_SIDE_STREAMS
    keeps on one stream. Every side-stream fork a graph can record asks this
    one predicate: the dual-stream MoE and the Engram lookup directly, and
    `side_stream`, the region graph's `forks` and DeepSeek-V4's compressors,
    which fork under a graph only, through `graph_may_fork`.

    The window is the capture loop's whole `in_hipgraph`, its warmup forward
    included, so a warmup forks exactly where its capture does, and any other
    stream capture: a plugin frontend's own graph, whose forward context does
    not say it records.

    HIP replays each recorded branch on a parallel stream of the graph's own,
    bound to one of `GPU_MAX_HW_QUEUES` hardware queues. A branch whose queue
    shares a command processor pipe with the launch stream's queue has its
    every fork and join serialized through that pipe, and runs several times
    slower. Without branches a graph has nothing to bind."""
    if envs.ATOM_GRAPH_SIDE_STREAMS:
        return False
    return get_forward_context().in_hipgraph or torch.cuda.is_current_stream_capturing()


def graph_may_fork() -> bool:
    """Whether this forward is in the capture loop (`in_hipgraph`, its warmup
    forward included) and its graph may record side-stream branches: not where
    ATOM_GRAPH_SIDE_STREAMS keeps it on one stream
    (`graph_records_single_stream`). The forks a graph alone allows ask this:
    `side_stream`, a whole-forward capture's region (`region_graph.forks`) and
    DeepSeek-V4's compressors."""
    return bool(envs.ATOM_GRAPH_SIDE_STREAMS) and get_forward_context().in_hipgraph


@contextmanager
def side_stream(stream: torch.cuda.Stream | None):
    """Issue the block beside the main stream instead of on it.

    Yields `(issuing, joining)`: the stream the block runs on, and the one to
    wait on it afterwards, `None` when nothing forked.

    Forks only inside the capture loop, the one window where a side stream is
    both safe and useful: eager launches pile up across layers with nothing to
    drain them, and a replay runs no Python, inheriting the recorded layout.
    `in_hipgraph` covers that loop's warmup forward too, which matters because
    AITER caches a kernel's scratch per `(device, stream)` and rejects a first
    allocation made during capture. Not where the graph stays on one stream
    (`graph_may_fork`).

    The gate lives here rather than at each caller so that two branches of one
    layer cannot drift into disagreeing about when forking is allowed. A caller
    whose feature is switched off hands `None` and takes the same path, so the
    switch needs no second branch anywhere.
    """
    context = get_forward_context()
    if stream is None or not graph_may_fork():
        yield context.main_stream, None
        return
    stream.wait_stream(context.main_stream)
    with torch.cuda.stream(stream):
        yield stream, context.main_stream


def plugin_graph_is_piecewise() -> bool:
    """Whether the plugin frontend is running the active forward under its
    own PIECEWISE graph. In plugin mode graph capture/replay is owned by the
    frontend, so its forward context is authoritative; native ATOM has no
    such graph. An unavailable context is not one. Replay does not execute
    this Python dispatcher."""
    from atom.plugin import is_vllm

    if not is_vllm():
        return False
    try:
        from vllm.forward_context import (
            get_forward_context as get_vllm_forward_context,
        )
        from vllm.forward_context import (
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return False
        mode = get_vllm_forward_context().cudagraph_runtime_mode
    except (ImportError, AttributeError, AssertionError):
        return False
    return (mode if isinstance(mode, str) else getattr(mode, "name", None)) == (
        "PIECEWISE"
    )


def set_forward_context(
    attn_metadata: AttentionMetaData,
    atom_config: Config,
    context: Context,
    running_tokens_per_dp_rank: np.ndarray,
    spec_decode_metadata: SpecDecodeMetadata | None = None,
    ubatch_slices: list[Any] | None = None,
    in_hipgraph: bool = False,
    ub_max_tokens_across_dp: tuple | None = None,
    ub_tokens_across_dp: tuple | None = None,
) -> None:
    """``running_tokens_per_dp_rank``: the rows every DP rank's forward runs,
    this rank's included (`DPMetadata.gather_running_tokens` when only that
    one is known)."""
    global _forward_context
    dp_metadata = (
        DPMetadata(running_tokens_per_dp_rank)
        if atom_config.parallel_config.data_parallel_size > 1
        else None
    )

    # Mirrored here rather than at each caller: the two going out of step is how
    # an all2all comes to bound its receive buffer by one rank's count.
    context.running_tokens_across_dp = tuple(running_tokens_per_dp_rank.tolist())

    forward_mode = context.forward_mode
    _forward_context = ForwardContext(
        attn_metadata=attn_metadata,
        no_compile_layers=atom_config.compilation_config.static_forward_context,
        kv_cache_data=_forward_kv_cache_context.kv_cache_data,
        context=context,
        dp_metadata=dp_metadata,
        spec_decode_metadata=spec_decode_metadata,
        ubatch_slices=ubatch_slices,
        ub_max_tokens_across_dp=ub_max_tokens_across_dp,
        ub_tokens_across_dp=ub_tokens_across_dp,
        main_stream=(torch.cuda.current_stream() if _CUDA_AVAILABLE else None),
        in_hipgraph=in_hipgraph,
        tr_graph=(
            "replay" if forward_mode is not None and forward_mode.token_graph else None
        ),
    )  # _forward_context.attn_metadata = attn_metadata
    # _forward_context.no_compile_layers = atom_config.compilation_config.static_forward_context
    # _forward_context = ForwardContext(no_compile_layers=atom_config.compilation_config.static_forward_context, attn_metadata=attn_metadata)


def reset_forward_context() -> None:
    global _forward_context
    _forward_context = ForwardContext()


# ---------------------------------------------------------------------------
# KV Connector global instances (lazy initialization)
# ---------------------------------------------------------------------------

_logger = logging.getLogger("atom")

_global_kvconnector: Any | None = None
_global_kvconnector_scheduler: Any | None = None


def get_kvconnector(role: str = "worker", config: Config | None = None) -> Any:
    """Get or lazily initialize the global KV connector instance.

    The connector is role-dependent:
      - ``"worker"``: Returns a :class:`KVConnectorBase` (worker-side, per TP rank).
      - ``"scheduler"``: Returns a :class:`KVConnectorSchedulerBase` (scheduler-side).

    The concrete backend is selected by :class:`KVConnectorFactory` based on
    ``config.kv_transfer_config["kv_connector"]`` (default: ``"moriio"``).

    Args:
        role: Either ``"worker"`` or ``"scheduler"``.
        config: Engine config; required on first call to trigger initialization.

    Returns:
        The KV connector instance, or ``None`` if KV transfer is not configured.
    """
    global _global_kvconnector, _global_kvconnector_scheduler

    if not (hasattr(config, "kv_transfer_config") and config.kv_transfer_config):
        return _global_kvconnector

    if role == "worker":
        from aiter.dist.parallel_state import get_tp_group

        try:
            tp_rank = get_tp_group().rank_in_group
        except Exception:  # noqa: BLE001 -- logged; any failure means "no group"
            _logger.warning(
                "get_tp_group() failed (dist not initialized?), returning None"
            )
            return None

        if _global_kvconnector is None:
            from atom.kv_transfer.disaggregation import KVConnectorFactory

            _global_kvconnector = KVConnectorFactory.create_connector(
                config, role="worker"
            )
            _logger.debug("Initialized global KVConnector at tp_rank %d", tp_rank)

    elif role == "scheduler":
        from atom.kv_transfer.disaggregation import KVConnectorFactory

        _global_kvconnector_scheduler = KVConnectorFactory.create_connector(
            config, role="scheduler"
        )
        _logger.debug("Initialized global KVConnectorScheduler")
        return _global_kvconnector_scheduler

    else:
        raise ValueError(f"Unknown KV connector role: {role!r}")

    return _global_kvconnector


def set_kv_cache_data(
    kv_cache_data: dict[int, KVCacheTensor],
    config: Config | None = None,
    transfer_tensors: Any = None,
    num_blocks: int | None = None,
) -> None:
    """Register KV cache data globally and with the KV connector if enabled.

    ``num_blocks`` is the scheduler-visible KV block count (the ID space used
    by request block tables). The offload connector needs it to byte-slice
    MLA's token-major latent cache, where tensor.shape[0] is the page-size-1
    physical row count rather than the scheduler block count.
    """
    if hasattr(config, "kv_transfer_config") and config.kv_transfer_config:
        connector = get_kvconnector(config=config)
        if connector is not None:
            connector.register_kv_caches(
                kv_cache_data, transfer_tensors, num_blocks=num_blocks
            )

    _forward_kv_cache_context.kv_cache_data = kv_cache_data
