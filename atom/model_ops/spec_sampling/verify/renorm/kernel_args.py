# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The renorm's arguments (`top_k_top_p_renorm_from_tile_stats`) by the part
of a CTA that reads them, each table read at that part's start
(`kernargs.stage_args`, `kernargs.read_stage_args`): none held from the
kernel's entry, a slot CTA's and a floor unit's (`pending_floor_helper_ctas`)
kept apart. Every name is one of the renorm kernel's parameters; the chain
launch, whose CTAs count the pending floors and finish them, reads its own
under these names (`RENORM_FINISH_ARGS`)."""

from atom.model_ops.spec_sampling.verify.floor_bin_counts import FilterArgs
from atom.model_ops.spec_sampling.verify.logits import LogitsArgs

#: A slot's token logits (`logits.slot_span_and_logits_base`).
LOGIT_ARGS = ("cu_num_draft_tokens", *LogitsArgs._fields)
#: A slot's logits, sampling, tile statistics and its request's stored q's
#: row base (`renorm_slot`'s head). A pending slot's finish reads none of
#: them: its record holds them.
SLOT_INPUT_ARGS = (
    *LOGIT_ARGS,
    "input_ids",
    "temperatures",
    "tile_max_ptr",
    "tile_argmax_ptr",
    "tile_exp_sum_ptr",
    "q_row_base",
    "draft_token_out",
    "argmax_out",
    "vocab_size",
)
FILTER_ARGS = FilterArgs._fields
#: A sampled slot's floor: its filters and window counts.
FLOOR_ARGS = (*FILTER_ARGS, "counts_ptr")
#: A finish's reads of its floor counts (`pending_floor_helper_ctas`).
FLOOR_BIN_ARGS = (
    "floor_bin_ptr",
    "n_above_ptr",
    "mass_above_ptr",
    "survivor_mass_out",
)
#: A pending slot's finish (`finish_pending_slot`): its record, its max and
#: its floor counts, read in one batch.
PENDING_FINISH_ARGS = ("pending_record", "row_max_out", *FLOOR_BIN_ARGS, "counts_ptr")
#: The slot's own CTA reads its max and record from
#: `pending_floor_queue.store_pending_slot` when it finishes the slot
#: itself in the mono LM head.
PENDING_RECORD_ARGS = ("row_max_out", "pending_record")
#: For a queued slot, the same max and record plus the coarse counts
#: that the floor units update.
PENDING_QUEUE_ARGS = (
    *PENDING_RECORD_ARGS,
    "coarse_count",
    "coarse_mass",
    "coarse_done",
)
#: `_finish`'s outputs, a `RenormedProbs`' fields but ``floor_key`` ..
#: ``draft_token`` in the order `_finish` stores them.
RENORM_OUTPUT_ARGS = (
    "row_max_out",
    "inv_z_f_out",
    "floor_key_out",
    "px_out",
    "qx_out",
    "p_f_on_q_candidates_out",
    "survivor_mass_out",
    "survivor_mass_on_q_candidates_out",
    "q_candidate_count_out",
)
#: A draft slot's stored q as far as `q_candidates.issue_q_candidate_loads` reads
#: it past its request's row base (`SLOT_INPUT_ARGS`').
Q_READ_ARGS = ("q_ids", "q_probs", "q_meta")
#: A pending slot's finish (`finish_pending_slot`): the ids and
#: probabilities its record locates, and p_at.
Q_ARGS = ("q_ids", "q_probs", "p_at_q_candidates_out")
#: A slot CTA's announcement past its renorm
#: (`pending_floor_queue.queue_if_pending_and_signal`).
ANNOUNCE_ARGS = ("sync", "sync_next", "queue", "done")

#: A CTA's floor units' arguments, read at each call of
#: `pending_floor_helper_ctas.run_floor_units`.
HELPER_LOOP_ARGS = ("sync", "queue", "coarse_done", "done")
#: A floor unit's token logits (`slot_span_and_logits_base_from_words`) and
#: their vocab shard stride (`tile_read`).
HELPER_LOGITS_ARGS = (*LOGIT_ARGS, "vocab_shard_stride")
#: A coarse floor unit's arguments.
HELPER_COARSE_ARGS = (
    *HELPER_LOGITS_ARGS,
    "row_max_out",
    "temperatures",
    "coarse_count",
    "coarse_mass",
    "vocab_size",
)
#: A fine floor unit's arguments.
HELPER_FINE_ARGS = (
    *HELPER_COARSE_ARGS,
    "pending_record",
    "survivor_mass_out",
    "floor_bin_ptr",
    "n_above_ptr",
    "mass_above_ptr",
    *FILTER_ARGS,
    "counts_ptr",
    "tile_max_ptr",
)
#: Every renorm argument a helper reads, its finish from its record and
#: floor counts (`finish_pending_slot`) included: the names a chain launch
#: hands its helpers.
RENORM_FINISH_ARGS = tuple(
    dict.fromkeys(
        (
            *PENDING_FINISH_ARGS,
            *RENORM_OUTPUT_ARGS,
            *Q_ARGS,
            *HELPER_LOOP_ARGS,
            *HELPER_FINE_ARGS,
        )
    )
)


def logits_args(staged) -> LogitsArgs:
    """The `LogitsArgs` of a staged table (``staged``: its arguments by
    name)."""
    return LogitsArgs(*(staged[n] for n in LogitsArgs._fields))
