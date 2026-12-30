# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The plan by which a MiniMax-M3 prefill step launches aiter's index block scorer
(ATOM_MINIMAX_M3_SCORE_PLAN).

The scorer's own grid is as long as the step's longest request both ways: the 256-row
tiles of the request with the most new tokens, by requests x index heads, by the chunks
of the longest context. Where the requests differ in length most of its workgroups have
nothing to score, and start all the same. aiter's `index_score_prefill_plan` lists the
others from each request's own lengths, which the host has when it builds the step's
metadata. So a step has one plan, and every layer that runs all of its rows launches by
it.

`scorer_takes` is the rule by which a step is that scorer's, here for the plan and in
`index_topk` for the launch.
"""

import inspect
import logging

from atom.config import M3_V4G_INDEX_DTYPE
from atom.model_ops import ext_kernels
from atom.utils import envs

logger = logging.getLogger("atom")


def scorer_takes(longest: int, rows: int) -> bool:
    """Whether aiter's FlyDSL prefill scorer is for a step of ``rows`` rows, ``longest``
    of them its longest request's: that request has
    ``ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS``, or all together
    ``ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS`` (0: off)."""
    step_rows = envs.ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS
    return longest >= envs.ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS or 0 < step_rows <= rows


def score_planner(index_cache_dtype: str | None, num_idx_heads: int, device):
    """``plan(new_tokens, seq_lens)``: the plan of a prefill step whose request i
    forwards the last ``new_tokens[i]`` of its ``seq_lens[i]`` tokens (host arrays), or
    None where the scorer is to run on its grid. Without the switch, or where nothing
    could use a plan, None in the function's place. Asked once, when the attention
    metadata builder is made; the start log has the answer."""
    name = "ATOM_MINIMAX_M3_SCORE_PLAN"
    if not envs.ATOM_MINIMAX_M3_SCORE_PLAN:
        return None
    if index_cache_dtype != M3_V4G_INDEX_DTYPE:
        why = f"the index cache is {index_cache_dtype}, not {M3_V4G_INDEX_DTYPE}"
    elif not envs.ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL:
        why = "ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL is off"
    else:
        try:
            # The scorer's own module (`_flydsl_prefill_scorer`): no other's takes the plan.
            index_score_prefill_plan = ext_kernels.aiter(
                "ops.flydsl.index_score_prefill"
            ).index_score_prefill_plan
        except (ImportError, AttributeError):
            why = "this aiter has no index_score_prefill_plan"
        else:
            # Workgroups of 128 rows where they are the faster, short steps mostly; an
            # aiter that does not know the argument has them of 256.
            tiles = {}
            if (
                envs.ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS > 0
                and "short_tiles"
                in inspect.signature(index_score_prefill_plan).parameters
            ):
                tiles["short_tiles"] = True

            def plan(new_tokens, seq_lens):
                # Else the step is the Triton scorer's.
                if not scorer_takes(new_tokens.max(), new_tokens.sum()):
                    return None
                return index_score_prefill_plan(
                    new_tokens, seq_lens, num_idx_heads, device, **tiles
                )

            logger.info(
                f"{name} armed: the index scorer launches each prefill step by a plan "
                "of its requests; aiter's fused scorer + top-16 has none"
            )
            return plan
    logger.info(f"{name} declined: the index scorer keeps its grid, {why}")
    return None
