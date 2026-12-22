# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter's FlyDSL GDN prefill front: conv, SiLU, split and q/k L2 norm in one launch.

The caller decides per layer whether to run it and gives every layer of an
eager extend batch the same `FrontSchedule`; the first layer aiter accepts
builds the conv schedule and the batch's other layers reuse it.
Slot values remain the allocator's contract: unique live destinations, no
destination aliasing another sequence's source, shared read-only sources
permitted. No per-layer host synchronization.
"""

import functools
import logging

from aiter.ops.flydsl.gdn_prefill import (
    CHUNK_TOKENS,
    flydsl_gdn_prefill_front,
    gdn_prefill_front_supported,
)
from aiter.ops.prefill_batch_metadata import build_causal_conv_prefill_metadata

logger = logging.getLogger(__name__)


@functools.cache
def _log_once(level, message):
    logger.log(level, message)


class FrontSchedule:
    """One eager batch's host lengths, and the conv schedule built from them."""

    def __init__(self, query_start_loc, lengths):
        self.query_start_loc = query_start_loc
        self.lengths = lengths

    @functools.cached_property
    def metadata(self):
        return build_causal_conv_prefill_metadata(
            self.lengths,
            query_start_loc=self.query_start_loc,
            block_sizes=(CHUNK_TOKENS,),
        )


def try_prefill_front(
    qkv,
    weight,
    conv_state,
    write_slots,
    read_slots,
    has_initial_state,
    query_start_loc,
    num_k_heads,
    num_v_heads,
    schedule,
):
    """Return 2-D q/k/v with normalized q/k, or None when aiter rejects the layer.

    An admitted launch failure propagates: the kernel may already have updated
    the state, so retrying the Triton conv would apply the step twice.
    """
    if not gdn_prefill_front_supported(
        qkv, weight, conv_state, num_k_heads, num_v_heads, qkvz_layout="flat"
    ):
        _log_once(
            logging.WARNING,
            "aiter's FlyDSL GDN prefill front does not support this layer (arch, "
            "heads or tensors); ATOM_ENABLE_GDN_PREFILL_FRONT keeps the Triton conv",
        )
        return None
    q, k, v = flydsl_gdn_prefill_front(
        qkv,
        weight,
        conv_state,
        write_slots,
        has_initial_state,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        metadata=schedule.metadata,
        qkvz_layout="flat",
        cache_indices_in=read_slots,
    )
    _log_once(logging.INFO, "GDN prefill: using aiter's FlyDSL prefill front")
    tokens = qkv.shape[0]
    return q.view(tokens, -1), k.view(tokens, -1), v.view(tokens, -1)
