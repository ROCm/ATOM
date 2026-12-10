# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU-only decode admission of a V4.1 mono route: the mono layers'
(``dispatch.MonoDecodeModel``) and the standalone indexer's around the native
layers (``indexer_dispatch.MonoIndexerModel``)."""

from atom.utils.forward_context import get_forward_context


def step_supported(rows: int, max_rows: int, *, dp: int = 1, embeds=False) -> bool:
    """Is this forward a decode step of ``rows`` rows, up to ``max_rows``
    (``embeds``: its input embeddings given, not its ids: no)? Its width, not
    the scheduled request count: a captured graph's width is the one its
    replays run, while the scheduled count differs from replay to replay.

    ``dp``: the DP attention ranks one route spans. The mono layers' MoE spans
    every rank (``dp`` the plan's): a step is theirs on every rank or on none,
    only when no rank prefills (``running_tokens_are_unified``, agreed across
    DP); then every rank's width is the agreed ``running_tokens``, and an idle
    rank's step, requests or none, is a decode as well. A rank's standalone
    indexer is its own (``dp`` 1): its step is judged on this rank alone."""
    if embeds or not 0 < rows <= max_rows:
        return False
    fwd = get_forward_context()
    if fwd.context is None or fwd.context.is_prefill or fwd.ubatch_slices is not None:
        return False
    if dp > 1 and not fwd.context.running_tokens_are_unified:
        return False
    md = fwd.attn_metadata
    step = getattr(md, "step", None)
    if step is None or getattr(md, "image_mask", None) is not None:
        return False
    return step.decode and step.running_tokens == rows
