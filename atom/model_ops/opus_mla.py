# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MTP decode on aiter's opus flat-row MLA kernel (``ATOM_OPUS_MLA``): the
target's, and an MTP drafter's first step where its KV matches the target's
(:meth:`OpusMlaPlan.serves`).

``aiter.ops.opus.mla_flat.OpusMlaFlatDecode`` runs a decode step off a plan the
host builds from the step's ``kv_indptr``: one stage-1 launch over every
workgroup, then a bf16 merge. The plan and partial buffers keep their
addresses, so a CUDA graph recorded around the call replays with each later
step's plan.

The metadata builder owns the rank's decoder (:func:`build`, at construction)
and decides which decode buckets run it (:meth:`OpusMla.takes`, the same answer
at graph capture and on every step). A step of such a bucket publishes its plan
in ``finish_decode`` and hangs it on ``attn_metadata.opus_plan``;
``MLAAttention._forward_decode`` runs the plan it finds there (:func:`decode`)
and ``mla_decode_fwd`` otherwise.

What the kernel can run and where it is the faster one are aiter's
(``unsupported_reason``, ``min_batch``); this module adds what only ATOM
knows: the backend, the cache layout and the width a layer decodes at.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from aiter.ops.opus.mla_flat import (
    OpusMlaFlatDecode,
    min_batch,
    unsupported_reason,
)

logger = logging.getLogger("atom")


def unusable_reason(
    *,
    kv_dtype: torch.dtype,
    page_size: int,
    sparse: bool,
    triton: bool,
    kv_shuffled: bool,
    dcp_gathered: bool,
    num_heads: int,
    cp_world_size: int,
    max_bs: int,
    max_q_len: int,
    kv_bytes: int = 0,
    kv_format: str | None = None,
) -> str | None:
    """Why no decode bucket of up to ``max_bs`` requests and ``max_q_len``
    query tokens on this rank runs the kernel, or None. The KV cache itself
    (its row width and size) is checked once it exists (:meth:`OpusMla.check_kv`).

    ``dcp_gathered``: under DCP, whether the builder plans decode at the
    gathered head width a target layer decodes at (it does where aiter has a
    persistent kernel at that width; elsewhere its width is the rank's own).
    ``kv_bytes``: the most a layer's KV cache can reach on this rank.
    ``kv_format``: the MLA cache's page format where it is not the packed
    latent row (``Config.mla_kv_format``), whose ``kv_cache_dtype`` still
    reads FP8.
    """
    if kv_format is not None:
        return f"an {kv_format} MLA KV cache (--kv-cache-dtype {kv_format})"
    if kv_shuffled:
        return "a shuffled KV cache (ATOM_MLA_KV_SHUFFLED)"
    if triton:
        return "the Triton MLA backend (ATOM_USE_TRITON_MLA)"
    if sparse:
        return "sparse (DSA) attention"
    if not dcp_gathered:
        return "a DCP decode with no persistent kernel at the gathered head width"
    if max_q_len < 2:
        return "no speculative decoding (one query token a request)"
    why = unsupported_reason(
        num_heads,
        max_q_len,
        kv_dtype=kv_dtype,
        page_size=page_size,
        kv_bytes=kv_bytes,
    )
    if why is not None:
        return why
    least = min_batch(num_heads, max_q_len, cp_world_size)
    if least is None or least > max_bs:
        return (
            f"{num_heads} heads at {max_q_len} query tokens under DCP "
            f"{cp_world_size}, batches up to {max_bs}: aiter keeps "
            "mla_decode_fwd there"
        )
    return None


class OpusMlaPlan:
    """``attn_metadata.opus_plan``: the step's (or a capture's) decode runs the
    plan ``decoder`` last published, built for ``max_q_len`` query tokens a
    request over ``num_heads`` heads."""

    __slots__ = ("decoder", "max_q_len", "num_heads")

    def __init__(self, decoder, num_heads: int, max_q_len: int):
        self.decoder = decoder
        self.num_heads = num_heads
        self.max_q_len = max_q_len

    def serves(
        self, q: torch.Tensor, kv: torch.Tensor, max_q_len: int, causal: bool
    ) -> bool:
        """Whether a layer's decode call is one the plan was built for, on
        tensors the kernel takes.

        A drafter runs on the target's metadata after the target. An MTP
        drafter's step 0 (``EagleProposer._propose``) leaves that metadata as
        it is: the same ``qo_indptr``, ``kv_indptr`` and ``kv_indices``,
        indexing its own layer of the pool, whose KV is written at the
        target's slots. A plan is built from those indptrs alone, so it is the
        drafter's too, unless its KV cache is another dtype
        (``--spec-decode-kv-cache-dtype``) or its layers another width; its
        later steps rewrite the metadata to one token a request, and DSpark's
        draft block makes it non-causal. Host values only, so a graph capture
        and its replays agree.
        """
        return (
            causal
            and max_q_len == self.max_q_len
            and q.shape[1] == self.num_heads
            and unsupported_reason(
                self.num_heads,
                max_q_len,
                kv_dtype=kv.dtype,
                q_dtype=q.dtype,
                kv_dim=kv.shape[-1],
                kv_bytes=kv.numel() * kv.element_size(),
            )
            is None
        )


class OpusMla:
    """One rank's flat-row decode: aiter's decoder, sized for every decode
    bucket of up to ``max_bs`` requests and ``max_q_len`` query tokens, and the
    buckets that run it."""

    def __init__(
        self,
        *,
        num_heads: int,
        cp_world_size: int,
        max_bs: int,
        max_q_len: int,
        device: torch.device,
    ):
        self.num_heads = num_heads
        self.cp_world_size = cp_world_size
        self.max_q_len = max_q_len
        # Set by `check_kv`: the KV pool is allocated after the builder.
        self.kv_checked = False
        self.decoder = OpusMlaFlatDecode(
            max_batch=max_bs,
            device=device,
            max_q_len=max_q_len,
            num_heads=num_heads,
        )

    def takes(self, bs: int, max_q_len: int) -> bool:
        """Whether a decode bucket of ``bs`` running requests of up to
        ``max_q_len`` query tokens runs the kernel. Graph capture and every
        step ask this, so a replayed graph always finds a plan for the kernel
        it recorded. MTP decode only: aiter also takes one token a request at
        wide head counts, a decode ATOM keeps on ``mla_decode_fwd``."""
        least = min_batch(self.num_heads, max_q_len, self.cp_world_size)
        return (
            least is not None
            and least <= bs <= self.decoder.max_batch
            and 2 <= max_q_len <= self.max_q_len
        )

    def check_kv(self, kv: torch.Tensor) -> bool:
        """Whether the kernel can run on a layer's KV cache ``kv`` (its row
        width and size); logs why not."""
        self.kv_checked = True
        why = unsupported_reason(
            self.num_heads,
            self.max_q_len,
            kv_dtype=kv.dtype,
            kv_dim=kv.shape[-1],
            kv_bytes=kv.numel() * kv.element_size(),
        )
        if why is None:
            return True
        logger.info(
            "ATOM_OPUS_MLA: opus MLA decode not used: %s; decode stays on "
            "mla_decode_fwd",
            why,
        )
        return False

    def plan(
        self, kv_indptr: np.ndarray, q_lens: np.ndarray, max_q_len: int
    ) -> OpusMlaPlan:
        """Publish a step's plan from the host rank-local ``kv_indptr`` of its
        scheduled requests and their query lengths ``q_lens``; the copy is
        queued on the current stream."""
        self.decoder.plan(
            kv_indptr,
            # An empty step has no per-request length to read.
            q_lens if len(q_lens) else max_q_len,
            self.num_heads,
            self.cp_world_size,
        )
        return OpusMlaPlan(self.decoder, self.num_heads, max_q_len)

    def capture_plan(self, max_q_len: int) -> OpusMlaPlan:
        """The plan of a graph capture's metadata, built outside the capture:
        an empty one, so neither the warm-up forward nor the recording runs an
        earlier step's plan over the capture's layout. A replay reads its own
        step's."""
        self.decoder.clear()
        return OpusMlaPlan(self.decoder, self.num_heads, max_q_len)


def build(
    *,
    kv_dtype: torch.dtype,
    page_size: int,
    sparse: bool,
    triton: bool,
    kv_shuffled: bool,
    dcp_gathered: bool,
    num_heads: int,
    cp_world_size: int,
    max_bs: int,
    max_q_len: int,
    device: torch.device,
    kv_bytes: int = 0,
    kv_format: str | None = None,
) -> OpusMla | None:
    """This rank's flat-row decode, or None where no decode bucket runs it
    (:func:`unusable_reason`); logs which. A metadata builder calls it once, at
    construction: outside graph capture, and before the KV pool is sized, so
    the decoder's partial buffers are charged to the model and a refusal on
    ``kv_bytes`` (the most a layer's KV can reach) reserves none."""
    why = unusable_reason(
        kv_dtype=kv_dtype,
        page_size=page_size,
        sparse=sparse,
        triton=triton,
        kv_shuffled=kv_shuffled,
        dcp_gathered=dcp_gathered,
        num_heads=num_heads,
        cp_world_size=cp_world_size,
        max_bs=max_bs,
        max_q_len=max_q_len,
        kv_bytes=kv_bytes,
        kv_format=kv_format,
    )
    if why is not None:
        logger.info(
            "ATOM_OPUS_MLA: opus MLA decode not used: %s; decode stays on "
            "mla_decode_fwd",
            why,
        )
        return None
    opus = OpusMla(
        num_heads=num_heads,
        cp_world_size=cp_world_size,
        max_bs=max_bs,
        max_q_len=max_q_len,
        device=device,
    )
    partials = opus.decoder.o_accum
    logger.info(
        "ATOM_OPUS_MLA: opus MLA decode for %d heads under DCP %d, %d query "
        "tokens, batches %d to %d (%d work items, %d MiB of partials)",
        num_heads,
        cp_world_size,
        max_q_len,
        min_batch(num_heads, max_q_len, cp_world_size),
        max_bs,
        opus.decoder.item_cap,
        partials.numel() * partials.element_size() >> 20,
    )
    return opus


def decode(
    plan: OpusMlaPlan,
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    o: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    sm_scale: float,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    g_kv_indptr: torch.Tensor | None,
    cp_world_size: int,
    cp_rank: int,
) -> torch.Tensor:
    """Run the step's plan over the tensors ``mla_decode_fwd`` would take:
    writes the bf16 output into ``o`` and returns the LSE."""
    return plan.decoder(
        q,
        kv_buffer,
        o,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        q_scale,
        kv_scale,
        g_kv_indptr,
        cp_world_size,
        cp_rank,
    )
