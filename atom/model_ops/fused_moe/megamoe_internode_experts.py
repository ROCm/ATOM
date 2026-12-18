# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER MegaMoEInternode (two-node EP16 fused MoE): the implementation the Mega
method and ``MegaFusedExperts`` run on gfx950 two-node EP16
(``atom.model_ops.moe.mega_impl_for``).

``moe_backend="mega"`` on two-node EP16 replaces dispatch + GEMM1 + activation +
GEMM2 + combine of a SiLU-gated MXFP4 MoE layer with aiter's
``MegaMoEInternode``, which quantizes the bf16 rows itself in the format
``MegaMxfp4MoEMethod.mega_quant(self.moe)`` picks. Its operators live in the
Mega method's instance cache (``cached_mega_instance``) beside MegaMoEV2's, and
it logs the capacity a unified step selects as MegaMoEV2 does
(``log_mega_capacity``). What is its own:

* Capacities. The prefill capacity rounds the scheduler's token budget (the
  same on every rank, as on one node) up to a power of two, between 32 and
  4096; the decode capacities in ``_DECODE_MTPRS`` below it serve the steps
  that fit. A step larger than the prefill capacity runs in chunks. Every rank
  must issue the same sequence of collective forwards, so the capacity and the
  chunk count come from the group-agreed row count (``_group_num_tokens``), never
  from this rank's own; a rank with fewer rows runs empty chunks.
* Communicators: one cco communicator per operator family, sized for all of
  its capacities (``mega_cco.mega_communicator``).
* Weights: laid out by ``MegaMoEInternode.prepare_weights`` from the raw
  checkpoint layout (gate rows then up rows).

Pad rows, which ATOM routes to ``-1``, are invalid slots to the op: they are
not dispatched.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import NamedTuple

import torch

from atom.model_ops.fused_moe.flydsl_mega_experts import (
    _max_tokens_hint,
    cached_mega_instance,
    log_mega_capacity,
    mega_swiglu_limit,
    pop_mega_instances,
)
from atom.model_ops.fused_moe.mega_cco import mega_communicator, register_closer
from atom.utils import forward_context

logger = logging.getLogger("atom")

# Decode capacities, smallest first. A unified decode step (incl. speculative
# verify: bs * (1 + num_spec)) runs on the smallest capacity that fits.
_DECODE_MTPRS = (32, 64, 128, 256, 512, 1024)
# Prefill capacity cap: each capacity owns its symmetric buffers, so a larger
# prefill step runs in chunks of this size instead.
_PREFILL_MTPR = 4096
# Tags this implementation's keys in the Mega method's instance cache.
_CACHE_TAG = "internode"

# Operator family (the instance key without the capacity) -> the cco
# communicator all of its capacities allocate on (mega_cco.mega_communicator).
_COMMUNICATORS: dict = {}


def close_internode_instances() -> None:
    """Close this implementation's cached operators, newest first, while their
    communicators and the distributed groups are alive (mega_cco's
    close_mega_operators runs this first), attempting every close even when
    one raises."""
    instances = pop_mega_instances(_CACHE_TAG)
    _COMMUNICATORS.clear()
    if instances:
        logger.info("[MEGA-INTERNODE] closing %d cached capacities", len(instances))
    with ExitStack() as cleanup:
        for instance in instances:
            cleanup.callback(instance.close)


def build_internode_weights(layer) -> None:
    """Lay the raw MXFP4 weights out for the op, replacing ATOM's shuffle.

    w13 [E, 2*inter, hidden//2] (gate rows, then up rows) and w2
    [E, hidden, inter//2] with their per-1x32 e8m0 scales.
    """
    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

    E = int(layer.w13_weight.shape[0])
    if E != layer.local_num_experts:
        raise RuntimeError(
            f"internode MegaMoE: local weights {E} != local_num_experts "
            f"{layer.local_num_experts}"
        )
    (
        layer._mega_w1,
        layer._mega_w1_scale,
        layer._mega_w2,
        layer._mega_w2_scale,
    ) = MegaMoEInternode.prepare_weights(
        layer.w13_weight.data,
        layer.w13_weight_scale.data,
        layer.w2_weight.data,
        layer.w2_weight_scale.data,
    )


def refuse_unsupported_activation(layer) -> None:
    """Refuse, before its MXFP4 weights are allocated, a layer whose experts
    gate other than with SiLU: MegaMoEInternode is served with the SiLU gating
    it was run with (DeepSeek-V4.1)."""
    from aiter import ActivationType

    if layer.activation != ActivationType.Silu:
        raise NotImplementedError(
            "internode MegaMoE runs SiLU gating only; got activation="
            f"{layer.activation}"
        )


def _rank_world():
    from aiter.dist.parallel_state import get_ep_group

    group = get_ep_group()
    return int(group.rank_in_group), int(group.world_size)


def _communicator(family, capacities, *, model_dim, inter_dim, experts, topk, quant):
    """The cco communicator the ``capacities`` of one operator family allocate
    their windows on (above 1024 rows, only the rail windows: AITER puts the
    node-local window on a communicator the operator owns), sized for all of
    them before the first is built. Collective over the EP group."""
    comm = _COMMUNICATORS.get(family)
    if comm is not None:
        return comm
    from aiter.dist.parallel_state import get_ep_group
    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

    group = get_ep_group()
    world = int(group.world_size)
    per_rank_vmm = sum(
        MegaMoEInternode.required_vmm_bytes(
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            max_tok_per_rank=mtpr,
        )
        for mtpr in capacities
    )
    register_closer(close_internode_instances)
    comm = _COMMUNICATORS[family] = mega_communicator(
        group.device_communicator.get_or_create_all2all_manager("mori_v2"),
        ep_size=world,
        ep_rank=int(group.rank_in_group),
        ep_src_global_rank=group.ranks[0],
        per_rank_vmm=per_rank_vmm,
    )
    return comm


class InternodeRoute(NamedTuple):
    """A layer's operators, built at its first call: the prefill capacity's,
    then each decode capacity's, smallest first; and this rank in the EP
    group."""

    rank: int
    prefill: object
    decode: tuple


def _route(layer, *, model_dim, inter_dim, experts, topk, quant, max_tokens):
    """Build ``layer``'s capacities, every rank in the same order (symmetric
    allocations), on its family's communicator."""
    rank, world = _rank_world()
    swiglu_limit = mega_swiglu_limit(layer)
    # SiLU (refuse_unsupported_activation); swiglu_limit is baked into GEMM1 at
    # compile time.
    family = (
        _CACHE_TAG,
        torch.cuda.current_device(),
        rank,
        world,
        model_dim,
        inter_dim,
        experts,
        topk,
        quant,
        swiglu_limit,
    )
    # The op takes a power-of-two capacity. Keep the minimum decode capacity;
    # the larger ones are built only when the budget can reach them. EP keeps
    # rows local and the runner caps graph token rows at this same budget.
    rounded = 1 << (max_tokens - 1).bit_length()
    prefill = min(_PREFILL_MTPR, max(_DECODE_MTPRS[0], rounded))
    capacities = (prefill, *(m for m in _DECODE_MTPRS if m < prefill))

    def instance(mtpr):
        def build():
            from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

            op = MegaMoEInternode(
                rank=rank,
                world_size=world,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=experts,
                topk=topk,
                quant=quant,
                w1=layer._mega_w1,
                w1_scale=layer._mega_w1_scale,
                w2=layer._mega_w2,
                w2_scale=layer._mega_w2_scale,
                max_tok_per_rank=mtpr,
                swiglu_limit=swiglu_limit,
                communicator=_communicator(
                    family,
                    capacities,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    experts=experts,
                    topk=topk,
                    quant=quant,
                ),
            )
            if rank == 0:
                logger.info(
                    "[MEGA-INTERNODE] built capacity=%d ep=%d experts/rank=%d topk=%d",
                    mtpr,
                    world,
                    experts // world,
                    topk,
                )
            return op

        return cached_mega_instance((*family, mtpr), build, capacity=mtpr)

    ops = [instance(m) for m in capacities]
    return InternodeRoute(rank, ops[0], tuple(ops[1:]))


def _group_num_tokens(fc) -> int:
    """This pass's token count, agreed across ranks (target verify and draft
    passes each use their own), as MegaMoEV2's route hint has it."""
    rows = _max_tokens_hint(fc, pcp_merge=False)
    if rows is not None:
        return rows
    return int(fc.dp_metadata.max_tokens_across_dp)


def _run_chunk(op, layer, hidden_states, topk_ids, topk_weights, start, num_tokens):
    """Run tokens [start, start+num_tokens) of this rank (num_tokens may be 0)
    through one op call."""
    # Record quantization packs these inputs directly into operator-owned storage.
    # Invalid expert IDs are skipped by the operator regardless of their weights.
    # Slicing also handles an empty local chunk without forwarding stale buffer rows.
    end = start + num_tokens
    op.bind_weights(
        layer._mega_w1, layer._mega_w1_scale, layer._mega_w2, layer._mega_w2_scale
    )
    with torch.inference_mode(False), torch.no_grad():
        return op.forward(
            hidden_states[start:end].contiguous(),
            topk_weights[start:end],
            topk_ids[start:end],
        )


class MegaInternode:
    """AITER MegaMoEInternode (gfx950, two-node EP16) as the implementation
    behind the Mega method and ``MegaFusedExperts`` (``mega_impl_for``)."""

    # The op takes no shared expert: each layer keeps its own MLP.
    takes_shared_in = False

    def validate(self, moe) -> None:
        """Refuse a sharding the op does not run, before any weight is
        allocated."""
        from atom.config import validate_internode_mega_topology

        parallel = moe.moe_parallel_config
        validate_internode_mega_topology(
            use_ep=parallel.use_ep,
            tp_size=parallel.tp_size,
            dp_size=parallel.dp_size,
            ep_size=parallel.ep_size,
            local_ep_size=parallel.local_ep_size,
        )
        # The inherited routing/layout/forward paths use this selector to keep
        # rows local; refuse the DP-gather fallback.
        if not parallel.use_mori_kernels:
            raise ValueError(
                "internode MegaMoE requires the MoRI all-to-all path: use "
                "moe_all2all_backend='auto' or 'mori', install MoRI, and "
                "unset ATOM_DISABLE_MORI_EP"
            )

    def init_method(self, method) -> None:
        """Keep the inherited routing on the EP all-to-all path."""
        method.use_triton_ep = False

    def on_create_weights(self, layer) -> None:
        refuse_unsupported_activation(layer)

    def prepare_weights(self, layer) -> None:
        build_internode_weights(layer)
        # The raw scales are rebuilt into the op's layouts as well.
        for name in ("w13_weight_scale", "w2_weight_scale"):
            tensor = getattr(layer, name)
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)

    def routed_expert_copies(self, layer):
        """MegaMoEInternode's layout is its own, so it keeps none: mono refuses
        DP attention over 16 ranks today, and a mono path that did not must not
        read these as MegaMoEV2's."""
        raise NotImplementedError(
            "internode MegaMoE keeps no routed-expert copies for mono decode"
        )

    def shared_stream_allowed(self, moe, layer, *, model_dim, inter_dim, quant):
        """Never: the op has no staged route; its fused launch is persistent
        and waits on the peer ranks."""
        return False

    def run(
        self,
        fused_experts,
        hidden_states,
        topk_weights,
        topk_ids,
        *,
        num_experts,
        activation,
    ):
        del activation  # SiLU, refused otherwise at create_weights
        layer = fused_experts._layer
        route = fused_experts._route
        if route is None:
            route = fused_experts._route = _route(
                layer,
                model_dim=fused_experts._model_dim,
                inter_dim=fused_experts._inter_dim,
                experts=num_experts,
                topk=int(topk_ids.shape[1]),
                quant=fused_experts._quant,
                max_tokens=fused_experts._mtpr,
            )
        num_tokens = int(hidden_states.shape[0])
        topk_ids = topk_ids.to(torch.int32).contiguous()
        topk_weights = topk_weights.to(torch.float32).contiguous()
        fc = forward_context.get_forward_context()
        group_num_tokens = _group_num_tokens(fc)
        if num_tokens > group_num_tokens:
            raise RuntimeError(
                f"internode MegaMoE: local tokens {num_tokens} > group tokens "
                f"{group_num_tokens}"
            )
        out = torch.empty(
            num_tokens,
            fused_experts._model_dim,
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        op = next((op for op in route.decode if group_num_tokens <= op.mtpr), None)
        capacity = route.prefill.mtpr if op is None else op.mtpr
        context = fc.context
        if (
            route.rank == 0
            and context is not None
            and context.running_tokens_are_unified
            and context.running_tokens > 0
        ):
            log_mega_capacity(context.is_draft, group_num_tokens, capacity)
        args = (layer, hidden_states, topk_ids, topk_weights)
        if op is not None:
            res = _run_chunk(op, *args, 0, num_tokens)
            out.copy_(res[:num_tokens])
            return out
        for c in range((group_num_tokens + capacity - 1) // capacity):
            start = c * capacity
            num_chunk_tokens = max(0, min(num_tokens - start, capacity))
            res = _run_chunk(route.prefill, *args, start, num_chunk_tokens)
            if num_chunk_tokens > 0:
                out[start : start + num_chunk_tokens].copy_(res[:num_chunk_tokens])
        return out

    def m_tile(self, route, rows_per_rank: int) -> None:
        """None: MegaMoEInternode runs at its compiled capacity and answers no
        M-tile query."""


MEGA_INTERNODE = MegaInternode()
