# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter MegaMoEInternode (two-node EP16 fused MoE) behind ``MegaFusedExperts``.

``moe_backend="mega"`` on two-node EP16 replaces dispatch + GEMM1 + activation + GEMM2 +
combine of an MXFP4 MoE layer with aiter's ``MegaMoEInternode``, which quantizes
the bf16 rows itself in the format ``MegaMxfp4MoEMethod.mega_quant(self.moe)``
picks (under ``ATOM_MEGA_MOE_QUANT=auto``, the checkpoint's declared expert
activation quantization -- A8W4 for DSv4.1, A4W4 for checkpoints declaring MXFP4
activations -- or overridden by ``ATOM_MEGA_MOE_QUANT``).

Capacities. The prefill capacity rounds the scheduler's token budget (the same
on every rank, as on one node) up to a power of two, between 32 and 4096;
larger steps are chunked. The scheduler budget also bounds captured
token rows. Instances are shared by every shape-identical MoE layer (weights
are bound per call):

* decode: ``mtpr`` in ``_DECODE_MTPRS`` below the prefill capacity, the
  smallest that fits the group-agreed row count;
* prefill: the budgeted capacity; a larger step is split into chunks.

Every rank must issue the same sequence of collective forwards, so the
capacity and the chunk count come from the group-agreed row count
(``_group_rows``), never from this rank's own row count; a rank with fewer
rows runs empty chunks.

Pad rows, which ATOM routes to ``-1``, are invalid slots to the op: they are
not dispatched.

Weights: laid out by ``MegaMoEInternode.prepare_weights`` from the raw
checkpoint layout (gate rows then up rows).
"""

from __future__ import annotations

import logging
from contextlib import ExitStack

import torch

from atom.model_ops.fused_moe.flydsl_mega_experts import _max_tokens_hint
from atom.model_ops.fused_moe.mega_cco import mega_communicator, register_closer
from atom.utils import forward_context

logger = logging.getLogger("atom")

# Decode capacities, smallest first. A unified decode step (incl. speculative
# verify: bs * (1 + num_spec)) runs on the smallest capacity that fits.
_DECODE_MTPRS = (32, 64, 128, 256, 512, 1024)
# Prefill capacity cap: each capacity owns its symmetric buffers, so a larger
# prefill step runs in chunks of this size instead.
_PREFILL_MTPR = 4096

_INSTANCES: dict = {}
# Instance key without the capacity -> the cco communicator all of its
# capacities allocate on (mega_cco.mega_communicator).
_COMMUNICATORS: dict = {}


def close_internode_instances() -> None:
    """Close cached operators, newest first, while their communicators and
    the distributed groups are alive (mega_cco.close_mega_operators runs this
    first), attempting every close even when one raises."""
    instances = list(_INSTANCES.values())
    _INSTANCES.clear()
    _COMMUNICATORS.clear()
    _CAPACITY_LOGGED.clear()
    if instances:
        logger.info("[MEGA-INTERNODE] closing %d cached capacities", len(instances))
    with ExitStack() as cleanup:
        for instance in instances:
            cleanup.callback(instance["op"].close)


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


def _rank_world():
    from aiter.dist.parallel_state import get_ep_group

    group = get_ep_group()
    return int(group.rank_in_group), int(group.world_size)


def _communicator(family, capacities, *, model_dim, inter_dim, experts, topk, quant):
    """The cco communicator all ``capacities`` of one operator family allocate
    on, sized for all of them before the first is built, as the gfx1250
    MegaMoE sizes its own. Collective over the EP group."""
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


def _get_instance(
    mtpr,
    *,
    capacities,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    layer,
    activation,
    swiglu_limit,
    situ_beta=1.0,
    situ_linear_beta=1.0,
):
    """The operator of ``mtpr``, one of the family's ``capacities``."""
    # Activation parameters are baked into GEMM1 at compile time.
    rank, world = _rank_world()
    family = (
        torch.cuda.current_device(),
        rank,
        world,
        model_dim,
        inter_dim,
        experts,
        topk,
        quant,
        activation,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
    )
    key = (*family, mtpr)
    inst = _INSTANCES.get(key)
    if inst is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"internode MegaMoE capacity {mtpr} was not built before graph capture"
            )
        from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

        communicator = _communicator(
            family,
            capacities,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
        )
        with torch.inference_mode(False), torch.no_grad():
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
                act=activation,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                communicator=communicator,
            )
            inst = {"op": op}
            _INSTANCES[key] = inst
            register_closer(close_internode_instances)
        if rank == 0:
            logger.info(
                "[MEGA-INTERNODE] built capacity=%d ep=%d experts/rank=%d topk=%d",
                mtpr,
                world,
                experts // world,
                topk,
            )
    return inst


def _run_chunk(inst, layer, x, ids, wts, start, n):
    """Run rows [start, start+n) of this rank (n may be 0) through one op call."""
    op = inst["op"]
    # Record quantization packs these inputs directly into operator-owned storage.
    # Invalid expert IDs are skipped by the operator regardless of their weights.
    # Slicing also handles an empty local chunk without forwarding stale buffer rows.
    end = start + n
    op.bind_weights(
        layer._mega_w1, layer._mega_w1_scale, layer._mega_w2, layer._mega_w2_scale
    )
    with torch.inference_mode(False), torch.no_grad():
        return op.forward(x[start:end].contiguous(), wts[start:end], ids[start:end])


def _group_rows(fc=None) -> int:
    """This pass's row count, agreed across ranks (target verify and draft
    passes each use their own), as the single-node Mega path hints it."""
    if fc is None:
        fc = forward_context.get_forward_context()
    rows = _max_tokens_hint(fc, pcp_merge=False)
    if rows is not None:
        return rows
    return int(fc.dp_metadata.max_tokens_across_dp)


_CAPACITY_LOGGED: set = set()


def _log_capacity(fc, group_rows: int, capacity: int) -> None:
    """Log each (phase, capacity) on rank 0 the first time a step uses it."""
    context = fc.context
    is_draft = bool(context is not None and context.is_draft)
    key = (is_draft, capacity)
    if key in _CAPACITY_LOGGED:
        return
    _CAPACITY_LOGGED.add(key)
    if _rank_world()[0] != 0:
        return
    logger.info(
        "[MEGA-CAPACITY] phase=%s tokens=%d capacity=%d",
        "draft" if is_draft else "target",
        group_rows,
        capacity,
    )


class InternodeMegaMoE:
    """MegaMoEInternode behind ``MegaFusedExperts`` on two-node EP16: the
    capacities of one layer and its forward over them."""

    def __init__(
        self, layer, *, model_dim: int, inter_dim: int, max_tokens: int, quant: str
    ):
        if max_tokens <= 0:
            raise ValueError(
                f"internode MegaMoE token budget must be positive: {max_tokens}"
            )
        self._layer = layer
        self._quant = quant
        self._model_dim = model_dim
        self._inter_dim = inter_dim
        # The op takes a power-of-two capacity. Keep the minimum decode
        # capacity; the larger ones are built only when the budget can reach
        # them. EP keeps rows local and the runner caps graph token rows
        # at this same scheduler budget.
        rounded_tokens = 1 << (max_tokens - 1).bit_length()
        self._prefill_mtpr = min(_PREFILL_MTPR, max(_DECODE_MTPRS[0], rounded_tokens))
        self._decode_mtprs = tuple(m for m in _DECODE_MTPRS if m < self._prefill_mtpr)
        # (prefill, decode capacities), built on the first call: a layer's
        # activation parameters reach this backend only through its calls.
        self._instances = None

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        experts: int,
        activation,
        moe_extra_args: dict,
    ) -> torch.Tensor:
        from aiter import ActivationType

        if activation == ActivationType.Situv2:
            act, limit = "situv2", 0.0
            beta = moe_extra_args["beta"]
            linear_beta = moe_extra_args["linear_beta"]
            beta = 1.0 if beta is None else float(beta)
            linear_beta = 1.0 if linear_beta is None else float(linear_beta)
        elif activation in (None, ActivationType.Silu):
            # SwiGLU; a positive swiglu_limit (DeepSeek-V4: 10) clamps it.
            act, limit = "silu", float(moe_extra_args["swiglu_limit"])
            beta = linear_beta = 1.0
        else:
            raise NotImplementedError(
                f"internode MegaMoE: unsupported activation {activation}"
            )
        layer = self._layer
        rows = int(x.shape[0])
        topk = int(topk_ids.shape[1])
        ids = topk_ids.to(torch.int32).contiguous()
        wts = topk_weights.to(torch.float32).contiguous()
        if self._instances is None:
            build = {
                "model_dim": self._model_dim,
                "inter_dim": self._inter_dim,
                "experts": experts,
                "topk": topk,
                "quant": self._quant,
                "layer": layer,
                "activation": act,
                "swiglu_limit": limit,
                "situ_beta": beta,
                "situ_linear_beta": linear_beta,
            }
            build["capacities"] = (self._prefill_mtpr, *self._decode_mtprs)
            # Same construction order on every rank (symmetric allocations).
            self._instances = (
                _get_instance(self._prefill_mtpr, **build),
                [_get_instance(m, **build) for m in self._decode_mtprs],
            )
        inst_p, inst_ds = self._instances

        fc = forward_context.get_forward_context()
        group_rows = _group_rows(fc)
        if rows > group_rows:
            raise RuntimeError(
                f"internode MegaMoE: local rows {rows} > group rows {group_rows}"
            )
        out = torch.empty(rows, self._model_dim, dtype=torch.bfloat16, device=x.device)
        for inst_d in inst_ds:
            if group_rows <= inst_d["op"].mtpr:
                _log_capacity(fc, group_rows, inst_d["op"].mtpr)
                res = _run_chunk(inst_d, layer, x, ids, wts, 0, rows)
                out.copy_(res[:rows])
                return out
        cap = self._prefill_mtpr
        _log_capacity(fc, group_rows, cap)
        for c in range((group_rows + cap - 1) // cap):
            start = c * cap
            n = max(0, min(rows - start, cap))
            res = _run_chunk(inst_p, layer, x, ids, wts, start, n)
            if n > 0:
                out[start : start + n].copy_(res[:n])
        return out
