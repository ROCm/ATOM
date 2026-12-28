# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM MoE rollout patches for train-inference consistency (Qwen3-MoE).

aiter's 2-stage ``fused_moe`` accumulates the top-k expert outputs with atomics,
so a token's output changes with the batch around it. The patched unquantized
and per_1x128 FP8 methods route with ``fused_route_expand`` and run the experts
on expanded rows with a fixed-order reduce (``atomrl.moe.batch_invariant_experts``,
``atomrl.moe.batch_invariant_fp8_experts``) on ATOM's own shuffled weights, the
kernels the trainer's experts run. With ATOMRL_BI_ROUTER_GEMM=1 every
``Qwen3MoeSparseMoeBlock`` gate computes its logits with ``router_gemm``, as the
trainer's router does; otherwise the gate's ``tgemm.mm`` runs the aligned
BF16 GEMM.
"""

import logging
import os

logger = logging.getLogger("atomrl.alignment.moe")

_STASH = "_atomrl_bi_route"


def bi_router_gemm() -> bool:
    return os.environ.get("ATOMRL_BI_ROUTER_GEMM", "0") == "1"


def _plain_softmax(layer) -> bool:
    return (
        not layer.use_grouped_topk
        and layer.custom_routing_function is None
        and layer.scoring_func == "softmax"
        and layer.e_score_correction_bias is None
        and not getattr(layer, "num_fused_shared_experts", 0)
        and getattr(layer, "balance_router_logits", None) is None
    )


def _patch_select(method_cls, supported):
    from atomrl.moe.batch_invariant_experts import fused_route_expand

    orig = method_cls.select_experts

    def select_experts(self, layer, x, router_logits):
        if not supported(self, layer):
            layer.__dict__.pop(_STASH, None)
            return orig(self, layer, x, router_logits)
        weights, ids, ones, x_rep = fused_route_expand(
            router_logits, x, layer.top_k, bool(layer.renormalize)
        )
        layer.__dict__[_STASH] = (ids, ones, x_rep)
        return weights, ids

    method_cls.select_experts = select_experts


def _take_route(layer, topk_ids):
    """The (ones, x_rep) ``select_experts`` built with these ids, or None."""
    stash = layer.__dict__.pop(_STASH, None)
    if stash is None:
        return None
    if stash[0] is not topk_ids:
        raise RuntimeError(
            f"{layer.prefix}: experts got ids other than the batch-invariant route's"
        )
    return stash[1], stash[2]


def patch_moe(module) -> None:
    """Unquantized and per_1x128 FP8 ``FusedMoE`` on the batch-invariant path."""
    from aiter import QuantType

    from atomrl.moe.batch_invariant_experts import batch_invariant_experts_core
    from atomrl.moe.batch_invariant_fp8_experts import batch_invariant_fp8_experts_core

    def unquantized_ok(method, layer):
        return (
            getattr(method, "fused_experts", None) is None
            and not layer.apply_router_weight_on_input
            and layer.expert_map is None
            and _plain_softmax(layer)
        )

    def fp8_ok(method, layer):
        return (
            method.quant_type == QuantType.per_1x128
            and getattr(method, "fused_experts", None) is None
            and not layer.apply_router_weight_on_input
            and layer.expert_map is None
            and getattr(layer, "w13_input_scale", None) is None
            and getattr(layer, "w2_input_scale", None) is None
            and not getattr(layer, "swiglu_limit", 0.0)
            and _plain_softmax(layer)
        )

    unquantized = module.UnquantizedFusedMoEMethod
    _patch_select(unquantized, unquantized_ok)
    orig_apply = unquantized.apply

    def apply(self, layer, x, topk_weights, topk_ids, *args, **kwargs):
        route = _take_route(layer, topk_ids)
        if route is None:
            return orig_apply(self, layer, x, topk_weights, topk_ids, *args, **kwargs)
        ones, x_rep = route
        return batch_invariant_experts_core(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            ones=ones,
            x_rep=x_rep,
            expert_mask=layer.expert_mask,
            activation=layer.activation,
        )

    unquantized.apply = apply

    fp8 = module.Fp8MoEMethod
    _patch_select(fp8, fp8_ok)
    orig_fp8_apply = fp8.apply

    def fp8_apply(self, layer, x, topk_weights, topk_ids, *args, **kwargs):
        route = _take_route(layer, topk_ids)
        if route is None:
            return orig_fp8_apply(
                self, layer, x, topk_weights, topk_ids, *args, **kwargs
            )
        ones, x_rep = route
        return batch_invariant_fp8_experts_core(
            x,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            ones=ones,
            x_rep=x_rep,
            expert_mask=layer.expert_mask,
            activation=layer.activation,
        )

    fp8.apply = fp8_apply
    logger.info(
        "aligned MoE: unquantized and per_1x128 FP8 experts are batch-invariant"
    )


def patch_qwen3_moe_gate(module) -> None:
    """ATOMRL_BI_ROUTER_GEMM=1: Qwen3-MoE gates compute their logits with ``router_gemm``."""
    if not bi_router_gemm():
        return
    from atomrl.moe.batch_invariant_experts import router_gemm

    block = module.Qwen3MoeSparseMoeBlock
    orig_init = block.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        gate = self.gate

        def forward(x, *_args, _gate=gate, **_kwargs):
            if getattr(_gate.weight, "is_shuffled", False):
                raise RuntimeError(
                    f"{_gate.prefix}: router_gemm reads a plain (E, K) gate weight"
                )
            return router_gemm(x, _gate.weight)

        gate.forward = forward

    block.__init__ = __init__
    logger.info("aligned MoE: Qwen3-MoE gates run router_gemm")
