# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron MoE training options shared by the model provider and native engine."""

from __future__ import annotations

from functools import wraps

import torch


def freeze_moe_router(module: torch.nn.Module) -> None:
    """Freeze router parameters before DDP and optimizer construction.

    The weights remain in the model state dict.
    """
    frozen = [p for n, p in module.named_parameters() if ".mlp.router." in n]
    if not frozen:
        raise ValueError("freeze_moe_router: the model has no MoE router")
    for p in frozen:
        p.requires_grad_(False)


def skip_frozen_router_wgrad() -> None:
    """Have Megatron's router gating skip the weight gradient of a frozen router.

    ``RouterGatingLinearFunction.backward`` returns a weight gradient whether the
    weight wants one or not, and autograd discards it for a frozen router. With
    ``moe_router_dtype: fp64`` it is an fp64 GEMM reducing over every token of the
    micro batch, the slowest op of the router: 1.9 ms per Qwen3-30B-A3B layer per
    16k tokens on MI355X, against 0.35 ms for the forward. The input gradient is
    computed by the same ops as before, so the backward is bit for bit the same.
    """
    from megatron.core.transformer.moe import moe_utils

    fn = moe_utils.RouterGatingLinearFunction
    if getattr(fn, "_atomrl_frozen_wgrad", False):
        return
    full = fn.backward

    def backward(ctx, grad_output):
        # The optional bf16 backward owns fp32 routers in either install order.
        if ctx.needs_input_grad[1] or (
            ctx.router_dtype == torch.float32 and getattr(fn, "_lumen_bwd_bf16", False)
        ):
            return full(ctx, grad_output)
        inp, weight, bias = ctx.saved_tensors
        grad = grad_output.view(-1, grad_output.shape[-1])
        if moe_utils.te_general_gemm is not None and ctx.router_dtype != torch.float64:
            grad_input = moe_utils.te_general_gemm(
                weight.to(ctx.router_dtype),
                grad,
                ctx.router_dtype,
                layout="NN",
                grad=True,
            )[0]
        else:
            grad_input = torch.mm(grad, weight.to(ctx.router_dtype))
        grad_bias = None
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad.sum(dim=0).to(ctx.weight_dtype)
        return grad_input.to(ctx.input_dtype).view(*inp.shape), None, grad_bias, None

    fn.backward = staticmethod(backward)
    fn._atomrl_full_backward = full
    fn._atomrl_frozen_wgrad = True


def cast_expert_probs(module: torch.nn.Module, dtype: str) -> None:
    """Hand the MoE experts fp32 routing probabilities from an fp64 router.

    With ``moe_router_dtype: fp64`` the probabilities reach the experts in fp64, so
    the probability-weighted activation (``swiglu(y) * probs``) and its backward run
    in fp64 over the whole permuted activation: 5.5 ms per Qwen3-30B-A3B layer per
    16k tokens on MI355X, against 3.0 ms with fp32 probabilities. The router's
    logits, softmax and top-k stay fp64; only the weighting changes, which moves
    about 4e-6 of the bf16 activations by one ulp.
    """
    if dtype != "fp32":
        raise ValueError(
            f"moe_expert_probs_dtype: only 'fp32' is supported, got {dtype!r}"
        )
    experts = [m for n, m in module.named_modules() if n.endswith(".mlp.experts")]
    if not experts:
        raise ValueError("moe_expert_probs_dtype: the model has no MoE experts")

    def cast(_module, args, kwargs):
        probs = args[2] if len(args) > 2 else kwargs.get("permuted_probs")
        if probs is None or probs.dtype != torch.float64:
            return None
        if len(args) > 2:
            return (*args[:2], probs.float(), *args[3:]), kwargs
        return args, {**kwargs, "permuted_probs": probs.float()}

    added = 0
    for m in experts:
        if not getattr(m, "_atomrl_fp32_probs", False):
            m.register_forward_pre_hook(cast, with_kwargs=True)
            m._atomrl_fp32_probs = True
            added += 1
    if not added:
        return
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        # print, not logger: Ray forwards worker stdout, not log records.
        print(
            f"[Lumen] {added} MoE expert modules take fp32 "
            "routing probabilities (moe_expert_probs_dtype: fp32)",
            flush=True,
        )


def sort_router_topk() -> None:
    """Have Megatron's router sort its top-k in no-grad forwards too.

    ``topk_routing_with_score_function`` asks ``torch.topk`` for sorted output
    only when grad is enabled. Unsorted, ROCm returns a token's top-k in an
    order that varies from run to run, and the softmax over them sums in that
    order, so the routing probabilities of a log-prob or reference forward
    change in their last bits between two identical calls; MoE amplifies that
    (Qwen3-30B-A3B: 85% of token log-probs differ, by 0.03 on average). Under
    ``enable_grad`` nothing here records a graph: logits that still require
    grad, because a caller computed them before entering ``no_grad``, are
    detached first.
    """
    from megatron.core.transformer.moe import router

    fn = router.topk_routing_with_score_function
    if getattr(fn, "_atomrl_sorted_topk", False):
        return

    @wraps(fn)
    def sorted_topk_routing(logits, *args, **kwargs):
        if torch.is_grad_enabled():
            return fn(logits, *args, **kwargs)
        # A caller may reuse logits computed before entering no_grad.
        if logits.requires_grad:
            logits = logits.detach()
        with torch.enable_grad():
            return fn(logits, *args, **kwargs)

    sorted_topk_routing._atomrl_sorted_topk = True
    sorted_topk_routing._atomrl_unsorted = fn
    router.topk_routing_with_score_function = sorted_topk_routing


def apply_moe_training(*, model=None, args=None, config=None, is_moe=None) -> None:
    """Apply per-model options once experts are final, before the optimizer is built."""
    if model is None or args is None:
        return
    options = args if isinstance(args, dict) else vars(args)
    sorted_topk = options.get("moe_router_sorted_topk")
    if sorted_topk:
        if is_moe is None:
            is_moe = getattr(config, "num_moe_experts", None) or options.get(
                "num_experts"
            )
        if not is_moe:
            raise ValueError("moe_router_sorted_topk needs a MoE model")
    if dtype := options.get("moe_expert_probs_dtype"):
        cast_expert_probs(model, str(dtype))
    if options.get("freeze_moe_router") and options.get("build_optimizer", True):
        freeze_moe_router(model)
        skip_frozen_router_wgrad()
    if sorted_topk:
        sort_router_topk()
