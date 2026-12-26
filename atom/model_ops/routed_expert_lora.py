# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A fused MoE whose routed experts carry LoRA adapters (DeepSeek-V4.1's
`attach_routed_expert_lora`), run around them.

aiter's fused MoE applies the SwiGLU inside stage 1, and gate_up's delta has to
land before it. `fused_moe` hands the pre-activation gate/up and the sorted
routes to a ``pre_act_hook``; in it, per sorted block of one expert e
(`moe_lora_expand`, `moe_lora_shrink`):

    gate_up[t, k] += (scale * x_t A) B_e      A the layer's, B_e expert e's
    u[t, k]        = w[t, k] * act(gate_up[t, k]) A'_e

act the clamped SwiGLU, w the routing weight stage 2 applies. Once stage 2 has
summed the routes, ``out += scale * (sum_k u[t, k]) B'``: down's B is the
layer's, so it is applied once per token. Like the base output it is added to,
the result is this rank's experts' part, which the caller's all-reduce sums.

Built for the configuration V4.1 runs: MXFP4 weights preshuffled with gate and
up interleaved, MXFP8 activations, SwiGLU. Where the weights' widths are padded,
the factors are zero in the padding.
"""

from functools import partial

import torch

from atom.utils.forward_context import pass_scheduled_tokens_gpu


def unsupported_reason(rank: int) -> str | None:
    """Why AITER cannot run routed-expert adapters of ``rank`` here, or None."""
    from aiter.ops.triton.moe.moe_lora import moe_lora_supported

    ok, why = moe_lora_supported(rank)
    return None if ok else why


def unsupported_experts(experts, config) -> str | None:
    """Why ``experts`` (a built `FusedMoE`) cannot run adapted under ``config``,
    or None. Only the path `fused_moe_with_adapters` replaces applies them, on
    rows no other rank sent, and an adapter slot is an expert's place at load.
    AITER says which widths its pre-activation hook takes."""
    from aiter.fused_moe import pre_act_hook_supported

    method, parallel = experts.quant_method, experts.moe_parallel_config
    if not (
        getattr(method, "is_guinterleave", False)
        and getattr(method, "fp8_activations", False)
    ):
        return "its experts are not MXFP4 weights on MXFP8 activations"
    if config.moe_backend != "standard":
        return f"--moe-backend {config.moe_backend} runs the experts itself"
    if experts.num_fused_shared_experts:
        return "the shared expert is fused into its experts"
    if config.eplb_enable:
        return "EPLB moves experts between slots, and not their adapters"
    if (
        (parallel.use_ep and parallel.dp_size > 1)
        or experts.gathers_dp_rows
        or parallel.dwdp
        or parallel.dp_logical_ratio > 1
        or parallel.pcp_merge
    ):
        return (
            "its experts run rows of other ranks (data-parallel attention, "
            "DWDP or a merged prefill-context group)"
        )
    if method.use_triton or method.use_triton_ep:
        return "Triton runs its experts (ATOM_USE_TRITON_MOE)"
    if experts._comm_fused_moe is not None:
        return "the comm-fused MoE runs its experts"
    width = experts.w13_weight.shape[1] // 2
    ok, why = pre_act_hook_supported(width)
    if not ok:
        return (
            f"AITER's pre-activation hook does not take them: {why}; with "
            f"--enable-expert-parallel a rank holds its experts whole"
        )
    return None


def run_adapted_experts(
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_scale: torch.Tensor | None = None,
    gathered: bool = False,
    shared_add: torch.Tensor | None = None,
    shared_ready=None,
    placed: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``layer``'s `FusedMoE.expert_pass` once it carries adapters, whatever
    their values: a captured graph replays the path it was captured on, so a
    sync must not change it. `unsupported_experts` refused at startup what
    would gather rows or have the experts add a shared output. ``out`` is an
    offer of storage, not taken here."""
    assert x_scale is None and shared_add is None and not gathered
    method = layer.quant_method
    if not placed:
        topk_weights, topk_ids = method.place_experts(layer, topk_weights, topk_ids)
    return fused_moe_with_adapters(
        layer,
        hidden_states,
        topk_weights,
        topk_ids,
        expert_mask=layer.expert_mask,
        num_local_tokens=pass_scheduled_tokens_gpu(topk_ids.shape[0]),
        swiglu_limit=layer.swiglu_limit,
        hidden_pad=method.hidden_pad,
        intermediate_pad=method.intermediate_pad or 0,
    )


def install(experts) -> None:
    """Have ``experts`` (a `FusedMoE` whose factors are attached) run them."""
    experts.expert_pass = partial(run_adapted_experts, experts)


def fused_moe_with_adapters(
    experts,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_mask,
    num_local_tokens,
    swiglu_limit: float,
    hidden_pad: int = 0,
    intermediate_pad: int = 0,
) -> torch.Tensor:
    """``experts``' routed output for ``x`` [M, dim] with their adapters, this
    rank's part: what `fused_moe` returns for the base, plus the deltas.
    ``hidden_pad`` / ``intermediate_pad``: the weights' padding past the model's
    widths (a TP cut's intermediate rounds up to the quant method's alignment),
    which the stages skip."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.triton.moe.moe_lora import moe_lora_expand, moe_lora_shrink

    tokens, topk = topk_ids.shape
    scale = experts.lora_scale
    rank = experts.lora_gate_up_A.weight.shape[0]
    t = (x @ experts.lora_gate_up_A.weight.t()) * scale
    u = torch.zeros(tokens, topk, rank, dtype=torch.float32, device=x.device)

    def hook(gate_up, routes):
        rows = (routes.sorted_token_ids, routes.sorted_expert_ids, routes.num_valid_ids)
        moe_lora_expand(
            t, experts.lora_gate_up_B.weight, gate_up, *rows, routes.block_m
        )
        moe_lora_shrink(
            gate_up,
            experts.lora_down_A.weight,
            u,
            *rows,
            routes.sorted_weights,
            routes.block_m,
            swiglu_limit,  # 0 is no clamp, as stage 1 reads it
        )

    out = fused_moe(
        x,
        experts.w13_weight,
        experts.w2_weight,
        topk_weights,
        topk_ids,
        expert_mask=expert_mask,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=experts.w13_weight_scale,
        w2_scale=experts.w2_weight_scale,
        num_local_tokens=num_local_tokens,
        hidden_pad=hidden_pad,
        intermediate_pad=intermediate_pad,
        swiglu_limit=swiglu_limit,
        gate_mode="interleave",
        pre_act_hook=hook,
    )
    out.addmm_(u.sum(1).to(out.dtype), experts.lora_down_B.weight.t(), alpha=scale)
    return out
